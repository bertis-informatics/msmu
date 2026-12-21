import re
from collections import defaultdict, deque
from collections.abc import Iterable
from typing import Literal, TypedDict

import mudata as md
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .._core._provenance import log_provenance
from .._utils._mudata import copy_mudata
from .._utils._anndata import _get_target_feature_mask, _require_columns
from .._utils._deprecation import warn_deprecated
from .._utils._pandas import split_delimited_strings
from .._utils.fasta import CANONICAL_DECOY_PREFIX
from ..logging_utils import get_logger

logger = get_logger(__name__)

# Group names an error message lists before stopping.
MAX_LISTED_GROUP_NAMES = 5

# The peptide-level input is the reader's own vocabulary: the modality `to_peptide` writes, its
# stripped sequence, its accessions, and the engine's own protein group when the reader carried one.
PEPTIDE_MODALITY = "peptide"
PEPTIDE_COLUMN = "stripped_peptide"
PROTEIN_COLUMN = "proteins"
ENGINE_PROTEIN_GROUP_COLUMN = "engine_protein_group"

InferenceMethod = Literal["parsimony", "engine"]

# Accessions of a protein group string: parsimony joins the members of one group with "," and the
# groups of a shared peptide with ";"; an engine's own string is split the same way, whatever its
# separator means there.
_GROUP_MEMBER_SEPARATORS = re.compile(r"[;,]")
# Joins the members of one protein group.
PROTEIN_GROUP_MEMBER_SEPARATOR = ","


class Mapping(TypedDict):
    repr: dict[str, str]
    memb: dict[str, str]


@log_provenance
def infer_protein(
    mdata: md.MuData,
    *,
    method: InferenceMethod = "parsimony",
    modality: str | None = None,
    protein_colname: str | None = None,
    peptide_colname: str | None = None,
) -> md.MuData:
    """
    Assign each peptide a protein group and say whether it is unique to one group.

    Parameters:
        mdata: `MuData` object to update
        method: `"parsimony"` infers the groups from `.var["proteins"]` by parsimony (indistinguishable
            proteins merged, subset and subsumable proteins collapsed). `"engine"` takes the groups the
            search engine itself reported, `.var["engine_protein_group"]`, without removing an accession or
            merging groups.
        modality: deprecated, the modality is `peptide`
        protein_colname: deprecated, the accessions are `.var["proteins"]`
        peptide_colname: deprecated, the sequences are `.var["stripped_peptide"]`

    Returns:
        `MuData` object with `.var["protein_group"]` and `.var["peptide_type"]` on the peptide modality

    Notes:
        A peptide is `unique` when no other protein group's members are a strict subset of its
        group's members, `shared` otherwise: its peptides are then explained by a smaller group as
        well. Both methods use this rule. Under parsimony a shared peptide's group lists the groups
        it belongs to (`A,B;C`). An engine's protein group is written the same way, its members joined
        by `,` (DIA-NN's `P1;P2` becomes `P1,P2`); a group the engine wrote for shared peptides (`P1;P2`
        beside `P1`) keeps its `;`.

        Targets and decoys (`.var["decoy"] == 1`) are inferred apart, so a decoy peptide never joins
        a target group. `.uns["peptide_map"]` and `.uns["protein_map"]` describe the targets. A decoy
        group named like a target group raises `ValueError`, since `to_protein` would merge the two;
        msmu's readers prevent it by prefixing decoy accessions with `decoy_`.
    """
    modality = _resolve_deprecated_argument("modality", modality, PEPTIDE_MODALITY)
    protein_colname = _resolve_deprecated_argument("protein_colname", protein_colname, PROTEIN_COLUMN)
    peptide_colname = _resolve_deprecated_argument("peptide_colname", peptide_colname, PEPTIDE_COLUMN)
    if method not in ("parsimony", "engine"):
        raise ValueError(f"method should be 'parsimony' or 'engine', got {method!r}.")
    logger.info("Starting protein inference (%s)", method)

    mdata = copy_mudata(mdata)
    if modality not in mdata.mod:
        raise ValueError(f"Modality '{modality}' not found in MuData.")
    var = mdata.mod[modality].var
    _require_columns(var, columns=[peptide_colname, protein_colname], context=f"{modality}.var")
    if method == "engine":
        _require_engine_protein_group(var, modality)

    is_target_feature = _get_target_feature_mask(var)
    target_var = var.loc[is_target_feature]
    peptide_map, protein_map = _group_mapping(method, target_var, peptide_colname, protein_colname)
    mdata.uns["peptide_map"] = peptide_map
    mdata.uns["protein_map"] = protein_map
    protein_groups = _map_peptides_to_groups(
        peptides=target_var[peptide_colname],
        peptide_to_group=peptide_map.set_index("peptide")["protein_group"],
        context=f"{modality}.var['{peptide_colname}']",
    )
    # Classified apart as well: a decoy group may carry a target's accessions (DIA-NN reports them
    # so), and must not make the target's peptides look shared.
    peptide_types = _classify_peptide_type(protein_groups)

    if not is_target_feature.all():
        decoy_var = var.loc[~is_target_feature]
        decoy_peptide_map, _ = _group_mapping(method, decoy_var, peptide_colname, protein_colname)
        decoy_groups = _map_peptides_to_groups(
            peptides=decoy_var[peptide_colname],
            peptide_to_group=decoy_peptide_map.set_index("peptide")["protein_group"],
            context=f"decoy rows of {modality}.var['{peptide_colname}']",
        )
        _require_distinct_decoy_group_names(protein_groups, decoy_groups, modality)
        protein_groups = pd.concat([protein_groups, decoy_groups]).reindex(var.index)
        peptide_types = pd.concat([peptide_types, _classify_peptide_type(decoy_groups)]).reindex(var.index)

    var["protein_group"] = protein_groups
    var["peptide_type"] = peptide_types

    return mdata


def _resolve_deprecated_argument(name: str, value: str | None, default: str) -> str:
    """The argument's value for this release, with a warning when the caller still passes it."""
    if value is None:
        return default
    warn_deprecated(
        f"infer_protein's {name} argument is deprecated and will be removed: the peptide modality and its "
        f"'{PEPTIDE_COLUMN}' and '{PROTEIN_COLUMN}' columns are fixed."
    )
    return value


def _require_engine_protein_group(var: pd.DataFrame, modality: str) -> None:
    """Every row needs the engine's group: the column, and a value in it. An empty string is no
    value: read_diann writes one for a precursor DIA-NN put in no group, and a reader that prefixed
    the decoys before parsing left a bare decoy prefix where a decoy's group was empty."""
    if ENGINE_PROTEIN_GROUP_COLUMN not in var.columns:
        raise ValueError(
            f"{modality}.var has no '{ENGINE_PROTEIN_GROUP_COLUMN}' column, so there is no engine protein group to "
            "use. read writes it for DIA-NN, MaxQuant and FragPipe tables, as do read_diann, read_maxquant "
            "and read_fragpipe, and to_peptide carries it. Sage and DelPi report no protein groups: use "
            "method='parsimony'."
        )
    engine_groups = var[ENGINE_PROTEIN_GROUP_COLUMN]
    peptides_without_group = int(
        (engine_groups.isna() | (engine_groups == "") | (engine_groups == CANONICAL_DECOY_PREFIX)).sum()
    )
    if peptides_without_group:
        raise ValueError(
            f"{peptides_without_group} peptides of {modality} have no '{ENGINE_PROTEIN_GROUP_COLUMN}': the engine "
            "assigned them to no protein group (DIA-NN leaves Protein.Group empty for a precursor whose protein did "
            f"not pass its protein-level FDR; a bare '{CANONICAL_DECOY_PREFIX}' is such a decoy row). Remove them "
            f"first: mm.pp.filter(mdata, '{modality}', on='var', column='{ENGINE_PROTEIN_GROUP_COLUMN}', keep='ne', "
            f"value='') and, for the decoys, value='{CANONICAL_DECOY_PREFIX}'."
        )


def _group_mapping(
    method: InferenceMethod, var: pd.DataFrame, peptide_colname: str, protein_colname: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The peptide -> group and accession -> group tables of one set of rows (the targets or the decoys)."""
    if method == "engine":
        return get_engine_protein_mapping(var[peptide_colname], var[ENGINE_PROTEIN_GROUP_COLUMN])
    return get_protein_mapping(var[peptide_colname], var[protein_colname])


def get_engine_protein_mapping(peptides: pd.Series, engine_protein_groups: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Take the protein groups the search engine reported, with their members joined by ",".

    Parameters:
        peptides: peptide identifiers aligned to the groups
        engine_protein_groups: the engine's protein group of each peptide

    Returns:
        peptide mapping information: every group the engine wrote
        protein mapping information: each accession with the protein groups it belongs to. A group
        that contains another group (``P1;P2`` next to ``P1``) is the shared peptides' group, not a
        protein group, so it is left out; an accession with no group of its own has no row.
    """
    peptide_map = (
        pd.DataFrame({"peptide": peptides.to_numpy(), "protein_group": engine_protein_groups.to_numpy()})
        .drop_duplicates()
        .reset_index(drop=True)
    )
    groups = pd.Series(peptide_map["protein_group"].unique())
    shared_peptide_groups = _find_groups_containing_another_group(groups.astype(str))
    protein_groups = groups[~groups.astype(str).isin(shared_peptide_groups)]
    # Written as parsimony writes them: the members of a protein group joined by ",". A shared
    # peptides' group keeps ";" between its accessions, as parsimony separates the groups of a shared peptide.
    protein_group_names = {group: PROTEIN_GROUP_MEMBER_SEPARATOR.join(_GROUP_MEMBER_SEPARATORS.split(str(group))) for group in protein_groups}
    peptide_map["protein_group"] = peptide_map["protein_group"].map(lambda group: protein_group_names.get(group, group))
    protein_groups = protein_groups.map(protein_group_names)
    protein_map = (
        pd.DataFrame(
            {
                "initial_protein": protein_groups.map(lambda group: _GROUP_MEMBER_SEPARATORS.split(str(group))),
                "protein_group": protein_groups,
            }
        )
        .explode("initial_protein")
        .drop_duplicates()
        .reset_index(drop=True)
    )
    logger.info("Engine protein groups: %d, shared peptide groups: %d", len(protein_groups), len(shared_peptide_groups))

    return peptide_map, protein_map


def _require_distinct_decoy_group_names(target_groups: pd.Series, decoy_groups: pd.Series, modality: str) -> None:
    """Refuse decoy protein groups named like a target group, which to_protein would merge into one row.

    msmu's readers prefix decoy accessions with ``decoy_``; a modality built elsewhere may not.
    """
    shared_group_names = sorted(set(target_groups) & set(decoy_groups))
    if shared_group_names:
        raise ValueError(
            f"{len(shared_group_names)} decoy protein groups of {modality} share their name with a target group, "
            f"for example {shared_group_names[:MAX_LISTED_GROUP_NAMES]}. Give decoy accessions a prefix such as "
            "'decoy_' (msmu's readers do) so that no decoy is merged into a target protein."
        )


def _map_peptides_to_groups(
    peptides: pd.Series,
    peptide_to_group: pd.Series,
    context: str,
) -> pd.Series:
    """Map peptide identifiers to group IDs and fail loudly on unmapped peptides."""
    mapped_groups = peptides.map(peptide_to_group)
    missing_peptides = peptides[mapped_groups.isna()].dropna().unique().tolist()
    if missing_peptides:
        raise ValueError(f"Missing inferred protein groups for peptides in {context}: {missing_peptides}")

    return mapped_groups


def _classify_peptide_type(protein_groups: pd.Series) -> pd.Series:
    """``unique`` for a group no other group's members are a strict subset of, ``shared`` otherwise.

    A group whose members contain another group's members as a strict subset is explained by that
    smaller group too, so its peptides are not unique evidence: parsimony's ``A,B;C`` next to ``A,B``
    and ``C``, an engine's ``P1;P2`` next to ``P1``. The rule reads the group strings alone, so it
    applies to parsimony's output and to an engine's groups alike. Groups that overlap without one
    containing the other stay ``unique``.
    """
    group_strings = protein_groups.astype(str)
    shared_groups = _find_groups_containing_another_group(group_strings.unique())
    return group_strings.isin(shared_groups).map({True: "shared", False: "unique"})


def _find_groups_containing_another_group(groups: Iterable[str]) -> set[str]:
    """The groups whose members contain another of these groups' members as a strict subset.

    Such a group is explained by the smaller group too: parsimony's ``A,B;C`` next to ``A,B`` and
    ``C``, an engine's ``P1;P2`` next to ``P1``. Groups that overlap without one containing the
    other are not returned.
    """
    members_by_group = {group: frozenset(_GROUP_MEMBER_SEPARATORS.split(group)) for group in groups}
    groups_by_member: dict[str, set[str]] = defaultdict(set)
    for group, members in members_by_group.items():
        for member in members:
            groups_by_member[member].add(group)

    def contains_another_group(group: str) -> bool:
        members = members_by_group[group]
        overlapping_groups = set().union(*(groups_by_member[member] for member in members)) - {group}
        return any(members_by_group[other] < members for other in overlapping_groups)

    return {group for group in members_by_group if contains_another_group(group)}


def get_protein_mapping(
    peptides: pd.Series,
    proteins: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Infer peptide-to-protein group relationships from peptide and protein columns.

    Parameters:
        peptides: peptide identifiers aligned to proteins
        proteins: semicolon-separated accessions aligned to peptides

    Returns:
        peptide mapping information
        protein mapping information
    """
    # Initial load
    map_df = _get_map_df(peptides, proteins)
    _, initial_protein_df = _get_df(map_df)
    logger.info("Initial proteins: %d", len(initial_protein_df))

    # Find indistinguishable proteins
    map_df, indist_map = _find_indistinguishable(map_df)

    # Find subsettable proteins
    map_df, subset_map = _find_subsettable(map_df)

    # Find subsumable proteins
    map_df, subsum_map, removed_proteins = _find_subsumable(map_df)
    # Flatten merged names to drop fully subsumed proteins from the original list
    removed_proteins = [p for p2 in removed_proteins for p in p2.split(",")]
    initial_protein_df = initial_protein_df[~initial_protein_df["protein"].isin(removed_proteins)].reset_index(
        drop=True
    )

    # Get final output
    peptide_map, protein_map = _get_final_output(
        map_df=map_df,
        initial_protein_df=initial_protein_df,
        indist_repr_map=indist_map["repr"],
        subset_repr_map=subset_map["repr"],
        subsum_repr_map=subsum_map["repr"],
    )

    return peptide_map, protein_map


def _get_map_df(
    peptides: pd.Series,
    proteins: pd.Series,
) -> pd.DataFrame:
    """
    Build a long-form peptide-to-protein mapping table from aligned peptide and protein columns.

    Parameters:
        peptides: peptide information
        proteins: protein information

    Returns:
        mapping information
    """
    # Split proteins and explode the DataFrame
    map_df = pd.DataFrame({"protein": proteins, "peptide": peptides})
    map_df["protein"] = split_delimited_strings(map_df["protein"], ";")
    map_df = map_df.explode("protein").drop_duplicates().reset_index(drop=True)

    return map_df.sort_values("protein").reset_index(drop=True)


def _get_peptide_df(map_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize peptides and mark whether each peptide is unique to a single protein group.

    Parameters:
        map_df: mapping information

    Returns:
        peptide information
    """
    # Group by peptide and count the number of proteins
    peptide_df = map_df[["protein", "peptide"]]
    peptide_df = peptide_df.groupby("peptide", as_index=False, observed=True).count()
    peptide_df["is_unique"] = peptide_df["protein"] == 1

    return peptide_df


def _get_protein_df(map_df: pd.DataFrame, peptide_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize proteins with counts of shared and unique peptides.

    Parameters:
        map_df: mapping information
        peptide_df: peptide information

    Returns:
        protein information
    """
    PEP_COLS = ["peptide", "is_unique"]
    GROUP_COLS = ["protein"]

    data = map_df.merge(peptide_df[PEP_COLS], on="peptide", how="left")

    # Count shared & unique peptides for each protein
    protein_df = (
        data.groupby(GROUP_COLS, observed=True)
        .agg(
            shared_peptides=("is_unique", lambda x: (~x).sum()),
            unique_peptides=("is_unique", "sum"),
        )
        .reset_index()
    )

    return protein_df


def _get_df(map_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience wrapper to produce both peptide and protein summaries.

    Parameters:
        map_df: mapping information

    Returns:
        peptide information
        protein information
    """
    peptide_df = _get_peptide_df(map_df=map_df)
    protein_df = _get_protein_df(map_df=map_df, peptide_df=peptide_df)

    return peptide_df, protein_df


def _get_matrix(
    map_df: pd.DataFrame,
    peptide_df: pd.DataFrame,
    protein_df: pd.DataFrame,
) -> tuple[sp.csr_array, np.ndarray]:
    """
    Calculate protein group inclusion relationships.

    Parameters:
        map_df: peptide-to-protein map
        peptide_df: peptide summary
        protein_df: protein summary

    Returns:
        peptide-protein matrix
        protein-protein matrix
    """
    # Build dense indexers so we can place entries in sparse matrices efficiently
    peptide_index = {pep: idx for idx, pep in enumerate(peptide_df["peptide"])}
    protein_index = {prot: idx for idx, prot in enumerate(protein_df["protein"])}
    coordinates = np.array(
        [
            map_df["protein"].map(protein_index).values,
            map_df["peptide"].map(peptide_index).values,
        ],
        dtype=int,
    )

    # Get peptide-protein matrix
    peptide_mat = sp.lil_matrix((len(protein_df), len(peptide_df)), dtype=float)
    peptide_mat[coordinates[0], coordinates[1]] = 1
    peptide_mat = peptide_mat.tocsr()

    # Get protein-protein matrix (pairwise shared peptide counts)
    protein_mat = peptide_mat.dot(peptide_mat.T).toarray()

    return peptide_mat, protein_mat


def _find_indistinguishable(
    map_df: pd.DataFrame,
) -> tuple[pd.DataFrame, Mapping]:
    """
    Identify protein groups that share identical peptide sets and merge them under representative IDs.

    Parameters:
        map_df: mapping information

    Returns:
        filtered mapping information
        indistinguishable mapping information
    """
    # Prepare dataframe and matrix
    peptide_df, protein_df = _get_df(map_df)
    _, protein_mat = _get_matrix(map_df, peptide_df, protein_df)

    # Get indistinguishable matrix
    inclusion_mat = protein_mat == protein_mat.max(axis=0)
    indist_mat = inclusion_mat & (inclusion_mat.T == inclusion_mat)

    # Get indistinguishable mappings
    indist_map = _get_indist_map(indist_mat, protein_df)

    # Update protein IDs to their indistinguishable representative names
    map_df["protein"] = map_df["protein"].map(lambda protein: indist_map["repr"].get(protein, protein))
    map_df = map_df.drop_duplicates().reset_index(drop=True)
    peptide_df, protein_df = _get_df(map_df)

    removed_indist = len(indist_map["repr"]) - len(indist_map["memb"])
    logger.info("Removed indistinguishable: %d", removed_indist)

    return map_df, indist_map


def _get_indist_map(
    indist_mat: np.ndarray,
    protein_df: pd.DataFrame,
) -> Mapping:
    """
    Build mappings that collapse indistinguishable proteins into comma-joined representatives and track members.

    Parameters:
        indist_mat: indistinguishable matrix
        protein_df: protein information

    Returns:
        indistinguishable mapping information
    """
    # Initialize mappings
    indist_repr_map = {}
    indist_memb_map = {}

    # Get Groups
    graph = _build_graph(indist_mat)
    groups = _find_groups(graph)

    # Get mappings
    for group in groups:
        memb_prot = protein_df.iloc[group]["protein"].values
        repr_prot = ",".join(memb_prot)

        for memb in memb_prot:
            indist_repr_map[memb] = repr_prot

        indist_memb_map[repr_prot] = ";".join(memb_prot)

    return Mapping(repr=indist_repr_map, memb=indist_memb_map)


def _build_graph(indist_mat: np.ndarray) -> dict[int, list[int]]:
    """
    Build an undirected graph of proteins that are indistinguishable from one another.

    Parameters:
        indist_mat: indistinguishable matrix

    Returns:
        graph representation
    """
    x_idx, y_idx = np.where(indist_mat)
    graph: dict[int, list[int]] = {}
    for x, y in zip(x_idx, y_idx):
        if x >= y:
            continue
        graph.setdefault(x, []).append(y)
        graph.setdefault(y, []).append(x)
    return graph


def _find_groups(graph: dict[int, list[int]]) -> list[list[int]]:
    """
    Find connected components in the indistinguishability graph.

    Parameters:
        graph: graph representation

    Returns:
        list of groups
    """
    visited = set()
    groups = []

    for node in graph:
        if node not in visited:
            stack = deque([node])
            group = []

            while stack:
                n = stack.pop()
                if n in visited:
                    continue
                visited.add(n)
                group.append(n)
                stack.extend(graph.get(n, []))

            groups.append(sorted(group))

    return groups


def _find_subsettable(map_df: pd.DataFrame) -> tuple[pd.DataFrame, Mapping]:
    """
    Collapse proteins whose peptide sets are strict subsets of others.

    Parameters:
        map_df: mapping information

    Returns:
        filtered mapping information
        subset mapping information
    """
    # Prepare dataframe and matrix
    peptide_df, protein_df = _get_df(map_df)
    _, protein_mat = _get_matrix(map_df, peptide_df, protein_df)

    # Get subset matrix
    inclusion_mat = protein_mat == protein_mat.max(axis=0)
    subset_mat = inclusion_mat & (inclusion_mat.T != inclusion_mat)

    # Get subset mappings
    subset_map = _get_subset_map(subset_mat, protein_df)

    # Redirect subsetted proteins to their parent representatives
    map_df["protein"] = map_df["protein"].map(lambda protein: subset_map["repr"].get(protein, protein))
    map_df = map_df.drop_duplicates().reset_index(drop=True)
    peptide_df, protein_df = _get_df(map_df)

    removed_subsets = len(subset_map["repr"])
    logger.info("Removed subsettable: %d", removed_subsets)

    return map_df, subset_map


def _get_subset_map(
    subset_mat: np.ndarray,
    protein_df: pd.DataFrame,
) -> Mapping:
    """
    Build mappings that redirect subset proteins to their representative parents and record membership.

    Parameters:
        subset_mat: subset matrix
        protein_df: protein information

    Returns:
        subset mapping information
    """
    # Initialize mappings
    subset_repr_map = {}
    subset_memb_map = {}

    # Build hierarchy
    hierarchy = _build_hierarchy(subset_mat)

    # Get subset members
    for r_idx, m_idx in hierarchy.items():
        repr_prot = protein_df.loc[r_idx, "protein"]
        memb_prot = protein_df.loc[m_idx, "protein"].values

        for memb in memb_prot:
            subset_repr_map[memb] = repr_prot

        subset_memb_map[repr_prot] = ";".join(memb_prot)

    return Mapping(repr=subset_repr_map, memb=subset_memb_map)


def _build_hierarchy(matrix: np.ndarray) -> dict[int, np.ndarray]:
    """
    Build a parent-to-children hierarchy from subset relationships.

    Parameters:
        matrix: subset matrix

    Returns:
        hierarchy mapping
    """
    p_idx, c_idx = np.where(matrix)

    # Get unique parents & children
    parents = np.unique(p_idx)
    children = np.unique(c_idx)

    # Find root nodes (parents that are NOT children)
    root_mask = ~np.isin(parents, children)
    root_nodes = parents[root_mask]

    # Store children for each parent
    hierarchy = {}
    for parent in root_nodes:
        hierarchy[parent] = np.sort(c_idx[p_idx == parent])

    return hierarchy


def _find_subsumable(map_df: pd.DataFrame) -> tuple[pd.DataFrame, Mapping, list[str]]:
    """
    Merge proteins that only share peptides within a connected component and lack unique evidence.

    Parameters:
        map_df: mapping information

    Returns:
        filtered mapping information
        subsum mapping information
        proteins dropped because they lack unique evidence
    """
    # Prepare dataframe and matrix
    peptide_df, protein_df = _get_df(map_df)
    peptide_mat, protein_mat = _get_matrix(map_df, peptide_df, protein_df)

    # Get subsum mappings
    subsum_map, removed_proteins = _get_subsum_map(peptide_mat, protein_mat, protein_df)

    # Remove subsumable proteins
    map_df = map_df[~map_df["protein"].isin(removed_proteins)].reset_index(drop=True)

    # Redirect subsumable proteins to their merged representatives
    map_df["protein"] = map_df["protein"].map(lambda protein: subsum_map["repr"].get(protein, protein))
    map_df = map_df.drop_duplicates().reset_index(drop=True)

    removed_subsumables = len(subsum_map["repr"]) - len(subsum_map["memb"]) + len(removed_proteins)
    logger.info("Removed subsumable: %d", removed_subsumables)

    return map_df, subsum_map, removed_proteins


def _get_subsum_map(
    peptide_mat: sp.csr_array,
    protein_mat: np.ndarray,
    protein_df: pd.DataFrame,
) -> tuple[Mapping, list[str]]:
    """
    Build mappings that merge subsumable proteins and list any removed due to absent unique peptides.

    Parameters:
        peptide_mat: peptide-protein matrix
        protein_mat: protein-protein matrix
        protein_df: protein information

    Returns:
        subsumable mapping information
        proteins removed for lacking unique support
    """
    # Initialize mappings
    subsum_repr_map = {}
    subsum_memb_map = {}
    removed_proteins: list[str] = []

    # Get connections
    subsum_indices = protein_df.loc[protein_df["unique_peptides"] == 0].index.tolist()
    connections = _build_connection(protein_mat, subsum_indices)

    # Get mappings
    for protein_idx in connections:
        # Make a connection dataframe
        protein_names = protein_df.loc[protein_idx, "protein"].values
        connection_mat = peptide_mat[protein_idx, :].toarray()
        connection_mat = connection_mat[:, np.sum(connection_mat, axis=0) > 0]

        # Boolean mask that are subsumable
        is_subsumable = np.array([i in subsum_indices for i in protein_idx])

        # Merge all subsumables into a single protein group
        connection_mat_subsum = np.any(connection_mat[is_subsumable, :], axis=0)
        connection_mat_unique = connection_mat[~is_subsumable, :]
        connection_mat = np.vstack([connection_mat_subsum, connection_mat_unique])

        # If there is no unique peptide, remove the protein
        if np.all(connection_mat[:, connection_mat_subsum].sum(axis=0) != 1):
            # Entire component lacks discriminating peptides; drop subsumable members
            [removed_proteins.append(p) for p in protein_names[is_subsumable]]
            continue

        subsum_group = protein_names[is_subsumable]
        subsum_group_name = ",".join(subsum_group)

        for protein in subsum_group:
            subsum_repr_map[protein] = subsum_group_name

        subsum_memb_map[subsum_group_name] = ";".join(subsum_group)

    return Mapping(repr=subsum_repr_map, memb=subsum_memb_map), removed_proteins


def _build_connection(protein_mat: np.ndarray, indices: list[int]) -> list[list[int]]:
    """
    Build connected components from the protein–protein overlap graph and keep only those containing subsumable candidates.

    Parameters:
        protein_mat: protein-protein matrix
        indices: indices to consider for connectivity

    Returns:
        list of connected component indices
    """
    np.fill_diagonal(protein_mat, 0)
    protein_mat = protein_mat.astype(bool)
    protein_mat_csr = sp.csr_array(protein_mat)
    n_components, labels = sp.csgraph.connected_components(csgraph=protein_mat_csr, directed=False, return_labels=True)
    components = [np.where(labels == i)[0].tolist() for i in range(n_components)]
    # Keep only components that have at least one candidate subsumable protein
    connections = [comp for comp in components if (len(comp) > 1) & (any([i in indices for i in comp]))]

    return connections


def _make_peptide_map(map_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the final peptide map, concatenating all protein IDs per peptide into a group string.

    Parameters:
        map_df: mapping information

    Returns:
        peptide mapping information
    """
    # Make peptide mapping
    peptide_map = (
        map_df[["peptide", "protein"]]
        .drop_duplicates()
        .groupby("peptide", as_index=False, observed=True)
        .agg({"protein": lambda x: ";".join(x)})
        .rename(columns={"protein": "protein_group"})
    )

    return peptide_map


def _make_protein_map(
    initial_protein_df: pd.DataFrame,
    subset_repr_map: dict[str, str],
    indist_repr_map: dict[str, str],
    subsum_repr_map: dict[str, str],
) -> pd.DataFrame:
    """
    Create the protein mapping table with representative groups and flags indicating how each protein was handled.

    Parameters:
        initial_protein_df: initial protein information
        subset_repr_map: subset representative map
        indist_repr_map: indistinguishable representative map
        subsum_repr_map: subsumable representative map

    Returns:
        protein mapping information
    """
    # Map protein groups
    # A protein without a representative keeps its own name.
    protein_indist = initial_protein_df["protein"].map(lambda protein: indist_repr_map.get(protein, protein))
    protein_subset = protein_indist.map(lambda protein: subset_repr_map.get(protein, protein))
    protein_subsum = protein_subset.map(lambda protein: subsum_repr_map.get(protein, protein))

    # Make protein mapping
    protein_map = pd.DataFrame(
        {
            "initial_protein": initial_protein_df["protein"],
            "protein_group": protein_subsum,
            "indistinguishable": initial_protein_df["protein"].isin(indist_repr_map.keys()),
            "subsetted": protein_indist.isin(subset_repr_map.keys()),
            "subsumable": protein_subset.isin(subsum_repr_map.keys()),
        }
    ).drop_duplicates()

    # Return protein_map
    return protein_map


def _get_final_output(
    map_df: pd.DataFrame,
    initial_protein_df: pd.DataFrame,
    subset_repr_map: dict[str, str],
    indist_repr_map: dict[str, str],
    subsum_repr_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Produce the final peptide and protein mapping tables after all grouping steps.

    Parameters:
        map_df: mapping information
        initial_protein_df: protein information
        subset_repr_map: subset member map
        indist_repr_map: identical representative map
        subsum_repr_map: subsumable representative map

    Returns:
        peptide mapping information
        protein mapping information
    """
    # Make peptide mapping
    peptide_map = _make_peptide_map(map_df)

    # Make protein mapping
    protein_map = _make_protein_map(
        initial_protein_df=initial_protein_df,
        subset_repr_map=subset_repr_map,
        indist_repr_map=indist_repr_map,
        subsum_repr_map=subsum_repr_map,
    )

    logger.info("Total protein groups: %d", map_df["protein"].nunique())

    return peptide_map, protein_map
