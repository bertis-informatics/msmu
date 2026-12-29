from __future__ import annotations

import urllib.parse
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Literal

import mudata as md
import numpy as np
import pandas as pd
import polars as pl
from mudata import MuData

from .._core._blockdiag import is_sparse
from .._core._provenance import log_provenance
from .._utils._mudata import copy_mudata, refresh_global_obs, replace_modality
from .._core._sources import open_source
from .._core._tabular import read_delimited
from .._tools import _sdrf_pipelines as sdrf_tools
from .._utils._filenames import strip_ms_extensions
from ..logging_utils import get_logger

_DATAFRAME_FORMATS = {"dataframe", "df", "generic"}
_TABULAR_TEXT_FORMATS = {"csv", "tsv"}
_PARQUET_FORMATS = {"parquet"}
_SDRF_FORMATS = {"sdrf"}
_INDEX_KEY = "index"

logger = get_logger(__name__)


@log_provenance(file_inputs=("metadata",))
def add_meta(
    mdata: MuData,
    metadata: pd.DataFrame | str | PathLike[str],
    *,
    format: Literal["dataframe", "df", "generic", "csv", "tsv", "parquet", "sdrf"] | None = None,
    metadata_on: str | Sequence[str] | None = None,
    match_columns: str | Sequence[str] | None = None,
    obs_columns: str | Sequence[str] | None = None,
    set_index: str | None = None,
    validate_sdrf: bool = True,
    skip_ontology: bool = True,
) -> MuData:
    """Attach metadata by exact matching of one metadata key to one observation key.

    Parameters:
        mdata: `MuData` whose modality and global `.obs` annotations will be updated in a copy.
        metadata: `DataFrame`, local file, or URL containing metadata.
        format: `dataframe`/`df`/`generic`, `csv`, `tsv`, `parquet`, or `sdrf`. `None` accepts a `DataFrame` or infers the file format from its name.
        metadata_on: Metadata join column; `None` uses its index. A sequence must contain exactly one key.
        match_columns: Alias of `metadata_on`; cannot be supplied together with it.
        obs_columns: Join column in each modality `.obs`; `None` uses each observation index. A sequence must contain exactly one key.
        set_index: After joining, replace ``.obs.index`` with the values of this column, as strings (a metadata
            or `.obs` column). Must be filled and unique across `.obs`. The old index is not kept as a column,
            unless it is joined to one (`metadata_on` without `obs_columns`). Default `None` keeps the index.
        validate_sdrf: Validate SDRF input when using SDRF format.
        skip_ontology: Skip ontology checks during SDRF validation.

    Returns:
        A new `MuData` with metadata merged into each modality and global `.obs`; the original is unchanged.

    Notes:
        Metadata must be nonempty with unique columns and unique non-null join keys. Each modality must have at least one matching row; unmatched rows receive missing metadata. Existing non-null annotations take precedence; only gaps are filled. For separate SDRF storage/application, see [`attach_sdrf`][msmu.pp.attach_sdrf] and [`apply_sdrf_to_obs`][msmu.pp.apply_sdrf_to_obs].

    Examples:
        ```python
        import msmu as mm
        import pandas as pd
        metadata = pd.DataFrame({"condition": ["control"] * mdata.n_obs}, index=mdata.obs_names)
        mdata = mm.pp.add_meta(mdata, metadata)
        ```
    """
    if not isinstance(mdata, md.MuData):
        raise TypeError("mdata must be a MuData object.")

    metadata_key = _coalesce_metadata_key(metadata_on=metadata_on, match_columns=match_columns)
    obs_key = _normalise_join_key(obs_columns, argument_name="obs_columns", default=_INDEX_KEY)
    dataframe = _load_metadata_input(
        metadata,
        format=_resolve_meta_format(format=format),
        validate_sdrf=validate_sdrf,
        skip_ontology=skip_ontology,
    )
    _validate_metadata_dataframe(dataframe)

    out = copy_mudata(mdata)
    _attach_metadata_to_modalities(
        out,
        dataframe,
        metadata_key=metadata_key,
        obs_key=obs_key,
    )
    if set_index is not None:
        _set_obs_names_from_column(out, set_index, allowed_columns_description="a column of the metadata or of .obs")
    return out


def read_sdrf(
    sdrf_file: str | Path,
    *,
    validate: bool = True,
    skip_ontology: bool = True,
) -> pd.DataFrame:
    """
    Read an SDRF file with Polars while preserving pandas-compatible header names.
    """
    metadata = _read_delimited_dataframe(
        sdrf_file,
        sep="\t",
        strings_only=True,
    )
    if validate:
        validate_sdrf_file(metadata, skip_ontology=skip_ontology, source_name=str(sdrf_file))
    return metadata


def validate_sdrf_file(
    sdrf_file: pd.DataFrame | str | Path,
    *,
    skip_ontology: bool = True,
    source_name: str | None = None,
) -> None:
    if isinstance(sdrf_file, pd.DataFrame):
        validation_df = sdrf_file
        source = source_name
    else:
        validation_df = read_sdrf(sdrf_file, validate=False)
        source = source_name if source_name is not None else sdrf_file

    subject = str(source) if source is not None else "DataFrame"
    logger.info("Validating SDRF metadata for %s.", subject)
    try:
        sdrf_tools.validate_sdrf_dataframe(validation_df, source=source, skip_ontology=skip_ontology)
    except Exception as exc:
        logger.error("SDRF validation failed for %s: %s", subject, exc)
        raise
    logger.info("SDRF validation succeeded for %s.", subject)


@log_provenance(file_inputs=("sdrf",))
def attach_sdrf(
    mdata: MuData,
    sdrf: pd.DataFrame | str | PathLike[str],
    *,
    validate: bool = True,
    skip_ontology: bool = True,
) -> MuData:
    """
    Attach an SDRF table to ``mdata.uns["sdrf"]`` as the immutable source of truth.

    The SDRF is stored whole because its rows span both axes -- ``comment[label]`` maps
    to the `.obs` axis (channels) and ``comment[data file]`` to the `.var` axis (runs/fractions) --
    so it is not reducible to `.obs` alone. ``.uns`` is copied through [`split_tmt`][msmu.pp.split_tmt] and
    [`collapse_obs`][msmu.pp.collapse_obs], making it the durable home for the original table; `.obs` is left
    untouched here. Use [`apply_sdrf_to_obs`][msmu.pp.apply_sdrf_to_obs] to project selected columns onto `.obs`.

    Parameters:
        mdata: `MuData` to annotate.
        sdrf: An SDRF as a `pandas` `DataFrame`, or a path/URL read via [`read_sdrf`][msmu.io.read_sdrf].
        validate: Validate the SDRF with ``sdrf-pipelines`` (if installed). Default `True`.
        skip_ontology: Skip ontology term checks during validation. Default `True`.

    Returns:
        A copy of ``mdata`` with the SDRF `DataFrame` stored at ``.uns["sdrf"]``.
    """
    if not isinstance(mdata, md.MuData):
        raise TypeError("mdata must be a MuData object.")

    if isinstance(sdrf, pd.DataFrame):
        sdrf_frame = sdrf.copy()
        if validate:
            validate_sdrf_file(sdrf_frame, skip_ontology=skip_ontology)
    else:
        sdrf_frame = read_sdrf(sdrf, validate=validate, skip_ontology=skip_ontology)

    out = copy_mudata(mdata)
    out.uns["sdrf"] = sdrf_frame
    return out


@log_provenance
def apply_sdrf_to_obs(
    mdata: MuData,
    *,
    on: str | Sequence[str] | None = None,
    columns: str | Sequence[str] | None = None,
    set_index: str | None = None,
    order_obs: bool = True,
    drop_unmatched: bool = True,
) -> MuData:
    """
    Project columns of the attached SDRF (``.uns["sdrf"]``) onto each modality's `.obs`.

    The SDRF spans both axes, so it is reduced to the `.obs` axis by the match key ``on`` and
    only columns that are a *function* of that key (one value per key group) are projected.
    Columns that vary within a key (e.g., ``comment[fraction identifier]`` under a channel key)
    cannot be represented on the `.obs` axis; they are left untouched in ``.uns["sdrf"]`` and
    skipped with a DEBUG message -- or, if named explicitly in ``columns``, raise. `.obs` never
    silently collapses SDRF data.

    By default the observations are also reordered to follow the SDRF rows, so an order written
    into the SDRF (plate wells, acquisition sequence) carries into `.obs` and into the category
    order every plot derives from it. Readers order `.obs` by file name or quant-table column.

    Observations absent from the SDRF (empty TMT channels, runs without an SDRF row) are removed, and a
    warning names them.

    Parameters:
        mdata: `MuData` with an SDRF attached via [`attach_sdrf`][msmu.pp.attach_sdrf].
        on: SDRF column (or list of columns) matched against ``.obs.index``. Default `None` auto-picks:
            after [`split_tmt`][msmu.pp.split_tmt] (which records its ``set_key`` in ``.uns``) it builds the composite
            ``[comment[label], set_key]`` matching the ``channel_set`` `.obs` automatically; otherwise
            ``comment[label]`` for TMT and ``comment[data file]`` elsewhere. Pass a `str` or `list` to
            override (a list forces a `"_"`-joined composite key).
        columns: SDRF column(s) to project. Default `None` projects every projectable column;
            naming a non-projectable column raises instead of skipping it.
        set_index: After projection, replace ``.obs.index`` with the values of this column, as strings: a
            projected SDRF column or a column already in `.obs`. Must be filled and unique across `.obs`.
            Default `None` keeps the index.
        order_obs: Reorder every modality's `.obs`, and the global `.obs`, to the SDRF row order: each
            observation takes the position of the first SDRF row carrying its match key, and
            observations absent from the SDRF, when kept, follow the matched ones in their current
            order. Default `True`; `False` keeps the reader's order.
        drop_unmatched: Remove the observations absent from the SDRF from every modality; a warning names
            them. For label-free and DIA data the variables found only in a removed run go too: the PSMs or
            precursors read from its file, and the features with values in removed runs only. The PSMs of a
            peptide that a separate peptide table still quantifies stay when it has no others. When no
            observation matches, none is removed. Default `True`; `False` keeps them with missing metadata.

    Returns:
        A copy of ``mdata`` with projected SDRF columns merged into each modality's `.obs` and, by
        default, only the observations in the SDRF, in SDRF row order; ``.uns["sdrf"]`` is left unchanged as
        the source of truth.
    """
    if not isinstance(mdata, md.MuData):
        raise TypeError("mdata must be a MuData object.")
    if "sdrf" not in mdata.uns:
        raise ValueError("No SDRF attached to mdata.uns['sdrf']; call attach_sdrf first.")

    sdrf = mdata.uns["sdrf"]
    if not isinstance(sdrf, pd.DataFrame):
        raise TypeError("mdata.uns['sdrf'] must be a pandas DataFrame (attach via attach_sdrf).")

    # File-name matching must ignore extensions: readers store bare stems (e.g., "QExHF03751")
    # while SDRF comment[data file] carries ".mzML"/".raw"/".d". Normalise to stems for matching and
    # projection (uns['sdrf'] keeps the originals), mirroring split_tmt's filename handling.
    if "comment[data file]" in sdrf.columns:
        sdrf = sdrf.copy()
        sdrf["comment[data file]"] = sdrf["comment[data file]"].astype(str).map(strip_ms_extensions)

    if on is None:
        split_set_key = mdata.uns.get("tmt_split_set_key")
        if split_set_key is not None:
            # obs are channel_set after split_tmt; match on the (label, set) composite automatically
            on = ["comment[label]", split_set_key]
    on, sdrf, composite_parts = _resolve_match_on(on, sdrf)
    requested_columns = _normalise_sdrf_columns(columns)

    out = _copy_aligned_to_sdrf(mdata, sdrf, on=on, order_obs=order_obs, drop_unmatched=drop_unmatched)
    projected_columns: list[str] = []  # preserve SDRF column order, deduped across modalities
    for mod_name in out.mod.keys():
        adata = out.mod[mod_name]
        match_key = on if on is not None else _default_sdrf_match_key(adata)
        for column in _project_sdrf_onto_obs(
            adata.obs,
            sdrf,
            match_key=match_key,
            requested_columns=requested_columns,
            modality=str(mod_name),
            exclude=composite_parts,
        ):
            if column not in projected_columns:
                projected_columns.append(column)
    refresh_global_obs(out)
    # update_obs() syncs obs *names* across modalities but not obs *columns*, so merge the projected
    # columns onto the MuData-level obs too (consumers like correct_batch_effect read mdata.obs).
    if projected_columns:
        out.obs = _merge_obs_metadata(out.obs, _collect_mudata_obs_metadata(out, projected_columns))
    else:
        # Report the fact, not a verdict: an empty projection can be multi-set TMT (needs split_tmt),
        # a mismatched `on`/SDRF, or simply that obs and SDRF don't share a granularity, so this is a
        # hint to inspect -- not an instruction.
        logger.warning(
            "apply_sdrf_to_obs: nothing was projected onto obs. Possible causes: multi-set TMT "
            "(obs are channels but the SDRF spans channel x set -> split_tmt first), or the `on` key "
            "/ SDRF columns not lining up. Inspect obs vs uns['sdrf'] and decide."
        )
    if set_index is not None:
        _set_obs_names_from_column(
            out,
            set_index,
            allowed_columns_description=(
                "a projected SDRF column (projectable, and named in columns when given) or an .obs column"
            ),
        )
    return out


def _set_obs_names_from_column(mdata: MuData, column: str, *, allowed_columns_description: str) -> None:
    """Rename the observations of every modality to the values of its `.obs` ``column``, in place.

    The names are stored as strings, as AnnData expects (a numeric index would come back from h5mu as
    strings, a categorical one would stay categorical). Whole numbers a blank cell turned into floats are
    named by their integers ("101", not "101.0"). An observation must take the same name in every modality
    and no two observations the same name, so the global `.obs` maps one to one onto the new names.

    Setting ``obs_names`` relabels the DataFrames in obsm too (the obs filter in ``obsm["filter"]``,
    PCA scores), which keep their own copy of the labels. The global `.obs` takes the same new names
    before it is rebuilt, so its columns stay on their samples. ``allowed_columns_description`` says, in
    the error for a missing column, where the column may come from.
    """
    new_name_by_old_name: dict[str, str] = {}
    old_name_by_new_name: dict[str, str] = {}
    for mod_name, adata in mdata.mod.items():
        if column not in adata.obs.columns:
            raise ValueError(
                f"set_index '{column}' is not a column of {mod_name}.obs; it must be {allowed_columns_description}."
            )
        if adata.obs[column].isna().any():
            raise ValueError(f"set_index '{column}' has unmatched (NaN) values in {mod_name}.obs; cannot index.")
        new_obs_names = pd.Index(adata.obs[column].convert_dtypes().astype(str)).rename(None)
        if new_obs_names.has_duplicates:
            raise ValueError(f"set_index '{column}' is not unique across {mod_name}.obs; cannot index.")
        for old_name, new_name in zip(adata.obs_names, new_obs_names):
            if new_name_by_old_name.setdefault(old_name, new_name) != new_name:
                raise ValueError(
                    f"set_index '{column}' gives observation '{old_name}' different names across modalities "
                    f"('{new_name_by_old_name[old_name]}' and '{new_name}' in {mod_name}); cannot index."
                )
            if old_name_by_new_name.setdefault(new_name, old_name) != old_name:
                raise ValueError(
                    f"set_index '{column}' gives the name '{new_name}' to both '{old_name_by_new_name[new_name]}' "
                    f"and '{old_name}' ({mod_name}) across modalities; cannot index."
                )
        adata.obs_names = new_obs_names
    mdata.obs.index = mdata.obs.index.map(new_name_by_old_name)
    refresh_global_obs(mdata)


def _default_sdrf_match_key(adata) -> str:
    """TMT obs are channels (``comment[label]``); label-free/DIA obs are files (``comment[data file]``)."""
    return "comment[label]" if adata.uns.get("label") == "tmt" else "comment[data file]"


def _copy_aligned_to_sdrf(
    mdata: MuData, sdrf: pd.DataFrame, *, on: str | None, order_obs: bool, drop_unmatched: bool
) -> MuData:
    """Copy ``mdata`` with its observations reduced to those in the SDRF and in SDRF row order, as asked.

    Slicing the MuData by the selected obs names moves every modality's obs, ``X``, layers, and obsm
    together and rebuilds the global obs, so the observations change in exactly one place. A MuData whose
    obs already follow the SDRF is copied as is.

    An observation is matched when any modality matches it, so the modalities stay on the same samples
    even where one of them resolves to a key its observations do not carry (a TMT peptide modality
    without ``uns["label"]``). With no match at all the key is wrong rather than every sample unwanted,
    so nothing is removed and the projection reports the unmatched keys.
    """
    rank_by_obs_name = _sdrf_rank_by_obs_name(mdata, sdrf, on=on)
    obs_names = list(mdata.obs_names)
    dropped: list[str] = []
    if drop_unmatched and rank_by_obs_name:
        dropped = [obs_name for obs_name in obs_names if obs_name not in rank_by_obs_name]
        if dropped:
            logger.warning(
                "apply_sdrf_to_obs: removed %d of %d observation(s) absent from the SDRF "
                "(drop_unmatched=False keeps them): %s",
                len(dropped),
                len(obs_names),
                dropped,
            )
            obs_names = [obs_name for obs_name in obs_names if obs_name in rank_by_obs_name]
    if order_obs:
        # sorted() is stable: ties and unmatched observations keep their current relative order
        obs_names = sorted(obs_names, key=lambda obs_name: rank_by_obs_name.get(obs_name, len(sdrf)))
    if obs_names == list(mdata.obs_names):
        return copy_mudata(mdata)
    out = mdata[obs_names, :].copy()
    if dropped and _is_label_free(mdata):
        _drop_variables_of_removed_runs(out, mdata, dropped)
    return out


def _is_label_free(mdata: MuData) -> bool:
    """Whether the observations are runs. Only the reader's modality records the label, so any modality counts."""
    labels = {adata.uns.get("label") for adata in mdata.mod.values()}
    return "label_free" in labels and "tmt" not in labels


def _drop_variables_of_removed_runs(out: MuData, mdata: MuData, removed_runs: list[str]) -> None:
    """Remove from ``out``, in place, the variables of ``mdata`` that only the removed runs support.

    A modality with one row per run and identification names the run in ``var["filename"]``. In the others
    a variable spans the runs, so it goes when it had a value and none is left; one that never had a value
    says nothing about the removed runs and stays.

    With a separate peptide quantification (Sage LFQ), a peptide identified in a removed run only can have
    values in the remaining runs, matched between runs. Its PSMs stay: they are its only identification,
    and ``to_peptide`` drops a quantified peptide without one.
    """
    for modality, adata in list(mdata.mod.items()):
        reduced = out.mod[modality]
        if "filename" in adata.var.columns:
            is_removed = adata.var["filename"].astype(str).isin(removed_runs).to_numpy()
            if adata.X is None:
                is_removed = is_removed & ~_is_only_identification_of_quantified_peptide(out, adata.var, is_removed)
        elif adata.X is not None:
            is_removed = _has_value(adata.X) & ~_has_value(reduced.X)
        else:
            continue
        if not is_removed.any():
            continue
        replace_modality(out, modality, reduced[:, ~is_removed].copy())
        logger.info(
            "apply_sdrf_to_obs: removed %d of %d %s variable(s) found only in the removed runs",
            int(is_removed.sum()),
            adata.n_vars,
            modality,
        )


def _is_only_identification_of_quantified_peptide(
    out: MuData, var: pd.DataFrame, is_removed: np.ndarray
) -> np.ndarray:
    """Per PSM, whether its peptide has values in ``out`` but no PSM among the rows that stay."""
    if "peptide" not in out.mod or out.mod["peptide"].X is None or "peptide" not in var.columns:
        return np.zeros(len(var), dtype=bool)
    peptide_adata = out.mod["peptide"]
    quantified_peptides = peptide_adata.var_names[_has_value(peptide_adata.X)]
    peptides = var["peptide"].astype(str)
    return (peptides.isin(quantified_peptides) & ~peptides.isin(peptides[~is_removed])).to_numpy()


def _has_value(matrix) -> np.ndarray:
    """Per variable, whether any observation has a value; cells a sparse matrix does not store have none."""
    if is_sparse(matrix):
        cells = matrix.tocoo()
        return np.bincount(cells.col[~np.isnan(cells.data)], minlength=matrix.shape[1]) > 0
    return ~np.isnan(np.asarray(matrix, dtype=float)).all(axis=0)


def _sdrf_rank_by_obs_name(mdata: MuData, sdrf: pd.DataFrame, *, on: str | None) -> dict[str, int]:
    """The SDRF row in which each observation's match key first appears; unmatched observations are left out.

    A key spanning several SDRF rows (fractions, technical replicates) takes its first row. The match
    key is resolved per modality exactly as the projection does, and a key missing from the SDRF is
    left for the projection to report.
    """
    rank_by_obs_name: dict[str, int] = {}
    for adata in mdata.mod.values():
        match_key = on if on is not None else _default_sdrf_match_key(adata)
        if match_key not in sdrf.columns:
            continue
        rank_by_key: dict[object, int] = {}
        for row_position, key in enumerate(sdrf[match_key]):
            rank_by_key.setdefault(key, row_position)
        for obs_name in adata.obs_names:
            rank = rank_by_key.get(obs_name)
            if rank is not None:
                rank_by_obs_name[obs_name] = min(rank, rank_by_obs_name.get(obs_name, rank))
    return rank_by_obs_name


def _resolve_match_on(
    on: str | Sequence[str] | None, sdrf: pd.DataFrame
) -> tuple[str | None, pd.DataFrame, list[str]]:
    """Resolve the match spec. A list becomes a synthetic "_"-joined key column so a post-split
    ``channel_set`` obs index (e.g., "TMT126_set1") lines up with SDRF ``(comment[label], batch)``.

    Returns ``(resolved_key, sdrf, composite_parts)``; the composite parts are excluded from
    projection since ``obs.index`` already encodes them.
    """
    if on is None or isinstance(on, str):
        return on, sdrf, []
    keys = [str(key) for key in on]
    if not keys:
        raise ValueError("on must name at least one SDRF column when given as a list.")
    missing = [key for key in keys if key not in sdrf.columns]
    if missing:
        raise ValueError(f"SDRF lacks composite match column(s): {missing}.")
    composite_name = "+".join(keys)
    sdrf = sdrf.copy()
    sdrf[composite_name] = sdrf[keys].astype(str).agg("_".join, axis=1)
    return composite_name, sdrf, keys


def _normalise_sdrf_columns(columns: str | Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    if isinstance(columns, str):
        return [columns]
    resolved = [str(column) for column in columns]
    if not resolved:
        raise ValueError("columns must name at least one SDRF column when provided.")
    return resolved


def _project_sdrf_onto_obs(
    obs: pd.DataFrame,
    sdrf: pd.DataFrame,
    *,
    match_key: str,
    requested_columns: list[str] | None,
    modality: str,
    exclude: Sequence[str] = (),
) -> list[str]:
    if match_key not in sdrf.columns:
        raise ValueError(f"SDRF match key '{match_key}' not found in SDRF columns (modality '{modality}').")

    if requested_columns is None:
        skip = {match_key, *exclude}
        candidate_columns = [column for column in sdrf.columns if column not in skip]
    else:
        candidate_columns = requested_columns
    projectable, skipped = _resolve_projectable_columns(sdrf, match_key, candidate_columns)

    if skipped:
        if requested_columns is not None:
            raise ValueError(
                f"SDRF columns are not a function of '{match_key}' (they vary within a key): {skipped}."
            )
        logger.debug(
            "apply_sdrf_to_obs: %s columns not projectable under '%s'; kept only in uns['sdrf']: %s",
            modality,
            match_key,
            skipped,
        )

    obs_keys = pd.Index(obs.index)
    sdrf_keys = set(sdrf[match_key])
    unmatched = [key for key in obs_keys if key not in sdrf_keys]
    if unmatched:
        logger.warning(
            "apply_sdrf_to_obs: %s has %d obs key(s) absent from SDRF['%s']; left unmatched (NaN): %s",
            modality,
            len(unmatched),
            match_key,
            unmatched[:5],
        )
    for column, key_to_value in projectable.items():
        obs[column] = obs_keys.map(key_to_value)

    return list(projectable.keys())


def _resolve_projectable_columns(
    sdrf: pd.DataFrame, match_key: str, candidate_columns: list[str]
) -> tuple[dict[str, pd.Series], list[str]]:
    """Split candidate columns into {column: key->value map} for key-functional ones, and a skipped list."""
    grouped = sdrf.groupby(match_key, sort=False)
    key_representative = sdrf.drop_duplicates(match_key).set_index(match_key)

    projectable: dict[str, pd.Series] = {}
    skipped: list[str] = []
    for column in candidate_columns:
        if column == match_key:
            continue
        if column not in sdrf.columns:
            raise ValueError(f"SDRF column not found: {column}.")
        if bool((grouped[column].nunique(dropna=False) <= 1).all()):
            projectable[column] = key_representative[column]
        else:
            skipped.append(column)
    return projectable, skipped


def _resolve_meta_format(
    *,
    format: str | None,
) -> Literal["dataframe", "df", "generic", "csv", "tsv", "parquet", "sdrf"] | None:
    normalised = None if format is None else str(format).strip().lower()
    if normalised is None:
        return None
    if normalised in _DATAFRAME_FORMATS | _TABULAR_TEXT_FORMATS | _PARQUET_FORMATS | _SDRF_FORMATS:
        return normalised  # type: ignore[return-value]
    raise ValueError("metadata format must be one of 'dataframe', 'df', 'generic', 'csv', 'tsv', 'parquet', or 'sdrf'.")


def _load_metadata_input(
    metadata: pd.DataFrame | str | PathLike[str],
    *,
    format: Literal["dataframe", "df", "generic", "csv", "tsv", "parquet", "sdrf"] | None,
    validate_sdrf: bool,
    skip_ontology: bool,
) -> pd.DataFrame:
    if isinstance(metadata, pd.DataFrame):
        if format in _TABULAR_TEXT_FORMATS | _PARQUET_FORMATS:
            raise TypeError(f"format='{format}' requires metadata to be a path-like object or URL string.")
        dataframe = metadata.copy()
        if format == "sdrf" and validate_sdrf:
            validate_sdrf_file(dataframe, skip_ontology=skip_ontology)
        return dataframe

    input_kind = _detect_metadata_input_kind(metadata)
    source = _normalise_metadata_source(metadata, input_kind=input_kind)
    resolved_format = _resolve_source_metadata_format(source, explicit_format=format)

    if resolved_format == "parquet":
        with open_source(source) as buffer:
            dataframe = pd.read_parquet(buffer)
    elif resolved_format == "csv":
        dataframe = _read_delimited_dataframe(source, sep=",")
    elif resolved_format == "tsv":
        dataframe = _read_delimited_dataframe(source, sep="\t")
    else:
        dataframe = read_sdrf(source, validate=validate_sdrf, skip_ontology=skip_ontology)

    return dataframe


def _detect_metadata_input_kind(
    metadata: pd.DataFrame | str | PathLike[str],
) -> Literal["dataframe", "path", "url"]:
    if isinstance(metadata, pd.DataFrame):
        return "dataframe"
    if isinstance(metadata, PathLike):
        return "path"
    if isinstance(metadata, str):
        return "url" if _is_url_like(metadata) else "path"
    raise TypeError("metadata must be a pandas DataFrame, path-like object, or URL string.")


def _is_url_like(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return bool(parsed.scheme and "://" in value)


def _normalise_metadata_source(source: str | PathLike[str], *, input_kind: Literal["path", "url"]) -> str | Path:
    if input_kind == "url":
        return str(source)
    return Path(source)


def _resolve_source_metadata_format(
    source: str | Path,
    *,
    explicit_format: Literal["dataframe", "df", "generic", "csv", "tsv", "parquet", "sdrf"] | None,
) -> Literal["csv", "tsv", "parquet", "sdrf"]:
    if explicit_format in _DATAFRAME_FORMATS:
        raise TypeError("format='dataframe' requires metadata to be a pandas DataFrame.")
    if explicit_format in _TABULAR_TEXT_FORMATS | _PARQUET_FORMATS | _SDRF_FORMATS:
        return explicit_format  # type: ignore[return-value]

    inferred = _infer_source_metadata_format(source)
    if inferred is None:
        raise ValueError("Could not infer metadata format from source. Pass format='csv', 'tsv', 'parquet', or 'sdrf'.")
    return inferred


def _infer_source_metadata_format(
    source: str | Path,
) -> Literal["csv", "tsv", "parquet", "sdrf"] | None:
    source_path = _source_path_for_detection(source)
    lower_source = str(source_path).lower()
    if lower_source.endswith(".sdrf.tsv") or lower_source.endswith(".sdrf.tab") or lower_source.endswith(".sdrf"):
        return "sdrf"

    suffix = source_path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in {".tsv", ".tab"}:
        return "tsv"
    if suffix == ".parquet":
        return "parquet"
    return None


def _source_path_for_detection(source: str | Path) -> Path:
    if isinstance(source, Path):
        return source
    if _is_url_like(source):
        return Path(urllib.parse.urlparse(source).path)
    return Path(source)


def _read_delimited_dataframe(source: str | Path, *, sep: str, strings_only: bool = False) -> pd.DataFrame:
    try:
        return read_delimited(
            source, separator=sep, strings_only=strings_only, pandas_headers=True
        ).to_pandas()
    except pl.exceptions.NoDataError as exc:
        raise ValueError(f"{source} is empty.") from exc


def _coalesce_metadata_key(
    *,
    metadata_on: str | Sequence[str] | None,
    match_columns: str | Sequence[str] | None,
) -> str:
    if metadata_on is not None and match_columns is not None:
        raise ValueError("Use either metadata_on or match_columns, not both.")
    requested = metadata_on if metadata_on is not None else match_columns
    return _normalise_join_key(requested, argument_name="metadata_on", default=_INDEX_KEY)


def _normalise_join_key(
    key: str | Sequence[str] | None,
    *,
    argument_name: str,
    default: str,
) -> str:
    if key is None:
        return default
    if isinstance(key, str):
        return key
    if not isinstance(key, Sequence):
        raise TypeError(f"{argument_name} must be a string or a sequence of strings.")

    resolved = [str(item) for item in key]
    if not resolved:
        raise ValueError(f"at least one {argument_name} value must be provided.")
    if len(resolved) != 1:
        raise ValueError(f"{argument_name} supports exactly one key in the simplified add_meta contract.")
    return resolved[0]


def _validate_metadata_dataframe(metadata: pd.DataFrame) -> None:
    if metadata.empty:
        raise ValueError("metadata is empty.")
    if metadata.columns.has_duplicates:
        raise ValueError("metadata columns must be unique.")


def _attach_metadata_to_modalities(
    mdata: MuData,
    metadata: pd.DataFrame,
    *,
    metadata_key: str,
    obs_key: str,
) -> None:
    metadata_columns = list(metadata.columns)

    for mod_name in mdata.mod.keys():
        adata = mdata.mod[mod_name]
        aligned = _align_metadata_to_obs(
            adata.obs,
            metadata,
            metadata_key=metadata_key,
            obs_key=obs_key,
            modality=str(mod_name),
        )
        adata.obs = _merge_obs_metadata(adata.obs, aligned)

    global_metadata = _collect_mudata_obs_metadata(mdata, metadata_columns)
    mdata.obs = _merge_obs_metadata(mdata.obs, global_metadata)


def _align_metadata_to_obs(
    obs: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    metadata_key: str,
    obs_key: str,
    modality: str,
) -> pd.DataFrame:
    metadata_values = _metadata_key_values(metadata, metadata_key)
    _validate_unique_metadata_key(metadata_values, metadata_key)

    metadata_lookup = metadata.copy()
    metadata_lookup.index = pd.Index(metadata_values, name=None)

    obs_values = _obs_key_values(obs, obs_key, modality=modality)
    matched_mask = obs_values.notna() & obs_values.isin(metadata_lookup.index)
    if not matched_mask.any():
        raise ValueError(
            f"metadata could not be matched to {modality}.obs using metadata key '{metadata_key}' and obs key '{obs_key}'."
        )

    aligned = metadata_lookup.reindex(obs_values)
    aligned.index = obs.index
    return aligned


def _metadata_key_values(metadata: pd.DataFrame, metadata_key: str) -> pd.Series:
    if metadata_key == _INDEX_KEY:
        return pd.Series(metadata.index, index=metadata.index)
    if metadata_key not in metadata.columns:
        raise ValueError(f"metadata key column not found: {metadata_key}.")
    return metadata[metadata_key]


def _obs_key_values(obs: pd.DataFrame, obs_key: str, *, modality: str) -> pd.Series:
    if obs_key == _INDEX_KEY:
        return pd.Series(obs.index, index=obs.index)
    if obs_key not in obs.columns:
        raise ValueError(f"obs column not found in {modality}.obs: {obs_key}.")
    return obs[obs_key]


def _validate_unique_metadata_key(values: pd.Series, metadata_key: str) -> None:
    duplicate_mask = values.notna() & values.duplicated(keep=False)
    if not duplicate_mask.any():
        return

    duplicates = pd.unique(values[duplicate_mask])
    preview = ", ".join(str(value) for value in duplicates[:5])
    raise ValueError(f"metadata key '{metadata_key}' must be unique. Duplicate values: {preview}.")


def _merge_obs_metadata(obs: pd.DataFrame, metadata_df: pd.DataFrame) -> pd.DataFrame:
    merged = obs.copy()
    aligned = metadata_df.reindex(merged.index)
    for column in aligned.columns:
        if column in merged.columns:
            merged[column] = merged[column].combine_first(aligned[column])
        else:
            merged[column] = aligned[column]
    return merged


def _collect_mudata_obs_metadata(mdata: MuData, metadata_columns: Sequence[object]) -> pd.DataFrame:
    global_metadata = pd.DataFrame(index=mdata.obs.index)
    for mod_name in mdata.mod.keys():
        mod_obs = mdata.mod[mod_name].obs.reindex(global_metadata.index)
        for column in metadata_columns:
            if column not in mod_obs.columns:
                continue
            if column not in global_metadata.columns:
                global_metadata[column] = mod_obs[column]
            else:
                global_metadata[column] = global_metadata[column].combine_first(mod_obs[column])
    return global_metadata
