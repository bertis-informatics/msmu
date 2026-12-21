import warnings

import anndata as ad
import numpy as np
import pandas as pd

from .._utils._anndata import _drop_decoy_features, _get_target_feature_mask
from .._utils._mudata import add_modality, copy_mudata, get_anndata_mod, replace_modality
from .._core._blockdiag import to_dense_df
from .._core._provenance import log_provenance
from .._core._status import MuDataStatus
from ..logging_utils import get_logger
from ._summarisation import (
    MATRIX_ROLLUP_METHODS,
    Aggregator,
    Multisite,
    PtmSummarisationPrep,
    CHARGE_COLUMN,
    Scorer,
    SparseQuant,
    SummarisationPrep,
    count_distinct_by_group,
    count_observed_features_by_group,
    identified_runs,
    observed_quantification,
    residual_size_by_group,
    looks_like_linear_intensity,
    warn_if_not_log_scale,
)
from .._statistics._target_decoy_q import estimate_q_values
from .._preprocessing._filter import filter as filter_modality

# for type checking only
import mudata as md
from collections.abc import Sequence
from typing import Literal

# ignore warnings in this module
warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
warnings.filterwarnings(action="ignore", message="Mean of empty slice")


logger = get_logger(__name__)

# The column-wise reductions and the matrix rollups. A matrix rollup at this step models a response
# factor per feature: per charge state of a label-free peptide (its PSMs are first combined into one
# feature per peptide and charge), per PSM of a TMT peptide, within each plex.
PEPTIDE_AGG_METHODS: tuple[str, ...] = ("median", "mean", "sum", *MATRIX_ROLLUP_METHODS)
# Label of a TMT modality; its PSMs carry every channel of their plex, so each PSM is a feature.
TMT_LABEL: str = "tmt"
# Rollup used when `agg_method` is left to the default and a matrix rollup applies.
DEFAULT_MATRIX_ROLLUP: str = "robust"
# Rollup used when `agg_method` is left to the default and a matrix rollup does not apply.
DEFAULT_REDUCTION: str = "median"
# A matrix rollup models the differences between samples, so it needs at least two of them.
MIN_SAMPLE_COUNT_FOR_MATRIX_ROLLUP: int = 2
# Joins peptide and charge into the key of a label-free precursor feature.
PRECURSOR_KEY_SEPARATOR: str = "\x1f"

# Modalities `to_peptide` can summarize. Both hold identifications of peptide ions; they differ in
# layout: `psm` has one variable per identification (long), `precursor` one per precursor with the
# runs as observations (wide).
PSM_MODALITY: str = "psm"
PRECURSOR_MODALITY: str = "precursor"
# Name of the posterior error probability, as a `.var` column (`psm`) or as a layer (`precursor`).
PEP_COLUMN: str = "PEP"
# `.uns` key under which earlier msmu versions saved a modality's decoys as a separate table.
LEGACY_DECOY_TABLE_KEY: str = "decoy"
# q-value under which the rollups report how many targets are identified.
REPORTED_Q_VALUE_THRESHOLD: float = 0.01


@log_provenance
def to_peptide(
    mdata: md.MuData,
    *,
    layer: str | None = None,
    agg_method: Literal["median", "mean", "sum", "median_polish", "directlfq", "robust"] | None = None,
    purity_threshold: float | None = 0.7,  # for tmt data
    top_n: int | None = None,
    rank_method: Literal["median_intensity", "total_intensity", "max_intensity", "mean_intensity"] = "median_intensity",
    calculate_q: bool = True,
    n_jobs: int = 1,
) -> md.MuData:
    """Summarize PSM-level data to peptide-level data.

    The source is the `psm` modality, or a wide `precursor` modality when there is no `psm`
    (observations = runs, variables = precursors, one identification per run and precursor). A
    `MuData` holding both `psm` and `precursor` is rejected.

    Decoy features (`.var["decoy"] == 1`) are summarized with the targets into decoy peptides, and
    q-values are calculated from the targets and decoys together. Without decoys no q-values are
    calculated.

    A `precursor` source keeps its identification scores per run in layers. The peptide `PEP` is the
    best value of the `PEP` layer over the peptide's precursors and runs, and q-values are calculated
    from it as for `psm`. Without a `PEP` layer only the quantification is summarized. `count_psm` is
    not produced.

    Evidence is counted in `.var`: `count_psm` (DDA and TMT `psm` only; a DIA row is one run's
    precursor), `count_precursor` (distinct charges), `count_run`, and the rows with a value used for
    the quantification after the purity and `top_n` masks (`count_psm_quantified`, or
    `count_precursor_quantified` without PSMs). The same inputs are counted per sample in the layer
    `count_psm` or `count_precursor`.

    A source without quantification (`.X is None`, e.g., a PSM table of identifications only) is
    summarized on its identifications alone, and the peptide `.X` is `None` too.

    Usage:
        mdata = mm.pp.to_peptide(
            mdata,
            purity_threshold=0.7,
            calculate_q=True,
        )

    Parameters:
        mdata: `MuData` object containing PSM-level data (`psm`) or wide precursor-level data (`precursor`).
        layer: Layer to use for quantification aggregation. If `None`, the default layer (`.X`) will be used. Defaults to `None`.
        agg_method: Aggregation method for quantification to use. One of `"median"`, `"mean"`, `"sum"`, `"median_polish"`, `"directlfq"`, or `"robust"`. Defaults to `None`: `"robust"` for label-free log2 quantification of two or more samples, and `"median"` otherwise (values that look like linear intensities, a single sample, TMT); the method used is logged. The column-wise reductions combine each sample's values independently. The matrix rollups fit a response factor per feature, so a peptide's value does not jump when the features observed change between samples. Features are built for the computation only: for label-free PSMs, one per peptide and charge (the median of its PSMs in each run); for TMT PSMs, each PSM, rolled up within its plex only -- align the plexes afterwards, e.g. with [`correct_batch_effect`][msmu.pp.correct_batch_effect]; for a wide `precursor` modality, each precursor. They assume log2 quantification (apply [`log2_transform`][msmu.pp.log2_transform] first).
        purity_threshold: Purity threshold for TMT data quantification aggregation (does not filter out features). If `None`, no filtering is applied. Defaults to `0.7`.
        top_n: Number of top features to consider for summarization. If `None`, all features are used. Defaults to `None`.
        rank_method: Method to rank features when selecting `top_n`. Defaults to `"median_intensity"`.
        calculate_q: Whether to calculate q-values. Defaults to `True`.
        n_jobs: Number of worker processes for `"median_polish"`, `"directlfq"` and `"robust"`. The result does not depend on it. Defaults to `1`.

    Returns:
        `MuData` object containing peptide-level data.
    """
    if agg_method is not None and agg_method not in PEPTIDE_AGG_METHODS:
        raise ValueError(f"to_peptide supports agg_method in {PEPTIDE_AGG_METHODS}, got {agg_method!r}.")

    mdata = copy_mudata(mdata)
    source_modality = _resolve_peptide_source_modality(mdata)
    adata_to_summarise: ad.AnnData = get_anndata_mod(mdata, source_modality)
    if layer is not None:
        adata_to_summarise.X = adata_to_summarise.layers[layer]
        logger.debug("Using layer '%s' for peptide summarisation.", layer)

    mstatus = MuDataStatus(mdata)
    source_status = getattr(mstatus, source_modality)
    _peptide_col: str = "peptide"
    _protein_col: str = "proteins"

    # Preparation
    summarisation_prep = SummarisationPrep(adata_to_summarise, col_to_groupby=_peptide_col)

    # Filtering for TMT purity in peptide quantification
    if source_status.label == "tmt":
        if not source_status.has_purity:
            logger.warning(
                "Purity column not found in %s modality for TMT data. Skipping purity filtering.", source_modality
            )
        elif purity_threshold is None:
            logger.debug("No purity threshold provided for TMT data. Skipping purity filtering.")
        else:
            summarisation_prep.filter_dict = {"purity": ("gt", purity_threshold)}

    # Ranking for top_n features
    if top_n is not None:
        summarisation_prep.rank_tuple = (
            rank_method,
            top_n,
        )  # e.g., ("total_intensity", 3)

    identification_df, quantification_df = summarisation_prep.prep()
    if agg_method is None:
        agg_method = _default_agg_method(
            quantification_df,
            label=source_status.label,
            sample_count=adata_to_summarise.n_obs,
            context="to_peptide",
        )
    elif agg_method in MATRIX_ROLLUP_METHODS and quantification_df is not None:
        warn_if_not_log_scale(quantification_df, context=f"to_peptide(agg_method='{agg_method}')")
    logger.debug(
        "Prepared peptide summarisation inputs: ident=%s quant=%s",
        identification_df.shape,
        None if quantification_df is None else quantification_df.shape,
    )

    # Aggregation
    score_method: str = "best_pep"
    if source_modality == PRECURSOR_MODALITY and PEP_COLUMN in adata_to_summarise.layers:
        # A wide precursor modality keeps its scores per run in a layer; one PEP per precursor is needed here.
        identification_df[PEP_COLUMN] = Scorer.score_variables_from_layer(
            adata_to_summarise.layers[PEP_COLUMN], score_method
        )

    # A row of a DIA `psm` modality is one run's precursor, not a spectrum, and a `precursor` variable
    # is a precursor: only a DDA (or TMT) `psm` row is counted as a PSM.
    counts_psm = source_modality == PSM_MODALITY and source_status.acquisition != "dia"
    aggregator = Aggregator.peptide(
        identification_df=identification_df,
        quantification_df=quantification_df,
        agg_method=agg_method,
        score_method=score_method,
        protein_col=_protein_col,
        peptide_col=_peptide_col,
        should_count_psm=counts_psm,
        n_jobs=n_jobs,
        feature_key=_rollup_feature_key(identification_df, source_modality, source_status.label),
    )

    # Aggregate identification and quantification data
    if not source_status.has_var:
        raise ValueError(f"The '{source_modality}' modality has no features (.var is empty); nothing to summarize.")
    ident_df_agg = aggregator.aggregate_identification()
    ident_df_agg, count_layers = _add_peptide_evidence(
        ident_df_agg,
        identification_df=identification_df,
        quantification_df=quantification_df,
        source_adata=adata_to_summarise,
        source_modality=source_modality,
        counts_psm=counts_psm,
    )

    if calculate_q:
        ident_df_agg = _add_q_values(
            ident_df_agg, level_name="Peptide", source_adata=adata_to_summarise, source_modality=source_modality
        )

    # Aggregate quantification data
    quant_df_agg = aggregator.aggregate_quantification()
    if quant_df_agg is not None:
        logger.debug("Aggregated peptide quantification shape: %s", quant_df_agg.shape)

    # build peptide-level anndata
    existing_peptide_adata = get_anndata_mod(mdata, "peptide") if "peptide" in mstatus.mod_names else None
    if (
        not source_status.has_quant and existing_peptide_adata is not None and existing_peptide_adata.X is not None
    ):  # for lfq (dda) data with peptide quantification already existing
        logger.info("Using existing peptide quantification data.")
        # NaN-aware densification: a sparse matrix's absent cells must stay missing, not become 0.
        quant_df_agg = to_dense_df(existing_peptide_adata).T
        quant_df_agg = pd.merge(
            ident_df_agg[[]],
            quant_df_agg,
            left_index=True,
            right_index=True,
            how="left",
        )
        logger.debug("Merged existing peptide quantification shape: %s", quant_df_agg.shape)
        peptide_adata = ad.AnnData(
            X=quant_df_agg.T,
            var=ident_df_agg,
        )
        mdata = replace_modality(mdata, "peptide", peptide_adata)

    else:  # all other cases
        logger.info("Building new peptide quantification data.")
        peptide_adata = _build_summarised_adata(quant_df_agg, ident_df_agg, adata_to_summarise.obs_names)
        _set_count_layers(peptide_adata, count_layers)

        # add modality
        mdata = add_modality(mdata=mdata, adata=peptide_adata, mod_name="peptide")
    peptide_mod = get_anndata_mod(mdata, "peptide")
    peptide_mod.uns["level"] = "peptide"

    return mdata


def _build_summarised_adata(
    quantification_df: pd.DataFrame | None, identification_df: pd.DataFrame, obs_names: pd.Index
) -> ad.AnnData:
    """AnnData of a rollup result: groups as variables, and ``.X`` left ``None`` without quantification."""
    if quantification_df is None:
        return ad.AnnData(X=None, obs=pd.DataFrame(index=obs_names), var=identification_df)
    return ad.AnnData(X=quantification_df.T, var=identification_df)


def _add_peptide_evidence(
    peptide_var: pd.DataFrame,
    identification_df: pd.DataFrame,
    quantification_df: pd.DataFrame | SparseQuant | None,
    source_adata: ad.AnnData,
    source_modality: str,
    counts_psm: bool,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Add the peptide evidence counts to the aggregated identifications.

    Returns the identifications with ``count_precursor``, ``count_run`` and the number of
    quantification inputs (``count_psm_quantified``, or ``count_precursor_quantified`` where rows are
    not PSMs), and the per-sample count of those inputs as ``(groups, samples)`` arrays by layer name.
    """
    groups = peptide_var.index
    peptide_keys = identification_df["peptide"]
    has_charge = CHARGE_COLUMN in identification_df.columns and identification_df[CHARGE_COLUMN].notna().any()

    def count_precursors(rows: pd.DataFrame) -> pd.Series:
        if has_charge:
            return count_distinct_by_group(rows, "peptide", CHARGE_COLUMN, groups)
        # A wide `precursor` variable is a precursor even when its charge is unknown.
        return rows.groupby("peptide", observed=True).size().reindex(groups, fill_value=0).astype(np.int64)

    counts: dict[str, pd.Series] = {}
    count_layers: dict[str, np.ndarray] = {}
    if has_charge or source_modality == PRECURSOR_MODALITY:
        counts["count_precursor"] = count_precursors(identification_df)
    runs = identified_runs(source_adata, is_wide=source_modality == PRECURSOR_MODALITY)
    if runs is not None:
        counts["count_run"] = count_distinct_by_group(runs, "peptide", "run", groups)

    if quantification_df is not None:
        observed = observed_quantification(quantification_df)
        is_input = np.asarray(observed.getnnz(axis=1) > 0)
        input_rows = identification_df.loc[is_input]
        per_sample = count_observed_features_by_group(observed, peptide_keys, groups)
        if counts_psm:
            counts["count_psm_quantified"] = (
                input_rows.groupby("peptide", observed=True).size().reindex(groups, fill_value=0).astype(np.int64)
            )
            count_layers["count_psm"] = per_sample
        elif has_charge or source_modality == PRECURSOR_MODALITY:
            counts["count_precursor_quantified"] = count_precursors(input_rows)
            count_layers["count_precursor"] = per_sample

    order = ["count_psm_quantified", "count_precursor", "count_precursor_quantified", "count_run"]
    anchor = "count_psm" if "count_psm" in peptide_var.columns else "stripped_peptide"
    return _insert_after(peptide_var, anchor, {name: counts[name] for name in order if name in counts}), count_layers


def _add_protein_evidence(
    protein_var: pd.DataFrame,
    identification_df: pd.DataFrame,
    quantification_df: pd.DataFrame | SparseQuant | None,
    peptide_to_protein: pd.Series,
    source_mdata: md.MuData,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Add the protein evidence counts to the aggregated identifications.

    ``count_peptide_quantified`` and the per-sample ``count_peptide`` count the peptides with an
    observed value after ``top_n``; ``count_run`` counts the runs in which any of the protein's
    peptides is identified, read from the `psm` (or wide `precursor`) modality still in the `MuData`.
    """
    groups = protein_var.index
    protein_keys = identification_df[peptide_to_protein.name]
    counts: dict[str, pd.Series] = {}
    count_layers: dict[str, np.ndarray] = {}
    if quantification_df is not None:
        observed = observed_quantification(quantification_df)
        is_input = np.asarray(observed.getnnz(axis=1) > 0)
        counts["count_peptide_quantified"] = (
            protein_keys[is_input].value_counts().reindex(groups, fill_value=0).astype(np.int64)
        )
        count_layers["count_peptide"] = count_observed_features_by_group(observed, protein_keys, groups)

    source_modalities = [name for name in (PSM_MODALITY, PRECURSOR_MODALITY) if name in source_mdata.mod]
    runs = None
    if len(source_modalities) == 1:
        source_modality = source_modalities[0]
        runs = identified_runs(
            get_anndata_mod(source_mdata, source_modality), is_wide=source_modality == PRECURSOR_MODALITY
        )
    if runs is not None:
        runs["protein"] = runs["peptide"].map(peptide_to_protein)
        runs = runs.dropna(subset=["protein"])
        if len(runs):
            counts["count_run"] = count_distinct_by_group(runs, "protein", "run", groups)
        else:
            logger.debug("No PSM of the source modality maps to a peptide; count_run is not added.")

    anchor = "count_stripped_peptide" if "count_stripped_peptide" in protein_var.columns else ""
    return _insert_after(protein_var, anchor, counts), count_layers


RESIDUAL_COLUMN = "residual"


def _insert_after(table: pd.DataFrame, anchor: str, columns: dict[str, pd.Series]) -> pd.DataFrame:
    """``table`` with ``columns`` inserted after ``anchor``, or appended where ``anchor`` is absent."""
    table = table.drop(columns=[name for name in columns if name in table.columns])
    position = table.columns.get_loc(anchor) + 1 if anchor in table.columns else len(table.columns)
    for offset, (name, values) in enumerate(columns.items()):
        table.insert(position + offset, name, values.to_numpy())
    return table


def _set_count_layers(adata: ad.AnnData, count_layers: dict[str, np.ndarray]) -> None:
    """Store per-sample counts, ``(groups, samples)`` arrays, as layers of the rollup result."""
    for name, counts in count_layers.items():
        adata.layers[name] = counts.T


def _add_q_values(
    identification_df: pd.DataFrame, level_name: str, source_adata: ad.AnnData, source_modality: str
) -> pd.DataFrame:
    """Add q-values from the aggregated targets and decoys, or return the table as it is without decoys."""
    is_target_feature = _get_target_feature_mask(identification_df)
    if is_target_feature.all():
        if LEGACY_DECOY_TABLE_KEY in source_adata.uns:
            logger.warning(
                "Decoys of '%s' are in .uns['%s'], where earlier msmu versions saved them, and are no longer "
                "read. Skipping q-value calculation; read the search output again to calculate q-values.",
                source_modality,
                LEGACY_DECOY_TABLE_KEY,
            )
        else:
            logger.warning("Decoy data not found. Skipping q-value calculation.")
        return identification_df
    if PEP_COLUMN not in identification_df.columns:
        logger.warning("PEP column not found. Skipping q-value calculation.")
        return identification_df

    identification_with_q = estimate_q_values(identification_df)
    target_q_values = identification_with_q.loc[is_target_feature, "q_value"]
    logger.info(
        "%s-level identifications: %d (%d at %g%% FDR)",
        level_name,
        len(target_q_values),
        int((target_q_values < REPORTED_Q_VALUE_THRESHOLD).sum()),
        REPORTED_Q_VALUE_THRESHOLD * 100,
    )
    return identification_with_q


def _resolve_peptide_source_modality(mdata: md.MuData) -> str:
    """Name of the modality `to_peptide` summarizes: `psm`, or a wide `precursor` when there is no `psm`."""
    available_sources = [modality for modality in (PSM_MODALITY, PRECURSOR_MODALITY) if modality in mdata.mod]
    if len(available_sources) > 1:
        raise ValueError(
            f"MuData holds both '{PSM_MODALITY}' and '{PRECURSOR_MODALITY}' modalities; to_peptide summarizes "
            "one of them. Remove the one that is not the source."
        )
    if not available_sources:
        raise KeyError(
            f"to_peptide needs a '{PSM_MODALITY}' or a '{PRECURSOR_MODALITY}' modality; found {list(mdata.mod)}."
        )
    return available_sources[0]


@log_provenance
def to_protein(
    mdata: md.MuData,
    *,
    layer: str | None = None,
    agg_method: Literal["median", "mean", "sum", "median_polish", "directlfq", "robust"] | None = None,
    top_n: int | None = None,
    rank_method: Literal["median_intensity", "total_intensity", "max_intensity", "mean_intensity"] = "median_intensity",
    calculate_q: bool = True,
    shared_peptide: Literal["discard", "keep"] = "discard",
    n_jobs: int = 1,
) -> md.MuData:
    """Summarize peptide-level data to protein-level data. By default, uses every `unique` peptide (`shared_peptide="discard"`) per `protein_group` for quantification aggregation, with the robust summarization for label-free log2 data (see `agg_method`); `top_n` with `rank_method` restricts the rollup to the top-ranked peptides.

    Parameters:
        mdata: `MuData` object containing Peptide-level data.
        layer: Layer to use for quantification aggregation. If `None`, the default layer (`.X`) will be used. Defaults to `None`.
        agg_method: Aggregation method to use. One of `"median"`, `"mean"`, `"sum"`, `"median_polish"`, `"directlfq"`, or `"robust"`. Defaults to `None`: `"robust"` for label-free log2 quantification of two or more samples, and `"median"` otherwise (values that look like linear intensities, a single sample, TMT); the method used is logged. `"median_polish"` applies Tukey's median polish per protein group, `"directlfq"` the DirectLFQ rollup, and `"robust"` the robust summarization of Sticker et al. (2020), a Huber M-estimation of the same additive model (robust to peptides seen in one condition only, e.g. a bait); all three assume the quantification is in log2 space (apply [`log2_transform`][msmu.pp.log2_transform] first).
        top_n: Number of top peptides to consider for summarization. If `None`, all peptides are used. Defaults to `None`.
        rank_method: Method to rank features when selecting `top_n`. Defaults to `"median_intensity"`.
        calculate_q: Whether to calculate q-values. Defaults to `True`.
        shared_peptide: `"discard"` rolls up the `unique` peptides only, so every protein row is a group with evidence of its own. `"keep"` rolls up every `protein_group`, the shared peptides as rows of their own named by their group string (parsimony's `A,B;C`, an engine's `P1;P2`). Both carry `peptide_type` into the protein `.var`, so a `"keep"` result can still be reduced to the unique rows with [`filter`][msmu.pp.filter]. Defaults to `"discard"`.
        n_jobs: Number of worker processes for `"median_polish"`, `"directlfq"` and `"robust"`, which roll up each protein group separately. The result does not depend on it. Defaults to `1`.

    Returns:
        `MuData` object containing protein-level data. `.var["peptide_type"]` says whether a row's peptides are `unique` to it or `shared`. A peptide modality without quantification (`.X is None`) gives a protein `.X` of `None`. `.var["count_peptide_quantified"]` and the layer `count_peptide` count the peptides with a value used for the quantification (overall and per sample), and `.var["count_run"]` the runs identifying any of the protein's peptides, read from the `psm` or `precursor` modality. `.var["residual"]` is the median absolute residual of the protein's peptides around its rolled-up profile, each peptide's own level removed, in the units of `.X`: how far the peptides disagree on the change between samples. It is 0 where there is nothing to measure (a single peptide), so read it with `count_peptide_quantified`; it is not added for `agg_method="sum"` or without quantification.

    Notes:
        q-values are estimated over the rows this call returns. [`adjust_ptm_by_protein`][msmu.pp.adjust_ptm_by_protein] and `select_repr_protein` expect rows of unique peptides, so filter a `"keep"` result before them.
    """
    if shared_peptide not in ("discard", "keep"):
        raise ValueError(f"shared_peptide should be 'discard' or 'keep', got {shared_peptide!r}.")
    original_mdata = copy_mudata(mdata)

    _protein_col: str = "protein_group"

    if shared_peptide == "discard":
        mdata = filter_modality(
            mdata=original_mdata,
            modality="peptide",
            on="var",
            column="peptide_type",
            keep="eq",
            value="unique",
        )
    else:
        mdata = original_mdata

    adata_to_summarise: ad.AnnData = get_anndata_mod(mdata, "peptide")
    if layer is not None:
        adata_to_summarise.X = adata_to_summarise.layers[layer]
        logger.debug("Using layer '%s' for protein summarisation.", layer)

    # Preparation
    summarisation_prep = SummarisationPrep(adata=adata_to_summarise, col_to_groupby=_protein_col)

    # Ranking for top_n features
    if top_n is not None:
        summarisation_prep.rank_tuple = (
            rank_method,
            top_n,
        )  # e.g ("total_intensity", 3)

    identification_df, quantification_df = summarisation_prep.prep()
    if agg_method is None:
        agg_method = _default_agg_method(
            quantification_df,
            label=_study_label(mdata, "peptide"),
            sample_count=adata_to_summarise.n_obs,
            context="to_protein",
        )
    logger.debug(
        "Prepared protein summarisation inputs: ident=%s quant=%s",
        identification_df.shape,
        None if quantification_df is None else quantification_df.shape,
    )

    # Aggregation
    score_method: str = "best_pep"
    aggregator = Aggregator.protein(
        identification_df=identification_df,
        quantification_df=quantification_df,
        agg_method=agg_method,
        score_method=score_method,
        protein_col=_protein_col,
        n_jobs=n_jobs,
    )

    # Aggregate identification
    ident_df_agg = aggregator.aggregate_identification()
    ident_df_agg, count_layers = _add_protein_evidence(
        ident_df_agg,
        identification_df=identification_df,
        quantification_df=quantification_df,
        peptide_to_protein=adata_to_summarise.var[_protein_col],
        source_mdata=original_mdata,
    )
    if calculate_q:
        ident_df_agg = _add_q_values(
            ident_df_agg, level_name="Protein", source_adata=adata_to_summarise, source_modality="peptide"
        )

    quant_df_agg = aggregator.aggregate_quantification()
    if quant_df_agg is not None:
        logger.debug("Aggregated protein quantification shape: %s", quant_df_agg.shape)

    if quant_df_agg is not None and agg_method != "sum" and isinstance(quantification_df, pd.DataFrame):
        residual = residual_size_by_group(quantification_df, identification_df[_protein_col], quant_df_agg)
        anchor = "count_run" if "count_run" in ident_df_agg.columns else "count_peptide_quantified"
        ident_df_agg = _insert_after(ident_df_agg, anchor, {RESIDUAL_COLUMN: residual.reindex(ident_df_agg.index)})

    # build protein-level anndata
    protein_adata = _build_summarised_adata(quant_df_agg, ident_df_agg, adata_to_summarise.obs_names)
    _set_count_layers(protein_adata, count_layers)

    # add modality
    mdata = add_modality(mdata=original_mdata, adata=protein_adata, mod_name="protein")
    protein_mod = get_anndata_mod(mdata, "protein")
    protein_mod.uns["level"] = "protein"

    return mdata


@log_provenance
def to_ptm(
    mdata: md.MuData,
    *,
    modi_name: str,
    modification: str | Sequence[str],
    layer: str | None = None,
    agg_method: Literal["median", "mean", "sum", "median_polish", "directlfq", "robust"] | None = None,
    top_n: int | None = None,
    rank_method: Literal["median_intensity", "total_intensity", "max_intensity", "mean_intensity"] = "median_intensity",
    multisite: Multisite = "combination",
    n_jobs: int = 1,
) -> md.MuData:
    """Summarize peptide-level data to PTM-level data.

    Sites are localized from the peptide's own ``proteins`` accessions and the attached FASTA, so
    this step does not need an inferred ``protein_group`` and the resulting site ids do not depend on
    any other dataset.

    A site's position counts residues only -- the text inside a modification tag is never counted --
    so the same peptidoform yields the same site in every notation. Each peptidoform is parsed and
    checked against its ``stripped_peptide``; a notation `msmu` cannot read raises rather than produce
    misplaced sites.

    Parameters:
        mdata: `MuData` object containing peptide-level data.
        modi_name: Name of the PTM to summarize (e.g., `"phospho"`). Will be used in the output modality name (e.g., `phospho_site`).
        modification: The modification tag, exactly as it appears in ``peptide`` (brackets and case
            included), or several of them to summarize into one modality. A tag may be qualified by
            its residue to match that residue only. Examples: ``"[+79.9663]"`` (Sage; the decimals
            follow the search settings), ``"(UniMod:21)"`` (DIA-NN), ``"(Phospho (STY))"``
            (MaxQuant), ``["S[167]", "T[181]", "Y[243]"]`` (FragPipe, which writes the modified
            residue's total mass). If nothing matches, the error lists the tags the data contains.
        layer: Layer to use for quantification aggregation. If `None`, the default layer (`.X`) will be used. Defaults to `None`.
        agg_method: Aggregation method to use. One of `"median"`, `"mean"`, `"sum"`, `"median_polish"`, `"directlfq"`, or `"robust"`. Defaults to `None`: `"robust"` for label-free log2 quantification of two or more samples, `"median_polish"` for TMT, and `"median"` for values that look like linear intensities or a single sample; the method used is logged. The matrix rollups model a per-peptidoform effect and so are not perturbed when the set of peptidoforms supporting a site changes between samples; for a site backed by a single peptidoform they are identical to `"median"`. A sample whose peptidoforms are all observed in that sample alone cannot be compared with the others and is left `NaN`. `"median_polish"` applies Tukey's median polish per group, `"directlfq"` the DirectLFQ rollup and `"robust"` the robust summarization (Huber M-estimation) of the additive model; all three assume the quantification is in log2 space (apply [`log2_transform`][msmu.pp.log2_transform] first).
        top_n: Number of top features to consider for summarization. If `None`, all features are used. Defaults to `None`.
        rank_method: Method to rank features when selecting `top_n`. Defaults to `"median_intensity"`.
        multisite: What a peptidoform carrying the target modification on several residues
            quantifies. ``"combination"`` (default) gives it to the set of sites it carries, as one
            feature (``"P1|S5_S8"``): a multiply modified peptide's change cannot be attributed to one
            of its sites, the way a shared peptide's cannot be attributed to one protein, so it is
            reported as the group it belongs to. Every peptidoform then feeds exactly one feature,
            and the features with ``.var["count_site"] == 1`` are the site table built from singly
            modified peptidoforms alone. ``"pool"`` gives its whole value to each of its sites
            instead -- copied, not divided -- so a site pools singly and multiply modified
            peptidoforms and one measurement can reach several sites. Peptidoforms differing only in
            other modifications or missed cleavages share a feature either way.
        n_jobs: Number of worker processes for `"median_polish"`, `"directlfq"` and `"robust"`, which roll up each site separately. The result does not depend on it. Defaults to `1`.

    Returns:
        MuData: `MuData` object containing PTM-level data.

    Notes:
        Adds `<modi_name>_site` to the supplied `MuData` in place. Use a copy to preserve the original. Requires peptide data and FASTA-derived `protein_info`; see [`to_peptide`][msmu.pp.to_peptide] and [`attach_fasta`][msmu.utils.attach_fasta]. Decoy peptides (`.var["decoy"] == 1`) are always left out, so no site is built from them.

    Examples:
        ```python
        import msmu as mm
        # mdata already contains peptide quantification and attached FASTA annotations.
        mdata = mm.pp.to_ptm(mdata, modi_name="phospho", modification="(unimod:21)")
        ```
    """
    adata_to_summarise: ad.AnnData = _drop_decoy_features(get_anndata_mod(mdata, "peptide")).copy()
    if layer is not None:
        adata_to_summarise.X = adata_to_summarise.layers[layer]
        logger.debug("Using layer '%s' for PTM summarisation.", layer)

    if agg_method is None:
        agg_method = _default_agg_method(
            adata_to_summarise.X,
            label=_study_label(mdata, "peptide"),
            sample_count=adata_to_summarise.n_obs,
            context="to_ptm",
            tmt_default="median_polish",
        )
    elif agg_method in MATRIX_ROLLUP_METHODS:
        warn_if_not_log_scale(adata_to_summarise.X, context=f"to_ptm(agg_method='{agg_method}')")

    modality_name = f"{modi_name}_site"
    mstatus = MuDataStatus(mdata)

    # Preparation

    if "protein_info" not in mdata.uns:
        raise KeyError("protein_info not found in mdata.uns. Attach a FASTA with mm.utils.attach_fasta() first.")
    summarisation_prep = PtmSummarisationPrep(
        adata_to_summarise,
        modification=modification,
        fasta=mdata.uns["protein_info"],
        multisite=multisite,
    )

    # Ranking for top_n features
    if top_n is not None:
        summarisation_prep.rank_tuple = (
            rank_method,
            top_n,
        )  # e.g., ("total_intensity", 3)

    identification_df, quantification_df = summarisation_prep.prep()
    logger.debug(
        "Prepared PTM summarisation inputs: ident=%s quant=%s",
        identification_df.shape,
        None if quantification_df is None else quantification_df.shape,
    )

    # Aggregation
    aggregator = Aggregator.ptm_site(
        identification_df=identification_df,
        quantification_df=quantification_df,
        agg_method=agg_method,
        n_jobs=n_jobs,
    )

    # Aggregate identification and quantification data
    if not mstatus.peptide.has_var:
        raise ValueError("The 'peptide' modality has no features (.var is empty); nothing to summarize.")
    ident_df_agg = aggregator.aggregate_identification()

    logger.info("%s site level identifications: %d", modi_name, len(ident_df_agg))

    # Aggregate quantification data
    quant_df_agg = aggregator.aggregate_quantification()

    # build ptm-level anndata
    logger.info("Building new %s AnnData.", modality_name)
    ptm_adata = _build_summarised_adata(quant_df_agg, ident_df_agg, adata_to_summarise.obs_names)

    # add modality
    mdata = add_modality(mdata=mdata, adata=ptm_adata, mod_name=modality_name)
    get_anndata_mod(mdata, modality_name).uns["level"] = "ptm_site"

    return mdata


def _study_label(mdata: md.MuData, modality: str) -> str | None:
    """Labelling of the study (e.g., ``"tmt"``) as seen from a modality.

    Readers write the label on the modality they build (`psm` or `precursor`); a rolled-up modality
    does not carry it, so the modality itself, the `MuData` and the source modalities are tried in turn.
    """
    candidates = [get_anndata_mod(mdata, modality).uns, mdata.uns]
    candidates += [mdata.mod[source].uns for source in (PSM_MODALITY, PRECURSOR_MODALITY) if source in mdata.mod]
    for uns in candidates:
        label = uns.get("label")
        if label is not None:
            return label
    return None


def _default_agg_method(
    quantification, label: str | None, sample_count: int, context: str, tmt_default: str = DEFAULT_REDUCTION
) -> str:
    """Rollup used when the caller leaves `agg_method` to the default.

    Label-free log2 quantification of two or more samples is rolled up with the robust
    summarization. A matrix rollup models the differences between samples on an additive (log)
    scale, so where that cannot hold -- linear intensities, a single sample -- the median is used
    and the reason logged. TMT keeps the defaults it had (``tmt_default``).
    """
    if quantification is None:
        return DEFAULT_REDUCTION
    if label == TMT_LABEL:
        logger.info("%s: agg_method not given; using '%s' (the default for TMT).", context, tmt_default)
        return tmt_default
    if looks_like_linear_intensity(quantification):
        logger.info(
            "%s: agg_method not given and the values look like linear intensities; using '%s'. "
            "Apply log2_transform first to get the default '%s' rollup.",
            context,
            DEFAULT_REDUCTION,
            DEFAULT_MATRIX_ROLLUP,
        )
        return DEFAULT_REDUCTION
    if sample_count < MIN_SAMPLE_COUNT_FOR_MATRIX_ROLLUP:
        logger.info(
            "%s: agg_method not given and there is a single sample; using '%s'.", context, DEFAULT_REDUCTION
        )
        return DEFAULT_REDUCTION
    logger.info("%s: agg_method not given; using '%s'.", context, DEFAULT_MATRIX_ROLLUP)
    return DEFAULT_MATRIX_ROLLUP


def _rollup_feature_key(identification_df: pd.DataFrame, source_modality: str, label: str | None) -> pd.Series | None:
    """Key of the feature a matrix rollup models at peptide level, per identification.

    A wide precursor modality and a TMT modality already hold one feature per row (a precursor
    across runs; a PSM across its plex's channels), so no key is needed. A label-free PSM is seen in
    one run only; its PSMs are first combined into one feature per peptide and charge state.
    """
    if source_modality == PRECURSOR_MODALITY or label == TMT_LABEL:
        return None
    peptides = identification_df["peptide"].astype(str)
    if "charge" not in identification_df.columns:
        logger.warning("No 'charge' column found; each peptide is modelled as one feature across runs.")
        return peptides
    charges = identification_df["charge"].astype("string").fillna("")
    return peptides + PRECURSOR_KEY_SEPARATOR + charges
