import warnings
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..logging_utils import get_logger
from .._core._blockdiag import aggregate_features_by_group, dense_block, is_sparse
from .._utils._anndata import DECOY_COLUMN, _require_columns
from .._utils._pandas import split_delimited_strings
from .._utils.fasta import CANONICAL_CONTAMINANT_PREFIX, CANONICAL_DECOY_PREFIX
from .._utils.peptide import (
    MODIFICATION_TAG_CLOSER_BY_OPENER,
    is_residue_qualified_modification,
    parse_modified_peptide,
    residue_carries_modification,
)
from ._filter import _mask_boolean_filter

# for type checking only
import anndata as ad
from typing import Callable, Literal, get_args


logger = get_logger(__name__)

# How many unreadable peptidoforms a notation error quotes, and how many present tags a
# modification-not-found error lists; enough to diagnose, few enough to read.
MAX_REPORTED_MISREAD_PEPTIDES: int = 5
MAX_REPORTED_PRESENT_TAGS: int = 10
# How many accessions or peptide-accession pairs a FASTA mismatch names before it says "and N more".
MAX_REPORTED_UNLOCALISABLE_EXAMPLES: int = 5

# "single" is reserved for a single-site table that prefers singly modified peptidoforms and fills the
# sites seen only on multiply modified ones from the least-modified form (TMT-Integrator, PTM-SEA).
Multisite = Literal["pool", "combination"]
_MULTISITE_OPTIONS: tuple[str, ...] = get_args(Multisite)
# Joins the sites of one peptidoform inside a site-combination label: "P1|S5_S8". An underscore rather
# than "+": it survives regular expressions, R column names and file names, and it is what MSstatsPTM
# writes. It only ever follows the label's last "|", so an accession containing "_" stays unambiguous.
SITE_COMBINATION_SEPARATOR: str = "_"


def _format_examples(values: set[str]) -> str:
    """Render a few sorted examples, saying how many were left out."""
    shown = sorted(values)[:MAX_REPORTED_UNLOCALISABLE_EXAMPLES]
    remainder = len(values) - len(shown)
    return ", ".join(shown) + (f", and {remainder} more" if remainder else "")


@dataclass
class SparseQuant:
    """Carrier for a sparse block-diagonal quantification matrix through the summarization path.

    Wraps a SciPy sparse ``(samples, features)`` matrix together with its sample names so the
    aggregator can reduce features per group without ever densifying the full matrix (see
    :mod:`msmu._core._blockdiag`). Exposes ``shape``/``copy`` so it can stand in for the dense
    quantification DataFrame in the existing flow.
    """

    matrix: sp.spmatrix  # (n_samples, n_features)
    sample_names: list[str]

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape

    def copy(self) -> "SparseQuant":
        return SparseQuant(matrix=self.matrix.copy(), sample_names=list(self.sample_names))

MEDIAN_POLISH_MAX_ITERATIONS: int = 10
# Relative convergence on the sum of absolute residuals, matching R's ``stats::medpolish``
# (the summarisation used by MSstats). Median polish does not always converge to a unique
# fixed point on data with missing values, so this stops at the standard residual criterion
# rather than iterating to machine precision.
MEDIAN_POLISH_CONVERGENCE_TOLERANCE: float = 1e-4

# directlfq's within-protein normalisation caps how many samples it uses to build the
# pairwise-shift graph (directlfq's ``number_of_quadratic_samples`` default) and requires at
# least this many observed ions to emit a protein estimate.
DIRECTLFQ_NUM_SAMPLES_QUADRATIC: int = 10
DIRECTLFQ_MIN_NON_MISSING_IONS: int = 1

# directlfq's low-level per-protein worker (unlike its top-level ``run_lfq``) never runs the
# copy-flag probe itself. On pandas>=3 / numpy>=2, ``DataFrame.to_numpy()`` returns a read-only
# (copy-on-write) array that directlfq's in-place sample shift cannot mutate, so the flag has to
# be set before the first call. Guarded so the one-off configuration runs at most once per process.
_directlfq_runtime_configured: bool = False


def _directlfq_rollup(feature_by_sample_matrix: np.ndarray) -> np.ndarray:
    """Summarize a feature-by-sample matrix to per-sample estimates via directlfq (DirectLFQ).

    DirectLFQ, described by Ammar et al. (2023), aligns each feature's intensity trace onto a common scale
    (a within-group "peptide shift") and takes the per-sample median of the aligned traces.
    It is a fast, MaxLFQ-inspired label-free quantification method, but a *distinct* algorithm
    from the classical MaxLFQ pairwise-ratio least-squares — the results are correlated, not
    identical.

    This calls directlfq's per-protein worker on a single group's submatrix, so the estimate for
    each group depends only on that group's own features (directlfq's cross-group step is its
    between-sample normalization, which is skipped here — msmu handles normalization upstream).
    That keeps this rollup a drop-in per-group aggregation, symmetric with ``_median_polish``.

    IMPORTANT: like median polish this operates in log space. directlfq's per-protein worker
    consumes log2 intensities and returns a log2-space profile, so the input must be log2
    (e.g., apply [`log2_transform`][msmu.pp.log2_transform] first) and the output is log2.

    NaN handling: missing values propagate as directlfq's own missingness. Features (rows) with
    no observed values are dropped before the call; a sample column with no observed values
    across every feature yields ``NaN``.

    Args:
        feature_by_sample_matrix (np.ndarray): 2D array of log-space intensities with
            shape ``(n_features, n_samples)``. May contain NaN for missing values.

    Returns:
        np.ndarray: 1D array of length ``n_samples`` with the per-sample rollup estimate.
    """
    global _directlfq_runtime_configured

    # Imported on use: directlfq takes ~0.4 s to import and only this rollup needs it.
    import directlfq.config as directlfq_config
    import directlfq.protein_intensity_estimation as directlfq_estimation

    if not _directlfq_runtime_configured:
        directlfq_config.check_wether_to_copy_numpy_arrays_derived_from_pandas()
        # The worker is called once per group with idx=0, and directlfq logs an INFO line
        # whenever idx % 100 == 0 (always true at idx=0). Left on, that emits one identical
        # "lfq-object 0" line per protein group — thousands of lines on a real run.
        directlfq_config.set_log_processed_proteins(log_processed_proteins=False)
        _directlfq_runtime_configured = True

    matrix = np.asarray(feature_by_sample_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("directlfq rollup expects a 2D feature-by-sample matrix.")

    _number_of_features, number_of_samples = matrix.shape
    sample_estimates = np.full(number_of_samples, np.nan, dtype=float)

    # Drop features with no observed values; they contribute nothing and match directlfq's own
    # all-NaN-row removal. A fully-missing sample column is preserved and returns NaN.
    observed_feature_mask = ~np.all(np.isnan(matrix), axis=1)
    if not observed_feature_mask.any():
        return sample_estimates

    observed_matrix = matrix[observed_feature_mask]
    peptide_by_sample_df = pd.DataFrame(
        observed_matrix,
        index=pd.MultiIndex.from_arrays(
            [
                np.zeros(observed_matrix.shape[0], dtype=int),  # single protein group
                np.arange(observed_matrix.shape[0]),  # ion (feature) identifiers
            ],
            names=[directlfq_config.PROTEIN_ID, directlfq_config.QUANT_ID],
        ),
    )

    protein_profile, _shifted_peptides = directlfq_estimation.calculate_peptide_and_protein_intensities(
        0,
        peptide_by_sample_df,
        DIRECTLFQ_NUM_SAMPLES_QUADRATIC,
        DIRECTLFQ_MIN_NON_MISSING_IONS,
    )
    if protein_profile is None:
        return sample_estimates

    return np.asarray(protein_profile, dtype=float)


# log2 intensities from real MS data sit well under 64 (2**64 is ~1.8e19, far above any observed
# linear intensity), so a maximum above it is a reliable sign the matrix is still on a linear scale.
MAX_PLAUSIBLE_LOG2_INTENSITY: float = 64.0

# A feature says something about the difference between samples only when it is observed in at
# least two of them; observed once, its residual is zero by construction (the row median is its own
# value) and would cast a "no difference" vote in every column median.
MIN_COMPARABLE_OBSERVATION_COUNT: int = 2


def _observed_maximum(matrix) -> float:
    """Largest observed value of a quantification matrix, ``NaN`` when nothing is observed."""
    if isinstance(matrix, SparseQuant):
        matrix = matrix.matrix
    # Only the stored values matter here, so a sparse matrix is never densified.
    values = np.asarray(matrix.data, dtype=float) if is_sparse(matrix) else np.asarray(matrix, dtype=float)
    if values.size == 0 or np.all(np.isnan(values)):
        return float("nan")
    return float(np.nanmax(values))


def looks_like_linear_intensity(matrix) -> bool:
    """Whether a matrix's values are too large to be log2 intensities (a heuristic)."""
    if matrix is None:
        return False
    observed_maximum = _observed_maximum(matrix)
    return bool(np.isfinite(observed_maximum) and observed_maximum > MAX_PLAUSIBLE_LOG2_INTENSITY)


def warn_if_not_log_scale(matrix, context: str) -> None:
    """Warn when a matrix headed for an additive rollup still looks like linear intensities.

    ``median_polish`` and ``directlfq`` fit an additive feature + sample model, which is only
    meaningful in log space. Applying them to linear intensities silently produces nonsense rather
    than failing, so this warns instead of leaving the user with no signal. It is a heuristic, hence
    a warning and not an error.
    """
    if matrix is None:
        return
    observed_maximum = _observed_maximum(matrix)
    if np.isfinite(observed_maximum) and observed_maximum > MAX_PLAUSIBLE_LOG2_INTENSITY:
        logger.warning(
            "%s: values reach %.3g, which looks like linear intensity rather than log2. "
            "Additive rollups (median_polish, directlfq, robust) assume log space -- apply log2_transform first.",
            context,
            observed_maximum,
        )


def _comparable_feature_mask(observed_cell_mask: np.ndarray) -> np.ndarray:
    """Mark the features that can say something about the difference between samples.

    A feature needs ``MIN_COMPARABLE_OBSERVATION_COUNT`` observations to compare samples. When the
    group is observed in one sample only there is no difference to estimate, so every observed
    feature counts towards that sample's level.

    Args:
        observed_cell_mask: boolean ``(n_features, n_samples)`` observation mask.

    Returns:
        boolean ``(n_features,)`` mask of the comparable features.
    """
    number_of_detected_samples = int(observed_cell_mask.any(axis=0).sum())
    required_observation_count = min(MIN_COMPARABLE_OBSERVATION_COUNT, number_of_detected_samples)
    return observed_cell_mask.sum(axis=1) >= required_observation_count


def _comparable_sample_mask(comparable_observed_mask: np.ndarray) -> np.ndarray:
    """Mark the samples whose estimates sit on one common scale.

    Two samples are comparable when a comparable feature is observed in both, and by extension
    when a chain of such features links them. A sample with no comparable observation is not
    linked to anything. When the linked samples fall into several groups, no feature says how the
    groups' levels relate: the largest group is kept, since its samples are comparable among
    themselves, and the others are marked ``False``. Groups tied for largest give no reason to
    prefer one, so every sample is marked ``False``.

    Args:
        comparable_observed_mask: boolean ``(n_comparable_features, n_samples)`` observation mask.

    Returns:
        boolean ``(n_samples,)`` mask of the samples whose estimates are comparable to each other.
    """
    number_of_features, number_of_samples = comparable_observed_mask.shape
    linked_sample_mask = comparable_observed_mask.any(axis=0)
    if not linked_sample_mask.any():
        return linked_sample_mask
    # The usual case needs no graph: one feature observed in every linked sample links them all.
    if (comparable_observed_mask.sum(axis=1) == linked_sample_mask.sum()).any():
        return linked_sample_mask
    feature_indices, sample_indices = np.nonzero(comparable_observed_mask)

    # Bipartite graph over feature nodes ``0..n_features-1`` and sample nodes after them; one edge
    # per observed cell, so the cost is linear in the observed cells rather than quadratic in samples.
    number_of_nodes = number_of_features + number_of_samples
    observation_graph = sp.coo_matrix(
        (np.ones(len(feature_indices)), (feature_indices, number_of_features + sample_indices)),
        shape=(number_of_nodes, number_of_nodes),
    )
    _, component_labels = connected_components(observation_graph, directed=False)
    sample_components = component_labels[number_of_features:]
    component_ids, component_sizes = np.unique(sample_components[linked_sample_mask], return_counts=True)
    if len(component_ids) == 1:
        return linked_sample_mask
    if (component_sizes == component_sizes.max()).sum() > 1:
        return np.zeros(number_of_samples, dtype=bool)
    largest_component = component_ids[component_sizes.argmax()]
    return linked_sample_mask & (sample_components == largest_component)


def _polish_comparable_samples(feature_by_sample_matrix: np.ndarray) -> np.ndarray:
    """Run the median polish sweeps on a matrix whose samples are already known to be comparable.

    Every sample has at least one observation in a comparable feature and every feature is observed
    somewhere, so no median is taken over an empty slice. The sweeps run on the comparable features
    alone, so the between-sample differences are those of a polish of those features. A feature
    observed in a single sample is then fitted exactly: its row effect is what remains of its value
    once the level and its sample's effect are removed, and the level is re-aligned on the median
    row effect over all features -- the fixed point the sweeps would reach if such a feature took
    part in them without a vote in the column medians.
    """
    comparable_feature_mask = _comparable_feature_mask(~np.isnan(feature_by_sample_matrix))
    # Boolean indexing returns a fresh writable copy, so the sweeps mutate in place safely.
    residual_matrix = feature_by_sample_matrix[comparable_feature_mask]
    number_of_comparable_features, number_of_samples = residual_matrix.shape

    overall_effect: float = 0.0
    row_effects = np.zeros(number_of_comparable_features, dtype=float)
    col_effects = np.zeros(number_of_samples, dtype=float)
    previous_residual_sum: float = np.inf

    for iteration in range(MEDIAN_POLISH_MAX_ITERATIONS):
        # Row sweep: remove the median of each feature (row) across samples.
        row_medians = np.nan_to_num(np.nanmedian(residual_matrix, axis=1))
        residual_matrix -= row_medians[:, np.newaxis]
        row_effects += row_medians
        col_alignment = np.nan_to_num(np.nanmedian(col_effects))
        col_effects -= col_alignment
        overall_effect += col_alignment

        # Column sweep: remove the median of each sample (column) across features.
        col_medians = np.nan_to_num(np.nanmedian(residual_matrix, axis=0))
        residual_matrix -= col_medians[np.newaxis, :]
        col_effects += col_medians
        row_alignment = np.nan_to_num(np.nanmedian(row_effects))
        row_effects -= row_alignment
        overall_effect += row_alignment

        # Convergence on the sum of absolute residuals (R medpolish criterion).
        current_residual_sum = float(np.nansum(np.abs(residual_matrix)))
        if current_residual_sum == 0.0:
            break
        if iteration > 0 and abs(previous_residual_sum - current_residual_sum) < (
            MEDIAN_POLISH_CONVERGENCE_TOLERANCE * current_residual_sum
        ):
            break
        previous_residual_sum = current_residual_sum

    # Each single-sample feature holds exactly one observation, so its row effect is that value less
    # the fitted level and sample effect; ``nansum`` over the row picks out that one term.
    single_sample_values = feature_by_sample_matrix[~comparable_feature_mask]
    if single_sample_values.shape[0]:
        single_sample_row_effects = np.nansum(single_sample_values - (overall_effect + col_effects), axis=1)
        overall_effect += float(np.median(np.concatenate([row_effects, single_sample_row_effects])))

    return overall_effect + col_effects


def _median_polish(feature_by_sample_matrix: np.ndarray) -> np.ndarray:
    """Summarize a feature-by-sample matrix to per-sample estimates via Tukey's median polish.

    Median polish fits the additive model ``value[feature, sample] = overall +
    row_effect[feature] + col_effect[sample] + residual`` by iteratively sweeping row
    and column medians out of the matrix. The rollup estimate for each sample is
    ``overall + col_effect[sample]``.

    Convergence follows R's ``stats::medpolish`` (MSstats' summarization): iterate until the
    relative change in the sum of absolute residuals falls below
    ``MEDIAN_POLISH_CONVERGENCE_TOLERANCE`` or ``MEDIAN_POLISH_MAX_ITERATIONS`` is reached.
    Convergence on ``overall`` alone is NOT sufficient — it can stabilise while the row/column
    effects are still moving, stopping early with a wrong estimate.

    IMPORTANT: this is an *additive* model, so it must be applied to log-space
    intensities (e.g., log2). Applying it to linear intensities is not meaningful.

    NaN handling: fully-missing features (all-NaN rows) are dropped before polishing --
    they carry no information, and keeping them would bias the row-effect alignment median
    that recovers the overall protein level toward zero (collapsing groups whose features
    are mostly all-NaN, e.g., proteins quantified by a few unique peptides among many masked
    shared ones). Remaining missing values are ignored via ``nanmedian``. A sample column
    with no observed values across every feature yields ``NaN`` (there is nothing to summarize).

    Comparability: an estimate is returned only where it is on the same scale as the other
    returned estimates, so that any two non-NaN values of the result can be compared directly.
    A feature observed in a single sample still sets the group level through its row effect,
    but it is left out of the column medians: its residual is zero by construction and would vote
    "no difference" for that sample, which with enough such features pins every sample to the
    same value. A sample with no feature observed in at least ``MIN_COMPARABLE_OBSERVATION_COUNT``
    samples has nothing to compare it with and yields ``NaN``; when the remaining samples split
    into groups that share no feature, the groups' relative levels are undefined, so the largest
    group is kept and the others yield ``NaN`` (every sample does when groups tie for largest).
    The comparable samples are polished on their own, as if the others had not been measured, and
    their between-sample differences equal those of ``medpolish`` on the features observed in more
    than one sample. A group observed in one sample only keeps that sample's level. On a matrix
    where every feature is observed in at least two samples the result matches ``medpolish``.

    Args:
        feature_by_sample_matrix (np.ndarray): 2D array of log-space intensities with
            shape ``(n_features, n_samples)``. May contain NaN for missing values.

    Returns:
        np.ndarray: 1D array of length ``n_samples`` with the per-sample rollup estimate.
    """
    input_matrix = np.asarray(feature_by_sample_matrix, dtype=float)

    if input_matrix.ndim != 2:
        raise ValueError("median polish expects a 2D feature-by-sample matrix.")

    number_of_samples = input_matrix.shape[1]
    sample_estimates = np.full(number_of_samples, np.nan, dtype=float)

    # Drop fully-missing features before polishing (symmetric with ``_directlfq_rollup``). An
    # all-NaN row carries no information, yet ``nanmedian`` still yields a placeholder row effect
    # that, folded back through the row-effect alignment median, drags ``overall`` -- and therefore
    # every sample estimate -- toward zero. When such rows are the majority of a protein group
    # (e.g., a few unique peptides among many masked shared ones) they collapse the whole protein
    # to ~0.
    observed_feature_mask = ~np.all(np.isnan(input_matrix), axis=1)
    if not observed_feature_mask.any():
        return sample_estimates
    observed_matrix = input_matrix[observed_feature_mask]

    observed_cell_mask = ~np.isnan(observed_matrix)
    comparable_feature_mask = _comparable_feature_mask(observed_cell_mask)
    comparable_sample_mask = _comparable_sample_mask(observed_cell_mask[comparable_feature_mask])
    if not comparable_sample_mask.any():
        return sample_estimates

    # Restricting to the comparable samples can leave features with no observation (those seen
    # only in the dropped samples); they are dropped for the same reason as above.
    comparable_matrix = observed_matrix[:, comparable_sample_mask]
    comparable_matrix = comparable_matrix[~np.all(np.isnan(comparable_matrix), axis=1)]
    sample_estimates[comparable_sample_mask] = _polish_comparable_samples(comparable_matrix)

    return sample_estimates


# Huber M-estimation as in R's ``MASS::rlm`` defaults (the fit behind ``MsCoreUtils::robustSummary``):
# tuning constant 1.345 (95% efficiency at the normal), scale re-estimated as MAD each iteration, and
# the same stopping rule on the relative change of the residuals.
HUBER_TUNING_CONSTANT: float = 1.345
HUBER_MAX_ITERATIONS: int = 20
HUBER_CONVERGENCE_TOLERANCE: float = 1e-4
# Consistency factor that turns the median absolute residual into a normal-scale standard deviation.
MAD_NORMAL_CONSISTENCY: float = 0.6745
# Largest feature-by-sample block whose weights are held as a dense matrix in the least-squares
# step (8 MB of float64); larger blocks keep them sparse.
MAX_DENSE_CROSS_CELL_COUNT: int = 1_000_000


def _fit_additive_model(
    values: np.ndarray, feature_index: np.ndarray, sample_index: np.ndarray, weights: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares of ``value = feature_effect + sample_effect`` over the observed cells.

    The feature effects are eliminated from the normal equations, leaving a ``(n_samples, n_samples)``
    system (the Schur complement), so the cost grows with the samples, not with the cells. The model
    is unchanged by adding a constant to every sample effect and removing it from every feature
    effect; the minimum-norm solution picks one, and every quantity returned to callers (a sample
    effect plus a feature-effect summary) is the same for all of them.
    """
    number_of_features, number_of_samples = shape
    feature_weight = np.bincount(feature_index, weights=weights, minlength=number_of_features)
    sample_weight = np.bincount(sample_index, weights=weights, minlength=number_of_samples)
    feature_total = np.bincount(feature_index, weights=weights * values, minlength=number_of_features)
    sample_total = np.bincount(sample_index, weights=weights * values, minlength=number_of_samples)

    if number_of_features * number_of_samples <= MAX_DENSE_CROSS_CELL_COUNT:
        # Most blocks are a handful of features by the samples; building sparse matrices for each of
        # them costs far more than the arithmetic.
        cross = np.zeros(shape)
        cross[feature_index, sample_index] = weights
        reduced_system = np.diag(sample_weight) - cross.T @ (cross / feature_weight[:, None])
    else:
        cross = sp.csr_matrix((weights, (feature_index, sample_index)), shape=shape)
        reduced_system = np.diag(sample_weight) - (cross.T @ sp.diags(1.0 / feature_weight) @ cross).toarray()
    reduced_rhs = sample_total - cross.T @ (feature_total / feature_weight)
    sample_effects = np.linalg.lstsq(reduced_system, reduced_rhs, rcond=None)[0]
    feature_effects = (feature_total - cross @ sample_effects) / feature_weight
    return feature_effects, sample_effects


def _exactly_fitted_cell_mask(feature_index: np.ndarray, sample_index: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Mark the observed cells that the additive model fits exactly, whatever their value.

    Take the features and the samples as nodes and every observed cell as an edge between its feature
    and its sample. A cell that is the only link between two parts of this graph (a bridge) can always
    be matched by shifting one part against the other, so its residual is zero: the only observation
    of a feature, the only observation of a sample, or the one cell joining two blocks of samples.
    Cells on a cycle are constrained by the other cells of the cycle and keep a real residual.

    Bridges are found with one depth-first pass (Tarjan's low-link), written without recursion.
    """
    number_of_features, number_of_samples = shape
    number_of_cells = feature_index.size
    exactly_fitted = np.zeros(number_of_cells, dtype=bool)
    if number_of_cells == number_of_features * number_of_samples and min(shape) >= 2:
        return exactly_fitted  # a complete matrix has no bridge

    number_of_nodes = number_of_features + number_of_samples
    neighbours: list[list[tuple[int, int]]] = [[] for _ in range(number_of_nodes)]
    for cell, (feature, sample) in enumerate(zip(feature_index.tolist(), sample_index.tolist())):
        sample_node = number_of_features + sample
        neighbours[feature].append((sample_node, cell))
        neighbours[sample_node].append((feature, cell))

    discovery = [-1] * number_of_nodes
    low_link = [0] * number_of_nodes
    counter = 0
    for root in range(number_of_nodes):
        if discovery[root] != -1 or not neighbours[root]:
            continue
        discovery[root] = low_link[root] = counter
        counter += 1
        stack = [(root, -1, 0)]  # node, cell it was entered through, next neighbour to visit
        while stack:
            node, entry_cell, position = stack[-1]
            if position < len(neighbours[node]):
                stack[-1] = (node, entry_cell, position + 1)
                neighbour, cell = neighbours[node][position]
                if cell == entry_cell:
                    continue
                if discovery[neighbour] == -1:
                    discovery[neighbour] = low_link[neighbour] = counter
                    counter += 1
                    stack.append((neighbour, cell, 0))
                elif discovery[neighbour] < low_link[node]:
                    low_link[node] = discovery[neighbour]
            else:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    if low_link[node] < low_link[parent]:
                        low_link[parent] = low_link[node]
                    if low_link[node] > discovery[parent]:
                        exactly_fitted[entry_cell] = True
    return exactly_fitted


def _huber_fit_comparable_samples(feature_by_sample_matrix: np.ndarray) -> np.ndarray:
    """Fit the additive model by Huber M-estimation on samples already known to be comparable.

    Iteratively reweighted least squares from the ordinary least-squares fit, as ``MASS::rlm``: the
    scale is the MAD of the residuals (``median(|r|) / 0.6745``), the weights are Huber's
    ``min(1, k / |r / scale|)``, and the loop stops on the relative change of the residuals.

    One departure from ``rlm``: the MAD leaves out the cells the model fits exactly whatever their
    value (see ``_exactly_fitted_cell_mask``), such as the only observation of a feature. Their
    residual is zero by construction, not because the noise is small. Counted in, these zeros shrink
    the scale -- to rounding error once they are half of the cells, where the weights then rest on
    floating-point noise and the fit becomes arbitrary. Without such cells the fit is ``rlm``'s.
    """
    feature_index, sample_index = np.nonzero(~np.isnan(feature_by_sample_matrix))
    values = feature_by_sample_matrix[feature_index, sample_index]
    shape = feature_by_sample_matrix.shape
    informative_cell_mask = ~_exactly_fitted_cell_mask(feature_index, sample_index, shape)

    weights = np.ones_like(values)
    feature_effects, sample_effects = _fit_additive_model(values, feature_index, sample_index, weights, shape)
    residuals = values - feature_effects[feature_index] - sample_effects[sample_index]
    for _ in range(HUBER_MAX_ITERATIONS):
        informative_residuals = residuals[informative_cell_mask]
        if informative_residuals.size == 0:
            break
        scale = float(np.median(np.abs(informative_residuals))) / MAD_NORMAL_CONSISTENCY
        if scale <= 0.0:
            break
        standardized = np.abs(residuals) / scale
        weights = np.minimum(1.0, HUBER_TUNING_CONSTANT / np.maximum(standardized, np.finfo(float).tiny))
        feature_effects, sample_effects = _fit_additive_model(values, feature_index, sample_index, weights, shape)
        previous_residuals = residuals
        residuals = values - feature_effects[feature_index] - sample_effects[sample_index]
        change = np.sqrt(np.sum((previous_residuals - residuals) ** 2) / max(1e-20, np.sum(previous_residuals**2)))
        if change < HUBER_CONVERGENCE_TOLERANCE:
            break

    # ``robustSummary`` codes the features with a sum contrast, so its sample coefficient is the
    # sample effect plus the mean feature effect.
    return sample_effects + float(np.mean(feature_effects))


def _huber_rollup(feature_by_sample_matrix: np.ndarray) -> np.ndarray:
    """Summarize a feature-by-sample matrix to per-sample estimates by Huber M-estimation.

    Fits ``value[feature, sample] = feature_effect + sample_effect + residual`` to the observed cells
    with Huber weights, the robust summarization of Sticker et al. (2020) and R's
    ``MsCoreUtils::robustSummary``. Unlike median polish, every feature carries its own effect in one
    joint fit, so a feature observed only in some samples (a peptide seen in one condition) informs the
    differences among those samples and cannot outvote the features that link them to the rest.

    Like [`_median_polish`][msmu._preprocessing._summarisation._median_polish], an estimate is returned
    only where it is comparable to the others: a sample not linked to the rest through a feature
    observed in at least two samples, or outside the largest group of linked samples, is ``NaN`` --
    there the model leaves the difference undetermined (``robustSummary`` drops the inestimable
    coefficients and reports the rest without this check). Otherwise the fit follows ``robustSummary``:
    ``MASS::rlm`` defaults, with the scale taken from the cells the model does not fit exactly,
    and the level is the mean feature effect (its sum contrast), not the median feature effect of
    median polish. Input must be log-space.

    Args:
        feature_by_sample_matrix (np.ndarray): ``(n_features, n_samples)`` log intensities, NaN missing.

    Returns:
        np.ndarray: per-sample estimates, length ``n_samples``.
    """
    input_matrix = np.asarray(feature_by_sample_matrix, dtype=float)
    if input_matrix.ndim != 2:
        raise ValueError("robust rollup expects a 2D feature-by-sample matrix.")

    sample_estimates = np.full(input_matrix.shape[1], np.nan, dtype=float)
    observed_matrix = input_matrix[~np.all(np.isnan(input_matrix), axis=1)]
    if observed_matrix.shape[0] == 0:
        return sample_estimates

    observed_cell_mask = ~np.isnan(observed_matrix)
    comparable_sample_mask = _comparable_sample_mask(observed_cell_mask[_comparable_feature_mask(observed_cell_mask)])
    if not comparable_sample_mask.any():
        return sample_estimates

    comparable_matrix = observed_matrix[:, comparable_sample_mask]
    comparable_matrix = comparable_matrix[~np.all(np.isnan(comparable_matrix), axis=1)]
    sample_estimates[comparable_sample_mask] = _huber_fit_comparable_samples(comparable_matrix)
    return sample_estimates


# Blocks are stacked for the batched robust rollup after padding their features to a power of two,
# so that a few array shapes cover every group; larger blocks are fitted one at a time.
MAX_BATCHED_FEATURE_COUNT: int = 1024
# Cells of the ``(blocks, samples, samples)`` systems held at once by the batched robust rollup.
MAX_BATCHED_SYSTEM_CELL_COUNT: int = 4_000_000


def _padded_feature_count(number_of_features: int) -> int:
    """Smallest power of two (at least 2) that holds a block's features."""
    padded = 2
    while padded < number_of_features:
        padded *= 2
    return padded


def _fit_additive_model_stack(
    weights: np.ndarray, weighted_values: np.ndarray, linked_sample_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`_fit_additive_model` for a stack of blocks: ``(blocks, features, samples)`` arrays.

    Unobserved cells have weight zero. Each block's reduced system is singular along the constant
    vector over its linked samples and empty for its other samples; that direction is added back,
    which makes the system regular and selects the minimum-norm solution `_fit_additive_model` takes.
    """
    feature_weight = weights.sum(axis=2)
    sample_weight = weights.sum(axis=1)
    feature_total = weighted_values.sum(axis=2)
    sample_total = weighted_values.sum(axis=1)
    inverse_feature_weight = np.divide(1.0, feature_weight, out=np.zeros_like(feature_weight), where=feature_weight > 0)

    reduced_system = -np.einsum("bfs,bft->bst", weights * inverse_feature_weight[:, :, None], weights)
    diagonal = np.arange(weights.shape[2])
    reduced_system[:, diagonal, diagonal] += sample_weight
    linked = linked_sample_mask.astype(float)
    constant_direction_weight = sample_weight.sum(axis=1) / np.maximum(linked.sum(axis=1), 1.0) ** 2
    reduced_system += linked[:, :, None] * linked[:, None, :] * constant_direction_weight[:, None, None]
    reduced_system[:, diagonal, diagonal] += ~linked_sample_mask
    reduced_rhs = sample_total - np.einsum("bfs,bf->bs", weights, feature_total * inverse_feature_weight)

    sample_effects = np.linalg.solve(reduced_system, reduced_rhs[:, :, None])[:, :, 0]
    feature_effects = (feature_total - np.einsum("bfs,bs->bf", weights, sample_effects)) * inverse_feature_weight
    return feature_effects, sample_effects


def _huber_fit_stack(values: np.ndarray) -> np.ndarray:
    """`_huber_rollup` for a stack of blocks of one shape: ``(blocks, features, samples)``, NaN missing.

    The same estimates as `_huber_rollup` block by block (rows of NaN are ignored, so blocks may be
    padded), with the arithmetic done on the whole stack. Each block leaves the iteration when its own
    stopping rule is met. A block in which one feature is observed in every linked sample -- the
    usual case -- gets its comparable samples and its exactly fitted cells from array operations;
    the other blocks get them from the graph routines of the one-block path.
    """
    number_of_blocks, number_of_features, number_of_samples = values.shape
    observed = ~np.isnan(values)
    observation_count = observed.sum(axis=2)
    detected_sample_count = observed.any(axis=1).sum(axis=1)
    required_observation_count = np.minimum(MIN_COMPARABLE_OBSERVATION_COUNT, detected_sample_count)[:, None]
    comparable_feature = (observation_count >= required_observation_count) & (observation_count > 0)
    linked = (observed & comparable_feature[:, :, None]).any(axis=1)
    linked_count = linked.sum(axis=1)
    # One feature observed in every linked sample makes them one comparable group.
    spanned = ((observation_count == linked_count[:, None]) & comparable_feature).any(axis=1) & (linked_count > 0)

    observed = observed & linked[:, None, :]
    observation_count = observed.sum(axis=2)
    # With a spanning feature, a cell is fitted exactly (a bridge of the observation graph) when it
    # is its feature's only cell, or when no other feature observed in its sample has a second cell.
    several_cells = observation_count >= 2
    features_with_several_cells_in_sample = (observed & several_cells[:, :, None]).sum(axis=1)
    exactly_fitted = observed & (~several_cells[:, :, None] | (features_with_several_cells_in_sample[:, None, :] == 1))
    informative = observed & ~exactly_fitted

    for block in np.nonzero(~spanned)[0]:
        block_observed = ~np.isnan(values[block])
        feature_rows = np.nonzero(block_observed.any(axis=1))[0]
        observed[block] = False
        informative[block] = False
        linked[block] = False
        if feature_rows.size == 0:
            continue
        block_observed = block_observed[feature_rows]
        sample_mask = _comparable_sample_mask(block_observed[_comparable_feature_mask(block_observed)])
        if not sample_mask.any():
            continue
        sample_columns = np.nonzero(sample_mask)[0]
        block_observed = block_observed[:, sample_columns]
        kept_rows = block_observed.any(axis=1)
        feature_rows, block_observed = feature_rows[kept_rows], block_observed[kept_rows]
        feature_index, sample_index = np.nonzero(block_observed)
        fitted_exactly = _exactly_fitted_cell_mask(feature_index, sample_index, block_observed.shape)
        linked[block] = sample_mask
        observed[block, feature_rows[feature_index], sample_columns[sample_index]] = True
        informative[block, feature_rows[feature_index], sample_columns[sample_index]] = ~fitted_exactly

    estimates = np.full((number_of_blocks, number_of_samples), np.nan)
    fitted_blocks = np.nonzero(linked.any(axis=1))[0]
    if fitted_blocks.size == 0:
        return estimates
    observed, informative, linked = observed[fitted_blocks], informative[fitted_blocks], linked[fitted_blocks]
    observed_values = np.where(observed, values[fitted_blocks], 0.0)

    def residuals_of(feature_effects, sample_effects, cells, cell_values):
        return np.where(cells, cell_values - feature_effects[:, :, None] - sample_effects[:, None, :], 0.0)

    weights = observed.astype(float)
    feature_effects, sample_effects = _fit_additive_model_stack(weights, observed_values, linked)
    residuals = residuals_of(feature_effects, sample_effects, observed, observed_values)
    iterating = np.ones(fitted_blocks.size, dtype=bool)
    for _ in range(HUBER_MAX_ITERATIONS):
        current = np.nonzero(iterating)[0]
        if current.size == 0:
            break
        current_residuals = residuals[current]
        current_informative = informative[current]
        scale = np.zeros(current.size)
        has_informative = current_informative.any(axis=(1, 2))
        if has_informative.any():
            informative_sizes = np.where(
                current_informative[has_informative], np.abs(current_residuals[has_informative]), np.nan
            )
            scale[has_informative] = (
                np.nanmedian(informative_sizes.reshape(informative_sizes.shape[0], -1), axis=1) / MAD_NORMAL_CONSISTENCY
            )
        continues = scale > 0.0
        iterating[current[~continues]] = False
        current, current_residuals, scale = current[continues], current_residuals[continues], scale[continues]
        if current.size == 0:
            break
        standardized = np.abs(current_residuals) / scale[:, None, None]
        weights = np.where(
            observed[current],
            np.minimum(1.0, HUBER_TUNING_CONSTANT / np.maximum(standardized, np.finfo(float).tiny)),
            0.0,
        )
        current_values = observed_values[current]
        current_feature_effects, current_sample_effects = _fit_additive_model_stack(
            weights, weights * current_values, linked[current]
        )
        new_residuals = residuals_of(current_feature_effects, current_sample_effects, observed[current], current_values)
        change = np.sqrt(
            ((current_residuals - new_residuals) ** 2).sum(axis=(1, 2))
            / np.maximum(1e-20, (current_residuals**2).sum(axis=(1, 2)))
        )
        feature_effects[current], sample_effects[current] = current_feature_effects, current_sample_effects
        residuals[current] = new_residuals
        iterating[current[change < HUBER_CONVERGENCE_TOLERANCE]] = False

    has_observation = observed.any(axis=2)
    mean_feature_effect = (feature_effects * has_observation).sum(axis=1) / has_observation.sum(axis=1)
    estimates[fitted_blocks] = np.where(linked, sample_effects + mean_feature_effect[:, None], np.nan)
    return estimates


def _huber_rollup_blocks(blocks: list[np.ndarray]) -> list[np.ndarray]:
    """`_huber_rollup` of every block, with the blocks of similar size fitted together.

    Most of the cost of fitting thousands of small blocks one at a time is the per-call overhead, not
    the arithmetic, so blocks are padded with empty features to a common shape and fitted as a stack.
    """
    estimates: list[np.ndarray | None] = [None] * len(blocks)
    blocks_by_shape: dict[tuple[int, int], list[int]] = {}
    for position, block in enumerate(blocks):
        block = np.asarray(block, dtype=float)
        if block.ndim != 2 or not 0 < block.shape[0] <= MAX_BATCHED_FEATURE_COUNT or block.shape[1] == 0:
            estimates[position] = _huber_rollup(block)
            continue
        blocks_by_shape.setdefault((_padded_feature_count(block.shape[0]), block.shape[1]), []).append(position)

    for (number_of_features, number_of_samples), positions in blocks_by_shape.items():
        cells_per_block = number_of_samples * max(number_of_features, number_of_samples)
        stack_size = max(1, MAX_BATCHED_SYSTEM_CELL_COUNT // cells_per_block)
        for start in range(0, len(positions), stack_size):
            stack_positions = positions[start : start + stack_size]
            stack = np.full((len(stack_positions), number_of_features, number_of_samples), np.nan)
            for row, position in enumerate(stack_positions):
                stack[row, : blocks[position].shape[0]] = blocks[position]
            for position, estimate in zip(stack_positions, _huber_fit_stack(stack)):
                estimates[position] = estimate
    return estimates


# Rollups that consume a group's whole feature-by-sample submatrix rather than reducing each column
# independently. Both fit an additive model and so require log-space input; keeping the mapping here
# gives the aggregator and the callers that must warn about scale a single source of truth.
MATRIX_ROLLUP_FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "median_polish": _median_polish,
    "directlfq": _directlfq_rollup,
    "robust": _huber_rollup,
}
MATRIX_ROLLUP_METHODS: tuple[str, ...] = tuple(MATRIX_ROLLUP_FUNCTIONS)
# Rollups with a routine that takes all of the blocks at once and returns what the one-block function
# would for each of them.
MATRIX_ROLLUP_BLOCK_FUNCTIONS: dict[str, Callable[[list[np.ndarray]], list[np.ndarray]]] = {
    "robust": _huber_rollup_blocks,
}


def _roll_up_blocks(method: str, blocks: list[np.ndarray]) -> list[np.ndarray]:
    """Apply one matrix rollup to several groups' blocks; a module-level function so workers can run it."""
    if method in MATRIX_ROLLUP_BLOCK_FUNCTIONS:
        return MATRIX_ROLLUP_BLOCK_FUNCTIONS[method](blocks)
    rollup_function = MATRIX_ROLLUP_FUNCTIONS[method]
    return [rollup_function(block) for block in blocks]


def apply_matrix_rollup(
    feature_by_sample_values: np.ndarray, group_keys, method: str, n_jobs: int = 1
) -> tuple[pd.Index, np.ndarray]:
    """Roll up each group's feature-by-sample block with a matrix rollup.

    Groups come out in the order of a pandas ``groupby(sort=True, observed=True)`` over ``group_keys``
    (features without a group are left out), so the result aligns with the aggregated identifications.
    ``n_jobs`` > 1 spreads the groups over that many worker processes; the result does not depend on it.

    Returns:
        ``(groups, estimates)`` with ``estimates`` of shape ``(n_groups, n_samples)``.
    """
    if n_jobs < 1:
        raise ValueError(f"n_jobs should be 1 or more, got {n_jobs}.")
    codes, groups = pd.factorize(pd.Series(group_keys), sort=True)
    if isinstance(groups, pd.CategoricalIndex):
        groups = pd.Index(groups.astype(object))
    has_group = codes >= 0
    values = np.asarray(feature_by_sample_values, dtype=float)[has_group]
    codes = codes[has_group]

    order = np.argsort(codes, kind="stable")
    boundaries = np.cumsum(np.bincount(codes, minlength=len(groups)))[:-1]
    blocks = np.split(values[order], boundaries)

    estimates = _roll_up_all_blocks(method, blocks, n_jobs)

    number_of_samples = values.shape[1]
    stacked = np.vstack(estimates) if estimates else np.empty((0, number_of_samples))
    return pd.Index(groups), stacked


def _roll_up_all_blocks(method: str, blocks: list[np.ndarray], n_jobs: int) -> list[np.ndarray]:
    """Roll up every block, in order, in this process or spread over ``n_jobs`` worker processes."""
    if n_jobs < 1:
        raise ValueError(f"n_jobs should be 1 or more, got {n_jobs}.")
    if n_jobs == 1 or len(blocks) < 2:
        return _roll_up_blocks(method, blocks)

    from concurrent.futures import ProcessPoolExecutor

    number_of_chunks = min(len(blocks), n_jobs * 4)
    chunk_bounds = np.linspace(0, len(blocks), number_of_chunks + 1).astype(int)
    chunks = [blocks[start:stop] for start, stop in zip(chunk_bounds[:-1], chunk_bounds[1:])]
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        return [
            estimate
            for chunk_estimates in executor.map(_roll_up_blocks, [method] * len(chunks), chunks)
            for estimate in chunk_estimates
        ]


def _observation_components(observed: sp.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """Connected components of the feature-sample observation graph.

    Two samples are in one component when a chain of features observed in both links them. In a
    block-diagonal TMT matrix the components are the plexes; a label-free matrix of precursors
    observed across runs is usually one component.

    Returns:
        ``(feature_components, sample_components)``; a sample observed in no feature gets ``-1``.
    """
    number_of_features, number_of_samples = observed.shape
    coo = observed.tocoo()
    graph = sp.coo_matrix(
        (np.ones(len(coo.row)), (coo.row, number_of_features + coo.col)),
        shape=(number_of_features + number_of_samples,) * 2,
    )
    _, labels = connected_components(graph, directed=False)
    sample_components = labels[number_of_features:].copy()
    sample_components[np.bincount(coo.col, minlength=number_of_samples) == 0] = -1
    return labels[:number_of_features], sample_components


def roll_up_feature_blocks(feature_by_sample, group_keys, method: str, n_jobs: int = 1) -> tuple[pd.Index, np.ndarray]:
    """Roll up features into groups with a matrix rollup, one comparable block at a time.

    Features that are never observed in the same samples as each other -- the plexes of a TMT study
    -- cannot be placed on one scale by a feature-plus-sample model, so each group is rolled up
    separately within every component of the observation graph (see :func:`_observation_components`)
    and only over that component's samples. A group's estimates in different components are therefore
    on different scales, as the plexes themselves are; align them afterwards (e.g., by
    [`correct_batch_effect`][msmu.pp.correct_batch_effect]). Only one group's block within one
    component is ever dense, so a sparse block-diagonal matrix is never densified as a whole.

    Args:
        feature_by_sample: ``(n_features, n_samples)`` sparse matrix (stored cells are the observed
            ones) or dense array (NaN = missing), in log space.
        group_keys: group of each feature.
        method: a key of ``MATRIX_ROLLUP_FUNCTIONS``.
        n_jobs: worker processes; the result does not depend on it.

    Returns:
        ``(groups, estimates)``: groups in sorted order, estimates ``(n_groups, n_samples)``.
    """
    if sp.issparse(feature_by_sample):
        matrix = feature_by_sample.tocsr()
        observed = matrix.copy()
        observed.data = np.isfinite(observed.data).astype(float)
        observed.eliminate_zeros()
    else:
        matrix = np.asarray(feature_by_sample, dtype=float)
        observed = sp.csr_matrix(np.isfinite(matrix).astype(float))
    number_of_samples = matrix.shape[1]

    codes, groups = pd.factorize(pd.Series(group_keys), sort=True)
    if isinstance(groups, pd.CategoricalIndex):
        groups = pd.Index(groups.astype(object))
    feature_components, sample_components = _observation_components(observed)
    samples_by_component = pd.Series(np.arange(number_of_samples)).groupby(sample_components).indices

    # One block per (group, component): the group's features in that component, over its samples.
    keep = (codes >= 0) & (np.asarray(observed.sum(axis=1)).ravel() > 0)
    feature_indices = np.flatnonzero(keep)
    pair_frame = pd.DataFrame(
        {"group": codes[feature_indices], "component": feature_components[feature_indices], "feature": feature_indices}
    )
    estimates = np.full((len(groups), number_of_samples), np.nan)
    blocks: list[np.ndarray] = []
    targets: list[tuple[int, np.ndarray]] = []
    for (group_code, component), rows in pair_frame.groupby(["group", "component"], sort=True)["feature"]:
        columns = samples_by_component[component]
        # Rows first: slicing rows of a CSR matrix is cheap, slicing its columns is not.
        block = dense_block(matrix[rows.to_numpy()], col_indices=columns)
        if block.shape[0] == 1 and np.isfinite(block).sum() >= 2:
            # One feature seen in two or more samples: both rollups return its own values, so skip
            # the fit (most TMT peptides). Seen once, directlfq returns NaN, so it goes through.
            estimates[group_code, columns] = block[0]
            continue
        blocks.append(block)
        targets.append((group_code, columns))

    for (group_code, columns), block_estimates in zip(targets, _roll_up_all_blocks(method, blocks, n_jobs)):
        estimates[group_code, columns] = block_estimates
    return pd.Index(groups), estimates


# How each ``rank_method`` scores a feature from its observed values across the samples.
RANK_SCORE_REDUCERS: dict[str, str] = {
    "total_intensity": "sum",
    "max_intensity": "max",
    "median_intensity": "median",
    "mean_intensity": "mean",
}


def _sparse_column_scores(matrix: sp.spmatrix, reducer: str) -> np.ndarray:
    """Score each feature (column) of a ``(samples, features)`` sparse matrix from its stored values.

    Only stored cells are observations, so the scores equal the NaN-skipping reductions of the dense
    matrix without ever building it. A feature with no observation scores ``NaN``.
    """
    coo = matrix.tocoo()
    observed = np.isfinite(coo.data)
    columns, values = coo.col[observed], coo.data[observed].astype(float)
    number_of_features = matrix.shape[1]
    counts = np.bincount(columns, minlength=number_of_features)
    scores = np.full(number_of_features, np.nan)
    has_observation = counts > 0

    if reducer in ("sum", "mean"):
        sums = np.bincount(columns, weights=values, minlength=number_of_features)
        scores[has_observation] = sums[has_observation] if reducer == "sum" else (sums / np.maximum(counts, 1))[has_observation]
        return scores

    # max and median: sort the values within each column, then index into each column's run.
    order = np.lexsort((values, columns))
    sorted_values = values[order]
    run_starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    observed_starts, observed_counts = run_starts[has_observation], counts[has_observation]
    if reducer == "max":
        scores[has_observation] = sorted_values[observed_starts + observed_counts - 1]
    elif reducer == "median":
        lower = sorted_values[observed_starts + (observed_counts - 1) // 2]
        upper = sorted_values[observed_starts + observed_counts // 2]
        scores[has_observation] = (lower + upper) / 2
    else:
        raise ValueError(f"Unknown rank reducer '{reducer}'.")
    return scores


def feature_rank_scores(quantification, rank_method: str, exclude_columns: Sequence[str] = ()) -> np.ndarray:
    """Score every feature for ``top_n`` ranking from its observed values, NaN where it has none.

    ``quantification`` is a ``(features, samples)`` DataFrame or a :class:`SparseQuant`; a sparse one is
    scored from its stored values without densifying it.
    """
    if rank_method not in RANK_SCORE_REDUCERS:
        raise ValueError(f"Unknown rank_method '{rank_method}'. Choose from {tuple(RANK_SCORE_REDUCERS)}.")
    reducer = RANK_SCORE_REDUCERS[rank_method]
    if isinstance(quantification, SparseQuant):
        return _sparse_column_scores(quantification.matrix, reducer)

    sample_values = quantification.drop(columns=[column for column in exclude_columns if column in quantification])
    sample_values = sample_values.apply(pd.to_numeric)
    if reducer == "sum":
        return sample_values.sum(axis=1, min_count=1).to_numpy(dtype=float)
    return getattr(sample_values, reducer)(axis=1).to_numpy(dtype=float)


def rank_within_groups(identification_df: pd.DataFrame, scores: np.ndarray, col_to_groupby: str) -> np.ndarray:
    """Rank features within their group by descending score: 1, 2, 3, ... with no ties.

    A tie in score goes to the lower ``pep`` when the table has one, then to the feature listed first,
    so ``top_n`` keeps exactly ``n`` features of a group that has that many with an observation. A
    feature with no observation is not ranked (``NaN``).
    """
    order_frame = pd.DataFrame(
        {
            "group": identification_df[col_to_groupby].to_numpy(),
            "score": scores,
            "pep": identification_df["pep"].to_numpy(dtype=float) if "pep" in identification_df else 0.0,
            "position": np.arange(len(identification_df)),
        }
    )
    ordered = order_frame.sort_values(
        ["group", "score", "pep", "position"], ascending=[True, False, True, True], na_position="last", kind="stable"
    )
    ranks = np.empty(len(ordered), dtype=float)
    ranks[ordered["position"].to_numpy()] = ordered.groupby("group", sort=False, observed=True).cumcount().to_numpy() + 1
    ranks[np.isnan(scores)] = np.nan
    return ranks


class FeatureRanker:
    """Ranking methods for selecting top features based on quantification data.

    Each method adds ``rank_score`` and ``rank`` (1 = best in its group, ties broken by ``pep`` and then
    by order; ``NaN`` for a feature with no observation) to ``identification_df`` and returns it.
    """

    @staticmethod
    def _rank(identification_df, quantification_df, col_to_groupby, rank_method):
        scores = feature_rank_scores(quantification_df, rank_method, exclude_columns=[col_to_groupby])
        identification_df.loc[:, "rank_score"] = scores
        identification_df.loc[:, "rank"] = rank_within_groups(identification_df, scores, col_to_groupby)
        return identification_df

    @staticmethod
    def total_intensity(identification_df, quantification_df, col_to_groupby):
        """Rank features by their total intensity across the samples."""
        return FeatureRanker._rank(identification_df, quantification_df, col_to_groupby, "total_intensity")

    @staticmethod
    def max_intensity(identification_df, quantification_df, col_to_groupby):
        """Rank features by their maximum intensity across the samples."""
        return FeatureRanker._rank(identification_df, quantification_df, col_to_groupby, "max_intensity")

    @staticmethod
    def median_intensity(identification_df, quantification_df, col_to_groupby):
        """Rank features by their median intensity across the samples."""
        return FeatureRanker._rank(identification_df, quantification_df, col_to_groupby, "median_intensity")

    @staticmethod
    def mean_intensity(identification_df, quantification_df, col_to_groupby):
        """Rank features by their mean intensity across the samples."""
        return FeatureRanker._rank(identification_df, quantification_df, col_to_groupby, "mean_intensity")


class Scorer:
    """Scoring methods for aggregating PSM scores to peptide/protein scores."""

    EPS = 1e-10

    def __init__(self, pep: float | np.ndarray | list[float]):
        self._raw_pep = np.asarray(pep, dtype=float)
        self._picked_pep: float | None = None

    @classmethod
    def best_pep(cls, values):
        """Factory for best PEP aggregation."""
        scorer = cls(values)
        scorer._picked_pep = scorer._best_pep()
        return scorer

    def _best_pep(self) -> float:
        """Return the minimum PEP (best evidence)."""
        arr = np.asarray(self._raw_pep, dtype=float)
        if arr.size == 0:
            return np.nan
        return np.nanmin(arr)

    @property
    def picked_pep(self) -> float:
        """The aggregated PEP value."""
        return self._picked_pep

    @property
    def picked_score(self) -> float:
        """The −log10 transformed score."""
        if self._picked_pep is None or np.isnan(self._picked_pep):
            return np.nan
        return -np.log10(self._picked_pep + self.EPS)

    @classmethod
    def func(cls, method: str):
        """Return the aggregation pandas ``.agg`` applies to a group's PEPs."""
        if method == "best_pep":
            # pandas' own NaN-skipping minimum: what ``best_pep`` picks, without a Python call per group.
            return "min"
        raise ValueError(f"Scoring method '{method}' not recognized.")

    @classmethod
    def score_variables_from_layer(cls, pep_layer: np.ndarray, method: str) -> np.ndarray:
        """Reduce an (observations x variables) PEP layer to one PEP per variable.

        The layer is reduced over the observations here and the aggregation then reduces the
        variables of a group. That equals scoring all the group's cells at once only for a method
        that can be applied in two passes; the minimum is one.
        """
        if method != "best_pep":
            raise ValueError(f"Scoring method '{method}' cannot be applied to a PEP layer.")
        # fmin skips NaN and, unlike nanmin, returns NaN without a warning where every cell is missing.
        return np.fmin.reduce(np.asarray(pep_layer), axis=0, initial=np.nan)


# A peptide is a contaminant when any of its PSMs is one (`.var["contaminant"] == 1`): its accessions
# include a contaminant. A protein group or PTM site is one when an accession in its name is, as
# MaxQuant flags a protein group: a group explaining a peptide shared with a contaminant is not.
CONTAMINANT_COLUMN = "contaminant"
# Splits a protein group or site name into its accessions' entries ("A,B;C", "P1|S8;P2|S30").
_FEATURE_NAME_ENTRY_SEPARATORS = re.compile(r"[;,]")
# Ends the accession of a site entry ("P1|S8").
_SITE_SEPARATOR = "|"


def _names_a_contaminant(feature_name: str, *, site: bool) -> bool:
    """Whether an accession in a protein group or PTM site name carries the canonical contaminant prefix."""
    for entry in _FEATURE_NAME_ENTRY_SEPARATORS.split(feature_name):
        accession = entry.rsplit(_SITE_SEPARATOR, 1)[0] if site else entry
        if accession.removeprefix(CANONICAL_DECOY_PREFIX).startswith(CANONICAL_CONTAMINANT_PREFIX):
            return True
    return False


# Columns a rollup carries up only when its input has them: without `pep` there is no score (and
# no q-value) to carry, without `count_psm` no count to sum, without `decoy` every row is a target,
# without `contaminant` nothing is flagged. Every other source column is required.
OPTIONAL_IDENTIFICATION_SOURCE_COLUMNS: tuple[str, ...] = (
    "pep",
    "count_psm",
    DECOY_COLUMN,
    CONTAMINANT_COLUMN,
    "engine_protein_group",
    "peptide_type",
)


class Aggregator:
    """
    Base class for aggregating identification and quantification data.
    """

    def __init__(
        self,
        identification_df: pd.DataFrame,
        quantification_df: "pd.DataFrame | SparseQuant | None",
        agg_method: Literal["median", "mean", "sum", "median_polish", "directlfq", "robust"],
        score_method: Literal["best_pep"],
        n_jobs: int = 1,
    ) -> None:
        self._id_df: pd.DataFrame = identification_df.copy()
        # ``None`` when the source modality carries no quantification (``.X is None``): only the
        # identifications are aggregated then.
        self._quant_df = None if quantification_df is None else quantification_df.copy()
        self._agg_method: Literal["median", "mean", "sum", "median_polish", "directlfq", "robust"] = agg_method
        self._score_method: Literal["best_pep"] = score_method
        # Worker processes for the matrix rollups (median_polish, directlfq).
        self._n_jobs: int = n_jobs
        # Rows sharing a key form one feature of a peptide matrix rollup (see to_peptide); None: each row.
        self._feature_key = None
        # Peptide rollups build features and roll them up per comparable block of samples.
        self._rolls_up_feature_blocks: bool = False

        self._id_agg_dict: dict = dict()  # placeholder
        # Protein groups and PTM sites read the contaminant flag from the accessions in their name.
        self._contaminant_from_name: Literal["protein", "site"] | None = None
        self._col_to_groupby: str = ""  # placeholder

    @classmethod
    def peptide(
        cls,
        identification_df,
        quantification_df,
        agg_method,
        score_method,
        protein_col,
        peptide_col,
        should_count_psm: bool = True,
        n_jobs: int = 1,
        feature_key=None,
    ):
        """
        Create a peptide-level aggregator.

        `should_count_psm` is False when the input rows are not PSMs (a wide `precursor` modality has
        one row per precursor, whatever the number of runs identifying it).
        """
        aggregator = cls(
            identification_df,
            quantification_df,
            agg_method,
            score_method,
            n_jobs=n_jobs,
        )
        aggregator._feature_key = feature_key
        aggregator._rolls_up_feature_blocks = True
        aggregator._col_to_groupby = peptide_col
        aggregator._protein_col = protein_col
        aggregator._id_agg_dict = {
            aggregator._col_to_groupby: (aggregator._col_to_groupby, "first"),
            aggregator._protein_col: (aggregator._protein_col, "first"),
            "engine_protein_group": ("engine_protein_group", "first"),
            "stripped_peptide": ("stripped_peptide", "first"),
            "count_psm": ("peptide", "count"),
            "pep": ("pep", Scorer.func(score_method)),
            DECOY_COLUMN: (DECOY_COLUMN, "first"),
            CONTAMINANT_COLUMN: (CONTAMINANT_COLUMN, "max"),
        }
        if not should_count_psm:
            del aggregator._id_agg_dict["count_psm"]

        return aggregator

    @classmethod
    def protein(
        cls,
        identification_df,
        quantification_df,
        agg_method,
        score_method,
        protein_col,
        n_jobs: int = 1,
    ):
        """
        Create a protein-level aggregator.
        """
        aggregator = cls(identification_df, quantification_df, agg_method, score_method, n_jobs=n_jobs)
        aggregator._col_to_groupby = protein_col
        aggregator._id_agg_dict = {
            # "total_psm": "sum",
            "count_psm": ("count_psm", "sum"),
            "count_stripped_peptide": ("stripped_peptide", "nunique"),
            "pep": ("pep", Scorer.func(score_method)),
            DECOY_COLUMN: (DECOY_COLUMN, "first"),
            # Constant within a group: a group's peptides are all unique to it or all shared.
            "peptide_type": ("peptide_type", "first"),
        }
        aggregator._contaminant_from_name = "protein"

        return aggregator

    @classmethod
    def ptm_site(
        cls,
        identification_df,
        quantification_df,
        agg_method,
        n_jobs: int = 1,
    ):
        """
        Create a PTM site-level aggregator.
        """
        aggregator = cls(identification_df, quantification_df, agg_method, None, n_jobs=n_jobs)
        aggregator._col_to_groupby = "protein_site"
        aggregator._id_agg_dict = {
            "count_psm": ("count_psm", "sum"),
            "peptide": ("peptide", lambda x: ";".join(sorted(x.unique()))),
            "count_peptide": ("peptide", "nunique"),
            "count_stripped_peptide": ("stripped_peptide", "nunique"),
            "modified_protein": ("modified_protein", "first"),
            "count_site": ("count_site", "first"),
        }
        aggregator._contaminant_from_name = "site"

        return aggregator

    def aggregate_identification(self) -> pd.DataFrame:
        aggregated = self._aggregate_available_columns(self._id_df, self._id_agg_dict)
        if self._contaminant_from_name is not None and CONTAMINANT_COLUMN in self._id_df.columns:
            site = self._contaminant_from_name == "site"
            flags = [int(_names_a_contaminant(str(name), site=site)) for name in aggregated.index]
            position = aggregated.columns.get_loc(DECOY_COLUMN) + 1 if DECOY_COLUMN in aggregated.columns else len(aggregated.columns)
            aggregated.insert(position, CONTAMINANT_COLUMN, flags)
        return aggregated

    def _aggregate_available_columns(self, table: pd.DataFrame, agg_dict: dict) -> pd.DataFrame:
        """Aggregate ``table`` per group, skipping the optional source columns it does not carry."""
        available_agg_dict = {
            output_column: (source_column, agg_function)
            for output_column, (source_column, agg_function) in agg_dict.items()
            if source_column in table.columns or source_column not in OPTIONAL_IDENTIFICATION_SOURCE_COLUMNS
        }
        grouped_table = table.groupby(self._col_to_groupby, observed=True)
        if available_agg_dict:
            aggregated_table = grouped_table.agg(**available_agg_dict)
        else:
            # pandas refuses an aggregation without columns; the groups themselves are still the result.
            aggregated_table = pd.DataFrame(index=grouped_table.size().index)

        return aggregated_table.rename_axis(index=None)

    def aggregate_quantification(self) -> pd.DataFrame | None:
        """Aggregate the quantification per group, or return ``None`` when there is none.

        A group with no observed value in a sample is ``NaN`` for every method, ``sum`` included:
        a sum over no observation is a missing value, not an intensity of 0.
        """
        if self._quant_df is None:
            return None
        if self._agg_method in MATRIX_ROLLUP_FUNCTIONS and self._rolls_up_feature_blocks:
            return self._aggregate_quantification_by_feature_blocks()
        if isinstance(self._quant_df, SparseQuant):
            return self._aggregate_quantification_sparse()

        # The PTM path carries its grouping column inside the quantification frame (it is what aligns
        # quant rows to the exploded site rows), so exclude it explicitly. The column-wise ``.agg``
        # branch drops the groupby key on its own, but a matrix rollup would try to average a string.
        sample_columns = [column for column in self._quant_df.columns if column != self._col_to_groupby]
        agg_quant_df: pd.DataFrame = self._quant_df.copy()
        agg_quant_df[self._col_to_groupby] = self._id_df[self._col_to_groupby]
        grouped_quant = agg_quant_df.groupby(self._col_to_groupby, observed=True)

        # Matrix rollups operate on each group's full feature-by-sample submatrix, so they cannot
        # be expressed as a column-wise pandas aggregation and are applied per group instead.
        if self._agg_method in MATRIX_ROLLUP_FUNCTIONS:
            groups, estimates = apply_matrix_rollup(
                self._quant_df[sample_columns].to_numpy(dtype=float),
                self._id_df[self._col_to_groupby].to_numpy(),
                self._agg_method,
                n_jobs=self._n_jobs,
            )
            # The rollup returns the groups sorted by name; the aggregated identifications follow the
            # groupby order, which for a categorical key (a column read back from an h5mu file) is the
            # order of its categories.
            group_order = grouped_quant.size().index
            agg_quant_df = pd.DataFrame(estimates, index=groups, columns=sample_columns).reindex(group_order)
        elif self._agg_method == "sum":
            agg_quant_df = grouped_quant[sample_columns].sum(min_count=1)
        else:
            agg_quant_df = grouped_quant.agg(self._agg_method)

        agg_quant_df = agg_quant_df.rename_axis(index=None)

        return agg_quant_df

    def _aggregate_quantification_by_feature_blocks(self) -> pd.DataFrame:
        """Roll up peptides with a matrix rollup over features built for the purpose.

        With a ``feature_key`` (label-free PSMs: peptide and charge), the rows sharing a key are first
        reduced to one feature per sample by their median -- a precursor observed across runs, which
        is what the model compares. Without one, each row is a feature (TMT PSMs, observed in every
        channel of their plex; precursors of a wide modality). The features are then rolled up per
        peptide within each comparable block of samples (:func:`roll_up_feature_blocks`). The
        features exist only for this computation.
        """
        row_groups = self._id_df[self._col_to_groupby].to_numpy()
        if isinstance(self._quant_df, SparseQuant):
            sample_by_feature = self._quant_df.matrix
            sample_names = list(self._quant_df.sample_names)
        else:
            sample_names = [column for column in self._quant_df.columns if column != self._col_to_groupby]
            sample_by_feature = self._quant_df[sample_names].to_numpy(dtype=float).T

        if self._feature_key is not None:
            feature_keys = np.asarray(self._feature_key)
            keys, feature_by_sample = aggregate_features_by_group(sample_by_feature, feature_keys, "median")
            group_of_key = pd.Series(row_groups).groupby(feature_keys, sort=True).first()
            feature_groups = group_of_key.reindex(keys).to_numpy()
        else:
            feature_by_sample = sample_by_feature.T
            feature_groups = row_groups

        groups, estimates = roll_up_feature_blocks(feature_by_sample, feature_groups, self._agg_method, self._n_jobs)
        group_order = self._id_df.groupby(self._col_to_groupby, observed=True).size().index
        aggregated = pd.DataFrame(estimates, index=groups, columns=sample_names).reindex(group_order)
        return aggregated.rename_axis(index=None)

    def _aggregate_quantification_sparse(self) -> pd.DataFrame:
        """Aggregate a sparse block-diagonal quantification per group without densifying it.

        Reduces feature columns within each group (median/mean/sum) directly on the sparse
        matrix, one small group-block at a time. The group order matches
        :meth:`aggregate_identification` (same pandas ``groupby`` order) so the returned frame
        aligns positionally with the aggregated identifications downstream.
        """
        if self._agg_method not in ("median", "mean", "sum"):
            # The matrix rollups take their own path (_aggregate_quantification_by_feature_blocks).
            raise NotImplementedError(
                f"Sparse quantification supports agg_method in ('median', 'mean', 'sum'); "
                f"got {self._agg_method!r}."
            )
        feature_groups = self._id_df[self._col_to_groupby].to_numpy()
        group_order = self._id_df.groupby(self._col_to_groupby, observed=True).size().index.to_numpy()
        groups, aggregated = aggregate_features_by_group(
            self._quant_df.matrix,
            feature_groups,
            self._agg_method,
            group_order=group_order,
        )
        agg_quant_df = pd.DataFrame(aggregated, index=groups, columns=self._quant_df.sample_names)
        return agg_quant_df.rename_axis(index=None)


# Evidence counts a rollup writes besides the aggregated identifications. A row of the source counts
# as a quantification input where it has an observed value after the purity and top_n masks.
RUN_COLUMN: str = "filename"
CHARGE_COLUMN: str = "charge"
# Score layers that mark a cell of a wide `precursor` modality as an identification.
IDENTIFICATION_SCORE_LAYERS: tuple[str, ...] = ("q_value", "pep")


def observed_quantification(quantification_df: "pd.DataFrame | SparseQuant") -> sp.csr_matrix:
    """``(features, samples)`` 0/1 matrix of the cells holding an observed (non-``NaN``) value."""
    if isinstance(quantification_df, SparseQuant):
        stored = quantification_df.matrix.tocoo()
        observed_entry = ~np.isnan(stored.data)
        return sp.csr_matrix(
            (
                np.ones(int(observed_entry.sum()), dtype=np.int32),
                (stored.col[observed_entry], stored.row[observed_entry]),
            ),
            shape=(stored.shape[1], stored.shape[0]),
        )
    return sp.csr_matrix(quantification_df.notna().to_numpy(), dtype=np.int32)


def residual_size_by_group(
    quantification_df: pd.DataFrame, group_keys: pd.Series, aggregated_df: pd.DataFrame
) -> pd.Series:
    """How far a group's features depart from the group's rolled-up profile, one value per group.

    A feature's values minus the group's values leave the feature's own level and a residual; the
    level is taken as the feature's median difference, and the result is the median absolute
    residual over the group's features. It is in the units of the quantification (log2 for the
    usual input) and is defined the same way for every aggregation method. Features with a single
    value have a residual of 0 by construction and are left out. A group with nothing left to
    measure (one feature, or no feature observed with the group in two samples) gets 0, so the
    value is read together with the group's feature count.
    """
    groups = aggregated_df.index
    codes = groups.get_indexer(group_keys.reindex(quantification_df.index).to_numpy())
    has_group = codes >= 0
    features = quantification_df.to_numpy(dtype=float)[has_group]
    codes = codes[has_group]
    aggregated = aggregated_df.reindex(columns=quantification_df.columns).to_numpy(dtype=float)
    difference = features - aggregated[codes]
    observed = ~np.isnan(difference)
    informative = observed.sum(axis=1) >= 2
    difference, codes, observed = difference[informative], codes[informative], observed[informative]
    result = pd.Series(0.0, index=groups)
    if not len(difference):
        return result
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        residual = np.abs(difference - np.nanmedian(difference, axis=1, keepdims=True))
    cell_group = np.broadcast_to(codes[:, None], residual.shape)[observed]
    medians = pd.Series(residual[observed]).groupby(cell_group).median()
    result.iloc[medians.index.to_numpy()] = medians.to_numpy()
    return result


def count_observed_features_by_group(
    observed: sp.csr_matrix, group_keys: pd.Series, groups: pd.Index
) -> np.ndarray:
    """``(groups, samples)`` number of each group's features with an observed value in each sample."""
    codes = groups.get_indexer(group_keys.to_numpy())
    has_group = codes >= 0
    membership = sp.csr_matrix(
        (np.ones(int(has_group.sum()), dtype=np.int32), (codes[has_group], np.flatnonzero(has_group))),
        shape=(len(groups), observed.shape[0]),
    )
    return np.asarray((membership @ observed).todense(), dtype=np.int32)


def count_distinct_by_group(
    table: pd.DataFrame, group_column: str, value_column: str, groups: pd.Index
) -> pd.Series:
    """Distinct values of ``value_column`` per group, missing values included as one; 0 for an absent group."""
    counts = table.groupby(group_column, observed=True)[value_column].nunique(dropna=False)
    return counts.reindex(groups, fill_value=0).astype(np.int64)


def identified_runs(adata: ad.AnnData, is_wide: bool) -> pd.DataFrame | None:
    """``peptide``/``run`` pairs of a source modality's identifications, or ``None`` without run information.

    A long modality (``psm``) names the run of each row in ``filename``; its observations are samples,
    which are TMT channels rather than runs, so without ``filename`` there is no run information. A
    wide ``precursor`` modality has the runs as observations; a cell is an identification where
    ``.X`` or a score layer holds a value.
    """
    if not is_wide:
        if RUN_COLUMN not in adata.var.columns:
            return None
        return pd.DataFrame(
            {"peptide": adata.var["peptide"].to_numpy(), "run": adata.var[RUN_COLUMN].astype(str).to_numpy()}
        )
    identified = np.zeros(adata.shape, dtype=bool)
    sources = [adata.X] + [adata.layers[name] for name in IDENTIFICATION_SCORE_LAYERS if name in adata.layers]
    sources = [source for source in sources if source is not None]
    if not sources:
        return None
    for source in sources:
        if is_sparse(source):
            stored = sp.coo_matrix(source)
            observed_entry = ~np.isnan(stored.data)
            identified[stored.row[observed_entry], stored.col[observed_entry]] = True
        else:
            identified |= ~np.isnan(np.asarray(source, dtype=float))
    run_positions, feature_positions = np.nonzero(identified)
    return pd.DataFrame(
        {
            "peptide": adata.var["peptide"].to_numpy()[feature_positions],
            "run": adata.obs_names.to_numpy()[run_positions],
        }
    )


class SummarisationPrep:
    """
    Preparation steps for summarization.

    Attributes:
        mdata (MuData): MuData object containing feature-level data.
        filter_dict (dict): Dictionary specifying filtering criteria.
        rank_dict (dict): Dictionary specifying ranking criteria.
    """

    def __init__(self, adata: ad.AnnData, col_to_groupby: str) -> None:
        self.adata: ad.AnnData = adata.copy()
        self._col_to_groupby = col_to_groupby

        self._filter_dict: dict = {}  # {"column_name": (keep, value)} | {"purity": ("gt", 0.7)}
        self._rank_tuple: tuple = ()  # ("method", num_top) | ("max_intensity", 3)

    @property
    def filter_dict(self) -> dict:
        return self._filter_dict

    @filter_dict.setter
    def filter_dict(self, new_filter_dict: dict) -> None:
        logger.debug("Applying filter criteria: %s", new_filter_dict)
        self._filter_dict = new_filter_dict

    @property
    def rank_tuple(self) -> tuple:
        return self._rank_tuple

    @rank_tuple.setter
    def rank_tuple(self, new_rank_tuple: tuple) -> None:
        logger.debug(
            "Ranking features by '%s' to select top %s features.",
            new_rank_tuple[0],
            new_rank_tuple[1],
        )
        self._rank_tuple = new_rank_tuple

    def prepare_data_to_summarise(self) -> tuple[pd.DataFrame, "pd.DataFrame | SparseQuant | None"]:
        identification_df: pd.DataFrame = self.adata.var.copy()
        if self.adata.X is None:
            # Identifications only (e.g., a PSM table without quantities): nothing to aggregate.
            quantification_df = None
        elif is_sparse(self.adata.X):
            # Keep the block-diagonal quantification sparse; the aggregator reduces it per group
            # without materialising the full (samples x features) matrix. Values are aligned to
            # var order (== identification_df order) so no dense pivot is needed here.
            quantification_df = SparseQuant(
                matrix=self.adata.X.tocsc(),
                sample_names=list(self.adata.obs_names),
            )
        else:
            quantification_df = self.adata.to_df().transpose().copy()

        return identification_df, quantification_df

    def _make_filter_mask(self, id_df: pd.DataFrame):
        filter_indices = pd.Series(False, index=id_df.index)

        for column, (keep, value) in self._filter_dict.items():
            column_mask = _mask_boolean_filter(values_to_mask=id_df[column], keep=keep, value=value)
            filter_indices = filter_indices | column_mask

        return filter_indices

    def _make_rank_mask(self, identification_df: pd.DataFrame, quantification_df, col_to_groupby: str) -> pd.Series:
        """Mask of the features among the ``top_n`` of their group, scored on ``quantification_df``."""
        rank_method, top_n = self.rank_tuple
        scores = feature_rank_scores(quantification_df, rank_method, exclude_columns=[col_to_groupby])
        ranks = rank_within_groups(identification_df, scores, col_to_groupby)
        return pd.Series(ranks <= top_n, index=identification_df.index)

    def _mask_quantification(self, quant_df, mask_indices: pd.Series):
        if isinstance(quant_df, SparseQuant):
            # Drop stored entries in the masked-out feature columns so those features become
            # all-absent (contribute nothing to the group aggregation) -- no densification. The mask
            # is over features, whose order (id_df.index == var == matrix columns) matches the CSC.
            keep = np.asarray(mask_indices, dtype=bool)
            coo = quant_df.matrix.tocoo()
            keep_entry = keep[coo.col]
            masked = sp.coo_matrix(
                (coo.data[keep_entry], (coo.row[keep_entry], coo.col[keep_entry])),
                shape=quant_df.matrix.shape,
                dtype=quant_df.matrix.dtype,
            ).tocsc()
            return SparseQuant(matrix=masked, sample_names=quant_df.sample_names)

        mask_with_nan_quant = quant_df.copy()
        mask_with_nan_quant.loc[~mask_indices, :] = np.nan

        return mask_with_nan_quant

    def prep(self):
        identification_df, quantification_df = self.prepare_data_to_summarise()
        if quantification_df is None:
            if self.rank_tuple:
                raise ValueError(
                    "top_n ranks features by their intensity, but the modality has no quantification (.X is None)."
                )
            # The filters only mask quantification values, so there is nothing for them to do.
            return identification_df, None

        # A sparse block-diagonal quantification stays sparse throughout: the filter drops stored
        # entries and the rank is scored from the stored values, so it is never densified here.
        if self._filter_dict:
            filter_mask = self._make_filter_mask(identification_df)
            quantification_df = self._mask_quantification(quantification_df, filter_mask)

        # Ranked after the filter, so a feature the filter masked cannot take a top_n place.
        if self.rank_tuple:
            rank_mask = self._make_rank_mask(identification_df, quantification_df, self._col_to_groupby)
            quantification_df = self._mask_quantification(quantification_df, rank_mask)

        return identification_df, quantification_df


def normalise_target_modifications(modification: str | Sequence[str]) -> tuple[str, ...]:
    """Validate [`to_ptm`][msmu.pp.to_ptm]'s ``modification`` argument and return it as a tuple of tags.

    Each entry must be a tag exactly as the search engine writes it (``[+79.9663]``, ``(UniMod:21)``)
    or a tag qualified by its residue (``S[167]``). Matching is by equality with a parsed tag, not by
    substring, so anything that does not look like a tag can never match and is rejected here.
    """
    modifications = (modification,) if isinstance(modification, str) else tuple(modification)
    if not modifications:
        raise ValueError("modification must name at least one modification tag.")

    for target_modification in modifications:
        tag_text = _get_modification_tag_text(target_modification) if isinstance(target_modification, str) else ""
        if tag_text[:1] not in MODIFICATION_TAG_CLOSER_BY_OPENER:
            raise ValueError(
                f"Invalid modification {target_modification!r}. Pass the tag exactly as it appears in the "
                "peptide string, brackets included -- e.g. '[+79.9663]' (Sage), '(UniMod:21)' (DIA-NN) -- "
                "or qualify it with its residue, e.g. 'S[167]' (FragPipe)."
            )

    return modifications


def _get_modification_tag_text(modification: str) -> str:
    """The tag part of a target modification: ``S[167]`` -> ``[167]``; a bare tag is returned as is."""
    return modification[1:] if is_residue_qualified_modification(modification) else modification


class PtmSummarisationPrep(SummarisationPrep):
    """
    Preparation steps for PTM site summarization.
        1. Keep the peptidoforms carrying a target modification, labeled with the peptide positions
           of the residues that carry it
        2. Explode data to one row per peptide site
        3. Explode data to the peptide's own accessions for labeling protein site
        4. Label protein site to each single protein
        5. Group by modified peptide and its peptide site
        6. Merge data with peptide value indexed by peptide
    """

    def __init__(
        self,
        adata: ad.AnnData,
        modification: str | Sequence[str],
        fasta: pd.DataFrame,
        multisite: Multisite = "combination",
    ) -> None:
        if multisite not in _MULTISITE_OPTIONS:
            raise ValueError(f"Unknown multisite option '{multisite}'. Choose from {_MULTISITE_OPTIONS}.")
        self._multisite: Multisite = multisite
        self._target_modifications: tuple[str, ...] = normalise_target_modifications(modification)
        self._fasta_dict: dict = fasta["Sequence"].to_dict()
        self._col_to_groupby = "ptm_site"

        super().__init__(adata, self._col_to_groupby)

    def prep(self):
        identification_df, quantification_df = self.prepare_data_to_summarise()
        if quantification_df is None and self.rank_tuple:
            raise ValueError(
                "top_n ranks features by their intensity, but the modality has no quantification (.X is None)."
            )
        # PTM sites are aggregated from the peptide modality, which is dense (peptides span samples,
        # so it is not block-diagonal). Densify defensively if a sparse .X is ever passed -- the
        # pd.merge below cannot operate on a SparseQuant.
        if isinstance(quantification_df, SparseQuant):
            quantification_df = pd.DataFrame(
                dense_block(quantification_df.matrix).T,
                index=self.adata.var_names,
                columns=quantification_df.sample_names,
            )
        identification_df["peptide"] = identification_df.index
        _require_columns(
            identification_df,
            columns=["proteins", "stripped_peptide"],
            context="peptide.var (PTM site localisation)",
        )
        modi_df = self._extract_modi_peptide_df(data=identification_df)

        labelled_ptm_df = self.label_ptm_site(
            data=modi_df,
        )

        if quantification_df is None:
            return labelled_ptm_df, None

        quantification_df = pd.merge(
            labelled_ptm_df[["peptide", "protein_site"]],
            quantification_df,
            how="left",
            left_on="peptide",
            right_index=True,
        ).drop(columns="peptide")
        quantification_df.index = labelled_ptm_df.index

        # Rank the peptidoforms of each site, the rows the site is summarised from.
        if self.rank_tuple:
            rank_mask = self._make_rank_mask(labelled_ptm_df, quantification_df, "protein_site")
            quantification_df = self._mask_quantification(quantification_df, rank_mask)

        return labelled_ptm_df, quantification_df

    def _extract_modi_peptide_df(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Keep the peptidoforms carrying a target modification, labeled with where it sits.

        ``peptide_site`` lists every residue carrying a target modification as ``<residue><1-based
        position>`` (e.g., ``S7``), counted over residues only, so the letters inside a tag such as
        ``(UniMod:35)`` never shift it. Each parse is checked against the engine's own
        ``stripped_peptide``; a disagreement means msmu misread the notation, and every site in that
        peptide would be misplaced, so it raises instead.
        """
        peptide_strings = data["peptide"].astype(str)
        # A cheap substring pre-filter, so only plausible peptidoforms are parsed -- and a notation
        # msmu cannot read fails only if it actually carries the modification being summarised.
        has_target_tag_text = pd.Series(False, index=data.index)
        for target_modification in self._target_modifications:
            has_target_tag_text |= peptide_strings.str.contains(
                _get_modification_tag_text(target_modification), regex=False
            )
        candidate_df: pd.DataFrame = data.loc[has_target_tag_text].copy()

        peptide_sites: list[list[str]] = []
        misread_peptide_descriptions: list[str] = []
        for peptide, stripped_peptide in zip(
            candidate_df["peptide"].astype(str), candidate_df["stripped_peptide"].astype(str)
        ):
            try:
                modified_residues = parse_modified_peptide(peptide)
            except ValueError as parse_error:
                misread_peptide_descriptions.append(str(parse_error))
                peptide_sites.append([])
                continue

            parsed_sequence = "".join(modified_residue.residue for modified_residue in modified_residues)
            if parsed_sequence != stripped_peptide:
                misread_peptide_descriptions.append(
                    f"{peptide!r} parsed as {parsed_sequence!r}, but stripped_peptide is {stripped_peptide!r}"
                )
                peptide_sites.append([])
                continue

            peptide_sites.append(
                [
                    f"{modified_residue.residue}{modified_residue.position_in_peptide}"
                    for modified_residue in modified_residues
                    if any(
                        residue_carries_modification(modified_residue, target_modification)
                        for target_modification in self._target_modifications
                    )
                ]
            )

        if misread_peptide_descriptions:
            raise ValueError(
                f"Could not read the modification notation of {len(misread_peptide_descriptions)} "
                f"peptidoform(s), so their site positions would be wrong. First "
                f"{min(len(misread_peptide_descriptions), MAX_REPORTED_MISREAD_PEPTIDES)}:\n  "
                + "\n  ".join(misread_peptide_descriptions[:MAX_REPORTED_MISREAD_PEPTIDES])
            )

        candidate_df["peptide_site"] = pd.Series(peptide_sites, index=candidate_df.index, dtype=object)
        has_target_site = np.array([len(sites) > 0 for sites in peptide_sites], dtype=bool)
        extracted_df = candidate_df.loc[has_target_site].copy()
        if extracted_df.empty:
            raise ValueError(self._describe_missing_target_modification(peptide_strings))

        logger.debug("Extracted modified peptides: %d / %d", len(extracted_df), len(data))

        return extracted_df

    def _describe_missing_target_modification(self, peptide_strings: pd.Series) -> str:
        """Explain a modification that matched nothing, listing the tags the data does contain."""
        peptidoform_count_by_tag: Counter[str] = Counter()
        for peptide in peptide_strings.unique():
            try:
                modified_residues = parse_modified_peptide(peptide)
            except ValueError:
                continue
            peptidoform_count_by_tag.update(
                {tag for modified_residue in modified_residues for tag in modified_residue.tags}
            )

        present_tags = ", ".join(
            f"{tag!r} x{count}" for tag, count in peptidoform_count_by_tag.most_common(MAX_REPORTED_PRESENT_TAGS)
        )
        return (
            f"No peptidoform carries the modification {list(self._target_modifications)}. Tags are matched "
            f"exactly, brackets and case included. Tags present (peptidoform counts): "
            f"{present_tags or 'none'}. A tag may also be qualified by its residue, e.g. 'S[167]'."
        )

    def label_ptm_site(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Label PTM site to each single protein and get data arranged by peptide - peptide site

        Site identity is derived from the peptide's own ``proteins`` accessions rather than from an
        inferred ``protein_group``. Localization needs only an accession, a sequence, and the FASTA;
        protein grouping is a judgment made from one dataset's peptide evidence, so folding it into
        the site name would make the same PTM data yield different site ids depending on which global
        dataset it was processed alongside. Keeping accessions flat makes the site id a function of
        (peptide, FASTA) alone. Resolving an accession to a quantifiable protein group is the
        denominator step's job, not this one's.

        Parameters:
            data (pd.DataFrame): Peptide data from msmu mudata['peptide'], already reduced to the
                target peptidoforms and labeled with ``peptide_site`` by ``_extract_modi_peptide_df``

        Returns:
            ptm_data (pd.DataFrame): PTM data arranged by peptide - peptide site
        """
        ptm_info: pd.DataFrame = data.copy()

        if self._multisite == "combination":
            # The peptidoform is assigned to the set of sites it carries, as one unit: a multiply
            # modified peptide's change cannot be attributed to one of its sites, the way a shared
            # peptide's cannot be attributed to one protein. Joining the sites here makes the explode
            # below a no-op, so each peptidoform reaches exactly one feature.
            ptm_info["count_site"] = ptm_info["peptide_site"].map(len)
            ptm_info["peptide_site"] = ptm_info["peptide_site"].map(SITE_COMBINATION_SEPARATOR.join)
        else:
            ptm_info["count_site"] = 1

        # explode data to single protein for label protein site
        ptm_info = self._explode_mod_site(ptm_info)
        ptm_info = self._explode_proteins(ptm_info)

        # label protein site to each single protein
        ptm_info["protein_site"] = ptm_info.apply(
            lambda x: self._label_protein_site(
                protein=x._prots,
                peptide=x.stripped_peptide,
                pep_site=x.peptide_site,
                fasta_dict=self._fasta_dict,
            ),
            axis=1,
        )
        self._report_unlocalisable_matches(ptm_info)
        ptm_info = ptm_info.loc[ptm_info["protein_site"].str.len() > 0].copy()
        # The accession itself, not protein_site cut at its first "|": accessions such as GENCODE ids
        # contain "|", and this column is what adjust_ptm_by_protein resolves denominators from.
        ptm_info["modified_protein"] = ptm_info["_prots"]

        # group by modified peptide and its peptide site
        ptm_info = self._implode_peptide_peptide_site(ptm_info)

        return ptm_info

    def _report_unlocalisable_matches(self, labelled_ptm_info: pd.DataFrame) -> None:
        """Report the peptide-accession matches the attached FASTA cannot reproduce.

        The search engine found each peptide in that accession's sequence, so an accession the
        attached FASTA does not hold -- or a sequence of it that does not contain the peptide --
        means the attached FASTA is not the one the search used. Such matches are dropped, which
        silently costs sites and can also turn a site that should be ``shared_groups`` into an
        adjusted one, so they are counted here rather than passed over.

        Contaminant accessions are reported separately: search engines add contaminant entries of
        their own, so a user's FASTA routinely lacks them and that alone is not a mismatch.
        """
        is_unlocalised = labelled_ptm_info["protein_site"].str.len() == 0
        absent_accessions: set[str] = set()
        absent_contaminants: set[str] = set()
        sequence_mismatches: set[str] = set()
        unreproducible_match_count = 0
        for accession, stripped_peptide in zip(
            labelled_ptm_info.loc[is_unlocalised, "_prots"].astype(str),
            labelled_ptm_info.loc[is_unlocalised, "stripped_peptide"].astype(str),
        ):
            if self._get_uniprot(accession) in self._fasta_dict:
                sequence_mismatches.add(f"{stripped_peptide} in {accession}")
            elif CANONICAL_CONTAMINANT_PREFIX in accession:
                absent_contaminants.add(accession)
                continue
            else:
                absent_accessions.add(accession)
            unreproducible_match_count += 1

        if absent_contaminants:
            logger.info(
                "%d contaminant accessions are not in the attached FASTA (%s). Search engines add "
                "their own contaminant entries, so this is expected unless the same contaminants "
                "were part of the search database.",
                len(absent_contaminants),
                _format_examples(absent_contaminants),
            )

        if not absent_accessions and not sequence_mismatches:
            return

        reasons = []
        if absent_accessions:
            reasons.append(
                f"{len(absent_accessions)} accessions are absent from it ({_format_examples(absent_accessions)})"
            )
        if sequence_mismatches:
            reasons.append(
                f"{len(sequence_mismatches)} peptides are not in the attached sequence of their "
                f"accession ({_format_examples(sequence_mismatches)})"
            )

        has_any_site = labelled_ptm_info.groupby("peptide", observed=True)["protein_site"].apply(
            lambda protein_sites: bool((protein_sites.str.len() > 0).any())
        )
        logger.warning(
            "The attached FASTA cannot reproduce %d of the search engine's peptide-protein matches: %s. "
            "%d of %d modified peptidoforms produced no site at all. Attach the FASTA the search used -- "
            "sites are otherwise lost, and a site whose accessions no longer span two protein groups can "
            "be adjusted as if it were unambiguous.",
            unreproducible_match_count,
            "; ".join(reasons),
            int((~has_any_site).sum()),
            len(has_any_site),
        )

    def _label_protein_site(self, protein: str, peptide: str, pep_site: str, fasta_dict: dict) -> str:
        # One peptide site ("S5") or a site combination ("S5_S8"); each is shifted by the peptide's offset.
        peptide_sites: list[tuple[str, int]] = [
            (site[0], int(site[1:])) for site in pep_site.split(SITE_COMBINATION_SEPARATOR)
        ]
        prot_site: str = ""

        res: list = list()
        prot_split = self._get_uniprot(protein)

        if prot_split in fasta_dict.keys():
            refseq: str = fasta_dict[prot_split]
            for match in re.finditer(peptide, refseq):
                protein_sites = SITE_COMBINATION_SEPARATOR.join(
                    f"{residue}{position + match.span()[0]}" for residue, position in peptide_sites
                )
                res.append(f"{prot_split}|{protein_sites}")
            prot_site = "/".join(res)

        return prot_site

    def _explode_mod_site(self, pep_labed_data: pd.DataFrame) -> pd.DataFrame:
        pep_labed_data = pep_labed_data.explode("peptide_site", ignore_index=True)

        return pep_labed_data

    def _explode_proteins(self, pep_labed_data: pd.DataFrame) -> pd.DataFrame:
        """Explode the peptide's accession list to one row per accession, in canonical order.

        The accessions are sorted so the imploded ``protein_site`` is the same string whichever order
        the search engine happened to list them in -- otherwise two peptidoforms covering one site
        could disagree on the site name and split into two features.
        """
        accessions = split_delimited_strings(pep_labed_data["proteins"], ";")
        pep_labed_data["_prots"] = accessions.apply(lambda parts: sorted(parts) if isinstance(parts, list) else parts)
        exploded_data = pep_labed_data.explode("_prots", ignore_index=True)

        return exploded_data

    def _implode_peptide_peptide_site(self, data) -> pd.DataFrame:
        site_agg_dict = {
            "protein_site": ";".join,
            "modified_protein": ";".join,
            "stripped_peptide": "first",
            # "first", not "sum": the accession explode duplicated this peptidoform's row, so
            # summing here would multiply its PSM count by the number of accessions it maps to.
            "count_psm": "first",
            "count_site": "first",
        }
        if CONTAMINANT_COLUMN in data.columns:
            site_agg_dict[CONTAMINANT_COLUMN] = "first"
        if "count_psm" not in data.columns:
            del site_agg_dict["count_psm"]
        data = data.groupby(["peptide", "peptide_site"], as_index=False, observed=True).agg(site_agg_dict)

        return data

    def _get_uniprot(self, protein: str) -> str:
        return protein
