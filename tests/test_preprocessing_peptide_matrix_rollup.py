"""Matrix rollups (median_polish, directlfq) in `to_peptide`.

The features the model compares are built inside the call: a label-free PSM is seen in one run, so
the PSMs of a peptide and charge state are first combined into one precursor across runs; a TMT PSM
already spans its plex's channels, so each PSM is a feature and the rollup runs within each plex.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from mudata import MuData

import msmu as mm
from msmu._preprocessing._summarisation import MATRIX_ROLLUP_FUNCTIONS, roll_up_feature_blocks

MATRIX_METHODS = list(MATRIX_ROLLUP_FUNCTIONS)


def _sparse(values: np.ndarray) -> sp.csr_matrix:
    """(samples, features) with NaN as unobserved; stored cells are exactly the observed ones."""
    rows, cols = np.nonzero(np.isfinite(values))
    return sp.csr_matrix((values[rows, cols], (rows, cols)), shape=values.shape)


def _centered(profile: np.ndarray) -> np.ndarray:
    return profile - np.nanmean(profile)


def _label_free_psm_mdata() -> MuData:
    """Peptide P in four runs as charge 2 (every run) and charge 3 (runs 3 and 4, 3 log2 brighter).

    Each PSM is observed in one run, as `mm.read` gives DIA-NN or DDA PSMs. Peptide Q is a second
    peptide so the runs are linked by more than one group.
    """
    profile = np.array([10.0, 11.0, 12.0, 13.0])
    psms = [("P", 2, run, profile[run]) for run in range(4)]
    psms += [("P", 3, run, profile[run] + 3.0) for run in (2, 3)]
    psms += [("Q", 2, run, 20.0 + 0.5 * run) for run in range(4)]

    values = np.full((4, len(psms)), np.nan)
    for column, (_, _, run, value) in enumerate(psms):
        values[run, column] = value
    var = pd.DataFrame(
        {
            "peptide": [peptide for peptide, *_ in psms],
            "stripped_peptide": [peptide for peptide, *_ in psms],
            "proteins": ["A" if peptide == "P" else "B" for peptide, *_ in psms],
            "charge": pd.array([charge for _, charge, *_ in psms], dtype="Int64"),
            "pep": np.linspace(0.001, 0.01, len(psms)),
        },
        index=[f"psm{i}" for i in range(len(psms))],
    )
    adata = AnnData(X=_sparse(values), obs=pd.DataFrame(index=[f"run{i}" for i in range(4)]), var=var)
    adata.uns.update({"level": "psm", "label": "label_free", "acquisition": "dia"})
    return MuData({"psm": adata})


@pytest.mark.parametrize("method", MATRIX_METHODS)
def test_label_free_rollup_removes_the_charge_state_offset(method):
    mdata = _label_free_psm_mdata()

    peptide = mm.pp.to_peptide(mdata, agg_method=method, calculate_q=False)["peptide"]
    by_median = mm.pp.to_peptide(mdata, agg_method="median", calculate_q=False)["peptide"]

    profile = np.asarray(peptide[:, "P"].X, dtype=float).ravel()
    np.testing.assert_allclose(_centered(profile), _centered(np.array([10.0, 11.0, 12.0, 13.0])), atol=1e-6)
    # The PSM median jumps where the brighter charge state appears; the rollup does not.
    median_profile = np.asarray(by_median[:, "P"].X, dtype=float).ravel()
    assert not np.allclose(_centered(median_profile), _centered(profile))


def _two_plex_tmt_mdata() -> MuData:
    """Peptide P in two plexes of three channels; plex 1 has two PSMs (one 2 log2 brighter)."""
    values = np.full((6, 4), np.nan)
    values[:3, 0] = [10.0, 11.0, 12.0]  # P, plex 1
    values[:3, 1] = [12.0, 13.0, 14.0]  # P, plex 1, brighter PSM
    values[3:, 2] = [5.0, 7.0, 6.0]  # P, plex 2
    values[3:, 3] = [8.0, 8.0, 8.0]  # Q, plex 2
    var = pd.DataFrame(
        {
            "peptide": ["P", "P", "P", "Q"],
            "stripped_peptide": ["P", "P", "P", "Q"],
            "proteins": ["A", "A", "A", "B"],
            "charge": pd.array([2, 3, 2, 2], dtype="Int64"),
            "pep": [0.001, 0.002, 0.003, 0.004],
        },
        index=[f"psm{i}" for i in range(4)],
    )
    adata = AnnData(X=_sparse(values), obs=pd.DataFrame(index=[f"ch{i}" for i in range(6)]), var=var)
    adata.uns.update({"level": "psm", "label": "tmt", "acquisition": "dda"})
    return MuData({"psm": adata})


@pytest.mark.parametrize("method", MATRIX_METHODS)
def test_tmt_rollup_runs_within_each_plex(method):
    peptide = mm.pp.to_peptide(_two_plex_tmt_mdata(), agg_method=method, calculate_q=False)["peptide"]

    profile = np.asarray(peptide[:, "P"].X, dtype=float).ravel()
    assert np.isfinite(profile).all()  # neither plex is dropped as incomparable to the other
    np.testing.assert_allclose(_centered(profile[:3]), [-1.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(_centered(profile[3:]), [-1.0, 1.0, 0.0], atol=1e-6)
    q_profile = np.asarray(peptide[:, "Q"].X, dtype=float).ravel()
    assert np.isnan(q_profile[:3]).all()


@pytest.mark.parametrize("method", MATRIX_METHODS)
def test_wide_precursors_are_the_features(wide_precursor_mdata, method):
    mdata = wide_precursor_mdata
    mdata["precursor"].X = np.log2(mdata["precursor"].X)

    peptide = mm.pp.to_peptide(mdata, agg_method=method, calculate_q=False)["peptide"]

    assert np.isfinite(np.asarray(peptide[:, "AAK"].X, dtype=float)).all()
    assert np.isnan(np.asarray(peptide[:, "DDK"].X, dtype=float).ravel()[0])


@pytest.mark.parametrize("method", MATRIX_METHODS)
def test_sparse_and_dense_inputs_and_n_jobs_give_the_same_estimates(method):
    rng = np.random.default_rng(3)
    values = rng.normal(20, 2, (30, 8))  # (features, samples)
    values[rng.random(values.shape) < 0.4] = np.nan
    values[:12, 4:] = np.nan  # features 0-11 only in samples 0-3
    values[12:, :4] = np.nan  # features 12-29 only in samples 4-7: two components
    groups = np.repeat(np.arange(6), 5)

    dense_groups, dense = roll_up_feature_blocks(values, groups, method)
    sparse_groups, sparse = roll_up_feature_blocks(_sparse(values.T).T.tocsr(), groups, method)
    _, parallel = roll_up_feature_blocks(values, groups, method, n_jobs=2)

    assert list(dense_groups) == list(sparse_groups)
    np.testing.assert_allclose(dense, sparse, equal_nan=True)
    np.testing.assert_allclose(dense, parallel, equal_nan=True)


@pytest.mark.parametrize(
    "values",
    [
        np.array([[20.0, np.nan, np.nan]]),
        np.array([[20.0, np.nan, np.nan], [22.0, np.nan, np.nan]]),
        np.array([[20.0, 21.0, np.nan]]),
    ],
)
@pytest.mark.parametrize("method", MATRIX_METHODS)
def test_each_group_gets_the_rollups_own_result(values, method):
    # No shortcut may change what median polish or DirectLFQ itself returns, e.g. directlfq's NaN
    # for a peptide seen in one sample.
    other_peptide = np.array([[18.0, 19.0, 20.0]])  # links the samples into one block
    matrix = np.vstack([values, other_peptide])

    _, estimates = roll_up_feature_blocks(matrix, ["P"] * len(values) + ["Q"], method)

    np.testing.assert_allclose(estimates[0], MATRIX_ROLLUP_FUNCTIONS[method](values), equal_nan=True)
