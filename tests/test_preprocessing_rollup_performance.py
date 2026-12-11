"""The faster rollup paths give the results of the straightforward ones.

top_n ranks a sparse PSM matrix from its stored values instead of densifying it, and the matrix
rollups split the groups with numpy (optionally over worker processes) instead of pandas ``apply``.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from mudata import MuData

import msmu as mm
from msmu._preprocessing._summarisation import (
    MATRIX_ROLLUP_FUNCTIONS,
    RANK_SCORE_REDUCERS,
    SparseQuant,
    apply_matrix_rollup,
    feature_rank_scores,
    rank_within_groups,
)


def _observed_only_sparse(values: np.ndarray) -> sp.csc_matrix:
    matrix = sp.csc_matrix(np.nan_to_num(values))
    matrix.eliminate_zeros()
    return matrix


@pytest.mark.parametrize("rank_method", list(RANK_SCORE_REDUCERS))
def test_sparse_rank_scores_equal_the_dense_nan_skipping_scores(rank_method):
    rng = np.random.default_rng(1)
    values = rng.uniform(1, 10, (6, 9))  # (samples, features)
    values[rng.random(values.shape) < 0.5] = np.nan
    values[:, 4] = np.nan  # a feature never observed

    sparse_scores = feature_rank_scores(SparseQuant(_observed_only_sparse(values), list("abcdef")), rank_method)
    dense_scores = feature_rank_scores(pd.DataFrame(values.T), rank_method)

    np.testing.assert_allclose(sparse_scores, dense_scores, equal_nan=True)
    assert np.isnan(sparse_scores[4])


def test_ties_go_to_the_lower_pep_and_unobserved_features_are_not_ranked():
    identification_df = pd.DataFrame(
        {"peptide": ["A", "A", "A", "B"], "PEP": [0.2, 0.1, 0.05, 0.1]}, index=["f0", "f1", "f2", "f3"]
    )
    scores = np.array([5.0, 5.0, np.nan, 1.0])

    ranks = rank_within_groups(identification_df, scores, "peptide")

    np.testing.assert_array_equal(ranks, [2.0, 1.0, np.nan, 1.0])


def _tmt_psm_mdata(values: np.ndarray, purity: list[float]) -> MuData:
    var = pd.DataFrame(
        {
            "peptide": ["P1"] * values.shape[1],
            "stripped_peptide": ["P1"] * values.shape[1],
            "proteins": ["A"] * values.shape[1],
            "PEP": np.linspace(0.01, 0.02, values.shape[1]),
            "purity": purity,
        },
        index=[f"f{i}" for i in range(values.shape[1])],
    )
    adata = AnnData(X=_observed_only_sparse(values), obs=pd.DataFrame(index=["c1", "c2"]), var=var)
    adata.uns["label"] = "tmt"
    return MuData({"psm": adata})


def test_top_n_ranks_only_the_psms_that_pass_the_purity_filter():
    # The most intense PSM is impure: it must not take the single top_n place and leave nothing.
    values = np.array([[100.0, 10.0, 1.0], [100.0, 12.0, 1.0]])
    mdata = _tmt_psm_mdata(values, purity=[0.1, 0.9, 0.9])

    peptide = mm.pp.to_peptide(mdata, top_n=1, purity_threshold=0.7, calculate_q=False)["peptide"]

    np.testing.assert_allclose(np.asarray(peptide.X).ravel(), [10.0, 12.0])


def test_to_ptm_top_n_ranks_the_peptidoforms_of_each_site():
    phospho = "[+79.97]"
    var = pd.DataFrame(
        {"stripped_peptide": ["SPGSPVLR", "SPGSPVLR"], "proteins": ["P1", "P1"], "count_psm": [1, 1]},
        index=[f"SPGS{phospho}PVLR", f"SPGS{phospho}PVLR[+15.99]"],
    )
    mdata = MuData(
        {"peptide": AnnData(X=np.array([[10.0, 30.0], [11.0, 31.0]]), obs=pd.DataFrame(index=["s1", "s2"]), var=var)}
    )
    mdata.uns["protein_info"] = pd.DataFrame({"Sequence": ["MAAASPGSPVLRKKQ"]}, index=["P1"])

    site = mm.pp.to_ptm(mdata, modi_name="phospho", modification=phospho, agg_method="median", top_n=1)["phospho_site"]

    np.testing.assert_allclose(np.asarray(site.X).ravel(), [30.0, 31.0])


@pytest.mark.parametrize("method", list(MATRIX_ROLLUP_FUNCTIONS))
def test_matrix_rollup_matches_a_per_group_loop_and_does_not_depend_on_n_jobs(method):
    rng = np.random.default_rng(2)
    values = rng.normal(20, 2, (30, 5))
    values[rng.random(values.shape) < 0.2] = np.nan
    group_keys = pd.Categorical(rng.choice(["g2", "g0", "g1", "g3"], size=30), categories=["g3", "g2", "g1", "g0"])

    groups, estimates = apply_matrix_rollup(values, group_keys, method)
    expected_groups = pd.Series(group_keys).groupby(group_keys, observed=True).size().index
    expected = np.vstack(
        [MATRIX_ROLLUP_FUNCTIONS[method](values[np.asarray(group_keys) == g]) for g in expected_groups]
    )

    assert list(groups) == list(expected_groups)
    np.testing.assert_allclose(estimates, expected, equal_nan=True)
    _, parallel_estimates = apply_matrix_rollup(values, group_keys, method, n_jobs=2)
    np.testing.assert_array_equal(parallel_estimates, estimates)
