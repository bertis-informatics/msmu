import numpy as np
import pandas as pd
import pytest

from msmu._preprocessing._summarisation import (
    Aggregator,
    FeatureRanker,
    Scorer,
    SummarisationPrep,
    _directlfq_rollup,
    _median_polish,
)


def test_feature_ranker_total_intensity():
    id_df = pd.DataFrame({"peptide": ["p1", "p2", "p3"]}, index=["f1", "f2", "f3"])
    quant_df = pd.DataFrame({"s1": [1.0, 5.0, 2.0], "s2": [1.0, 5.0, 0.5]}, index=id_df.index)
    ranked = FeatureRanker.total_intensity(id_df.copy(), quant_df, col_to_groupby="peptide")
    assert "rank_score" in ranked.columns
    assert ranked.loc["f2", "rank"] == 1.0


def test_scorer_best_pep_and_score():
    scorer = Scorer.best_pep([0.2, 0.05, 0.1])
    assert scorer.picked_pep == 0.05
    assert scorer.picked_score > 0


def test_scorer_func_invalid():
    with pytest.raises(ValueError, match="not recognized"):
        Scorer.func("nope")


def test_aggregator_peptide_quantification():
    id_df = pd.DataFrame(
        {
            "peptide": ["p1", "p1", "p2"],
            "proteins": ["A", "A", "B"],
            "stripped_peptide": ["p1", "p1", "p2"],
            "PEP": [0.1, 0.2, 0.3],
        },
        index=["f1", "f2", "f3"],
    )
    quant_df = pd.DataFrame({"s1": [1.0, 2.0, 3.0], "s2": [1.0, 2.0, 3.0]}, index=id_df.index)
    agg = Aggregator.peptide(
        identification_df=id_df,
        quantification_df=quant_df,
        agg_method="median",
        score_method="best_pep",
        protein_col="proteins",
        peptide_col="peptide",
    )
    ident = agg.aggregate_identification()
    quant = agg.aggregate_quantification()
    assert ident.loc["p1", "count_psm"] == 2
    assert quant.shape[0] == 2


def test_median_polish_additive_matrix_recovers_column_effects():
    # An exactly additive matrix: value = overall + row_effect + col_effect.
    overall = 5.0
    row_effects = np.array([0.0, 1.0, -2.0])
    col_effects = np.array([0.0, 3.0, -1.0, 2.0])
    matrix = overall + row_effects[:, None] + col_effects[None, :]

    estimates = _median_polish(matrix)

    # Per-sample estimate should equal overall + col_effect (row median is 0 here).
    expected = overall + col_effects
    np.testing.assert_allclose(estimates, expected, atol=1e-8)


def test_median_polish_is_robust_to_a_single_outlier_peptide():
    base = np.array(
        [
            [10.0, 11.0, 12.0],
            [10.0, 11.0, 12.0],
            [10.0, 11.0, 12.0],
        ]
    )
    with_outlier = base.copy()
    with_outlier[0, 0] = 100.0  # one wildly high peptide value

    estimates = _median_polish(with_outlier)

    # The outlier should not drag the sample-0 estimate away from the consensus.
    np.testing.assert_allclose(estimates, [10.0, 11.0, 12.0], atol=1e-8)


def test_median_polish_handles_missing_values():
    matrix = np.array(
        [
            [10.0, np.nan, 12.0],
            [10.0, 11.0, np.nan],
            [np.nan, np.nan, np.nan],  # sample 1 has no other observation -> stays NaN here
        ]
    )
    estimates = _median_polish(matrix)

    assert not np.isnan(estimates[0])
    assert not np.isnan(estimates[1])  # sample 1 still has one observed value (row 1)
    assert not np.isnan(estimates[2])


def test_median_polish_fully_missing_sample_is_nan():
    matrix = np.array(
        [
            [10.0, np.nan, 12.0],
            [11.0, np.nan, 13.0],
        ]
    )
    estimates = _median_polish(matrix)

    assert np.isnan(estimates[1])  # sample 1 has no observations at all
    assert not np.isnan(estimates[0])
    assert not np.isnan(estimates[2])


def test_median_polish_ignores_fully_missing_features():
    # Regression: all-NaN peptide rows (e.g. shared peptides masked out during the protein
    # rollup) must not drag the protein level toward zero. The estimate has to match the same
    # matrix with those empty rows removed and stay on the input's log2 scale, not collapse to ~0.
    signal = np.array([16.64, 16.73, 16.55, 16.55, 15.99, 16.53])
    empty = np.full_like(signal, np.nan)
    with_empty_rows = np.vstack([signal, empty, empty, empty])

    estimates = _median_polish(with_empty_rows)

    np.testing.assert_allclose(estimates, _median_polish(signal[None, :]), atol=1e-8)
    np.testing.assert_allclose(estimates, signal, atol=1e-8)
    assert np.nanmedian(estimates) > 5.0  # not collapsed toward zero


def test_median_polish_level_survives_majority_missing_features():
    # A few observed peptides among many all-NaN rows (a large protein group quantified by only
    # a handful of unique peptides). The recovered level must track the ~21 observations, not 0.
    observed = np.array(
        [
            [20.8, 20.9, 20.8, 20.8, 19.0, 20.8],
            [21.1, 21.3, 21.1, 21.0, 17.8, 21.1],
            [21.7, 21.7, 21.5, 21.7, 20.0, 21.4],
        ]
    )
    padded = np.full((50, observed.shape[1]), np.nan)
    padded[[10, 25, 40], :] = observed

    estimates = _median_polish(padded)

    np.testing.assert_allclose(estimates, _median_polish(observed), atol=1e-8)
    assert np.nanmin(estimates) > 15.0  # on the ~21 log2 scale, not collapsed toward zero


def test_median_polish_all_missing_matrix_is_all_nan():
    estimates = _median_polish(np.full((3, 4), np.nan))
    assert estimates.shape == (4,)
    assert np.all(np.isnan(estimates))


def test_median_polish_matches_r_medpolish_when_every_feature_is_shared():
    # R: medpolish(m, eps=1e-4, maxiter=10, na.rm=TRUE); overall + col. Every row is observed in at
    # least two samples and every sample is linked, so the comparability rules change nothing.
    complete = np.array([[20, 21, 22], [23, 25, 24], [19, 20, 22], [24, 22, 21]], dtype=float)
    np.testing.assert_allclose(_median_polish(complete), [20.5, 21.5, 22.0], atol=1e-10)

    with_gaps = np.array(
        [[20, 21, np.nan], [23, np.nan, 24], [np.nan, 20, 22], [24, 22, 21]],
        dtype=float,
    )
    np.testing.assert_allclose(_median_polish(with_gaps), [20.875, 21.375, 21.875], atol=1e-10)


def test_median_polish_features_seen_in_one_sample_do_not_vote_on_the_difference():
    # Regression (BID-330): a peptide observed in one sample has a zero residual by construction
    # and used to vote "no difference" in that sample's column median. With such peptides in the
    # majority, both samples collapsed onto the overall level and the protein read as unchanged.
    # The difference must come from the shared peptides alone, and the level must stay put.
    shared = [[22.0, 18.0]] * 3
    wt_only = [[22.0, np.nan]] * 5
    ko_only = [[np.nan, 18.0]]
    estimates = _median_polish(np.array(shared + wt_only + ko_only))

    np.testing.assert_allclose(estimates, [22.0, 18.0], atol=1e-8)


def test_median_polish_difference_is_the_median_shared_peptide_ratio():
    matrix = np.array(
        [
            [22.0, 20.0],  # the only shared peptide: difference 2
            [23.0, np.nan],
            [24.0, np.nan],
            [np.nan, 19.0],
            [np.nan, 21.0],
        ]
    )
    estimates = _median_polish(matrix)

    np.testing.assert_allclose(estimates[0] - estimates[1], 2.0, atol=1e-8)


def test_median_polish_two_samples_without_a_shared_feature_are_nan():
    matrix = np.array([[23.0, np.nan], [24.0, np.nan], [np.nan, 19.0], [np.nan, 21.0]])
    assert np.all(np.isnan(_median_polish(matrix)))


def test_median_polish_single_sample_protein_keeps_its_level():
    # Nothing to compare against, so every feature counts and the level is simply their median.
    matrix = np.array([[22.0, np.nan, np.nan], [21.0, np.nan, np.nan]])
    estimates = _median_polish(matrix)

    np.testing.assert_allclose(estimates[0], 21.5, atol=1e-8)
    assert np.all(np.isnan(estimates[1:]))


def test_median_polish_isolated_sample_is_nan_and_the_linked_samples_keep_their_estimates():
    # Sample 3 is observed through a feature nobody else sees; it is dropped on its own, and the
    # three linked samples are summarised exactly as if it had never been there.
    linked = np.array([[20.0, 21.0, 22.0], [21.0, 22.0, 23.0]])
    with_isolated = np.array(
        [
            [20.0, 21.0, 22.0, np.nan],
            [21.0, 22.0, 23.0, np.nan],
            [np.nan, np.nan, np.nan, 25.0],
        ]
    )
    estimates = _median_polish(with_isolated)

    np.testing.assert_allclose(estimates[:3], _median_polish(linked), atol=1e-8)
    assert np.isnan(estimates[3])


def test_median_polish_keeps_the_largest_linked_group():
    # Samples 0-2 are linked by two features and samples 3-4 by another; nothing links the two
    # groups, so only the larger one is placed on a scale, exactly as if polished on its own.
    larger = np.array([[20.0, 21.0, 22.0], [21.0, 22.0, 23.0]])
    split = np.array(
        [
            [20.0, 21.0, 22.0, np.nan, np.nan],
            [21.0, 22.0, 23.0, np.nan, np.nan],
            [np.nan, np.nan, np.nan, 24.0, 25.0],
        ]
    )
    estimates = _median_polish(split)

    np.testing.assert_allclose(estimates[:3], _median_polish(larger), atol=1e-8)
    assert np.all(np.isnan(estimates[3:]))
    # Sample order must not matter: with the smaller group first the answer is the same, reversed.
    np.testing.assert_allclose(_median_polish(split[:, ::-1]), estimates[::-1], atol=1e-8)


def test_median_polish_differences_equal_a_polish_of_the_shared_features():
    # Features seen in one sample set the level only. The between-sample differences must be those
    # of a polish of the shared features alone -- including where the iteration stops, which the
    # single-sample rows must not influence (their residual is just the last column median).
    with_singletons = np.array(
        [
            [20.6, 20.6, np.nan],
            [19.6, np.nan, np.nan],
            [np.nan, 22.3, 20.2],
            [17.9, np.nan, np.nan],
        ]
    )
    shared_only = with_singletons[[0, 2]]
    estimates = _median_polish(with_singletons)
    reference = _median_polish(shared_only)

    np.testing.assert_allclose(estimates - estimates[0], reference - reference[0], atol=1e-10)


def test_median_polish_groups_tied_for_largest_are_all_nan():
    # Samples 0-1 and 2-3 share no feature and are the same size: nothing singles out either
    # group, and returning one would fabricate the between-group comparison the matrix cannot
    # support.
    matrix = np.array(
        [
            [20.0, 21.0, np.nan, np.nan],
            [22.0, 23.0, np.nan, np.nan],
            [np.nan, np.nan, 24.0, 25.0],
        ]
    )
    assert np.all(np.isnan(_median_polish(matrix)))


def test_aggregator_quantification_median_polish():
    id_df = pd.DataFrame(
        {
            "peptide": ["p1", "p2", "p3"],
            "protein_group": ["A", "A", "B"],
            "stripped_peptide": ["p1", "p2", "p3"],
            "PEP": [0.1, 0.2, 0.3],
        },
        index=["f1", "f2", "f3"],
    )
    quant_df = pd.DataFrame(
        {"s1": [10.0, 12.0, 5.0], "s2": [11.0, 13.0, 6.0]},
        index=id_df.index,
    )
    agg = Aggregator.protein(
        identification_df=id_df,
        quantification_df=quant_df,
        agg_method="median_polish",
        score_method="best_pep",
        protein_col="protein_group",
    )
    quant = agg.aggregate_quantification()

    # Two protein groups, both samples present.
    assert sorted(quant.index) == ["A", "B"]
    assert list(quant.columns) == ["s1", "s2"]
    # Protein B has a single peptide, so its estimate is just that peptide's value.
    np.testing.assert_allclose(quant.loc["B", ["s1", "s2"]].to_numpy(dtype=float), [5.0, 6.0], atol=1e-8)


def test_directlfq_rollup_additive_matrix_recovers_column_effects():
    # DirectLFQ aligns feature traces then medians; on an exactly additive log2 matrix the
    # per-sample profile should recover the column effects up to a constant offset.
    row_effects = np.array([0.0, 1.0, 2.0, 3.0])
    col_effects = np.array([10.0, 11.0, 12.0])
    matrix = row_effects[:, None] + col_effects[None, :]

    estimates = _directlfq_rollup(matrix)

    # The absolute level is anchored by directlfq; only the between-sample shape is defined.
    centered = estimates - estimates[0]
    np.testing.assert_allclose(centered, col_effects - col_effects[0], atol=1e-8)


def test_directlfq_rollup_is_robust_to_a_single_outlier_peptide():
    base = np.array([0.0, 1.0, 2.0, 3.0])[:, None] + np.array([10.0, 11.0, 12.0])[None, :]
    with_outlier = base.copy()
    with_outlier[0, :] = with_outlier[0, :] + 8.0  # one wildly shifted peptide

    estimates = _directlfq_rollup(with_outlier)

    centered = estimates - estimates[0]
    np.testing.assert_allclose(centered, [0.0, 1.0, 2.0], atol=1e-8)


def test_directlfq_rollup_single_feature_returns_that_feature():
    estimates = _directlfq_rollup(np.array([[10.0, 11.0, 12.0]]))
    np.testing.assert_allclose(estimates, [10.0, 11.0, 12.0], atol=1e-8)


def test_directlfq_rollup_fully_missing_sample_is_nan():
    matrix = np.array(
        [
            [10.0, np.nan, 12.0],
            [11.0, np.nan, 13.0],
        ]
    )
    estimates = _directlfq_rollup(matrix)

    assert np.isnan(estimates[1])  # sample 1 has no observations at all
    assert not np.isnan(estimates[0])
    assert not np.isnan(estimates[2])


def test_directlfq_rollup_all_missing_matrix_is_all_nan():
    estimates = _directlfq_rollup(np.full((3, 3), np.nan))
    assert np.all(np.isnan(estimates))


def test_aggregator_quantification_directlfq():
    id_df = pd.DataFrame(
        {
            "peptide": ["p1", "p2", "p3"],
            "protein_group": ["A", "A", "B"],
            "stripped_peptide": ["p1", "p2", "p3"],
            "PEP": [0.1, 0.2, 0.3],
        },
        index=["f1", "f2", "f3"],
    )
    quant_df = pd.DataFrame(
        {"s1": [10.0, 12.0, 5.0], "s2": [11.0, 13.0, 6.0]},
        index=id_df.index,
    )
    agg = Aggregator.protein(
        identification_df=id_df,
        quantification_df=quant_df,
        agg_method="directlfq",
        score_method="best_pep",
        protein_col="protein_group",
    )
    quant = agg.aggregate_quantification()

    # Two protein groups, both samples present.
    assert sorted(quant.index) == ["A", "B"]
    assert list(quant.columns) == ["s1", "s2"]
    # Protein B has a single peptide, so its estimate is just that peptide's value.
    np.testing.assert_allclose(quant.loc["B", ["s1", "s2"]].to_numpy(dtype=float), [5.0, 6.0], atol=1e-8)


@pytest.mark.parametrize("rejected_method", ["median_polish", "directlfq"])
def test_to_peptide_rejects_matrix_rollups(mdata, rejected_method):
    from msmu._preprocessing._summarise import to_peptide

    with pytest.raises(ValueError, match="to_protein"):
        to_peptide(mdata, agg_method=rejected_method)


def test_summarisation_prep_filters_and_ranks(simple_adata):
    prep = SummarisationPrep(simple_adata, col_to_groupby="peptide")
    prep.filter_dict = {"score": ("lt", 0.5)}
    prep.rank_tuple = ("total_intensity", 1)
    _, quant = prep.prep()

    assert np.isnan(quant.loc["f2", "s1"])


def test_to_protein_uses_every_peptide_by_default():
    # A top-N cut ranks on a NaN-skipping median, which favours peptides seen in few samples --
    # exactly the ones that cannot compare samples under median polish -- so no cut is the default.
    import inspect

    import msmu as mm

    assert inspect.signature(mm.pp.to_protein).parameters["top_n"].default is None


def test_peptide_and_protein_summarisation_share_tied_pep_policy():
    import msmu as mm
    from anndata import AnnData
    from mudata import MuData

    # Five targets and one decoy, all tied at the same PEP.
    peptides = ["AA", "BB", "CC", "DD", "EE", "FF"]
    ident = pd.DataFrame({
        "peptide": peptides,
        "stripped_peptide": peptides,
        "proteins": ["P0", "P1", "P2", "P3", "P4", "decoy_P5"],
        "PEP": [0.1] * 6,
        "decoy": [0, 0, 0, 0, 0, 1],
    }, index=[f"psm_{i}" for i in range(6)])
    psm = AnnData(X=np.ones((1, 6)), obs=pd.DataFrame(index=["sample"]), var=ident)
    mdata = mm.pp.to_peptide(MuData({"psm": psm}))
    np.testing.assert_array_equal(mdata["peptide"].var["decoy"], [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(mdata["peptide"].var["q_value"], [0.4] * 6)

    mdata = mm.pp.to_protein(mm.pp.infer_protein(mdata))
    np.testing.assert_array_equal(mdata["protein"].var["decoy"], [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(mdata["protein"].var["q_value"], [0.4] * 6)


def test_to_peptide_carries_the_engine_protein_group_the_reader_wrote():
    import msmu as mm
    from anndata import AnnData
    from mudata import MuData

    # Two PSMs of one peptide and one of another; the engine's group is constant per peptide.
    ident = pd.DataFrame({
        "peptide": ["AA", "AA", "BB"],
        "stripped_peptide": ["AA", "AA", "BB"],
        "proteins": ["P0;P1", "P0;P1", "P2"],
        "engine_protein_group": ["P0", "P0", "P2"],
        "PEP": [0.1, 0.2, 0.1],
        "decoy": [0, 0, 0],
    }, index=["psm_0", "psm_1", "psm_2"])
    psm = AnnData(X=np.ones((1, 3)), obs=pd.DataFrame(index=["sample"]), var=ident)
    peptide_var = mm.pp.to_peptide(MuData({"psm": psm}), calculate_q=False)["peptide"].var
    assert peptide_var["engine_protein_group"].tolist() == ["P0", "P2"]

    # An engine without inference writes no such column, and the peptide modality has none either.
    psm = AnnData(X=np.ones((1, 3)), obs=pd.DataFrame(index=["sample"]), var=ident.drop(columns="engine_protein_group"))
    peptide_var = mm.pp.to_peptide(MuData({"psm": psm}), calculate_q=False)["peptide"].var
    assert "engine_protein_group" not in peptide_var.columns


def test_to_peptide_keeps_the_sample_annotations_on_a_replaced_peptide_modality():
    # DDA LFQ: read with the LFQ table creates the peptide modality up front, so to_peptide replaces it.
    # The rebuilt modality must carry the SDRF columns, which calls grouping by a sample annotation read
    # from the modality's own obs.
    from pathlib import Path

    import msmu as mm

    dataset = Path(__file__).resolve().parents[1] / "data" / "sage_lfq"
    mdata = mm.read(
        str(dataset / "sage" / "results.sage.tsv"),
        software="sage",
        quantification_file=str(dataset / "sage" / "lfq.tsv"),
    )
    mdata = mm.pp.apply_sdrf_to_obs(mm.pp.attach_sdrf(mdata, dataset / "meta.sdrf.tsv", validate=False))
    condition_column = "factor value[condition]"

    mdata = mm.pp.to_peptide(mdata)

    assert set(mdata["peptide"].obs.columns) == set(mdata.obs.columns)
    assert mdata["peptide"].obs[condition_column].tolist() == mdata.obs[condition_column].tolist()
    normalised = mm.pp.normalise(mdata, modality="peptide", method="median", group_obs=condition_column)
    assert normalised["peptide"].shape == mdata["peptide"].shape


def test_aggregator_peptide_omits_the_psm_count_on_request():
    id_df = pd.DataFrame(
        {"peptide": ["p1", "p1"], "proteins": ["A", "A"], "stripped_peptide": ["p1", "p1"], "PEP": [0.1, 0.2]},
        index=["f1", "f2"],
    )
    quant_df = pd.DataFrame({"s1": [1.0, 2.0]}, index=id_df.index)
    aggregator = Aggregator.peptide(
        identification_df=id_df,
        quantification_df=quant_df,
        agg_method="median",
        score_method="best_pep",
        protein_col="proteins",
        peptide_col="peptide",
        should_count_psm=False,
    )

    assert aggregator.aggregate_identification().columns.tolist() == ["peptide", "proteins", "stripped_peptide", "PEP"]


def test_aggregator_skips_optional_columns_but_requires_the_annotations():
    id_df = pd.DataFrame({"peptide": ["p1", "p1"], "proteins": ["A", "A"]}, index=["f1", "f2"])
    quant_df = pd.DataFrame({"s1": [1.0, 2.0]}, index=id_df.index)
    aggregator = Aggregator.peptide(
        identification_df=id_df,
        quantification_df=quant_df,
        agg_method="median",
        score_method="best_pep",
        protein_col="proteins",
        peptide_col="peptide",
    )

    # PEP is optional and skipped; stripped_peptide is an annotation every rollup needs.
    with pytest.raises(KeyError, match="stripped_peptide"):
        aggregator.aggregate_identification()


def test_to_peptide_summarises_a_wide_precursor_modality(wide_precursor_mdata):
    import msmu as mm

    mdata = mm.pp.to_peptide(wide_precursor_mdata)
    peptide = mdata["peptide"]

    # The decoy precursors XXK2 and YYR2 become the decoy peptides XXK and YYR.
    assert peptide.var_names.tolist() == ["AAK", "CCR", "DDK", "XXK", "YYR"]
    assert peptide.var["decoy"].tolist() == [0, 0, 0, 1, 1]
    assert peptide.obs_names.tolist() == ["run1", "run2"]
    # AAK has two precursors in run1 (median of 10 and 20) and one in run2.
    np.testing.assert_array_equal(
        peptide.X, np.array([[15.0, 30.0, np.nan, 5.0, np.nan], [12.0, 34.0, 40.0, np.nan, 6.0]])
    )
    # A precursor is not a PSM, so no count_psm; the scores come from the PEP layer.
    assert peptide.var.columns.tolist() == [
        "peptide",
        "proteins",
        "stripped_peptide",
        "count_precursor",
        "count_precursor_quantified",
        "count_run",
        "PEP",
        "decoy",
        "q_value",
    ]
    # AAK has two precursors, both quantified, identified in both runs; the fixture has no charge,
    # so a precursor is a variable.
    assert peptide.var["count_precursor"].tolist() == [2, 1, 1, 1, 1]
    assert peptide.var["count_precursor_quantified"].tolist() == [2, 1, 1, 1, 1]
    assert peptide.var["count_run"].tolist() == [2, 2, 1, 1, 1]
    np.testing.assert_array_equal(peptide.layers["count_precursor"], [[2, 1, 0, 1, 0], [1, 1, 1, 0, 1]])
    assert peptide.var["proteins"].tolist() == ["P1", "P2", "P3", "decoy_P8", "decoy_P9"]
    assert "decoy" not in peptide.uns
    assert mdata["precursor"].shape == (2, 6)


def test_to_peptide_scores_a_wide_precursor_from_its_pep_layer(wide_precursor_mdata):
    import msmu as mm

    precursor_var_before = wide_precursor_mdata["precursor"].var.copy()

    mdata = mm.pp.to_peptide(wide_precursor_mdata)
    peptide = mdata["peptide"]

    # Best PEP over runs, then over the precursors of the peptide: AAK takes 0.01 of AAK2 in run1,
    # not 0.02 (AAK2 in run2) or 0.2 (AAK3); CCR takes 0.03 of run1, not 0.9 of run2.
    assert peptide.var["PEP"].tolist() == pytest.approx([0.01, 0.03, 0.04, 0.04, 0.6])
    # Targets and decoys ordered by PEP: AAK 0.01, CCR 0.03, DDK and decoy XXK 0.04, decoy YYR 0.6.
    # (decoys + 1) / targets at each PEP is 1/1, 1/2, 2/3, 3/3; a q-value is the smallest from there on.
    assert peptide.var["q_value"].tolist() == pytest.approx([1 / 2, 1 / 2, 2 / 3, 2 / 3, 1.0])
    # The precursor modality keeps its scores in the layers only.
    pd.testing.assert_frame_equal(mdata["precursor"].var, precursor_var_before)


def test_to_peptide_scores_a_wide_precursor_from_the_cells_a_layer_filter_left(wide_precursor_mdata):
    import msmu as mm

    # Emptying the cells with PEP below 0.015 removes AAK2 in run1, the best score AAK had.
    filtered = mm.pp.filter(
        wide_precursor_mdata, modality="precursor", on="layers", column="PEP", keep="gt", value=0.015
    )

    peptide = mm.pp.to_peptide(filtered)["peptide"]

    assert peptide.var["PEP"].tolist() == pytest.approx([0.02, 0.03, 0.04, 0.04, 0.6])


def test_to_peptide_summarises_only_quantification_without_a_pep_layer(wide_precursor_mdata):
    import msmu as mm

    del wide_precursor_mdata["precursor"].layers["PEP"]

    peptide = mm.pp.to_peptide(wide_precursor_mdata)["peptide"]

    np.testing.assert_array_equal(
        peptide.X, np.array([[15.0, 30.0, np.nan, 5.0, np.nan], [12.0, 34.0, 40.0, np.nan, 6.0]])
    )
    # The decoys are still carried up, with nothing to compare their PEP against.
    assert peptide.var.columns.tolist() == [
        "peptide",
        "proteins",
        "stripped_peptide",
        "count_precursor",
        "count_precursor_quantified",
        "count_run",
        "decoy",
    ]
    assert peptide.var["decoy"].tolist() == [0, 0, 0, 1, 1]


def test_to_peptide_carries_the_pep_of_a_wide_precursor_without_decoys(wide_precursor_mdata, caplog):
    import msmu as mm
    from mudata import MuData

    precursor = wide_precursor_mdata["precursor"]
    targets_only = MuData({"precursor": precursor[:, precursor.var["decoy"] == 0].copy()})

    with caplog.at_level("WARNING", logger="msmu"):
        peptide = mm.pp.to_peptide(targets_only)["peptide"]

    assert peptide.var.columns.tolist() == [
        "peptide",
        "proteins",
        "stripped_peptide",
        "count_precursor",
        "count_precursor_quantified",
        "count_run",
        "PEP",
        "decoy",
    ]
    assert peptide.var["PEP"].tolist() == pytest.approx([0.01, 0.03, 0.04])
    assert "Decoy data not found. Skipping q-value calculation." in caplog.text


def test_rollups_name_the_former_decoy_table_when_they_skip_q_values(wide_precursor_mdata, caplog):
    # A file saved by an earlier msmu keeps its decoys in .uns["decoy"] and has no decoy rows.
    import msmu as mm
    from mudata import MuData

    precursor = wide_precursor_mdata["precursor"]
    is_decoy = (precursor.var["decoy"] == 1).to_numpy()
    saved_earlier = precursor[:, ~is_decoy].copy()
    saved_earlier.uns["decoy"] = precursor.var.loc[is_decoy].copy()

    with caplog.at_level("WARNING", logger="msmu"):
        mdata = mm.pp.to_peptide(MuData({"precursor": saved_earlier}))
    assert "Decoys of 'precursor' are in .uns['decoy']" in caplog.text
    assert "q_value" not in mdata["peptide"].var.columns

    caplog.clear()
    mdata["peptide"].uns["decoy"] = pd.DataFrame()
    with caplog.at_level("WARNING", logger="msmu"):
        mm.pp.to_protein(mm.pp.infer_protein(mdata))
    assert "Decoys of 'peptide' are in .uns['decoy']" in caplog.text


def test_to_protein_scores_proteins_from_a_wide_precursor(wide_precursor_mdata):
    import msmu as mm

    mdata = mm.pp.to_peptide(wide_precursor_mdata)
    mdata = mm.pp.infer_protein(mdata)
    protein = mm.pp.to_protein(mdata)["protein"]

    assert protein.var_names.tolist() == ["P1", "P2", "P3", "decoy_P8", "decoy_P9"]
    assert protein.var["decoy"].tolist() == [0, 0, 0, 1, 1]
    assert protein.var["PEP"].tolist() == pytest.approx([0.01, 0.03, 0.04, 0.04, 0.6])
    assert protein.var["q_value"].tolist() == pytest.approx([1 / 2, 1 / 2, 2 / 3, 2 / 3, 1.0])
    assert "count_psm" not in protein.var.columns


def test_to_peptide_rejects_psm_and_precursor_together(wide_precursor_mdata):
    import msmu as mm
    from mudata import MuData

    precursor = wide_precursor_mdata["precursor"]
    psm = precursor.copy()
    psm.var_names = [f"run1.{precursor_name}" for precursor_name in psm.var_names]
    both = MuData({"psm": psm, "precursor": precursor.copy()})
    with pytest.raises(ValueError, match="both 'psm' and 'precursor'"):
        mm.pp.to_peptide(both)


def test_to_peptide_names_the_modalities_it_can_summarise(wide_precursor_mdata):
    import msmu as mm
    from mudata import MuData

    without_source = MuData({"protein": wide_precursor_mdata["precursor"].copy()})
    with pytest.raises(KeyError, match="needs a 'psm' or a 'precursor' modality"):
        mm.pp.to_peptide(without_source)


def test_rollups_run_without_pep_and_count_columns():
    import msmu as mm
    from anndata import AnnData
    from mudata import MuData

    # Three target peptides from four PSMs, and one decoy PSM.
    peptides = ["AA", "AA", "BB", "CC", "DD"]
    identifications = pd.DataFrame(
        {
            "peptide": peptides,
            "stripped_peptide": peptides,
            "proteins": ["P1", "P1", "P2", "P3", "decoy_P9"],
            "decoy": [0, 0, 0, 0, 1],
        },
        index=[f"psm_{position}" for position in range(5)],
    )
    psm = AnnData(X=np.array([[1.0, 3.0, 5.0, 7.0, 9.0]]), obs=pd.DataFrame(index=["sample"]), var=identifications)

    mdata = mm.pp.to_peptide(MuData({"psm": psm}))
    peptide = mdata["peptide"]
    assert peptide.var.columns.tolist() == [
        "peptide",
        "proteins",
        "stripped_peptide",
        "count_psm",
        "count_psm_quantified",
        "decoy",
    ]
    assert peptide.var["count_psm"].tolist() == [2, 1, 1, 1]
    np.testing.assert_array_equal(peptide.X, [[2.0, 5.0, 7.0, 9.0]])

    peptide.var = peptide.var.drop(columns=["count_psm", "count_psm_quantified"])
    mdata = mm.pp.to_protein(mm.pp.infer_protein(mdata))
    protein = mdata["protein"]
    assert protein.var_names.tolist() == ["P1", "P2", "P3", "decoy_P9"]
    # The PSMs name no run, so the runs of a protein are not counted.
    assert protein.var.columns.tolist() == [
        "count_stripped_peptide",
        "count_peptide_quantified",
        "decoy",
        "peptide_type",
    ]
    assert protein.var["decoy"].tolist() == [0, 0, 0, 1]
    np.testing.assert_array_equal(protein.X, [[2.0, 5.0, 7.0, 9.0]])


def test_to_protein_drops_shared_peptides_without_the_deprecated_filter_functions():
    import warnings

    import msmu as mm
    from anndata import AnnData
    from mudata import MuData

    peptides = ["AA", "BB", "CC"]
    identifications = pd.DataFrame(
        {"peptide": peptides, "stripped_peptide": peptides, "proteins": ["P1", "P2", "P1;P2"]},
        index=[f"psm_{position}" for position in range(3)],
    )
    psm = AnnData(X=np.array([[1.0, 3.0, 5.0]]), obs=pd.DataFrame(index=["sample"]), var=identifications)
    mdata = mm.pp.infer_protein(mm.pp.to_peptide(MuData({"psm": psm})))
    assert mdata["peptide"].var["peptide_type"].tolist() == ["unique", "unique", "shared"]

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        mdata = mm.pp.to_protein(mdata)

    assert not [warning for warning in recorded if "use msmu.pp.filter instead" in str(warning.message)]
    assert mdata["protein"].var_names.tolist() == ["P1", "P2"]
    np.testing.assert_array_equal(mdata["protein"].X, [[1.0, 3.0]])
    # The shared peptide is left out of the rollup only; the peptide modality keeps it and gets no mask.
    assert mdata["peptide"].n_vars == 3
    assert "filter" not in mdata["peptide"].varm


def _inferred_peptides_with_a_shared_one():
    import msmu as mm
    from anndata import AnnData
    from mudata import MuData

    peptides = ["AA", "BB", "CC"]
    identifications = pd.DataFrame(
        {"peptide": peptides, "stripped_peptide": peptides, "proteins": ["P1", "P2", "P1;P2"]},
        index=[f"psm_{position}" for position in range(3)],
    )
    psm = AnnData(X=np.array([[1.0, 3.0, 5.0]]), obs=pd.DataFrame(index=["sample"]), var=identifications)
    return mm.pp.infer_protein(mm.pp.to_peptide(MuData({"psm": psm})))


def test_to_protein_keeps_the_shared_peptides_as_rows_of_their_own():
    import msmu as mm

    mdata = mm.pp.to_protein(_inferred_peptides_with_a_shared_one(), shared_peptide="keep")

    protein = mdata["protein"]
    assert protein.var_names.tolist() == ["P1", "P1;P2", "P2"]
    assert protein.var["peptide_type"].tolist() == ["unique", "shared", "unique"]
    np.testing.assert_array_equal(protein.X, [[1.0, 5.0, 3.0]])
    # The unique rows are the default result, reachable from a kept one with the ordinary filter.
    unique_only = mm.pp.filter(mdata, modality="protein", on="var", column="peptide_type", keep="eq", value="unique")
    assert unique_only["protein"].var_names.tolist() == ["P1", "P2"]


def test_to_protein_carries_peptide_type_when_it_discards_the_shared_peptides():
    import msmu as mm

    protein = mm.pp.to_protein(_inferred_peptides_with_a_shared_one())["protein"]

    assert protein.var["peptide_type"].tolist() == ["unique", "unique"]


def test_to_protein_refuses_an_unknown_shared_peptide_policy():
    import msmu as mm

    with pytest.raises(ValueError, match="shared_peptide should be 'discard' or 'keep'"):
        mm.pp.to_protein(_inferred_peptides_with_a_shared_one(), shared_peptide="razor")
