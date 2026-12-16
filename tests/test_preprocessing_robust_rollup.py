"""`agg_method="robust"`: Huber M-estimation of the additive peptide + sample model."""

import numpy as np
import pytest

from msmu._preprocessing._summarisation import (
    HUBER_TUNING_CONSTANT,
    MATRIX_ROLLUP_FUNCTIONS,
    _fit_additive_model,
    _huber_rollup,
    _median_polish,
)

NAN = np.nan


def _centered(values: np.ndarray) -> np.ndarray:
    return values - np.nanmean(values)


def test_huber_is_registered_as_a_matrix_rollup():
    assert MATRIX_ROLLUP_FUNCTIONS["robust"] is _huber_rollup


def test_an_exactly_additive_matrix_is_recovered():
    peptide_effects = np.array([0.0, 2.0, -1.5, 3.0])
    sample_effects = np.array([20.0, 21.0, 19.5, 22.0, 20.5])
    matrix = peptide_effects[:, None] + sample_effects[None, :]

    estimates = _huber_rollup(matrix)

    np.testing.assert_allclose(estimates, sample_effects + np.median(peptide_effects), atol=1e-8)


def test_without_outliers_the_fit_stays_within_the_noise_of_least_squares():
    # Huber downweights the largest normal residuals too (about 18% of them), so it is close to,
    # not equal to, least squares: within a fraction of the 0.01 noise.
    rng = np.random.default_rng(0)
    matrix = rng.normal(0, 2, (6, 1)) + rng.normal(20, 1, (1, 8)) + rng.normal(0, 0.01, (6, 8))
    feature_index, sample_index = np.nonzero(np.ones(matrix.shape, bool))

    _, least_squares_samples = _fit_additive_model(
        matrix[feature_index, sample_index], feature_index, sample_index, np.ones(matrix.size), matrix.shape
    )

    np.testing.assert_allclose(_centered(_huber_rollup(matrix)), _centered(least_squares_samples), atol=5e-3)


def test_the_result_is_a_fixed_point_of_the_huber_weights():
    rng = np.random.default_rng(1)
    matrix = rng.normal(0, 2, (8, 1)) + rng.normal(20, 1, (1, 6)) + rng.normal(0, 0.3, (8, 6))
    matrix[2, 3] += 5.0  # an outlier
    matrix[rng.random(matrix.shape) < 0.2] = NAN

    estimates = _huber_rollup(matrix)

    # Refit once with the weights the converged residuals give: the estimates do not move.
    feature_index, sample_index = np.nonzero(~np.isnan(matrix))
    values = matrix[feature_index, sample_index]
    feature_effects, sample_effects = _fit_additive_model(
        values, feature_index, sample_index, np.ones_like(values), matrix.shape
    )
    for _ in range(100):
        residuals = values - feature_effects[feature_index] - sample_effects[sample_index]
        scale = np.median(np.abs(residuals)) / 0.6745
        weights = np.minimum(1.0, HUBER_TUNING_CONSTANT / np.maximum(np.abs(residuals) / scale, 1e-300))
        feature_effects, sample_effects = _fit_additive_model(values, feature_index, sample_index, weights, matrix.shape)
    np.testing.assert_allclose(_centered(estimates), _centered(sample_effects), atol=1e-3)


def test_an_outlier_cell_moves_huber_less_than_least_squares():
    clean = np.array([[20.0, 21.0, 22.0], [18.0, 19.0, 20.0], [23.0, 24.0, 25.0], [21.0, 22.0, 23.0]])
    contaminated = clean.copy()
    contaminated[0, 2] += 6.0

    shift = np.abs(_centered(_huber_rollup(contaminated)) - _centered(_huber_rollup(clean))).max()
    least_squares_shift = 6.0 / clean.shape[0]  # a mean over 4 peptides moves by 1.5

    assert shift < least_squares_shift / 2


def test_peptides_seen_in_one_condition_do_not_outvote_the_linking_peptide():
    # pep1 links SEN and TET; pep2 and pep3 are seen in TET only. Median polish returns no difference.
    matrix = np.array(
        [
            [15.0, 15.0, 15.0, 24.0, 24.0],
            [NAN, NAN, NAN, 24.0, 24.0],
            [NAN, NAN, NAN, 22.0, 22.0],
        ]
    )

    huber = _huber_rollup(matrix)
    polished = _median_polish(matrix)

    assert huber[3:].mean() - huber[:3].mean() == pytest.approx(9.0, abs=1e-6)
    assert polished[3:].mean() - polished[:3].mean() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "matrix",
    [
        # Two groups of samples that share no peptide: tied for largest, so nothing is comparable.
        np.array([[12.7, NAN, 12.4, NAN], [NAN, 24.2, NAN, 23.5]]),
        # Sample 3 is seen only through a peptide observed in it alone.
        np.array([[20.0, 21.0, 22.0, NAN], [19.0, 20.5, 21.0, NAN], [NAN, NAN, NAN, 25.0]]),
        # A larger and a smaller group: the smaller one is NaN.
        np.array([[20.0, 21.0, 22.0, NAN, NAN], [NAN, NAN, NAN, 18.0, 18.5]]),
    ],
)
def test_samples_are_kept_or_dropped_by_the_median_polish_rules(matrix):
    np.testing.assert_array_equal(np.isnan(_huber_rollup(matrix)), np.isnan(_median_polish(matrix)))


def test_a_group_seen_in_one_sample_takes_the_median_of_its_features():
    matrix = np.array([[20.0, NAN, NAN], [22.0, NAN, NAN], [27.0, NAN, NAN]])

    np.testing.assert_allclose(_huber_rollup(matrix), [22.0, NAN, NAN], equal_nan=True)


def test_all_missing_and_single_feature_blocks():
    assert np.isnan(_huber_rollup(np.full((2, 3), NAN))).all()
    np.testing.assert_allclose(_huber_rollup(np.array([[20.0, 21.0, NAN]])), [20.0, 21.0, NAN], equal_nan=True)


def test_rejects_a_non_matrix():
    with pytest.raises(ValueError, match="2D"):
        _huber_rollup(np.array([1.0, 2.0]))
