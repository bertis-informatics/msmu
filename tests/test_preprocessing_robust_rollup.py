"""`agg_method="robust"`: Huber M-estimation of the additive peptide + sample model."""

import numpy as np
import pytest

from msmu._preprocessing._summarisation import (
    HUBER_TUNING_CONSTANT,
    _exactly_fitted_cell_mask,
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

    np.testing.assert_allclose(estimates, sample_effects + np.mean(peptide_effects), atol=1e-8)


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


def test_a_group_seen_in_one_sample_takes_the_mean_of_its_features():
    matrix = np.array([[20.0, NAN, NAN], [22.0, NAN, NAN], [27.0, NAN, NAN]])

    np.testing.assert_allclose(_huber_rollup(matrix), [23.0, NAN, NAN], equal_nan=True)


def test_all_missing_and_single_feature_blocks():
    assert np.isnan(_huber_rollup(np.full((2, 3), NAN))).all()
    np.testing.assert_allclose(_huber_rollup(np.array([[20.0, 21.0, NAN]])), [20.0, 21.0, NAN], equal_nan=True)


def test_rejects_a_non_matrix():
    with pytest.raises(ValueError, match="2D"):
        _huber_rollup(np.array([1.0, 2.0]))


def _robust_summary_reference(matrix: np.ndarray) -> np.ndarray:
    """Port of ``MsCoreUtils::robustSummary`` with ``MASS::rlm`` defaults, for connected input.

    Design ``~ -1 + sample + feature`` with a sum contrast on the features, ordinary least squares
    start, then IRLS with the MAD of all residuals, Huber weights and the relative-residual stop.
    """
    keep = ~np.all(np.isnan(matrix), axis=1)
    matrix = matrix[keep]
    number_of_features, number_of_samples = matrix.shape
    feature_index, sample_index = np.nonzero(~np.isnan(matrix))
    values = matrix[feature_index, sample_index]
    sample_columns = np.eye(number_of_samples)[sample_index]
    sum_contrast = np.vstack([np.eye(number_of_features - 1), -np.ones(number_of_features - 1)])
    design = np.hstack([sample_columns, sum_contrast[feature_index]])

    def weighted_fit(weights):
        root = np.sqrt(weights)
        coefficients = np.linalg.lstsq(design * root[:, None], values * root, rcond=None)[0]
        return coefficients, values - design @ coefficients

    # msmu's one departure: cells fitted exactly whatever their value (leverage 1) stay out of the MAD.
    leverage = np.einsum("ij,ji->i", design, np.linalg.pinv(design))
    informative = leverage < 1 - 1e-9

    coefficients, residuals = weighted_fit(np.ones_like(values))
    for _ in range(20):
        if not informative.any():
            break
        scale = np.median(np.abs(residuals[informative])) / 0.6745
        if scale == 0:
            break
        weights = np.minimum(1.0, 1.345 / np.maximum(np.abs(residuals / scale), np.finfo(float).tiny))
        previous = residuals
        coefficients, residuals = weighted_fit(weights)
        if np.sqrt(np.sum((previous - residuals) ** 2) / max(1e-20, np.sum(previous**2))) <= 1e-4:
            break
    return coefficients[:number_of_samples]


@pytest.mark.parametrize("seed", range(20))
def test_matches_a_port_of_robust_summary_on_connected_data(seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 2, (8, 1)) + rng.normal(20, 1, (1, 6)) + rng.standard_t(2, (8, 6)) * 0.3
    matrix[rng.random(matrix.shape) < rng.choice([0.25, 0.5, 0.7])] = NAN
    matrix[0] = 21.0 + rng.normal(0, 0.1, 6)  # one complete feature keeps every sample connected

    np.testing.assert_allclose(_huber_rollup(matrix), _robust_summary_reference(matrix), atol=1e-6)


def test_features_seen_in_one_sample_do_not_collapse_the_scale():
    # Ten features seen in the first sample only: their residuals are zero, and counted into the MAD
    # they would leave a scale of rounding-error size. The two linking features still set the result.
    matrix = np.full((12, 4), NAN)
    matrix[:10, 0] = np.linspace(18.0, 23.5, 10)
    matrix[10] = [18.1, 14.0, NAN, NAN]
    matrix[11] = [22.1, 16.2, 16.7, 15.0]

    estimates = _huber_rollup(matrix)

    assert -5.9 <= estimates[1] - estimates[0] <= -4.1
    np.testing.assert_allclose(estimates[3] - estimates[2], -1.7, atol=1e-6)


@pytest.mark.parametrize("seed", range(30))
def test_exactly_fitted_cells_are_the_cells_with_leverage_one(seed):
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(1, 9)), int(rng.integers(1, 9)))
    observed = rng.random(shape) < rng.choice([0.3, 0.5, 0.8, 1.0])
    feature_index, sample_index = np.nonzero(observed)
    if feature_index.size == 0:
        return
    design = np.hstack([np.eye(shape[0])[feature_index], np.eye(shape[1])[sample_index]])
    leverage = np.einsum("ij,ji->i", design, np.linalg.pinv(design))

    np.testing.assert_array_equal(_exactly_fitted_cell_mask(feature_index, sample_index, shape), leverage > 1 - 1e-9)


def test_a_block_held_by_single_cells_keeps_a_real_scale():
    # One feature spans every sample; a second is seen in three of them. Only those three pairs of
    # cells constrain each other -- the rest are fitted exactly -- and they must still share the
    # disagreement instead of one feature being followed arbitrarily.
    matrix = np.full((2, 8), NAN)
    matrix[0] = [20.0, 22.8, 20.6, 23.3, 22.1, 27.4, 22.4, 21.5]
    matrix[1, [1, 3, 5]] = [21.5, 20.8, 21.5]

    estimates = _huber_rollup(matrix)

    # Samples seen only through the first feature keep its differences exactly.
    np.testing.assert_allclose(np.diff(estimates[[0, 2, 4, 6, 7]]), np.diff(matrix[0, [0, 2, 4, 6, 7]]), atol=1e-8)
    # A sample seen through both features lies between what each of them says about it: the first
    # feature puts it 2.8 above the first sample, the second (through the mean offset of the two
    # features, 3.23) 4.73 above. Following one feature alone would sit on either end.
    difference = estimates[1] - estimates[0]
    assert 3.0 < difference < 4.5


def test_dense_and_sparse_least_squares_give_the_same_fit(monkeypatch):
    """Small blocks hold their weights densely, large ones sparsely; the arithmetic is the same."""
    import msmu._preprocessing._summarisation as summarisation

    random_generator = np.random.default_rng(7)
    matrix = random_generator.normal(20.0, 2.0, size=(12, 8))
    matrix[random_generator.random(matrix.shape) < 0.35] = np.nan
    dense_fit = summarisation._huber_rollup(matrix)

    monkeypatch.setattr(summarisation, "MAX_DENSE_CROSS_CELL_COUNT", 0)
    sparse_fit = summarisation._huber_rollup(matrix)

    np.testing.assert_allclose(dense_fit, sparse_fit, rtol=0, atol=1e-9, equal_nan=True)
    assert np.isfinite(dense_fit).any()


def _random_blocks(seed: int, number_of_blocks: int) -> list[np.ndarray]:
    """Blocks of many shapes and missingness patterns, some with outliers or two unlinked sample sets."""
    random_generator = np.random.default_rng(seed)
    blocks = []
    for _ in range(number_of_blocks):
        number_of_features = int(random_generator.choice([1, 2, 2, 3, 4, 5, 8, 13, 30]))
        number_of_samples = int(random_generator.choice([1, 2, 3, 6, 9]))
        block = (
            random_generator.normal(20.0, 2.0, (number_of_features, 1))
            + random_generator.normal(0.0, 1.0, (1, number_of_samples))
            + random_generator.normal(0.0, 0.3, (number_of_features, number_of_samples))
        )
        block[random_generator.random(block.shape) < random_generator.choice([0.0, 0.1, 0.3, 0.6, 0.9, 1.0])] = NAN
        if random_generator.random() < 0.1:
            block[random_generator.integers(number_of_features), random_generator.integers(number_of_samples)] += 8.0
        if random_generator.random() < 0.1 and number_of_samples >= 6:
            block[: number_of_features // 2, : number_of_samples // 2] = NAN
            block[number_of_features // 2 :, number_of_samples // 2 :] = NAN
        blocks.append(block)
    return blocks


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_blocks_fitted_together_match_blocks_fitted_one_at_a_time(seed):
    from msmu._preprocessing._summarisation import _huber_rollup_blocks

    blocks = _random_blocks(seed, number_of_blocks=1500)

    together = _huber_rollup_blocks(blocks)

    assert len(together) == len(blocks)
    for block, estimate in zip(blocks, together):
        np.testing.assert_allclose(estimate, _huber_rollup(block), rtol=0, atol=1e-7, equal_nan=True)


def test_blocks_too_large_to_stack_are_fitted_one_at_a_time(monkeypatch):
    import msmu._preprocessing._summarisation as summarisation

    blocks = _random_blocks(3, number_of_blocks=200)
    expected = summarisation._huber_rollup_blocks(blocks)

    monkeypatch.setattr(summarisation, "MAX_BATCHED_FEATURE_COUNT", 4)
    monkeypatch.setattr(summarisation, "MAX_BATCHED_SYSTEM_CELL_COUNT", 50)
    limited = summarisation._huber_rollup_blocks(blocks)

    for estimate, reference in zip(limited, expected):
        np.testing.assert_allclose(estimate, reference, rtol=0, atol=1e-7, equal_nan=True)


def test_an_empty_list_of_blocks_gives_an_empty_list():
    from msmu._preprocessing._summarisation import _huber_rollup_blocks

    assert _huber_rollup_blocks([]) == []
