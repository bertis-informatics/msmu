from msmu._provenance import get_log
import io
import logging
import warnings

import numpy as np
import pandas as pd
import pytest

import msmu as mm
from msmu.logging_utils import get_logger
from msmu._preprocessing._filter import _mask_boolean_filter, add_filter, apply_filter


def test_mask_boolean_filter_ops():
    series = pd.Series(["a", "b", "aa"])
    assert _mask_boolean_filter(series, "contains", "a").tolist() == [True, False, True]
    assert _mask_boolean_filter(series, "not_contains", "b").tolist() == [
        True,
        False,
        True,
    ]
    assert _mask_boolean_filter(pd.Series([1, 2, 3]), "gt", 1).tolist() == [
        False,
        True,
        True,
    ]


def test_mask_boolean_filter_invalid():
    with pytest.raises(ValueError, match="Unknown filter operator"):
        _mask_boolean_filter(pd.Series([1, 2, 3]), "nope", 1)


def test_add_filter_and_apply_filter_cover_the_decoy_rows(filter_mdata):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0)
    assert "filter" in filtered["psm"].varm.keys()
    assert filtered["psm"].varm["filter"]["score_gt_15.0"].tolist() == [False, True, True, False, True, True]

    applied = apply_filter(filtered, modality="psm")
    assert applied["psm"].var_names.tolist() == ["v2", "v3", "d2", "d3"]


def test_add_filter_on_obs_stores_in_obsm(filter_mdata):
    mdata = filter_mdata.copy()
    mdata.mod["psm"].obs["group"] = ["A", "B"]
    out = add_filter(mdata, modality="psm", column="group", keep="eq", value="A", on="obs")
    assert "filter" in out["psm"].obsm.keys()
    assert out["psm"].obsm["filter"].shape[1] == 1
    assert out["psm"].obsm["filter"].iloc[:, 0].tolist() == [True, False]


def test_add_filter_preserves_order_without_duplicates(filter_mdata):
    mdata = filter_mdata
    for value in [15.0, 25.0, 15.0]:
        mdata = add_filter(mdata, modality="psm", column="score", keep="gt", value=value)
    assert mdata["psm"].uns["filter"] == ["score_gt_15.0", "score_gt_25.0"]


def test_add_filter_on_obsm_with_key_stores_in_obsm(filter_mdata):
    mdata = filter_mdata.copy()
    mdata.mod["psm"].obsm["qc"] = pd.DataFrame({"score": [0.1, 0.9]}, index=mdata.mod["psm"].obs_names)
    out = add_filter(mdata, modality="psm", column="score", keep="gt", value=0.5, on="obsm", key="qc")
    assert "filter" in out["psm"].obsm.keys()
    assert out["psm"].obsm["filter"].iloc[:, 0].tolist() == [False, True]


def test_add_filter_requires_key_for_obsm(filter_mdata):
    with pytest.raises(ValueError, match="key must be provided"):
        add_filter(
            filter_mdata,
            modality="psm",
            column="score",
            keep="gt",
            value=0.5,
            on="obsm",
        )


def test_add_filter_requires_unique_source_column(filter_mdata):
    mdata = filter_mdata.copy()
    mdata.mod["psm"].var = pd.DataFrame(
        [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0], [5.0, 6.0], [25.0, 26.0], [30.0, 31.0]],
        columns=["score", "score"],
        index=mdata.mod["psm"].var_names,
    )

    with pytest.raises(ValueError, match="must identify a single column"):
        add_filter(mdata, modality="psm", column="score", keep="gt", value=15.0)


def test_apply_filter_on_obs(filter_mdata):
    mdata = filter_mdata.copy()
    mdata.mod["psm"].obs["group"] = ["A", "B"]
    filtered = add_filter(mdata, modality="psm", column="group", keep="eq", value="A", on="obs")
    applied = apply_filter(filtered, modality="psm", on="obs")
    assert applied["psm"].obs_names.tolist() == ["s1"]
    assert applied["psm"].var_names.tolist() == ["v1", "v2", "v3", "d1", "d2", "d3"]


def test_apply_filter_on_all(filter_mdata):
    mdata = filter_mdata.copy()
    mdata.mod["psm"].obs["group"] = ["A", "B"]
    filtered = add_filter(mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    filtered = add_filter(filtered, modality="psm", column="group", keep="eq", value="A", on="obs")
    applied = apply_filter(filtered, modality="psm", on="all")
    assert applied["psm"].obs_names.tolist() == ["s1"]
    assert applied["psm"].var_names.tolist() == ["v2", "v3", "d2", "d3"]


def test_apply_filter_columns_limits_var_filters(filter_mdata):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    filtered = add_filter(filtered, modality="psm", column="score", keep="lt", value=25.0, on="var")

    applied = apply_filter(filtered, modality="psm", on="var", columns=["score_gt_15.0"])
    assert applied["psm"].var_names.tolist() == ["v2", "v3", "d2", "d3"]


def test_apply_filter_columns_limits_obs_filters(filter_mdata):
    mdata = filter_mdata.copy()
    mdata.mod["psm"].obs["group"] = ["A", "B"]
    mdata.mod["psm"].obs["cohort"] = ["X", "X"]
    filtered = add_filter(mdata, modality="psm", column="group", keep="eq", value="A", on="obs")
    filtered = add_filter(filtered, modality="psm", column="cohort", keep="eq", value="X", on="obs")

    applied = apply_filter(filtered, modality="psm", on="obs", columns=["group_eq_A"])
    assert applied["psm"].obs_names.tolist() == ["s1"]


def test_apply_filter_columns_with_unknown_raises_for_var_mode(filter_mdata):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    with pytest.raises(ValueError, match="No matching var filter columns found"):
        apply_filter(filtered, modality="psm", on="var", columns=["not_existing"])


def test_apply_filter_payload_records_columns(filter_mdata):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    applied = apply_filter(filtered, modality="psm", on="var", columns=["score_gt_15.0"])

    entry = get_log(applied)["events"][-1]
    assert entry["function"] == "apply_filter"
    assert entry["parameters"]["columns"] == ["score_gt_15.0"]


def test_apply_filter_logs_filter_columns_to_console(filter_mdata, caplog):
    caplog.set_level(logging.INFO, logger="msmu")
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    applied = apply_filter(filtered, modality="psm", on="var")

    entry = get_log(applied)["events"][-1]
    assert "stdout" not in entry
    assert "Applying var filters for psm:" in caplog.text
    assert "score_gt_15.0" in caplog.text


def test_apply_filter_all_with_var_filters_does_not_warn_for_missing_obs(filter_mdata, caplog):
    caplog.set_level(logging.INFO, logger="msmu")
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0)
    filtered = add_filter(filtered, modality="psm", column="score", keep="lt", value=25.0)

    applied = apply_filter(filtered, modality="psm")

    assert applied["psm"].var_names.tolist() == ["v2"]
    assert "Applying var filters for psm:" in caplog.text
    assert "obsm['filter']" not in caplog.text


def test_apply_filter_all_columns_with_unknown_raises(filter_mdata):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")

    with pytest.raises(ValueError, match="No matching filter columns found"):
        apply_filter(filtered, modality="psm", columns=["not_existing"])


def test_apply_filter_prunes_closed_msmu_stream_handler(filter_mdata, capsys):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    logger = get_logger()
    original_handlers = list(logger.handlers)
    original_level = logger.level
    original_propagate = logger.propagate
    try:
        stream = io.StringIO()
        stale_handler = logging.StreamHandler(stream)
        stale_handler._msmu_handler = True  # type: ignore[attr-defined]
        logger.handlers = [stale_handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False
        stream.close()
        capsys.readouterr()

        applied = apply_filter(filtered, modality="psm", on="var")

        captured = capsys.readouterr()

        assert stale_handler not in logger.handlers
        assert "--- Logging error ---" not in captured.err
        assert "stdout" not in get_log(applied)["events"][-1]
    finally:
        logger.handlers = original_handlers
        logger.setLevel(original_level)
        logger.propagate = original_propagate


def test_apply_filter_prunes_closed_package_stream_handler(filter_mdata, capsys):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    logger = get_logger()
    original_handlers = list(logger.handlers)
    original_level = logger.level
    original_propagate = logger.propagate
    try:
        stream = io.StringIO()
        stale_handler = logging.StreamHandler(stream)
        logger.handlers = [stale_handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False
        stream.close()
        capsys.readouterr()

        applied = apply_filter(filtered, modality="psm", on="var")

        captured = capsys.readouterr()

        assert stale_handler not in logger.handlers
        assert "--- Logging error ---" not in captured.err
        assert "stdout" not in get_log(applied)["events"][-1]
    finally:
        logger.handlers = original_handlers
        logger.setLevel(original_level)
        logger.propagate = original_propagate


def test_apply_filter_prunes_closed_child_stream_handler(filter_mdata, capsys):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    logger = logging.getLogger("msmu._preprocessing._filter")
    original_handlers = list(logger.handlers)
    original_level = logger.level
    original_propagate = logger.propagate
    try:
        stream = io.StringIO()
        stale_handler = logging.StreamHandler(stream)
        logger.handlers = [stale_handler]
        logger.setLevel(logging.INFO)
        logger.propagate = True
        stream.close()
        capsys.readouterr()

        applied = apply_filter(filtered, modality="psm", on="var")

        captured = capsys.readouterr()

        assert stale_handler not in logger.handlers
        assert "--- Logging error ---" not in captured.err
        assert "stdout" not in get_log(applied)["events"][-1]
    finally:
        logger.handlers = original_handlers
        logger.setLevel(original_level)
        logger.propagate = original_propagate


def test_apply_filter_does_not_emit_to_closed_root_stream_handler(filter_mdata, capsys):
    filtered = add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0, on="var")
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    original_level = root_logger.level
    try:
        stream = io.StringIO()
        stale_handler = logging.StreamHandler(stream)
        root_logger.handlers = [stale_handler]
        root_logger.setLevel(logging.INFO)
        stream.close()
        capsys.readouterr()

        applied = apply_filter(filtered, modality="psm", on="var")

        captured = capsys.readouterr()

        assert "--- Logging error ---" not in captured.err
        assert "stdout" not in get_log(applied)["events"][-1]
    finally:
        root_logger.handlers = original_handlers
        root_logger.setLevel(original_level)


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize("keep", ["eq", "ne", "lt", "le", "gt", "ge"])
def test_numeric_filters_reject_missing_values(dtype, keep):
    values = pd.Series([1., float("nan"), 3.], dtype=dtype)
    mask = _mask_boolean_filter(values, keep, 2.)
    assert not mask.iloc[1]
    assert not mask.isna().any()


@pytest.mark.parametrize("dtype", [object, "string"])
@pytest.mark.parametrize("keep", ["contains", "not_contains"])
def test_string_filters_reject_missing_values(dtype, keep):
    mask = _mask_boolean_filter(pd.Series(["abc", None, "xyz"], dtype=dtype), keep, "a")
    assert mask.tolist() == ([True, False, False] if keep == "contains" else [False, False, True])


def test_filter_missing_values_fail_for_targets_and_decoys(filter_mdata):
    filter_mdata["psm"].var["score"] = pd.array([10., None, 30., 5., None, 30.], dtype="Float64")
    out = add_filter(filter_mdata, "psm", "score", "gt", 15.)
    out = apply_filter(out, "psm")
    assert out["psm"].var_names.tolist() == ["v3", "d3"]


@pytest.mark.parametrize("axis, matrix", [("var", "varm"), ("obs", "obsm")])
def test_matrix_filters_do_not_overwrite_other_sources(filter_mdata, axis, matrix):
    mdata = filter_mdata.copy()
    table = getattr(mdata["psm"], axis)
    table["score"] = [10.] + [30.] * (len(table) - 1)
    for key in ("qc", "other"):
        getattr(mdata["psm"], matrix)[key] = pd.DataFrame(
            {"score": [30.] + [10.] * (len(table) - 1)}, index=table.index
        )
    out = add_filter(mdata, "psm", "score", "gt", 15., on=axis)
    for key in ("qc", "other"):
        out = add_filter(out, "psm", "score", "gt", 15., on=matrix, key=key)
    masks = getattr(out["psm"], matrix)["filter"]
    assert len(masks.columns) == 3
    selected = apply_filter(out, "psm", on=axis, columns=[f"{matrix}['qc'].score_gt_15.0"])
    assert getattr(selected["psm"], axis).index.tolist() == [table.index[0]]
    assert len(getattr(apply_filter(out, "psm", on=axis)["psm"], axis)) == 0


def test_apply_filter_rejects_invalid_axis(filter_mdata):
    with pytest.raises(ValueError, match="Unknown filter axis"):
        apply_filter(filter_mdata, "psm", on="vars")


@pytest.mark.parametrize("second_columns", [None, ["score_lt_28.0"]])
def test_sequential_filters_match_the_filters_applied_together(filter_mdata, second_columns):
    out = add_filter(filter_mdata, "psm", "score", "gt", 15.)
    out = add_filter(out, "psm", "score", "lt", 28.)
    first = apply_filter(out, "psm", on="var", columns=["score_gt_15.0"])
    sequential = apply_filter(first, "psm", on="var", columns=second_columns)
    together = apply_filter(out, "psm", on="var")
    assert sequential["psm"].var_names.tolist() == together["psm"].var_names.tolist() == ["v2", "d2"]


@pytest.mark.parametrize("axis", ["var", "obs", "all"])
def test_missing_requested_filter_does_not_apply_partial_set(filter_mdata, axis):
    out = add_filter(filter_mdata, "psm", "score", "gt", 15.)
    out = add_filter(out, "psm", "score", "lt", 28.)
    if axis == "obs":
        out["psm"].obs["group"] = ["a", "b"]
        out = add_filter(out, "psm", "group", "eq", "a", on="obs")
        name = "group_eq_a"
    else:
        name = "score_gt_15.0"
    before = get_log(out)
    with pytest.raises(ValueError, match="Filter columns not found"):
        apply_filter(out, "psm", on=axis, columns=[name, "missing"])
    assert get_log(out) == before
    assert out["psm"].shape == (2, 6)


@pytest.mark.parametrize("filter_name", [None, "qc_score"])
def test_updated_filter_workflow_replays_and_generates_script(filter_mdata, tmp_path, filter_name):
    import msmu as mm

    source = tmp_path / "filters.h5mu"
    filter_mdata["psm"].obs["name"] = pd.array(["sample", None], dtype="string")
    filter_mdata["psm"].obsm["qc"] = pd.DataFrame({"score": [1., 0.]}, index=filter_mdata["psm"].obs_names)
    filter_mdata.write_h5mu(source)
    with mm.pv.options(hashing=True):
        original = mm.pv.log(mm.read_h5mu)(source)
        before_hash, before_log = mm.pv.compute_hash(original), get_log(original)
        out = add_filter(original, "psm", "score", "gt", 15.)
        out = add_filter(out, "psm", "score", "lt", 28.)
        out = add_filter(out, "psm", "name", "not_contains", "blank", on="obs")
        out = add_filter(out, "psm", "score", "gt", .5, on="obsm", key="qc", name=filter_name)
        out = apply_filter(out, "psm", on="var", columns=["score_gt_15.0"])
        out = apply_filter(out, "psm")
    assert mm.pv.compute_hash(original) == before_hash
    assert get_log(original) == before_log
    assert out["psm"].var_names.tolist() == ["v2", "d2"]
    assert out["psm"].obs_names.tolist() == ["s1"]
    assert mm.pv.compute_hash(mm.pv.replay(out, verify=True)) == mm.pv.compute_hash(out)
    namespace = {}
    exec(mm.pv.to_script(out, verify=True), namespace)
    assert mm.pv.compute_hash(namespace["mdata"]) == mm.pv.compute_hash(out)


def test_concat_undefined_masks_remain_unapplied(filter_mdata):
    import msmu as mm

    filter_mdata["psm"].obs["group"] = ["a", "b"]
    branches = {}
    for group in ("a", "b"):
        branch = add_filter(filter_mdata, "psm", "group", "eq", group, on="obs")
        branches[group] = apply_filter(branch, "psm", on="obs")
    merged = mm.dt.concat(branches)
    assert merged["psm"].obsm["filter"].isna().any().any()
    out = apply_filter(merged, "psm", on="obs")
    assert out["psm"].obs_names.tolist() == ["s1", "s2"]


def test_named_filter_selection_reuse_and_conflicts(filter_mdata):
    out = add_filter(filter_mdata, "psm", "score", "gt", 15., name="qc_score")
    repeated = add_filter(out, "psm", "score", "gt", 15., name="qc_score")
    assert repeated["psm"].varm["filter"].columns.tolist() == ["qc_score"]
    selected = apply_filter(repeated, "psm", columns=["qc_score"])
    assert selected["psm"].var_names.tolist() == ["v2", "v3", "d2", "d3"]
    assert out["psm"].uns["filter_conditions"]["qc_score"]["value"] == 15.
    before = get_log(out)
    with pytest.raises(ValueError, match="different condition"):
        add_filter(out, "psm", "score", "gt", 25., name="qc_score")
    assert get_log(out) == before
    pd.testing.assert_frame_equal(out["psm"].varm["filter"], repeated["psm"].varm["filter"])
    assert "filter_conditions" not in filter_mdata["psm"].uns


def test_named_filter_does_not_collide_with_other_axes_or_automatic_names(filter_mdata):
    out = add_filter(filter_mdata, "psm", "score", "gt", 15., name="score_gt_25.0")
    with pytest.raises(ValueError, match="different condition"):
        add_filter(out, "psm", "score", "gt", 25.)
    out["psm"].obs["score"] = [10., 20.]
    with pytest.raises(ValueError, match="different condition"):
        add_filter(out, "psm", "score", "gt", 15., on="obs", name="score_gt_25.0")
    auto = add_filter(filter_mdata, "psm", "score", "gt", 15.)
    with pytest.raises(ValueError, match="without a recorded condition"):
        add_filter(auto, "psm", "score", "gt", 25., name="score_gt_15.0")


@pytest.mark.parametrize("name", ["", "  ", 1, "qc/score"])
def test_named_filter_rejects_invalid_names(filter_mdata, name):
    with pytest.raises(ValueError, match="name must"):
        add_filter(filter_mdata, "psm", "score", "gt", 15., name=name)


def test_named_matrix_filter_h5mu_roundtrip(filter_mdata, tmp_path):
    import msmu as mm

    filter_mdata["psm"].obsm["qc"] = pd.DataFrame({"score": [1., 0.]}, index=filter_mdata["psm"].obs_names)
    out = add_filter(filter_mdata, "psm", "score", "gt", .01, on="obsm", key="qc", name="qc_score")
    out = add_filter(out, "psm", "score", "gt", 15., name="quality")
    path = tmp_path / "named.h5mu"
    out.write_h5mu(path)
    restored = mm.read_h5mu(path)
    assert restored["psm"].uns["filter_conditions"] == out["psm"].uns["filter_conditions"]
    restored = add_filter(restored, "psm", "score", "gt", 15., name="quality")
    with pytest.raises(ValueError, match="different condition"):
        add_filter(restored, "psm", "score", "gt", 25., name="quality")
    selected = apply_filter(restored, "psm", columns=["qc_score", "quality"])
    assert selected["psm"].shape == (1, 4)


def _assert_same_filtered_modality(actual, expected):
    assert actual.obs_names.tolist() == expected.obs_names.tolist()
    assert actual.var_names.tolist() == expected.var_names.tolist()
    np.testing.assert_array_equal(actual.X, expected.X)
    np.testing.assert_array_equal(actual.layers["doubled"], expected.layers["doubled"])
    pd.testing.assert_frame_equal(actual.obs, expected.obs)
    pd.testing.assert_frame_equal(actual.var, expected.var)
    pd.testing.assert_frame_equal(actual.varm["qc"], expected.varm["qc"])
    pd.testing.assert_frame_equal(actual.obsm["qc"], expected.obsm["qc"])


@pytest.mark.parametrize(
    "condition",
    [
        {"column": "score", "keep": "gt", "value": 15.0, "on": "var"},
        {"column": "score", "keep": "ne", "value": 20.0, "on": "var"},
        {"column": "score", "keep": "gt", "value": 15.0, "on": "varm", "key": "qc"},
        {"column": "group", "keep": "eq", "value": "A", "on": "obs"},
        {"column": "group", "keep": "not_contains", "value": "A", "on": "obs"},
        {"column": "score", "keep": "gt", "value": 0.5, "on": "obsm", "key": "qc"},
    ],
)
def test_filter_equals_add_filter_then_apply_filter(filter_mdata, condition):
    psm = filter_mdata["psm"]
    psm.obs["group"] = ["A", "B"]
    psm.layers["doubled"] = psm.X * 2
    psm.varm["qc"] = pd.DataFrame({"score": [30.0, 10.0, 30.0, 10.0, 30.0, 10.0]}, index=psm.var_names)
    psm.obsm["qc"] = pd.DataFrame({"score": [0.1, 0.9]}, index=psm.obs_names)

    expected = apply_filter(add_filter(filter_mdata, modality="psm", **condition), modality="psm")
    filtered = mm.pp.filter(filter_mdata, modality="psm", **condition)

    _assert_same_filtered_modality(filtered["psm"], expected["psm"])
    assert expected["psm"].shape != filter_mdata["psm"].shape
    assert filter_mdata["psm"].shape == (2, 6)


def test_filter_stores_no_mask_and_is_logged_under_its_name(filter_mdata):
    filtered = mm.pp.filter(filter_mdata, "psm", on="var", column="score", keep="gt", value=15.0)

    assert "filter" not in filtered["psm"].varm
    assert "filter" not in filtered["psm"].obsm
    assert set(filtered["psm"].uns) == set()
    entry = get_log(filtered)["events"][-1]
    assert entry["function"] == "filter"
    assert entry["parameters"]["column"] == "score"
    assert entry["parameters"]["on"] == "var"


def test_filter_has_no_default_source(filter_mdata):
    # Where the values are depends on the layout (var, obs, layers), so the caller always names it.
    with pytest.raises(TypeError, match="'on'"):
        mm.pp.filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"column": "score", "on": "obsm"}, "key must be provided"),
        ({"column": "score", "on": "varm", "key": "missing"}, "Key missing not found in psm.varm"),
        ({"column": "missing", "on": "var"}, "Column 'missing' not found in psm.var"),
        ({"column": "score", "on": "vars"}, "Unknown filter target"),
    ],
)
def test_filter_rejects_the_sources_add_filter_rejects(filter_mdata, arguments, message):
    for filter_function in (add_filter, mm.pp.filter):
        with pytest.raises(ValueError, match=message):
            filter_function(filter_mdata, modality="psm", keep="gt", value=15.0, **arguments)


def test_filter_keeps_a_pending_mask_aligned_with_the_kept_rows(filter_mdata):
    pending = add_filter(filter_mdata, "psm", "score", "lt", 28.0)
    filtered = mm.pp.filter(pending, "psm", on="var", column="score", keep="gt", value=15.0)
    assert filtered["psm"].varm["filter"].index.tolist() == ["v2", "v3", "d2", "d3"]

    applied = apply_filter(filtered, "psm")
    assert applied["psm"].var_names.tolist() == ["v2", "d2"]


def test_filter_removes_a_decoy_without_a_value_like_a_target(filter_mdata):
    filter_mdata["psm"].var["score"] = [10.0, np.nan, 30.0, 5.0, np.nan, 30.0]

    filtered = mm.pp.filter(filter_mdata, "psm", on="var", column="score", keep="gt", value=0.0)

    assert filtered["psm"].var_names.tolist() == ["v1", "v3", "d1", "d3"]


def test_filter_without_decoys_keeps_every_decoy_on_a_variable_condition(filter_mdata):
    filter_mdata["psm"].var.loc["d2", "score"] = np.nan

    filtered = mm.pp.filter(filter_mdata, "psm", on="var", column="score", keep="gt", value=15.0, include_decoy=False)

    assert filtered["psm"].var_names.tolist() == ["v2", "v3", "d1", "d2", "d3"]


@pytest.mark.parametrize("on, key", [("obs", None), ("obsm", "qc")])
def test_filter_without_decoys_is_refused_on_observations(filter_mdata, on, key):
    filter_mdata["psm"].obs["score"] = [1.0, 0.0]
    filter_mdata["psm"].obsm["qc"] = pd.DataFrame({"score": [1.0, 0.0]}, index=filter_mdata["psm"].obs_names)

    with pytest.raises(ValueError, match="include_decoy=False applies to variable and layer filters"):
        mm.pp.filter(filter_mdata, "psm", on=on, column="score", keep="gt", value=0.5, key=key, include_decoy=False)


def test_filter_warns_when_it_removes_the_last_decoy(filter_mdata, caplog):
    caplog.set_level(logging.WARNING, logger="msmu")

    mm.pp.filter(filter_mdata, "psm", on="var", column="score", keep="lt", value=25.0)
    assert "removed every decoy" not in caplog.text

    only_v2 = mm.pp.filter(filter_mdata, "psm", on="var", column="score", keep="eq", value=20.0)
    assert only_v2["psm"].var_names.tolist() == ["v2"]
    assert "The filter removed every decoy of psm" in caplog.text


def test_filter_on_the_decoy_column_removes_the_decoys_without_a_warning(filter_mdata, caplog):
    caplog.set_level(logging.WARNING, logger="msmu")

    targets_only = mm.pp.filter(filter_mdata, "psm", on="var", column="decoy", keep="eq", value=0)

    assert targets_only["psm"].var_names.tolist() == ["v1", "v2", "v3"]
    assert "removed every decoy" not in caplog.text


def test_apply_filter_warns_when_it_removes_the_last_decoy(filter_mdata, caplog):
    caplog.set_level(logging.WARNING, logger="msmu")
    pending = add_filter(filter_mdata, "psm", "decoy", "eq", 0)

    apply_filter(pending, "psm")

    assert "The filter removed every decoy of psm" in caplog.text


def test_filter_on_layers_empties_failing_cells_and_drops_emptied_variables(wide_precursor_mdata):
    filtered = mm.pp.filter(wide_precursor_mdata, "precursor", on="layers", column="q_value", keep="lt", value=0.01)
    precursor = filtered["precursor"]

    # AAK3 and decoy YYR2 pass in no run and are removed; DDK2 passes in run2 only and is kept with
    # run1 empty. Decoys are filtered on their own cells, like targets.
    assert precursor.var_names.tolist() == ["AAK2", "CCR2", "DDK2", "XXK2"]
    assert precursor.var["decoy"].tolist() == [0, 0, 0, 1]
    assert precursor.obs_names.tolist() == ["run1", "run2"]
    np.testing.assert_array_equal(
        precursor.X, np.array([[10.0, 30.0, np.nan, 5.0], [12.0, np.nan, 40.0, np.nan]], dtype="float32")
    )
    np.testing.assert_array_equal(
        precursor.layers["q_value"],
        np.array([[0.001, 0.003, np.nan, 0.004], [0.002, np.nan, 0.004, np.nan]], dtype="float32"),
    )
    np.testing.assert_array_equal(
        precursor.layers["pep"], np.array([[0.01, 0.03, np.nan, 0.04], [0.02, np.nan, 0.04, np.nan]], dtype="float32")
    )
    assert precursor.X.dtype == np.float32
    assert {key for key in precursor.layers.keys() if key is not None} == {"q_value", "pep"}
    assert "filter" not in precursor.uns
    assert get_log(filtered)["events"][-1]["parameters"]["on"] == "layers"

    # The input is left as it was.
    assert wide_precursor_mdata["precursor"].shape == (2, 6)
    assert wide_precursor_mdata["precursor"].X[0, 1] == 20.0


def test_filter_on_layers_without_decoys_leaves_the_decoy_cells_as_they_are(wide_precursor_mdata):
    filtered = mm.pp.filter(
        wide_precursor_mdata, "precursor", on="layers", column="q_value", keep="lt", value=0.01, include_decoy=False
    )
    precursor = filtered["precursor"]

    # Decoy YYR2 fails in its only run (q-value 0.2) and is kept with its cell intact.
    assert precursor.var_names.tolist() == ["AAK2", "CCR2", "DDK2", "XXK2", "YYR2"]
    assert precursor["run2", "YYR2"].X.item() == 6.0
    assert precursor["run2", "YYR2"].layers["q_value"].item() == pytest.approx(0.2)
    # Target cells are still emptied: CCR2 fails in run2.
    assert np.isnan(precursor["run2", "CCR2"].X.item())


def test_filter_on_layers_never_passes_a_missing_score(wide_precursor_mdata):
    # A negated condition is true of NaN in plain numpy; a cell without a score is still not kept.
    wide_precursor_mdata["precursor"].layers["q_value"][0, 0] = np.nan
    filtered = mm.pp.filter(wide_precursor_mdata, "precursor", on="layers", column="q_value", keep="ne", value=0.5)
    precursor = filtered["precursor"]

    assert precursor.var_names.tolist() == ["AAK2", "AAK3", "CCR2", "DDK2", "XXK2", "YYR2"]
    assert np.isnan(precursor.X[0, 0])
    assert np.isnan(precursor.layers["pep"][0, 0])
    assert precursor.X[1, 0] == 12.0
    assert np.isnan(precursor.X[1, 2])


@pytest.mark.parametrize("keep", ["contains", "not_contains"])
def test_filter_on_layers_rejects_string_conditions(wide_precursor_mdata, keep):
    with pytest.raises(ValueError, match="Layer filters compare numbers"):
        mm.pp.filter(wide_precursor_mdata, "precursor", on="layers", column="q_value", keep=keep, value="0.0")


def test_filter_on_layers_rejects_an_unknown_layer(wide_precursor_mdata):
    with pytest.raises(ValueError, match=r"Layer 'missing' not found in precursor.layers"):
        mm.pp.filter(wide_precursor_mdata, "precursor", on="layers", column="missing", keep="lt", value=0.01)


def test_filter_on_layers_empties_integer_and_boolean_layers_as_float(wide_precursor_mdata, tmp_path):
    # An integer or boolean matrix cannot hold NaN, so its failing cells are emptied in a float matrix.
    precursor = wide_precursor_mdata["precursor"]
    precursor.layers["fragment_count"] = np.array([[6, 5, 4, 0, 3, 0], [7, 0, 3, 8, 0, 2]], dtype="int64")
    precursor.layers["is_proteotypic"] = np.array(
        [[True, True, False, False, True, False], [True, False, False, True, False, True]]
    )

    filtered = mm.pp.filter(wide_precursor_mdata, "precursor", on="layers", column="q_value", keep="lt", value=0.01)

    # AAK3 and YYR2 are removed; CCR2 fails in run2, DDK2 and XXK2 have no identification in one run.
    expected_fragment_count = np.array([[6.0, 4.0, np.nan, 3.0], [7.0, np.nan, 8.0, np.nan]])
    expected_is_proteotypic = np.array([[1.0, 0.0, np.nan, 1.0], [1.0, np.nan, 1.0, np.nan]])
    for layers in (filtered["precursor"].layers, _write_and_read_h5mu(filtered, tmp_path)["precursor"].layers):
        np.testing.assert_array_equal(layers["fragment_count"], expected_fragment_count)
        np.testing.assert_array_equal(layers["is_proteotypic"], expected_is_proteotypic)
        assert layers["fragment_count"].dtype == np.float64
        assert layers["is_proteotypic"].dtype == np.float64

    # The input keeps its own values and dtypes.
    assert precursor.layers["fragment_count"].dtype == np.int64
    assert precursor.layers["is_proteotypic"].dtype == np.bool_


def _write_and_read_h5mu(mdata, directory):
    path = directory / "filtered.h5mu"
    mdata.write_h5mu(path)
    return mm.read_h5mu(path)


def test_filter_on_layers_never_passes_a_cell_an_earlier_layer_filter_emptied(wide_precursor_mdata):
    precursor = wide_precursor_mdata["precursor"]
    precursor.layers["fragment_count"] = np.array([[2, 5, 4, 0, 5, 0], [7, 0, 3, 8, 0, 5]], dtype="int64")

    score_filtered = mm.pp.filter(wide_precursor_mdata, "precursor", on="layers", column="q_value", keep="lt", value=0.01)
    filtered = mm.pp.filter(score_filtered, "precursor", on="layers", column="fragment_count", keep="le", value=3)

    # CCR2 holds 3 fragments in run2, but that identification failed the score filter: its cell was
    # emptied in every layer, so it cannot pass a later condition and keep CCR2.
    assert filtered["precursor"].var_names.tolist() == ["AAK2"]
    np.testing.assert_array_equal(filtered["precursor"].X, np.array([[10.0], [np.nan]], dtype="float32"))


def test_filter_on_layers_refuses_a_layer_of_strings(wide_precursor_mdata):
    # A string matrix has no missing value that an h5mu file can store, so its cells cannot be emptied.
    wide_precursor_mdata["precursor"].layers["note"] = np.array(
        [["a", "b", "c", "", "g", ""], ["d", "", "e", "f", "", "h"]], dtype=object
    )
    with pytest.raises(ValueError, match=r"precursor\.layers\['note'\] \(dtype object\) cannot hold an emptied cell"):
        mm.pp.filter(wide_precursor_mdata, "precursor", on="layers", column="q_value", keep="lt", value=0.01)


def test_filter_workflow_replays_and_generates_script(wide_precursor_mdata, tmp_path):
    source = tmp_path / "wide.h5mu"
    wide_precursor_mdata["precursor"].var["charge"] = [2, 3, 2, 2, 2, 2]
    wide_precursor_mdata.write_h5mu(source)
    with mm.pv.options(hashing=True):
        original = mm.pv.log(mm.read_h5mu)(source)
        out = mm.pp.filter(original, "precursor", on="layers", column="q_value", keep="lt", value=0.01)
        out = mm.pp.filter(out, "precursor", on="var", column="charge", keep="eq", value=2)
    assert out["precursor"].var_names.tolist() == ["AAK2", "CCR2", "DDK2", "XXK2"]
    assert [event["function"] for event in get_log(out)["events"][-2:]] == ["filter", "filter"]
    assert mm.pv.compute_hash(mm.pv.replay(out, verify=True)) == mm.pv.compute_hash(out)
    namespace = {}
    exec(mm.pv.to_script(out, verify=True), namespace)
    assert mm.pv.compute_hash(namespace["mdata"]) == mm.pv.compute_hash(out)


def _files_blamed_for_the_filter_deprecation(recorded) -> list[str]:
    return [warning.filename for warning in recorded if "use msmu.pp.filter instead" in str(warning.message)]


def test_add_filter_warns_that_it_is_deprecated_at_the_callers_line(filter_mdata):
    with pytest.warns(DeprecationWarning, match="add_filter is deprecated; use msmu.pp.filter instead") as recorded:
        mm.pp.add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0)

    # Python shows a DeprecationWarning by default only when it points at the caller's own code, so it
    # must not be attributed to the provenance wrapper around the function.
    assert _files_blamed_for_the_filter_deprecation(recorded) == [__file__]


def test_apply_filter_warns_that_it_is_deprecated_at_the_callers_line(filter_mdata):
    with pytest.warns(DeprecationWarning, match="add_filter is deprecated"):
        marked = mm.pp.add_filter(filter_mdata, modality="psm", column="score", keep="gt", value=15.0)

    with pytest.warns(DeprecationWarning, match="apply_filter is deprecated; use msmu.pp.filter instead") as recorded:
        mm.pp.apply_filter(marked, modality="psm")

    assert _files_blamed_for_the_filter_deprecation(recorded) == [__file__]


def test_filter_does_not_warn_about_deprecation(filter_mdata):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        mm.pp.filter(filter_mdata, "psm", on="var", column="score", keep="gt", value=15.0)

    assert _files_blamed_for_the_filter_deprecation(recorded) == []


def test_a_filter_on_PEP_recorded_before_0_5_replays_on_pep(wide_precursor_mdata, tmp_path):
    source = tmp_path / "wide.h5mu"
    wide_precursor_mdata.write_h5mu(source)
    with mm.pv.options(hashing=True):
        original = mm.pv.log(mm.read_h5mu)(source)
        out = mm.pp.filter(original, "precursor", on="layers", column="pep", keep="lt", value=0.035)
    history = get_log(out)
    history["events"][-1]["parameters"]["column"] = "PEP"  # as msmu recorded it before 0.5

    replayed = mm.pv.replay(history, verify=False)

    assert replayed["precursor"].var_names.tolist() == out["precursor"].var_names.tolist()
