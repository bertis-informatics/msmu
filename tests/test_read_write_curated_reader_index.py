"""The curated reader's feature index: ``<run>.<feature id>``, numbered only where rows repeat it.

Repeats are found on the index string, and a table without repeats takes the plain index without
the numbering's window functions. That the plain index equals the engine-specific readers' on the
shipped samples is covered by the equivalence tests already in place:
``test_read_search_result_equals_read_diann_on_the_tutorial_report`` (precursor index, needs
apb-catalog) and ``test_read_search_result_equals_read_sage_lfq_on_the_sample`` in
``test_read_write_curated_reader.py``, ``test_read_search_result_equals_read_sage_on_the_sample``
and ``test_read_search_result_equals_read_sage_tmt_on_the_sample`` (scan index) in
``test_read_write_local_curation.py``. The numbering of a table that does repeat a run's feature
is ``test_rows_repeating_a_run_feature_are_kept_under_a_numbered_index`` and, on a Sage table
with two PSMs of one scan, ``test_read_search_result_refuses_repeated_scans_next_to_a_scan_level_quantity_table``
in the same files.
"""

from __future__ import annotations

import numpy as np

from test_read_write_curated_reader import THREE_ROWS, _curation, _read, _table


def test_a_table_without_repeats_is_indexed_run_dot_feature_id_as_spelled():
    psm = _read(_table(THREE_ROWS), _curation())

    assert list(psm.var_names) == [f"{run}.{peptide}{charge}" for run, peptide, charge, _, _ in THREE_ROWS]
    assert psm.uns["curation"]["duplicate_feature_rows"] == 0


def test_rows_of_different_runs_that_spell_one_index_are_numbered_apart():
    # Run "a.b" with feature "c" and run "a" with feature "b.c" both spell "a.b.c": the repeat is
    # seen on the index string, so neither row loses its place in var or in X.
    rows = [("a.b", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 10.0), ("a", "QQQK", 3, "sp|P22222|B_HUMAN", 20.0)]
    frame = _table(rows, pmsm_index=["c", "b.c"])
    curation = _curation(feature_id_column="pmsm_index")

    psm = _read(frame, curation)

    assert list(psm.var_names) == ["a.b.c.1", "a.b.c.2"]
    assert psm.var_names.is_unique
    assert psm.var["filename"].tolist() == ["a.b", "a"]
    assert psm.uns["curation"]["duplicate_feature_rows"] == 2
    assert list(psm.obs_names) == ["a", "a.b"]
    assert np.allclose(psm.X.toarray(), [[0.0, 20.0], [10.0, 0.0]])


def test_the_same_run_repeating_a_feature_is_numbered_and_counted_once_per_row():
    rows = [
        ("a", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 10.0),
        ("a", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 20.0),
        ("a", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 30.0),
        ("b", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 40.0),
    ]
    psm = _read(_table(rows), _curation())

    # Every row of the repeated feature is counted, not the repeats beyond the first.
    assert list(psm.var_names) == ["a.PEPTIDEK2.1", "a.PEPTIDEK2.2", "a.PEPTIDEK2.3", "b.PEPTIDEK2"]
    assert psm.uns["curation"]["duplicate_feature_rows"] == 3
