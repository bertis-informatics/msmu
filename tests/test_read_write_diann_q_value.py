"""DIA-NN's q_value is the run-specific Q.Value in both readers (BID-588).

The bundled report was searched with match-between-runs, so its Lib.Q.Value is non-zero: the
readers used to take it (or Global.Q.Value) as q_value. A row is one run's precursor, so q_value is
that run's Q.Value; the experiment-wide and library q-values come only with extra_columns.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import msmu as mm

REPORT = Path(__file__).resolve().parents[1] / "data" / "diann_dia" / "diann" / "report.parquet"


@pytest.fixture(scope="module")
def expected_q_values() -> dict[str, float]:
    report = pl.read_parquet(REPORT, columns=["Run", "Precursor.Id", "Q.Value", "Global.Q.Value", "Lib.Q.Value"])
    # The report tells the three apart, or this test could not see which one was read.
    assert (report["Q.Value"] != report["Global.Q.Value"]).any()
    assert (report["Q.Value"] != report["Lib.Q.Value"]).any()
    return dict(zip((report["Run"] + "." + report["Precursor.Id"]).to_list(), report["Q.Value"].to_list()))


def test_read_takes_the_run_specific_q_value():
    var = mm.read(REPORT, software="diann")["psm"].var
    assert "Global.Q.Value" not in var.columns and "Lib.Q.Value" not in var.columns
    # read indexes a precursor by run, peptide and charge, so the values are compared as a multiset.
    report = pl.read_parquet(REPORT, columns=["Q.Value"])
    assert len(var) == report.height
    np.testing.assert_allclose(np.sort(var["q_value"].to_numpy(dtype=float)), np.sort(report["Q.Value"].to_numpy()))


def test_read_diann_takes_the_run_specific_q_value(expected_q_values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        var = mm.read_diann(REPORT)["psm"].var
    observed = {key: var.loc[key, "q_value"] for key in var.index}
    assert observed.keys() == expected_q_values.keys()
    np.testing.assert_allclose(
        [observed[key] for key in expected_q_values], list(expected_q_values.values()), rtol=1e-6
    )


def test_global_q_value_comes_with_extra_columns():
    var = mm.read(REPORT, software="diann", extra_columns=["Global.Q.Value", "Global.PG.Q.Value"])["psm"].var
    report = pl.read_parquet(REPORT, columns=["Global.Q.Value"])
    np.testing.assert_allclose(
        np.sort(var["Global.Q.Value"].to_numpy(dtype=float)), np.sort(report["Global.Q.Value"].to_numpy())
    )
    assert "Global.PG.Q.Value" in var.columns
