"""``read_maxquant(label="tmt")`` names the reporter channels by the order of their column number.

MaxQuant numbers ``Reporter intensity corrected`` from 1 since 1.6.3.3 and from 0 before; the
0-based file used to get every channel shifted by one label, with the last column left under its
own name. Both numberings must read as ``read_search_result(software="maxquant")`` does.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import msmu as mm
from msmu._read_write._base_reader import VAR_COLUMNS_IN_ORDER

PLEX = 6
TMT6_LABELS = ["TMT126", "TMT127", "TMT128", "TMT129", "TMT130", "TMT131"]
ROWS = 4


def _write_evidence(path: Path, first_reporter_number: int) -> None:
    """Four PSMs over one run; reporter column ``k`` (by position) holds ``1000 * (k + 1) + row``."""
    frame = pd.DataFrame(
        {
            "Type": ["MULTI-MSMS"] * ROWS,
            "Reverse": [None] * ROWS,
            "Potential contaminant": [None] * ROWS,
            "Proteins": [f"sp|P{10000 + i}|X{i}_HUMAN" for i in range(ROWS)],
            "Leading proteins": [f"sp|P{10000 + i}|X{i}_HUMAN" for i in range(ROWS)],
            "Leading razor protein": [f"sp|P{10000 + i}|X{i}_HUMAN" for i in range(ROWS)],
            "Sequence": [f"PEPTIDEK{'ABCD'[i]}" for i in range(ROWS)],
            "Modified sequence": [f"_PEPTIDEK{'ABCD'[i]}_" for i in range(ROWS)],
            "Length": [9] * ROWS,
            "Missed cleavages": [0] * ROWS,
            "Charge": [2] * ROWS,
            "Raw file": ["raw_0"] * ROWS,
            "MS/MS Scan Number": [str(101 + i) for i in range(ROWS)],
            "Retention time": [10.0 + i for i in range(ROWS)],
            "PEP": [0.001] * ROWS,
            "Score": [100.0] * ROWS,
            "Intensity": [1000.0] * ROWS,
            "Mass": [1000.0] * ROWS,
        }
    )
    for position, reporter_number in enumerate(range(first_reporter_number, first_reporter_number + PLEX)):
        frame[f"Reporter intensity corrected {reporter_number}"] = 1000.0 * (position + 1) + np.arange(ROWS)
    frame.to_csv(path, sep="\t", index=False)


def _expected_channel_values(psm) -> dict[str, float]:
    return {channel: float(np.asarray(psm[channel, psm.var_names[0]].X).ravel()[0]) for channel in psm.obs_names}


@pytest.mark.parametrize("first_reporter_number", [1, 0], ids=["1-based", "0-based"])
def test_reporter_columns_are_named_by_their_number_order(tmp_path, first_reporter_number):
    path = tmp_path / "evidence.txt"
    _write_evidence(path, first_reporter_number)

    psm = mm.read_maxquant(str(path), label="tmt", acquisition="dda")["psm"]

    assert list(psm.obs_names) == TMT6_LABELS
    assert _expected_channel_values(psm) == {label: 1000.0 * (k + 1) for k, label in enumerate(TMT6_LABELS)}


def test_read_maxquant_equals_read_search_result_on_a_0_based_file(tmp_path):
    path = tmp_path / "evidence.txt"
    _write_evidence(path, 0)

    reference = mm.read_search_result(str(path), software="maxquant")["psm"]
    legacy = mm.read_maxquant(str(path), label="tmt", acquisition="dda")["psm"]

    assert list(legacy.obs_names) == list(reference.obs_names)
    np.testing.assert_allclose(np.asarray(legacy.X), np.asarray(reference.X))
    shared_columns = [column for column in VAR_COLUMNS_IN_ORDER if column in legacy.var and column in reference.var]
    assert "decoy" in shared_columns and "scan_num" in shared_columns
    for column in shared_columns:
        pd.testing.assert_series_equal(
            legacy.var[column],
            reference.var[column],
            check_dtype=False,
            check_categorical=False,
            check_index=False,
            check_names=False,
            obj=column,
        )
