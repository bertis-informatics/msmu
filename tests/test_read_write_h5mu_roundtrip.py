"""Production ``write_h5mu`` robustness: a reader MuData must round-trip through .h5mu unaided.

Regression for the latent h5mu-serialisation bug found while building reader parity goldens. Two
independent failure modes on the anndata-0.13 / pandas-3 stack:

1. A vendor column carried into ``.var`` with ``extra_columns`` keeps the engine's name, and
   MaxQuant's ``MS/MS Scan Number`` (like FragPipe's ``Observed M/Z``) contains a ``/``, which h5py
   forbids as a dataset key -- the reader writes it under an h5-safe name.
2. The reader frames (polars -> pandas) carry pandas nullable / Arrow-backed string columns
   (including the obs/var index) that anndata refuses to write under ``infer_string=False`` unless
   ``anndata.settings.allow_write_nullable_strings`` is opted in.

These tests exercise the PUBLIC path (``read_maxquant`` -> ``mdata.write_h5mu`` -> ``read_h5mu``)
WITHOUT the parity helper and WITHOUT setting any anndata flag by hand, so they prove production is
self-sufficient: importing msmu must be enough.
"""

import anndata
import numpy as np
import pandas as pd
import pytest

import msmu as mm

from _parity_helpers import assert_reader_mdata_equal

PLEX = 6
SCAN_COLUMN = "MS/MS Scan Number"


def _write_maxquant_tmt_file(path, scan_numbers) -> None:
    """Minimal MaxQuant TMT msms table (mirrors tests/test_read_write_maxquant_null_scan.py)."""
    n_rows = len(scan_numbers)
    frame = pd.DataFrame(
        {
            "Type": ["MULTI-MSMS"] * n_rows,
            "Reverse": [None] * n_rows,
            "Potential contaminant": [None] * n_rows,
            "Proteins": [f"sp|P{10000 + i}|X{i}_HUMAN" for i in range(n_rows)],
            "Leading proteins": [f"sp|P{10000 + i}|X{i}_HUMAN" for i in range(n_rows)],
            "Leading razor protein": [f"sp|P{10000 + i}|X{i}_HUMAN" for i in range(n_rows)],
            "Sequence": [f"PEPTIDEK{i}" for i in range(n_rows)],
            "Modified sequence": [f"_PEPTIDEK{i}_" for i in range(n_rows)],
            "Length": [9] * n_rows,
            "Missed cleavages": [0] * n_rows,
            "Charge": [2] * n_rows,
            "Raw file": ["raw_0"] * n_rows,
            SCAN_COLUMN: scan_numbers,
            "Retention time": [10.0 + i for i in range(n_rows)],
            "PEP": [0.001] * n_rows,
            "Score": [100.0] * n_rows,
        }
    )
    for channel in range(1, PLEX + 1):
        frame[f"Reporter intensity corrected {channel}"] = np.arange(1, n_rows + 1, dtype=float) * channel
    frame.to_csv(path, sep="\t", index=False)


@pytest.mark.parametrize(
    "scan_numbers, case",
    [
        (["101", "102", "103"], "all-integer scans"),
        (["101", "", "103"], "one null scan"),
    ],
)
def test_reader_write_h5mu_round_trips(tmp_path, scan_numbers, case):
    """read -> write_h5mu -> read_h5mu succeeds and preserves .X, var and varm."""
    source = tmp_path / "msms.txt"
    _write_maxquant_tmt_file(source, scan_numbers)

    mdata = mm.read(str(source), software="maxquant", extra_columns=[SCAN_COLUMN])
    assert mdata["psm"].shape == (PLEX, len(scan_numbers)), f"features lost before write ({case})"
    assert "search_result" not in mdata["psm"].varm, "the raw table is no longer kept"

    out = tmp_path / "out.h5mu"
    mdata.write_h5mu(str(out))  # must not raise: the production path is self-sufficient
    assert out.exists()

    restored = mm.read_h5mu(str(out))

    # .X (NaN-aware), obs/var names and every var column survive the round-trip.
    assert_reader_mdata_equal(restored, mdata)

    # The carried column survived under its h5-safe name.
    assert not any("/" in str(col) for col in restored["psm"].var.columns)
    assert "MS_MS Scan Number" in restored["psm"].var.columns
    assert SCAN_COLUMN not in restored["psm"].var.columns


def test_importing_msmu_opts_into_nullable_string_writes():
    """Importing msmu makes write_h5mu robust to infer_string=False (task failure mode 2)."""
    assert anndata.settings.allow_write_nullable_strings is True


@pytest.mark.parametrize("reader", ["read_maxquant", "read"])
def test_extra_columns_of_only_missing_values_write_to_h5mu(tmp_path, reader):
    """A vendor column with no value in any row (MaxQuant's ``Potential contaminant`` in a table
    without contaminants) and a true/false column with gaps must survive ``write_h5mu``."""
    source = tmp_path / "msms.txt"
    _write_maxquant_tmt_file(source, ["101", "102", "103"])
    table = pd.read_csv(source, sep="\t")
    table["Flag"] = ["true", None, "false"]
    table.to_csv(source, sep="\t", index=False)
    extra_columns = ["Potential contaminant", "Flag"]
    if reader == "read_maxquant":
        mdata = mm.read_maxquant(str(source), label="tmt", acquisition="dda", extra_columns=extra_columns)
    else:
        mdata = mm.read(str(source), software="maxquant", extra_columns=extra_columns)
    var = mdata["psm"].var
    assert var["Potential contaminant"].isna().all()
    assert var["Flag"].tolist()[0] is True and var["Flag"].tolist()[2] is False and pd.isna(var["Flag"].tolist()[1])

    target = tmp_path / "out.h5mu"
    mdata.write_h5mu(target)
    reloaded = mm.read_h5mu(target)["psm"].var
    assert reloaded["Potential contaminant"].isna().all()
    assert reloaded["Flag"].tolist()[0] is True and pd.isna(reloaded["Flag"].tolist()[1])


def test_read_h5mu_renames_the_pep_of_a_file_written_before_0_5(tmp_path, caplog):
    import anndata as ad
    import mudata as md
    import numpy as np

    psm = ad.AnnData(
        X=np.ones((2, 2)),
        obs=pd.DataFrame(index=["s1", "s2"]),
        var=pd.DataFrame({"PEP": [0.01, 0.02], "q_value": [0.01, 0.01]}, index=["f1", "f2"]),
    )
    precursor = ad.AnnData(X=np.ones((2, 1)), obs=pd.DataFrame(index=["s1", "s2"]), var=pd.DataFrame(index=["p1"]))
    precursor.layers["PEP"] = np.full((2, 1), 0.03)
    path = tmp_path / "old.h5mu"
    md.MuData({"psm": psm, "precursor": precursor}).write_h5mu(path)

    with caplog.at_level("WARNING", logger="msmu"):
        mdata = mm.read_h5mu(path)

    assert mdata["psm"].var.columns.tolist() == ["pep", "q_value"]
    assert "pep" in mdata["precursor"].layers and "PEP" not in mdata["precursor"].layers
    assert "Renamed 'PEP' to 'pep' in psm, precursor" in caplog.text
