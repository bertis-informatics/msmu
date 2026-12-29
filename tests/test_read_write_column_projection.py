"""``mm.read`` reads only the columns the rule looks at, and the result is what reading every column gives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

import msmu as mm
from msmu._read_write._base_reader import SearchResultDataFrameConverter

from test_read_write_local_curation import _fragpipe_combined_modified_peptide, _fragpipe_psm, _maxquant_evidence

DATA = Path(__file__).resolve().parents[1] / "data"


def _dense(X) -> np.ndarray:
    return np.asarray(X.todense() if hasattr(X, "todense") else X, dtype=float)


def _read_every_column(monkeypatch, *args, **kwargs):
    """``mm.read`` as it was before the projection: every column of the table read."""
    convert = SearchResultDataFrameConverter.convert

    def convert_everything(self, file_paths, max_workers=4, columns=None):
        return convert(self, file_paths, max_workers=max_workers)

    with monkeypatch.context() as patch:
        patch.setattr(SearchResultDataFrameConverter, "convert", convert_everything)
        return mm.read(*args, **kwargs)


def _assert_same_read(projected, full) -> None:
    assert list(projected.mod) == list(full.mod)
    for name in full.mod:
        ours, theirs = projected[name], full[name]
        pd.testing.assert_frame_equal(ours.var, theirs.var)
        pd.testing.assert_frame_equal(ours.obs, theirs.obs)
        np.testing.assert_array_equal(_dense(ours.X), _dense(theirs.X))
        uns = lambda adata: {key: value for key, value in adata.uns.items() if not key.startswith("_")}  # noqa: E731
        assert repr(uns(ours)) == repr(uns(theirs)), name


def _write_fixture(tmp_path: Path, case: str) -> tuple[str, dict]:
    """A table of each kind the shipped and APB rules read, with the arguments ``mm.read`` takes for it."""
    if case == "diann":
        return str(DATA / "diann_dia" / "diann" / "report.parquet"), {"software": "diann"}
    if case == "sage_tmt":
        return str(DATA / "sage_tmt" / "sage" / "results.sage.tsv"), {
            "software": "sage",
            "quantification_file": str(DATA / "sage_tmt" / "sage" / "tmt.tsv"),
        }
    if case == "sage_lfq":
        return str(DATA / "sage_lfq" / "sage" / "results.sage.tsv"), {
            "software": "sage",
            "quantification_file": str(DATA / "sage_lfq" / "sage" / "lfq.tsv"),
        }
    if case == "delpi":
        return str(DATA / "delpi" / "pmsm_results.tsv"), {"software": "delpi"}
    if case == "maxquant_lfq":
        return str(_maxquant_evidence(tmp_path / "evidence.txt")), {"software": "maxquant"}
    if case == "maxquant_tmt":
        return str(_maxquant_evidence(tmp_path / "evidence.txt", channels=6)), {"software": "maxquant"}
    if case == "fragpipe_tmt":
        return str(_fragpipe_psm(tmp_path / "psm.tsv", channels=("126", "127N", "128C"))), {"software": "fragpipe"}
    if case == "fragpipe_lfq":
        quantity = _fragpipe_combined_modified_peptide(tmp_path / "combined_modified_peptide.tsv")
        return str(_fragpipe_psm(tmp_path / "psm.tsv")), {"software": "fragpipe", "quantification_file": str(quantity)}
    raise ValueError(case)


CASES = ["diann", "sage_tmt", "sage_lfq", "delpi", "maxquant_lfq", "maxquant_tmt", "fragpipe_tmt", "fragpipe_lfq"]


@pytest.mark.parametrize("case", CASES)
def test_reading_the_rule_columns_equals_reading_every_column(tmp_path, monkeypatch, case):
    path, arguments = _write_fixture(tmp_path, case)
    _assert_same_read(mm.read(path, **arguments), _read_every_column(monkeypatch, path, **arguments))


def test_the_columns_no_rule_names_are_not_read(monkeypatch):
    path = str(DATA / "diann_dia" / "diann" / "report.parquet")
    read_columns: list[list[str]] = []
    convert = SearchResultDataFrameConverter.convert

    def spy(self, file_paths, max_workers=4, columns=None):
        merged_path, frame = convert(self, file_paths, max_workers=max_workers, columns=columns)
        read_columns.append(frame.columns)
        return merged_path, frame

    monkeypatch.setattr(SearchResultDataFrameConverter, "convert", spy)
    mm.read(path, software="diann", extra_columns=["Precursor.Mz"])

    header = pl.read_parquet_schema(path).names()
    (columns,) = read_columns
    assert "Precursor.Mz" in columns  # an extra column asked for is read
    assert "Genes.MaxLFQ" not in columns and "Ms1.Area" not in columns
    assert len(columns) < len(header) // 4
    assert columns == [name for name in header if name in set(columns)]  # in the table's order


def test_extra_columns_are_read_and_carried(tmp_path, monkeypatch):
    path = str(_fragpipe_psm(tmp_path / "psm.tsv", channels=("126", "127N", "128C")))
    header = SearchResultDataFrameConverter().header([path])
    extra = [name for name in header if name in ("Hyperscore", "Calibrated Observed Mass", "Assigned Modifications")]
    assert extra
    projected = mm.read(path, software="fragpipe", extra_columns=extra)
    full = _read_every_column(monkeypatch, path, software="fragpipe", extra_columns=extra)
    _assert_same_read(projected, full)


def test_an_extra_column_the_table_lacks_is_still_refused():
    path = str(DATA / "diann_dia" / "diann" / "report.parquet")
    with pytest.raises(ValueError, match="not in the table header"):
        mm.read(path, software="diann", extra_columns=["No.Such.Column"])


def test_files_that_differ_in_an_optional_column_merge(tmp_path, monkeypatch):
    """A multi-file read where one file lacks a column the rule names reads each file's own columns."""
    report = pl.read_parquet(DATA / "diann_dia" / "diann" / "report.parquet")
    runs = report.get_column("Run").unique(maintain_order=True).to_list()
    first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
    report.filter(pl.col("Run").is_in(runs[:3])).write_parquet(first)
    report.filter(pl.col("Run").is_in(runs[3:])).drop("Lib.Q.Value").write_parquet(second)

    files = [str(first), str(second)]
    _assert_same_read(mm.read(files, software="diann"), _read_every_column(monkeypatch, files, software="diann"))


@pytest.mark.parametrize("suffix, separator", [(".tsv", "\t"), (".csv", ",")])
def test_a_text_header_names_columns_as_the_read_does(tmp_path, suffix, separator):
    path = tmp_path / f"table{suffix}"
    path.write_text(separator.join(["a", "b", "a", "", "c"]) + "\n" + separator.join(["1", "2", "3", "4", "5"]) + "\n")
    converter = SearchResultDataFrameConverter()
    header = converter.header([str(path)])
    _, every = converter.convert([str(path)])
    assert header == every.columns

    _, some = converter.convert([str(path)], columns=[header[2], "c", "missing"])
    assert some.columns == [header[2], "c"]
    assert some.row(0) == (3, 5)


def test_a_dataframe_input_is_projected_too():
    frame = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
    converter = SearchResultDataFrameConverter()
    assert converter.header([frame]) == ["a", "b", "c"]
    _, some = converter.convert([frame], columns={"c", "a"})
    assert some.columns == ["a", "c"]
