from msmu._provenance import get_log
import inspect
import logging
from pathlib import Path

import pandas as pd
import pytest
from mudata import MuData

from msmu._read_write import _reader_registry as rr


def _dummy_mdata() -> MuData:
    from anndata import AnnData
    import numpy as np

    adata = AnnData(
        X=np.array([[1.0]]),
        obs=pd.DataFrame(index=["s1"]),
        var=pd.DataFrame(index=["f1"]),
    )
    return MuData({"psm": adata})


def _dummy_convert(self, file_paths, max_workers=4):
    return file_paths[0], pd.DataFrame()


class _DummyReader:
    def __init__(self, *args, **kwargs):
        pass

    def read(self):
        logging.getLogger("msmu.test").info("reader log")
        return _dummy_mdata()


def _assert_cmd(mdata: MuData, expected_function: str):
    assert "_log" in mdata.uns
    entry = get_log(mdata)["events"][0]
    assert entry["function"] == expected_function
    assert entry["environment_id"] in get_log(mdata)["environments"]
    payload = entry["parameters"]
    assert isinstance(payload, dict)
    assert "stdout" not in entry


def test_read_h5mu_does_not_create_log(monkeypatch):
    expected = _dummy_mdata()
    monkeypatch.setattr(rr.md, "read_h5mu", lambda _: expected)
    out = rr.read_h5mu(Path("dummy.h5mu"))
    assert out is expected
    assert "_log" not in out.uns


def test_import_readers_do_not_accept_sdrf_metadata_parameters():
    readers = [
        rr.read_sage,
        rr.read_diann,
        rr.read_maxquant,
        rr.read_fragpipe,
        rr.read_delpi,
    ]

    for reader in readers:
        parameters = inspect.signature(reader).parameters
        assert "sdrf_file" not in parameters
        assert "validate_sdrf" not in parameters


def test_read_sdrf_accepts_sdrf_file_and_validation_parameter():
    readers = [
        rr.read_sdrf,
    ]

    for reader in readers:
        parameters = inspect.signature(reader).parameters
        assert "sdrf_path" not in parameters
        assert "sdrf_file" in parameters
        assert parameters["validate_sdrf"].default is True


def test_read_sage_logs_first_command(monkeypatch):
    monkeypatch.setattr(rr.SearchResultDataFrameConverter, "convert", _dummy_convert)
    monkeypatch.setattr(rr, "TmtSageReader", _DummyReader)
    out = rr.read_sage("id.tsv", label="tmt", quantification_file="quant.tsv")
    _assert_cmd(out, "read_sage")


def test_read_sage_label_free_without_quant_logs_first_command(monkeypatch):
    monkeypatch.setattr(rr.SearchResultDataFrameConverter, "convert", _dummy_convert)
    monkeypatch.setattr(rr, "LfqSageReader", _DummyReader)
    out = rr.read_sage("id.tsv", label="label_free")
    _assert_cmd(out, "read_sage")


def test_read_diann_logs_first_command(monkeypatch):
    monkeypatch.setattr(rr.SearchResultDataFrameConverter, "convert", _dummy_convert)
    monkeypatch.setattr(rr, "DiannReader", _DummyReader)
    out = rr.read_diann("id.tsv")
    _assert_cmd(out, "read_diann")


def test_read_diann_rejects_removed_sdrf_file_parameter(monkeypatch):
    monkeypatch.setattr(rr.SearchResultDataFrameConverter, "convert", _dummy_convert)
    monkeypatch.setattr(rr, "DiannReader", _DummyReader)

    import pytest

    with pytest.raises(TypeError, match="sdrf_file"):
        rr.read_diann("id.tsv", sdrf_file="meta.sdrf.tsv")


def test_read_diann_protein_group_not_implemented():
    import pytest

    with pytest.raises(NotImplementedError):
        rr.read_diann("id.tsv", level="protein_group")


def test_read_maxquant_logs_first_command(monkeypatch):
    monkeypatch.setattr(rr.MaxQuantDataFrameConverter, "convert", _dummy_convert)
    monkeypatch.setattr(rr, "MaxTmtReader", _DummyReader)
    out = rr.read_maxquant("id.tsv", label="tmt", acquisition="dda")
    _assert_cmd(out, "read_maxquant")


def test_read_fragpipe_logs_first_command(monkeypatch):
    monkeypatch.setattr(rr.SearchResultDataFrameConverter, "convert", _dummy_convert)
    monkeypatch.setattr(rr, "TmtFragPipeReader", _DummyReader)
    out = rr.read_fragpipe("id.tsv", label="tmt", acquisition="dda")
    _assert_cmd(out, "read_fragpipe")


# --- the engine-specific readers are deprecated ---------------------------------------------------

DELPI_CURRENT_RESULTS = Path(__file__).resolve().parents[1] / "data" / "delpi" / "pmsm_results.tsv"


def _files_blamed_for_the_reader_deprecation(recorded) -> list[str]:
    return [warning.filename for warning in recorded if "is deprecated" in str(warning.message)]


@pytest.mark.parametrize(
    ("call", "converter", "reader_name", "expected_replacement"),
    [
        (
            lambda: rr.read_sage("id.tsv", label="tmt", quantification_file="quant.tsv"),
            "SearchResultDataFrameConverter",
            "TmtSageReader",
            'read_search_result(identification_file, software="sage", quantification_file=quantification_file)',
        ),
        (
            lambda: rr.read_sage("id.tsv", label="label_free"),
            "SearchResultDataFrameConverter",
            "LfqSageReader",
            'read_search_result(identification_file, software="sage")',
        ),
        (
            lambda: rr.read_diann("id.parquet"),
            "SearchResultDataFrameConverter",
            "DiannReader",
            'read_search_result(identification_file, software="diann")',
        ),
        (
            lambda: rr.read_maxquant("evidence.txt", label="tmt", acquisition="dda"),
            "MaxQuantDataFrameConverter",
            "MaxTmtReader",
            'read_search_result(identification_file, software="maxquant")',
        ),
        (
            lambda: rr.read_maxquant("evidence.txt", label="label_free", acquisition="dda"),
            "MaxQuantDataFrameConverter",
            "MaxLfqReader",
            'read_search_result(identification_file, software="maxquant") and mm.pp.to_peptide for the peptide table',
        ),
        (
            lambda: rr.read_fragpipe("psm.tsv", label="label_free", acquisition="dda", quantification_file="cmp.tsv"),
            "SearchResultDataFrameConverter",
            "LfqFragPipeReader",
            'read_search_result(identification_file, software="fragpipe", quantification_file=quantification_file)',
        ),
        (
            lambda: rr.read_delpi("pmsm_results.tsv"),
            "SearchResultDataFrameConverter",
            "DelpiReader",
            'read_search_result(identification_file, software="delpi")',
        ),
    ],
    ids=["sage_tmt", "sage_lfq", "diann", "maxquant_tmt", "maxquant_lfq", "fragpipe_lfq", "delpi"],
)
def test_engine_specific_readers_warn_that_they_are_deprecated_at_the_callers_line(
    monkeypatch, call, converter, reader_name, expected_replacement
):
    monkeypatch.setattr(getattr(rr, converter), "convert", _dummy_convert)
    monkeypatch.setattr(rr, reader_name, _DummyReader)

    with pytest.warns(DeprecationWarning, match="will be removed in the next breaking release") as recorded:
        out = call()

    assert isinstance(out, MuData)
    messages = [str(warning.message) for warning in recorded if "is deprecated" in str(warning.message)]
    assert len(messages) == 1
    assert messages[0].endswith(f"use {expected_replacement} instead.")
    # Python shows a DeprecationWarning by default only when it points at the caller's own code, so it
    # must not be attributed to the provenance wrapper around the reader.
    assert _files_blamed_for_the_reader_deprecation(recorded) == [__file__]


def test_read_delpi_refuses_delpi_s_current_output_and_names_read_search_result():
    with pytest.raises(ValueError, match=r"current output.*ms2_quantity.*read_search_result\(.*software='delpi'\)"):
        rr.read_delpi(DELPI_CURRENT_RESULTS)
