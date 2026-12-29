"""The curated long reader: a curation names the columns, msmu reads the table.

The reader's own behaviour is tested on small in-memory tables with a hand-written curation and
needs no APB package; the APB provider and the equivalence with `read_diann` read apb-catalog's entries.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from msmu._read_write._rule_curation import _RuleDeclaration
from msmu._read_write._curated_reader import CuratedLongReader, select_q_value_column, stripped_sequence_by_peptide
from msmu._read_write._curation import ColumnCuration, Combine, Marking, QuantityCuration

from test_read_write_reader_registry import _DummyReader, _assert_cmd, _dummy_convert

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DIANN_REPORT = DATA_DIR / "diann_dia" / "diann" / "report.parquet"
SAGE_LFQ_RESULTS = DATA_DIR / "sage_lfq" / "sage" / "results.sage.tsv"
SAGE_LFQ_QUANTITY = DATA_DIR / "sage_lfq" / "sage" / "lfq.tsv"
DELPI_RESULTS = DATA_DIR / "delpi" / "pmsm_results.tsv"

# --- the reader on hand-written curations -------------------------------------------------------


def _curation(**fields) -> ColumnCuration:
    """A curation for a small DIA-NN-shaped table; ``fields`` replace the defaults."""
    defaults = dict(
        software_name="DIA-NN",
        software_slug="diann",
        rule_path="diann/v2/rules.json",
        software_version_pattern=r"^2\..*",
        acquisition="dia",
        identification_level="precursor",
        run_column="Run",
        feature_id_column=None,
        identification={"peptide": "Modified.Sequence", "charge": "Precursor.Charge", "proteins": "Protein.Ids"},
        q_value_candidates=(),
        intensity_column="Precursor.Quantity",
        missing_at_or_below=0.0,
        missing_sentinels=(),
        decoy=None,
        contaminant=None,
    )
    return ColumnCuration(**{**defaults, **fields})


def _quantity(**fields) -> QuantityCuration:
    """A curation for a small label-free peptide table (runs ``a`` and ``b``); ``fields`` replace the defaults."""
    defaults = dict(
        software_name="DIA-NN",
        software_slug="diann",
        rule_path="diann/quantity.json",
        software_version_pattern=r"^2\..*",
        level="peptide",
        feature_key={"peptide": "peptide"},
        sample_columns={"a.mzML": "a", "b.mzML": "b"},
        samples_are="run",
        missing_at_or_below=0.0,
        missing_sentinels=(),
    )
    return QuantityCuration(**{**defaults, **fields})


def _table(rows: list[tuple[str, str, int, str, float]], **extra_columns) -> pl.DataFrame:
    """Rows of (run, modified sequence, charge, protein group, quantity), plus any extra columns."""
    frame = pl.DataFrame(
        {
            "Run": [row[0] for row in rows],
            "Modified.Sequence": [row[1] for row in rows],
            "Precursor.Charge": [row[2] for row in rows],
            "Protein.Ids": [row[3] for row in rows],
            "Precursor.Quantity": [row[4] for row in rows],
        }
    )
    return frame.with_columns(**{name: pl.Series(values) for name, values in extra_columns.items()})


def _read(frame: pl.DataFrame, curation: ColumnCuration, **kwargs):
    return CuratedLongReader(["report.tsv"], frame, curation, **kwargs).read()["psm"]


THREE_ROWS = [
    ("a", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 10.0),
    ("a", "QQQK", 3, "sp|P22222|B_HUMAN", 20.0),
    ("b", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 30.0),
]


def test_reads_a_small_table_into_the_psm_layout():
    psm = _read(_table(THREE_ROWS), _curation())

    assert list(psm.var_names) == ["a.PEPTIDEK2", "a.QQQK3", "b.PEPTIDEK2"]
    assert list(psm.obs_names) == ["a", "b"]
    assert list(psm.var.columns) == [
        "proteins",
        "peptide",
        "stripped_peptide",
        "filename",
        "charge",
        "peptide_length",
        "decoy",
        "contaminant",
    ]
    assert psm.var["proteins"].tolist() == ["P11111", "P22222", "P11111"]
    assert psm.var["stripped_peptide"].tolist() == ["PEPTIDEK", "QQQK", "PEPTIDEK"]
    # .X is runs x features.
    assert np.allclose(psm.X.toarray(), [[10.0, 20.0, 0.0], [0.0, 0.0, 30.0]])
    assert psm.uns["curation"]["columns"]["feature_id"] == "Modified.Sequence+Precursor.Charge"
    assert psm.uns["curation"]["duplicate_feature_rows"] == 0


def test_a_float_charge_column_is_read_as_integers():
    # DIA-NN's parquet stores Precursor.Charge as a float.
    frame = _table(THREE_ROWS).with_columns(pl.col("Precursor.Charge").cast(pl.Float64))

    psm = _read(frame, _curation())

    assert psm.var["charge"].dtype.kind == "i"
    assert psm.var["charge"].tolist() == [2, 3, 2]
    assert list(psm.var_names) == ["a.PEPTIDEK2", "a.QQQK3", "b.PEPTIDEK2"]


def test_the_run_column_can_be_carried_as_an_extra_column():
    psm = _read(_table(THREE_ROWS), _curation(), extra_columns=["Run"])

    assert "Run" in psm.var.columns
    assert psm.var["Run"].tolist() == psm.var["filename"].tolist()


def test_a_raw_column_named_like_a_msmu_column_is_not_renamed_away():
    # AlphaDIA names its protein column ``proteins``; a raw -> msmu rename dictionary applied to
    # the feature frame would have renamed the raw column over msmu's own ``proteins`` column.
    frame = _table(THREE_ROWS).rename({"Protein.Ids": "proteins"})
    curation = _curation(
        identification={"peptide": "Modified.Sequence", "charge": "Precursor.Charge", "proteins": "proteins"}
    )
    psm = _read(frame, curation)

    assert psm.var["proteins"].tolist() == ["P11111", "P22222", "P11111"]


def test_optional_columns_are_present_only_when_the_curation_maps_them():
    # A PSM table's columns, as a rule document for Sage would name them; the vocabulary is fixed
    # and the curation decides which of its optional members the table fills.
    frame = _table(
        THREE_ROWS,
        scannr=[11, 12, 13],
        missed=[0, 1, 0],
        hyperscore=[30.0, 20.0, 25.0],
        expmass=[900.4, 500.2, 900.4],
        calcmass=[900.41, 500.21, 900.41],
    )
    curation = _curation(
        identification={
            "peptide": "Modified.Sequence",
            "charge": "Precursor.Charge",
            "proteins": "Protein.Ids",
            "scan_num": "scannr",
            "missed_cleavages": "missed",
            "score": "hyperscore",
            "expmass": "expmass",
            "calcmass": "calcmass",
        }
    )
    psm = _read(frame, curation)

    assert list(psm.var.columns) == [
        "proteins",
        "peptide",
        "stripped_peptide",
        "filename",
        "charge",
        "peptide_length",
        "decoy",
        "contaminant",
        "scan_num",
        "missed_cleavages",
        "expmass",
        "calcmass",
        "score",
    ]
    assert psm.var["scan_num"].tolist() == [11, 12, 13]
    assert psm.var["missed_cleavages"].tolist() == [0, 1, 0]
    assert psm.var["score"].tolist() == [30.0, 20.0, 25.0]
    assert psm.uns["curation"]["columns"]["score"] == "hyperscore"


def test_a_psm_table_is_indexed_by_run_and_scan_and_has_no_quantity():
    frame = _table(
        THREE_ROWS,
        scannr=["controllerType=0 controllerNumber=1 scan=11", "controllerType=0 controllerNumber=1 scan=12", "scan=13"],
        posterior_error=[-2.0, -1.0, 0.0],
    )
    curation = _curation(
        identification_level="psm",
        feature_id_column="scannr",
        identification={
            "peptide": "Modified.Sequence",
            "charge": "Precursor.Charge",
            "proteins": "Protein.Ids",
            "scan_num": "scannr",
            "log10_PEP": "posterior_error",
        },
        intensity_column=None,
    )
    psm = _read(frame, curation)

    assert list(psm.var_names) == ["a.11", "a.12", "b.13"]
    assert psm.var["scan_num"].tolist() == [11, 12, 13]
    assert np.allclose(psm.var["pep"].to_numpy(), [0.01, 0.1, 1.0])
    assert list(psm.obs_names) == ["a", "b"]
    assert psm.X is None  # identifications only: msmu's "no quantification" contract
    assert psm.shape == (2, 3)
    assert psm.uns["level"] == "psm"
    assert psm.uns["quantification"] is None
    assert psm.uns["curation"]["columns"]["feature_id"] == "scannr"
    assert psm.uns["curation"]["columns"]["log10_PEP"] == "posterior_error"
    assert "intensity" not in psm.uns["curation"]["columns"]


def test_a_text_scan_column_without_a_scan_token_is_refused():
    frame = _table(THREE_ROWS, scannr=["scan=11", "index=12", "scan=13"])
    curation = _curation(
        identification_level="psm",
        feature_id_column="scannr",
        identification={"peptide": "Modified.Sequence", "charge": "Precursor.Charge", "scan_num": "scannr"},
        intensity_column=None,
    )
    with pytest.raises(ValueError, match="neither a number, an mzML native id"):
        _read(frame, curation)


def _psm_curation_with_scan() -> ColumnCuration:
    return _curation(
        identification_level="psm",
        feature_id_column="scannr",
        identification={
            "peptide": "Modified.Sequence",
            "charge": "Precursor.Charge",
            "proteins": "Protein.Ids",
            "scan_num": "scannr",
        },
        intensity_column=None,
    )


def test_a_peptide_quantity_table_becomes_a_peptide_modality():
    quantity_frame = pl.DataFrame({"peptide": ["PEPTIDEK", "QQQK"], "a.mzML": [10.0, 0.0], "b.mzML": [30.0, 40.0]})
    mdata = CuratedLongReader(
        ["report.tsv"],
        _table(THREE_ROWS),
        _curation(intensity_column=None),
        quantification_file=["lfq.tsv"],
        quantification_df=quantity_frame,
        quantity=_quantity(),
    ).read()

    assert list(mdata.mod) == ["psm", "peptide"]
    psm, peptide = mdata["psm"], mdata["peptide"]
    assert psm.X is None  # the identification carries no quantity
    assert list(psm.obs_names) == ["a", "b"]
    assert list(peptide.obs_names) == ["a", "b"]
    assert list(peptide.var_names) == ["PEPTIDEK", "QQQK"]
    assert np.allclose(peptide.X, [[10.0, np.nan], [30.0, 40.0]], equal_nan=True)  # 0 is missing
    assert psm.uns["quantification"] == "diann"
    assert psm.uns["label"] == "label_free"
    assert psm.uns["curation"]["quantity"]["samples_are"] == "run"


def test_a_channel_quantity_table_becomes_the_psm_matrix_with_sdrf_channel_labels():
    frame = _table(THREE_ROWS, scannr=["scan=11", "scan=12", "scan=13"])
    quantity_frame = pl.DataFrame(
        {
            "Run": ["b", "a", "a"],
            "scannr": ["scan=13", "scan=11", "scan=12"],
            **{f"tmt_{channel}": [float(channel) * 100, float(channel), 0.0] for channel in range(1, 7)},
        }
    )
    quantity = _quantity(
        level="psm",
        feature_key={"filename": "Run", "scan_num": "scannr"},
        sample_columns={f"tmt_{channel}": str(channel) for channel in range(1, 7)},
        samples_are="channel",
    )
    psm = CuratedLongReader(
        ["report.tsv"],
        frame,
        _psm_curation_with_scan(),
        quantification_file=["tmt.tsv"],
        quantification_df=quantity_frame,
        quantity=quantity,
    ).read()["psm"]

    assert list(psm.obs_names) == ["TMT126", "TMT127", "TMT128", "TMT129", "TMT130", "TMT131"]
    assert list(psm.var_names) == ["a.11", "a.12", "b.13"]
    # Rows meet the identification through the run.scan index whatever their order in the table.
    assert np.allclose(psm.X[:, 0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert np.isnan(psm.X[:, 1]).all()
    assert np.allclose(psm.X[:, 2], [100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
    assert psm.uns["label"] == "tmt"
    assert psm.uns["level"] == "psm"


def test_a_quantity_table_that_repeats_a_key_is_refused():
    quantity_frame = pl.DataFrame({"peptide": ["PEPTIDEK", "PEPTIDEK"], "a.mzML": [1.0, 2.0], "b.mzML": [3.0, 4.0]})
    with pytest.raises(ValueError, match="repeat a peptide key"):
        CuratedLongReader(
            ["report.tsv"],
            _table(THREE_ROWS),
            _curation(intensity_column=None),
            quantification_file=["lfq.tsv"],
            quantification_df=quantity_frame,
            quantity=_quantity(),
        )


def test_a_quantity_table_is_refused_when_the_identification_carries_the_quantity():
    quantity_frame = pl.DataFrame({"peptide": ["PEPTIDEK"], "a.mzML": [1.0], "b.mzML": [2.0]})
    with pytest.raises(ValueError, match="carries the quantity"):
        CuratedLongReader(
            ["report.tsv"],
            _table(THREE_ROWS),
            _curation(),
            quantification_file=["lfq.tsv"],
            quantification_df=quantity_frame,
            quantity=_quantity(),
        )


def test_rows_the_curation_excludes_are_left_out_before_anything_is_read():
    frame = _table(THREE_ROWS, Type=["MULTI-MSMS", "MULTI-SECPEP", "MSMS"])
    psm = _read(frame, _curation(excluded_rows={"Type": ("MULTI-SECPEP",)}))

    assert list(psm.var_names) == ["a.PEPTIDEK2", "b.PEPTIDEK2"]
    assert psm.uns["curation"]["excluded_rows"] == {"Type": ["MULTI-SECPEP"]}


def test_a_coalesced_peptide_takes_the_next_column_where_the_first_is_empty():
    frame = _table(THREE_ROWS, Plain=["IGNORED", "QQQK", "IGNORED"]).with_columns(
        pl.when(pl.col("Modified.Sequence") == "QQQK").then(None).otherwise(pl.col("Modified.Sequence")).alias("Modified.Sequence")
    )
    curation = _curation(combined={"peptide": Combine("coalesce", ("Modified.Sequence", "Plain"))})
    psm = _read(frame, curation)

    assert psm.var["peptide"].tolist() == ["PEPTIDEK", "QQQK", "PEPTIDEK"]
    assert list(psm.var_names) == ["a.PEPTIDEK2", "a.QQQK3", "b.PEPTIDEK2"]
    assert psm.uns["curation"]["combined"] == {"peptide": {"how": "coalesce", "columns": ["Modified.Sequence", "Plain"]}}


def test_a_joined_protein_group_takes_every_non_empty_member_and_splits_comma_lists():
    frame = _table(THREE_ROWS, Mapped=["sp|P22222|B_HUMAN, sp|P33333|C_HUMAN", None, ""])
    curation = _curation(combined={"proteins": Combine("join", ("Protein.Ids", "Mapped"))})
    psm = _read(frame, curation)

    assert psm.var["proteins"].tolist() == ["P11111;P22222;P33333", "P22222", "P11111"]


def test_a_retention_time_in_seconds_is_read_in_minutes():
    frame = _table(THREE_ROWS, Retention=[600.0, 1200.0, 1800.0])
    curation = _curation(
        identification={
            "peptide": "Modified.Sequence",
            "charge": "Precursor.Charge",
            "proteins": "Protein.Ids",
            "rt_seconds": "Retention",
        }
    )
    psm = _read(frame, curation)

    assert psm.var["rt"].tolist() == [10.0, 20.0, 30.0]
    assert psm.uns["curation"]["columns"]["rt_seconds"] == "Retention"


def test_a_spectrum_id_gives_the_run_and_the_scan():
    frame = _table(THREE_ROWS, Spectrum=["runA.00101.00101.2", "runA.102.102.3", "run.B.103.103.2"])
    curation = _curation(
        identification_level="psm",
        run_column="Spectrum",
        feature_id_column="Spectrum",
        identification={
            "peptide": "Modified.Sequence",
            "charge": "Precursor.Charge",
            "proteins": "Protein.Ids",
            "scan_num": "Spectrum",
        },
        intensity_column=None,
    )
    psm = _read(frame, curation)

    assert list(psm.var_names) == ["runA.101", "runA.102", "run.B.103"]
    assert psm.var["filename"].tolist() == ["runA", "runA", "run.B"]
    assert psm.var["scan_num"].tolist() == [101, 102, 103]
    assert list(psm.obs_names) == ["run.B", "runA"] or list(psm.obs_names) == ["runA", "run.B"]


def test_channel_columns_inside_the_identification_table_become_the_psm_matrix():
    frame = _table(
        THREE_ROWS,
        scannr=["scan=11", "scan=12", "scan=13"],
        **{f"Reporter intensity corrected {channel}": [float(channel), 0.0, float(channel) * 10] for channel in range(1, 7)},
    )
    quantity = _quantity(
        level="psm",
        feature_key={},
        sample_columns={f"Reporter intensity corrected {channel}": str(channel) for channel in range(1, 7)},
        samples_are="channel",
    )
    psm = CuratedLongReader(
        ["evidence.txt"],
        frame,
        _psm_curation_with_scan(),
        quantification_file=["evidence.txt"],
        quantification_df=frame,
        quantity=quantity,
    ).read()["psm"]

    assert list(psm.obs_names) == ["TMT126", "TMT127", "TMT128", "TMT129", "TMT130", "TMT131"]
    assert list(psm.var_names) == ["a.11", "a.12", "b.13"]
    assert np.allclose(psm.X[:, 0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert np.isnan(psm.X[:, 1]).all()
    assert np.allclose(psm.X[:, 2], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    assert psm.uns["label"] == "tmt"
    assert psm.uns["curation"]["quantity"]["feature_key"] == {}


def test_rows_whose_runs_differ_only_by_path_or_extension_are_told_apart():
    rows = [("/data/a.mzML", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 10.0), ("a.raw", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 20.0)]
    psm = _read(_table(rows), _curation())

    # Both rows are run "a" once the names are normalised, so they repeat a feature and get numbered.
    assert list(psm.var_names) == ["a.PEPTIDEK2.1", "a.PEPTIDEK2.2"]
    assert list(psm.obs_names) == ["a"]


def test_a_null_feature_key_is_refused():
    frame = _table(THREE_ROWS, pmsm_index=["1", None, "3"])
    curation = _curation(
        feature_id_column="pmsm_index",
        identification={"peptide": "Modified.Sequence", "charge": "Precursor.Charge", "proteins": "Protein.Ids"},
    )
    with pytest.raises(ValueError, match="1 rows have no 'pmsm_index'"):
        _read(frame, curation)


def test_a_null_scan_number_is_refused_like_any_feature_key():
    frame = _table(THREE_ROWS, scannr=["11", None, "13"])
    curation = _curation(
        feature_id_column="scannr",
        identification={
            "peptide": "Modified.Sequence",
            "charge": "Precursor.Charge",
            "proteins": "Protein.Ids",
            "scan_num": "scannr",
        },
    )
    with pytest.raises(ValueError, match="1 rows have no 'scannr'"):
        _read(frame, curation)


def test_an_empty_protein_group_is_read_as_missing():
    rows = [THREE_ROWS[0], ("a", "QQQK", 3, "", 20.0), THREE_ROWS[2]]
    curation = _curation(
        identification={
            "peptide": "Modified.Sequence",
            "charge": "Precursor.Charge",
            "proteins": "Protein.Ids",
            "engine_protein_group": "Protein.Ids",
        }
    )

    psm = _read(_table(rows), curation)

    assert psm.var["proteins"].isna().tolist() == [False, True, False]
    assert psm.var["engine_protein_group"].isna().tolist() == [False, True, False]
    assert psm.var["contaminant"].tolist() == [0, 0, 0]


def test_a_text_scan_column_of_digits_is_read_as_numbers():
    frame = _table(THREE_ROWS, scannr=["00011", "12", "13"])
    psm = _read(frame, _psm_curation_with_scan())

    assert psm.var["scan_num"].tolist() == [11, 12, 13]
    assert list(psm.var_names) == ["a.11", "a.12", "b.13"]


def test_run_names_lose_their_directory_and_ms_extensions():
    rows = [("/data/a.mzML", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 10.0), ("b.raw", "QQQK", 3, "sp|P22222|B_HUMAN", 20.0)]
    psm = _read(_table(rows), _curation())

    assert list(psm.obs_names) == ["a", "b"]
    assert psm.var["filename"].tolist() == ["a", "b"]
    assert list(psm.var_names) == ["a.PEPTIDEK2", "b.QQQK3"]


def test_select_q_value_column_skips_all_zero_candidates_but_keeps_a_lone_one():
    frame = pl.DataFrame({"Lib.Q.Value": [0.0, 0.0], "Global.Q.Value": [0.01, 0.0], "qval": [0.0, 0.0]})

    assert select_q_value_column(frame, ("Lib.Q.Value", "Global.Q.Value")) == "Global.Q.Value"
    assert select_q_value_column(frame, ("Global.Q.Value", "Lib.Q.Value")) == "Global.Q.Value"
    assert select_q_value_column(frame, ("qval",)) == "qval"
    assert select_q_value_column(frame, ("Lib.Q.Value", "qval")) == "qval"
    assert select_q_value_column(frame, ("Not.There",)) is None


def test_a_single_all_zero_q_value_candidate_is_read_not_dropped():
    frame = _table(THREE_ROWS, qval=[0.0, 0.0, 0.0])
    psm = _read(frame, _curation(q_value_candidates=("qval",)))

    assert "q_value" in psm.var.columns
    assert psm.var["q_value"].tolist() == [0.0, 0.0, 0.0]
    assert psm.uns["curation"]["columns"]["q_value"] == "qval"


def test_rows_repeating_a_run_feature_are_kept_under_a_numbered_index():
    rows = [
        ("a", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 10.0),
        ("a", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 20.0),
        ("a", "QQQK", 3, "sp|P22222|B_HUMAN", 30.0),
        ("b", "PEPTIDEK", 2, "sp|P11111|A_HUMAN", 40.0),
    ]
    psm = _read(_table(rows), _curation())

    assert list(psm.var_names) == ["a.PEPTIDEK2.1", "a.PEPTIDEK2.2", "a.QQQK3", "b.PEPTIDEK2"]
    assert np.allclose(psm.X.toarray(), [[10.0, 20.0, 30.0, 0.0], [0.0, 0.0, 0.0, 40.0]])
    assert psm.uns["curation"]["duplicate_feature_rows"] == 2


def test_decoy_rows_stay_in_var_flagged_by_the_marking():
    frame = _table(THREE_ROWS, Decoy=[0, 1, 0])
    psm = _read(frame, _curation(decoy=Marking("Decoy", equals="true")))

    assert list(psm.var_names) == ["a.PEPTIDEK2", "a.QQQK3", "b.PEPTIDEK2"]
    assert psm.var["decoy"].tolist() == [0, 1, 0]
    # The base reader prefixes a decoy's accessions so it never shares one with its target.
    assert psm.var["proteins"].tolist() == ["P11111", "decoy_P22222", "P11111"]
    assert psm.uns["curation"]["columns"]["decoy"] == "Decoy"


def test_extra_column_with_a_slash_is_carried_under_an_h5_safe_name():
    frame = _table(THREE_ROWS, **{"Observed M/Z": [500.1, 600.2, 700.3]})
    reader = CuratedLongReader(["report.tsv"], frame, _curation(), extra_columns=["Observed M/Z"])

    assert reader._extra_column_names == {"Observed M/Z": "Observed M_Z"}
    assert reader.used_feature_cols[-1] == "Observed M_Z"


def test_unknown_and_reserved_extra_columns_are_refused():
    frame = _table(THREE_ROWS)
    with pytest.raises(ValueError, match="not in the table header"):
        CuratedLongReader(["report.tsv"], frame, _curation(), extra_columns=["No.Such.Column"])
    frame = frame.rename({"Precursor.Charge": "charge"})
    curation = _curation(identification={"peptide": "Modified.Sequence", "charge": "charge", "proteins": "Protein.Ids"})
    with pytest.raises(ValueError, match="already writes"):
        CuratedLongReader(["report.tsv"], frame, curation, extra_columns=["charge"])
    frame = _table(THREE_ROWS, protein_group=["sp|P11111|A_HUMAN", "sp|P22222|B_HUMAN", "sp|P11111|A_HUMAN"])
    with pytest.raises(ValueError, match="reads protein accessions from.*'engine_protein_group'"):
        CuratedLongReader(["report.tsv"], frame, _curation(), extra_columns=["protein_group"])


def test_stripped_sequence_handles_every_vendor_notation():
    assert stripped_sequence_by_peptide(
        [
            "AC(UniMod:4)S(UniMod:21)K",
            "_(Acetyl (Protein N-term))AAK_",
            "n[43]AAK",
            "[+42.0106]-AAK",
            "PEPTIDE",
            "^ETVLLYC(UniMod:4)NNTNHGPWK",
        ]
    ) == {
        "AC(UniMod:4)S(UniMod:21)K": "ACSK",
        "_(Acetyl (Protein N-term))AAK_": "AAK",
        "n[43]AAK": "AAK",
        "[+42.0106]-AAK": "AAK",
        "PEPTIDE": "PEPTIDE",
        "^ETVLLYC(UniMod:4)NNTNHGPWK": "ETVLLYCNNTNHGPWK",
    }


# --- reading a rule declaration -----------------------------------------------------------------


def _declaration(var_columns: list[dict]) -> _RuleDeclaration:
    text = json.dumps({"software_version_pattern": "^1", "shape": "long", "columns": {"var": var_columns}})
    return _RuleDeclaration.from_json("x/rules.json", text)


def test_charge_input_of_the_ion_is_the_integer_input_whatever_the_peptidoform_is():
    # i2MassChroQ: the peptidoform is a raw column, not a sequence computation.
    raw_peptidoform = _declaration(
        [
            {"name": "ProForma_peptidoform", "source": "ProForma"},
            {"name": "charge", "source": "charge", "type": "integer"},
            {"name": "ProForma_ion", "inputs": ["ProForma_peptidoform", "charge"], "how": "proforma_ion"},
        ]
    )
    header = frozenset({"ProForma", "charge"})
    assert raw_peptidoform.charge_source_of_ion("ProForma_ion", "ProForma_peptidoform", header) == "charge"

    # DIA-NN: the peptidoform is computed from the modified sequence.
    computed_peptidoform = _declaration(
        [
            {"name": "Modified_Sequence", "source": "Modified.Sequence"},
            {"name": "ProForma_peptidoform", "inputs": ["Modified_Sequence"], "how": "proforma_sequence"},
            {"name": "Precursor_Charge", "source": "Precursor.Charge"},
            {"name": "ProForma_ion", "inputs": ["ProForma_peptidoform", "Precursor_Charge"], "how": "proforma_ion"},
        ]
    )
    header = frozenset({"Modified.Sequence", "Precursor.Charge"})
    assert computed_peptidoform.charge_source_of_ion("ProForma_ion", "ProForma_peptidoform", header) == (
        "Precursor.Charge"
    )


# --- the APB provider and the DIA-NN equivalence ------------------------------------------------


def _diann_header() -> list[str]:
    return pl.scan_parquet(DIANN_REPORT).collect_schema().names()


def test_apb_curation_resolves_diann_columns_by_meaning():
    from msmu._read_write._apb_curation import apb_curation

    curation = apb_curation("diann", _diann_header())

    assert curation.software_name == "DIA-NN"
    assert curation.software_slug == "diann"
    assert curation.rule_path == "diann/v2/rules.json"
    assert curation.acquisition == "dia"
    assert curation.run_column == "Run"
    assert curation.feature_id_column is None
    # APB computes its stripped sequence from the modified one, so there is no raw column to name:
    # the reader strips the modified sequence itself. The vendor's protein group is a column of its
    # own next to the accessions, so it is carried as ``engine_protein_group`` (never as msmu's
    # ``protein_group``, which is ``infer_protein``'s output).
    assert curation.identification == {
        "peptide": "Modified.Sequence",
        "charge": "Precursor.Charge",
        "proteins": "Protein.Ids",
        "engine_protein_group": "Protein.Group",
        "pep": "PEP",
        "rt": "RT",
    }
    assert curation.q_value_candidates == ("Q.Value", "Global.Q.Value", "Lib.Q.Value")
    assert curation.intensity_column == "Precursor.Quantity"
    assert curation.missing_at_or_below == 0.0
    assert curation.missing_sentinels == ()
    assert curation.decoy == Marking("Decoy", equals="true")
    assert curation.contaminant is None
    assert curation.provenance["source"] == "apb"
    assert curation.provenance["rule"] == "diann/v2/rules.json"
    assert "DIA-NN/*/peptidoform_ion/var/-/ProForma_peptidoform" in curation.provenance["catalog_entry_ids"]


def test_apb_curation_selects_the_variant_by_version_or_header():
    from msmu._read_write._apb_curation import apb_curation

    header = _diann_header()
    assert apb_curation("DIA-NN", header).software_version_pattern == r"^2\..*"
    assert apb_curation("diann", header, version="2.1").software_version_pattern == r"^2\..*"

    with pytest.raises(ValueError, match="no apb2 rule for 'DIA-NN'"):
        apb_curation("diann", header, version="3.0")
    # A version narrows the variants; the header still has to fit the one left (this is a 2.x
    # report, whatever version is claimed for it).
    with pytest.raises(ValueError, match="with version '1.9'"):
        apb_curation("diann", header, version="1.9")
    with pytest.raises(ValueError, match="packages no rule"):
        apb_curation("not-a-search-engine", header)


def test_apb_curation_takes_the_acquisition_from_the_catalog_when_the_rule_says_unknown():
    """A DIA-NN 1.9 report (no ``PG.TopN``, no ``Decoy``, ``PG.Normalised`` present) fits the
    ``v1_8`` rule, whose signature declares the acquisition ``unknown``; the catalog assigns that
    rule to DIA alone, so the curation says ``dia`` like ``read_diann`` does."""
    from msmu._read_write._apb_curation import apb_curation

    header = [column for column in _diann_header() if column not in ("PG.TopN", "Decoy")] + ["PG.Normalised"]
    curation = apb_curation("diann", header)

    assert curation.rule_path == "diann/v1_8/rules.json"
    assert curation.software_version_pattern == r"^1\.[89](\.|$)"
    assert curation.acquisition == "dia"


def test_apb_maxquant_evidence_carries_no_engine_protein_group():
    """apb2's MaxQuant rule assigns proteins from proteinGroups.txt's ``Protein IDs`` and falls back
    to evidence.txt's ``Proteins``; evidence.txt read alone would carry the accessions twice."""
    from msmu._read_write._apb_curation import apb_curation

    header = [
        "Sequence", "Length", "Modifications", "Modified sequence", "Missed cleavages", "Proteins",
        "Leading proteins", "Leading razor protein", "Type", "Raw file", "Experiment", "Charge", "m/z",
        "Mass", "Retention time", "PEP", "MS/MS count", "MS/MS scan number", "Score", "Intensity",
        "Reverse", "Potential contaminant", "id",
    ]
    curation = apb_curation("maxquant", header)

    assert curation.identification["proteins"] == "Proteins"
    assert curation.combined["proteins"].columns == ("Proteins", "Leading proteins")
    assert "engine_protein_group" not in curation.identification


def _alphadia_precursors(tmp_path: Path) -> Path:
    """A two-run AlphaDIA 2.x ``precursors.parquet`` with the columns apb2's rule declares."""
    rows = 4
    frame = pl.DataFrame(
        {
            "raw.name": ["runA", "runA", "runB", "runB"],
            "pg.master_protein": ["P1", "P2", "P1", "P2"],
            "precursor.intensity": [1e5, 2e5, 1.1e5, 2.1e5],
            "precursor.qval": [0.001] * rows,
            "precursor.proba": [0.01] * rows,
            # seconds, as AlphaDIA writes them: 30.5 and 60.1 minutes
            "precursor.rt.observed": [1830.0, 3606.0, 1834.2, 3610.2],
            "precursor.rt.calibrated": [1825.0, 3600.0, 1825.0, 3600.0],
            "precursor.rt.library": [30.0, 60.0, 30.0, 60.0],
            "precursor.rt.fwhm": [3.0] * rows,
            "precursor.mz.observed": [500.0] * rows,
            "precursor.mobility.observed": [0.0] * rows,
            "precursor.sequence": ["PEPTIDEK", "AAAK", "PEPTIDEK", "AAAK"],
            "precursor.charge": [2] * rows,
            "precursor.mods": [""] * rows,
            "precursor.mod_sites": [""] * rows,
            "pg.genes": ["G1", "G2", "G1", "G2"],
            "pg.proteins": ["P1", "P2", "P1", "P2"],
            "pg.name": ["P1", "P2", "P1", "P2"],
            "precursor.decoy": [0] * rows,
            "pg.intensity": [1e6] * rows,
            "pg.qval": [0.001] * rows,
        }
    )
    path = tmp_path / "precursors.parquet"
    frame.write_parquet(path)
    return path


def test_apb_curation_reads_a_retention_time_in_seconds_as_seconds(tmp_path):
    """apb-catalog records AlphaDIA's ``precursor.rt.observed`` in seconds; msmu's ``rt`` is in
    minutes, so the column goes to the seconds key the reader divides by 60."""
    from msmu._read_write._apb_curation import apb_curation
    from msmu._read_write._curation import RT_SECONDS

    header = pl.scan_parquet(_alphadia_precursors(tmp_path)).collect_schema().names()
    curation = apb_curation("alphadia", header, version="2.0")

    assert curation.identification[RT_SECONDS] == "precursor.rt.observed"
    assert "rt" not in curation.identification


def _catalog_without_units(monkeypatch):
    """The catalog as apb-catalog 0.1.8+ publishes it: no ``qualifier.*`` columns."""
    from msmu._read_write import _apb_curation

    table = _apb_curation._catalog_table()
    stripped = table.drop([column for column in table.columns if column.startswith("qualifier.")])
    monkeypatch.setattr(_apb_curation, "_catalog_table", lambda: stripped)


def test_apb_curation_falls_back_to_msmus_retention_time_units(tmp_path, monkeypatch):
    """apb-catalog 0.1.8 dropped ``qualifier.unit``; msmu's copy of the units still reads AlphaDIA's
    retention time as seconds, and DIA-NN's as minutes."""
    from msmu._read_write._apb_curation import apb_curation
    from msmu._read_write._curation import RT_SECONDS

    _catalog_without_units(monkeypatch)
    header = pl.scan_parquet(_alphadia_precursors(tmp_path)).collect_schema().names()
    curation = apb_curation("alphadia", header, version="2.0")
    assert curation.identification[RT_SECONDS] == "precursor.rt.observed"
    assert "rt" not in curation.identification

    diann_header = pl.scan_parquet(DIANN_REPORT).collect_schema().names()
    diann = apb_curation("diann", diann_header)
    assert diann.identification["rt"] == "RT"
    assert RT_SECONDS not in diann.identification


def test_retention_time_units_cover_every_catalog_retention_time():
    """Every retention time the installed catalog names has a unit in msmu's copy, and where the
    catalog still records units (apb-catalog < 0.1.8) the two agree."""
    from msmu._read_write._apb_curation import _RETENTION_TIME_UNITS, _catalog_table
    from msmu._read_write._rule_curation import CATALOG_SET_CHROMATOGRAPHY

    table = _catalog_table().filter(
        (pl.col("set") == CATALOG_SET_CHROMATOGRAPHY) & (pl.col("key") == "retention_time")
    )
    assert table.height > 0
    for row in table.iter_rows(named=True):
        assert (row["source"], row["name"]) in _RETENTION_TIME_UNITS, row
        if "qualifier.unit" in row:
            assert _RETENTION_TIME_UNITS[(row["source"], row["name"])] == row["qualifier.unit"], row


def test_read_converts_alphadia_seconds_to_minutes(tmp_path):
    import msmu as mm

    mdata = mm.read(_alphadia_precursors(tmp_path), software="alphadia", version="2.0")

    rt = mdata["psm"].var.set_index(["filename", "peptide"])["rt"]
    assert rt[("runA", "PEPTIDEK")] == pytest.approx(30.5)
    assert rt[("runB", "AAAK")] == pytest.approx(60.17)


def _assert_same_values(left: pd.Series, right: pd.Series, column: str) -> None:
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        assert np.allclose(left.to_numpy(dtype=float), right.to_numpy(dtype=float), equal_nan=True), column
    else:
        assert (left.astype(str).to_numpy() == right.astype(str).to_numpy()).all(), column


def test_read_equals_read_diann_on_the_tutorial_report(tmp_path):
    import msmu as mm

    reference = mm.read_diann(str(DIANN_REPORT))["psm"]
    curated_mdata = mm.read(str(DIANN_REPORT), software="diann")
    curated = curated_mdata["psm"]

    assert list(curated.var_names) == list(reference.var_names)
    assert list(curated.obs_names) == list(reference.obs_names)
    assert list(curated.var.columns) == list(reference.var.columns)
    for column in reference.var.columns:
        _assert_same_values(reference.var[column], curated.var[column], column)

    assert curated.X.dtype == np.float32
    assert curated.X.nnz == reference.X.nnz
    assert np.allclose(curated.X.toarray(), reference.X.toarray())

    for key in ("level", "search_engine", "quantification", "label", "acquisition"):
        assert curated.uns[key] == reference.uns[key], key
    record = curated.uns["curation"]
    assert record["source"] == "apb"
    assert record["rule"] == "diann/v2/rules.json"
    assert record["columns"]["filename"] == "Run"
    # No DIA-NN-specific setting: the generic peptide-plus-charge identifier reproduces Precursor.Id.
    assert record["columns"]["feature_id"] == "Modified.Sequence+Precursor.Charge"
    assert "stripped_peptide" not in record["columns"]  # computed, not read from a column
    assert record["columns"]["decoy"] == "Decoy"
    assert record["columns"]["q_value"] in ("Lib.Q.Value", "Global.Q.Value", "Q.Value")
    assert record["duplicate_feature_rows"] == 0
    # The report carries decoys; they are among the compared .var rows.
    assert (curated.var["decoy"] == 1).any()

    assert "search_result" not in curated.varm

    # The curation record survives the h5mu round trip.
    curated_mdata.write_h5mu(tmp_path / "curated.h5mu")
    reloaded = mm.read_h5mu(tmp_path / "curated.h5mu")
    assert reloaded["psm"].uns["curation"]["rule"] == "diann/v2/rules.json"
    assert reloaded["psm"].uns["curation"]["columns"]["filename"] == "Run"


def test_read_reads_the_diann_parquet_charge_as_integers():
    import msmu as mm

    assert pl.scan_parquet(DIANN_REPORT).collect_schema()["Precursor.Charge"] == pl.Float64

    charge = mm.read(str(DIANN_REPORT), software="diann")["psm"].var["charge"]

    assert charge.dtype.kind == "i"
    assert sorted(charge.unique().tolist()) == [2, 3, 4]


def test_read_carries_extra_columns_into_var():
    import msmu as mm

    curated = mm.read(str(DIANN_REPORT), software="diann", extra_columns=["Precursor.Mz", "Proteotypic"])[
        "psm"
    ]

    assert list(curated.var.columns)[-2:] == ["Precursor.Mz", "Proteotypic"]
    raw = pl.read_parquet(DIANN_REPORT).select("Run", "Precursor.Id", "Precursor.Mz", "Proteotypic").to_pandas()
    raw.index = raw["Run"] + "." + raw["Precursor.Id"]
    raw = raw.loc[curated.var_names]
    _assert_same_values(raw["Precursor.Mz"], curated.var["Precursor.Mz"], "Precursor.Mz")
    _assert_same_values(raw["Proteotypic"], curated.var["Proteotypic"], "Proteotypic")
    assert curated.var.loc[curated.var["decoy"] == 1, "Precursor.Mz"].notna().all()
    assert curated.uns["curation"]["extra_columns"] == ["Precursor.Mz", "Proteotypic"]


def test_read_refuses_unknown_and_reserved_extra_columns():
    import msmu as mm

    with pytest.raises(ValueError, match="not in the table header"):
        mm.read(str(DIANN_REPORT), software="diann", extra_columns=["No.Such.Column"])
    with pytest.raises(ValueError, match="already writes"):
        mm.read(str(DIANN_REPORT), software="diann", extra_columns=["PEP"])


def test_read_refuses_an_extra_column_named_like_the_accession_columns():
    """DelPi's raw ``protein_group`` would be read in place of the parsed accessions by map_fasta."""
    import msmu as mm

    with pytest.raises(ValueError, match="'protein_group' is a name msmu reads protein accessions from"):
        mm.read(str(DELPI_RESULTS), software="delpi", extra_columns=["protein_group"])


# --- the registry entry point -------------------------------------------------------------------


def test_read_logs_first_command(monkeypatch):
    from msmu._read_write import _reader_registry as rr

    stub_curation = _curation()
    monkeypatch.setattr(rr.SearchResultDataFrameConverter, "convert", _dummy_convert)
    monkeypatch.setattr(rr.SearchResultDataFrameConverter, "header", lambda self, file_paths: [])
    # The provenance record is the point here; no APB package is needed to make it.
    monkeypatch.setattr(rr, "packaged_software", lambda: ["diann"])
    monkeypatch.setattr(rr, "apb_curation", lambda *args, **kwargs: stub_curation)
    monkeypatch.setattr(rr, "CuratedLongReader", _DummyReader)

    out = rr.read("report.parquet", software="diann")
    _assert_cmd(out, "read")


def test_an_unknown_software_is_refused_with_the_known_ones(monkeypatch):
    from msmu._read_write import _reader_registry as rr

    monkeypatch.setattr(rr, "packaged_software", lambda: ["diann", "spectronaut"])
    with pytest.raises(ValueError, match=r"no rule document for 'sgae'.*msmu ships documents for \['delpi', 'fragpipe', 'maxquant', 'sage'\].*apb2 packages rules for \['diann', 'spectronaut'\]"):
        rr.read("report.parquet", software="sgae")


def test_read_is_exported():
    import msmu as mm

    assert callable(mm.read)
    assert "read" in mm.__all__
    assert callable(mm.io.read)


def test_apb_quantity_curation_reads_sage_lfq_at_the_peptide_level():
    from msmu._read_write._apb_curation import apb_quantity_curation

    quantity = apb_quantity_curation("sage", pl.read_csv(SAGE_LFQ_QUANTITY, separator="\t", n_rows=0).columns)

    # The ion level (charge states apart) is passed over for the peptide level, as read_sage assumes.
    assert quantity.level == "peptide"
    assert quantity.provenance["level"] == "peptidoform"
    assert quantity.feature_key == {"peptide": "peptide"}
    assert quantity.samples_are == "run"
    assert list(quantity.sample_columns.values()) == [
        "QExHF04026", "QExHF04028", "QExHF04036", "QExHF04038", "QExHF04046", "QExHF04048"
    ]
    assert quantity.missing_at_or_below == 0.0


def test_read_equals_read_sage_lfq_on_the_sample():
    import msmu as mm

    reference = mm.read_sage(str(SAGE_LFQ_RESULTS), label="label_free", quantification_file=str(SAGE_LFQ_QUANTITY))
    curated = mm.read(str(SAGE_LFQ_RESULTS), software="sage", quantification_file=str(SAGE_LFQ_QUANTITY))

    assert list(curated.mod) == ["psm", "peptide"]
    for modality in ("psm", "peptide"):
        assert list(curated[modality].obs_names) == list(reference[modality].obs_names), modality
        assert list(curated[modality].var_names) == list(reference[modality].var_names), modality
        assert np.allclose(
            np.asarray(curated[modality].X, dtype=float), np.asarray(reference[modality].X, dtype=float), equal_nan=True
        ), modality
    assert list(curated["psm"].var.columns) == list(reference["psm"].var.columns)
    for column in reference["psm"].var.columns:
        _assert_same_values(reference["psm"].var[column], curated["psm"].var[column], column)
    assert curated["psm"].uns["label"] == "label_free"
    assert curated["psm"].uns["curation"]["quantity"]["source"] == "apb"

    # The engine's peptide quantity is what to_peptide keeps, on both sides alike.
    summarised_reference = mm.pp.to_peptide(reference)["peptide"]
    summarised_curated = mm.pp.to_peptide(curated)["peptide"]
    assert list(summarised_curated.var_names) == list(summarised_reference.var_names)
    assert np.allclose(
        np.asarray(summarised_curated.X, dtype=float), np.asarray(summarised_reference.X, dtype=float), equal_nan=True
    )
