"""The rule documents msmu ships and the Sage PSM read they drive; no APB package is needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import pytest

import msmu as mm
from msmu._read_write._curation import Combine, Marking
from msmu._read_write._local_curation import (
    LOCAL_RULES,
    MSMU_ONLY_DOCUMENTS,
    RULE_DOCUMENTS_PACKAGE,
    _local_document,
    local_curation,
    local_quantity_curation,
    shipped_documents_misfit,
)

from test_read_write_curated_reader import _assert_same_values, requires_apb

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SAGE_RESULTS = DATA_DIR / "sage_lfq" / "sage" / "results.sage.tsv"
SAGE_LFQ_QUANTITY = DATA_DIR / "sage_lfq" / "sage" / "lfq.tsv"
SAGE_TMT_RESULTS = DATA_DIR / "sage_tmt" / "sage" / "results.sage.tsv"
SAGE_TMT_QUANTITY = DATA_DIR / "sage_tmt" / "sage" / "tmt.tsv"
DIANN_REPORT = DATA_DIR / "diann_dia" / "diann" / "report.parquet"
DELPI_RESULTS = DATA_DIR / "delpi" / "pmsm_results.tsv"


def _header(path: Path) -> list[str]:
    return pl.read_csv(path, separator="\t", n_rows=0).columns


def _sage_header() -> list[str]:
    return _header(SAGE_RESULTS)


def test_every_shipped_document_is_in_apb2_schema_with_one_table_per_level():
    for rule in LOCAL_RULES.values():
        for document_path in rule.documents:
            document = _local_document(document_path)
            assert document["schema_version"] == "0.11"
            levels = [level for table in document["tables"] for level in table["levels"]]
            assert len(levels) == len(set(levels)), document_path  # apb2: each level belongs to one table
        assert _local_document(rule.documents[0])["tables"][0]["input"]["shape"] == "long"


# --- MaxQuant evidence.txt, written as MaxQuant 1.6 writes it (the header casing the old reader expects)


def _maxquant_evidence(path: Path, *, channels: int = 0) -> Path:
    """Six evidence rows over two runs: one decoy (whose ``Proteins`` MaxQuant leaves empty), one
    contaminant, one second peptide of a chimeric spectrum (MULTI-SECPEP); reporter columns when asked."""
    rows = 6
    frame = pd.DataFrame(
        {
            "Type": ["MULTI-MSMS", "MULTI-MSMS", "MULTI-SECPEP", "MULTI-MSMS", "MULTI-MSMS", "MSMS"],
            "Reverse": [None, None, None, "+", None, None],
            "Potential contaminant": [None, "+", None, None, None, None],
            "Proteins": [f"sp|P{10000 + i}|X{i}_HUMAN" if i != 3 else None for i in range(rows)],
            "Leading proteins": [f"sp|P{10000 + i}|X{i}_HUMAN" for i in range(rows)],
            "Leading razor protein": [f"sp|P{10000 + i}|X{i}_HUMAN" for i in range(rows)],
            "Sequence": [f"PEPTIDEK{'ABCDEF'[i]}" for i in range(rows)],
            "Modified sequence": [f"_PEPTIDEK{'ABCDEF'[i]}_" for i in range(rows)],
            "Length": [9] * rows,
            "Missed cleavages": [0, 1, 0, 0, 2, 0],
            "Charge": [2, 2, 3, 2, 2, 2],
            "Raw file": ["raw_0", "raw_0", "raw_0", "raw_1", "raw_1", "raw_1"],
            "MS/MS Scan Number": [str(101 + i) for i in range(rows)],
            "Retention time": [10.0 + i for i in range(rows)],
            "PEP": [0.001 * (i + 1) for i in range(rows)],
            "Score": [100.0 + i for i in range(rows)],
            "Intensity": [1000.0 * (i + 1) for i in range(rows)],
            "Mass": [1000.0 + i for i in range(rows)],
        }
    )
    for channel in range(1, channels + 1):
        frame[f"Reporter intensity corrected {channel}"] = np.arange(1, rows + 1, dtype=float) * channel
    frame.to_csv(path, sep="\t", index=False)
    return path


# --- FragPipe psm.tsv and combined_modified_peptide.tsv, as FragPipe 22 writes them --------------------


def _fragpipe_psm(path: Path, *, channels: tuple[str, ...] = ()) -> Path:
    """Six PSMs over two runs; an unmodified peptide has an empty ``Modified Peptide``, one row maps
    extra proteins."""
    runs = ["runA", "runA", "runA", "runB", "runB", "runB"]
    frame = pd.DataFrame(
        {
            "Spectrum": [f"{run}.{101 + i:05d}.{101 + i:05d}.2" for i, run in enumerate(runs)],
            "Spectrum File": [f"interact-{run}.pep.xml" for run in runs],
            "Peptide": ["PEPTIDEKA", "PEPTIDEKB", "PEPTIDEKC"] * 2,
            "Modified Peptide": ["PEPTIDEKA", None, "PEPTIDEKC", None, "n[42.0106]PEPTIDEKB", "PEPTIDEKC"],
            "Peptide Length": [9] * 6,
            "Charge": [2, 2, 3, 2, 2, 3],
            "Retention": [600.0 + 60 * i for i in range(6)],
            "Observed Mass": [1000.5 + i for i in range(6)],
            "Calculated Peptide Mass": [1000.0 + i for i in range(6)],
            "Expectation": [1e-5] * 6,
            "Hyperscore": [20.0 + i for i in range(6)],
            "PeptideProphet Probability": [0.99] * 6,
            "Number of Missed Cleavages": [0, 1, 0, 0, 1, 0],
            "Intensity": [1e6 * (i + 1) for i in range(6)],
            "Protein": ["sp|P11111|A_HUMAN", "sp|P22222|B_HUMAN", "sp|P33333|C_HUMAN"] * 2,
            "Protein ID": ["P11111", "P22222", "P33333"] * 2,
            "Mapped Proteins": ["sp|P44444|D_HUMAN, sp|P55555|E_HUMAN", None, "", "sp|P44444|D_HUMAN", None, None],
        }
    )
    for position, channel in enumerate(channels, start=1):
        frame[channel] = np.arange(1, 7, dtype=float) * position
    frame.to_csv(path, sep="\t", index=False)
    return path


def _fragpipe_combined_modified_peptide(path: Path) -> Path:
    pd.DataFrame(
        {
            "Peptide Sequence": ["PEPTIDEKA", "PEPTIDEKB", "PEPTIDEKB", "PEPTIDEKC"],
            "Modified Sequence": ["PEPTIDEKA", "PEPTIDEKB", "n[42.0106]PEPTIDEKB", "PEPTIDEKC"],
            "Protein": ["sp|P11111|A_HUMAN", "sp|P22222|B_HUMAN", "sp|P22222|B_HUMAN", "sp|P33333|C_HUMAN"],
            "Protein ID": ["P11111", "P22222", "P22222", "P33333"],
            "Gene": ["A", "B", "B", "C"],
            "runA Intensity": [1e6, 2e6, 0.0, 3e6],
            "runB Intensity": [4e6, 0.0, 5e6, 6e6],
        }
    ).to_csv(path, sep="\t", index=False)
    return path


# The table each upstream-meant document is compiled against by apb2, as the upstream fixture would be.
def _sample_table(document_path: str, tmp_path: Path) -> Path:
    if document_path == "sage/rules.json":
        return SAGE_RESULTS
    if document_path == "maxquant/rules.json":
        return _maxquant_evidence(tmp_path / "evidence.txt")
    raise KeyError(document_path)


@requires_apb
def test_shipped_documents_meant_for_upstream_compile_with_apb2(tmp_path):
    """apb2 compiles the documents meant for upstream on their sample tables, as its converter would,
    so they stay documents apb2 accepts. The others are msmu's own (see MSMU_ONLY_DOCUMENTS)."""
    from importlib import resources

    from apb2.parserV2.compile import ParseRuleCompiler

    compiled = []
    for rule in LOCAL_RULES.values():
        for document_path in rule.documents:
            if document_path in MSMU_ONLY_DOCUMENTS:
                continue
            sample = _sample_table(document_path, tmp_path)
            with resources.as_file(resources.files(RULE_DOCUMENTS_PACKAGE).joinpath(document_path)) as file_path:
                ParseRuleCompiler.from_rule(sample, Path(file_path))
            compiled.append(document_path)
    assert compiled == ["sage/rules.json", "maxquant/rules.json"]


def test_local_sage_rule_resolves_the_psm_columns():
    curation = local_curation("Sage", _sage_header())

    assert curation is not None
    assert curation.software_slug == "sage"
    assert curation.identification_level == "psm"
    assert curation.acquisition == "dda"
    assert curation.run_column == "filename"
    assert curation.feature_id_column == "scannr"
    assert curation.identification == {
        "peptide": "peptide",
        "charge": "charge",
        "proteins": "proteins",
        "log10_PEP": "posterior_error",
        "rt": "rt",
        "scan_num": "scannr",
        "missed_cleavages": "missed_cleavages",
        "score": "hyperscore",
        "expmass": "expmass",
        "calcmass": "calcmass",
    }
    assert curation.q_value_candidates == ("spectrum_q",)
    assert curation.intensity_column is None
    assert curation.decoy == Marking("label", equals="-1")
    assert curation.contaminant is None
    assert curation.provenance["source"] == "msmu"
    assert curation.provenance["rule"] == "sage/rules.json"


def test_local_curation_declines_what_the_document_does_not_fit():
    diann_header = pl.scan_parquet(DIANN_REPORT).collect_schema().names()
    assert local_curation("sage", diann_header) is None  # not a results.sage.tsv
    assert local_curation("diann", _sage_header()) is None  # msmu ships no DIA-NN document
    assert local_curation("sage", _sage_header(), version="1.0") is None  # outside the version pattern
    assert local_curation("sage", _sage_header(), version="0.14.7") is not None


def test_read_search_result_equals_read_sage_on_the_sample():
    reference = mm.read_sage(str(SAGE_RESULTS), label="label_free")["psm"]
    curated = mm.read_search_result(str(SAGE_RESULTS), software="sage")["psm"]

    assert list(curated.var_names) == list(reference.var_names)
    assert list(curated.obs_names) == list(reference.obs_names)
    assert list(curated.var.columns) == list(reference.var.columns)
    for column in reference.var.columns:
        _assert_same_values(reference.var[column], curated.var[column], column)
    assert curated.X.shape == reference.X.shape
    assert np.isnan(curated.X).all()
    assert np.isnan(reference.X).all()
    for key in ("level", "search_engine", "quantification", "label", "acquisition"):
        assert curated.uns[key] == reference.uns[key], key
    assert curated.uns["curation"]["source"] == "msmu"
    assert curated.uns["curation"]["columns"]["feature_id"] == "scannr"
    # Sage infers no proteins: its accessions column carries both roles, so there is no engine group.
    assert "engine_protein_group" not in curated.var.columns


def test_a_sage_row_without_a_scan_number_is_refused(tmp_path):
    table = pl.read_csv(SAGE_RESULTS, separator="\t", infer_schema_length=0).head(30)
    table = table.with_columns(
        pl.when(pl.int_range(pl.len()) == 3).then(None).otherwise(pl.col("scannr")).alias("scannr")
    )
    path = tmp_path / "results.sage.tsv"
    table.write_csv(path, separator="\t")

    with pytest.raises(ValueError, match="1 rows have no 'scannr'"):
        mm.read_search_result(str(path), software="sage")


def test_a_header_only_table_is_refused_naming_the_file(tmp_path):
    path = tmp_path / "results.sage.tsv"
    pl.read_csv(SAGE_RESULTS, separator="\t", n_rows=0).write_csv(path, separator="\t")

    with pytest.raises(ValueError, match=r"no rows, only a header.*results\.sage\.tsv"):
        mm.read_search_result(str(path), software="sage")


# --- the quantity table next to the identification: Sage's tmt.tsv -----------------------------------


def test_local_sage_rule_resolves_the_tmt_quantity_table():
    quantity = local_quantity_curation("sage", _header(SAGE_TMT_QUANTITY))

    assert quantity is not None
    assert quantity.level == "psm"
    assert quantity.feature_key == {"filename": "filename", "scan_num": "scannr"}
    assert quantity.sample_columns == {f"tmt_{channel}": str(channel) for channel in range(1, 7)}
    assert quantity.samples_are == "channel"
    assert quantity.missing_at_or_below == 0.0
    assert quantity.provenance["source"] == "msmu"
    assert quantity.provenance["rule"] == "sage/tmt.json"
    assert quantity.provenance["declared_names"] == ["intensity"]


def test_the_two_sage_tables_do_not_accept_each_other():
    assert local_quantity_curation("sage", _sage_header()) is None  # results.sage.tsv is not a quantity table
    assert local_quantity_curation("sage", _header(SAGE_LFQ_QUANTITY)) is None  # lfq.tsv is APB's to describe
    assert local_curation("sage", _header(SAGE_TMT_QUANTITY)) is None  # tmt.tsv is not an identification table


def test_read_search_result_equals_read_sage_tmt_on_the_sample():
    reference = mm.read_sage(str(SAGE_TMT_RESULTS), label="tmt", quantification_file=str(SAGE_TMT_QUANTITY))["psm"]
    curated_mdata = mm.read_search_result(
        str(SAGE_TMT_RESULTS), software="sage", quantification_file=str(SAGE_TMT_QUANTITY)
    )
    curated = curated_mdata["psm"]

    assert list(curated_mdata.mod) == ["psm"]
    assert list(curated.obs_names) == ["TMT126", "TMT127", "TMT128", "TMT129", "TMT130", "TMT131"]
    assert list(curated.obs_names) == list(reference.obs_names)
    assert list(curated.var_names) == list(reference.var_names)
    assert list(curated.var.columns) == list(reference.var.columns)
    for column in reference.var.columns:
        _assert_same_values(reference.var[column], curated.var[column], column)
    assert np.allclose(np.asarray(curated.X, dtype=float), np.asarray(reference.X, dtype=float), equal_nan=True)
    for key in ("level", "search_engine", "quantification", "label", "acquisition"):
        assert curated.uns[key] == reference.uns[key], key
    assert curated.uns["label"] == "tmt"
    quantity_record = curated.uns["curation"]["quantity"]
    assert quantity_record["samples_are"] == "channel"
    assert quantity_record["feature_key"] == {"filename": "filename", "scan_num": "scannr"}


def test_read_search_result_refuses_repeated_scans_next_to_a_scan_level_quantity_table(tmp_path):
    results = pl.read_csv(SAGE_TMT_RESULTS, separator="\t", n_rows=20, infer_schema_length=0)
    second_rank = results.head(1).with_columns(pl.lit("2").alias("rank"), pl.lit("0").alias("psm_id"))
    repeated = tmp_path / "results.sage.tsv"
    pl.concat([results, second_rank]).write_csv(repeated, separator="\t")

    with pytest.raises(ValueError, match="2 rows repeat a run's scan.*one row per scan.*report_psms"):
        mm.read_search_result(str(repeated), software="sage", quantification_file=str(SAGE_TMT_QUANTITY))

    # Without the scan-level quantity table both PSMs of the scan are kept under a numbered index.
    psm = mm.read_search_result(str(repeated), software="sage")["psm"]
    repeated_scan_index = psm.var.index[psm.var["scan_num"].duplicated(keep=False)]
    assert psm.n_vars == 21
    assert sorted(name[-2:] for name in repeated_scan_index) == [".1", ".2"]
    assert psm.uns["curation"]["duplicate_feature_rows"] == 2


def test_a_wide_layer_written_as_a_template_names_the_samples_too():
    # MaxQuant's and FragPipe's rules write the sample columns as "Intensity {sample}"; Sage's as a
    # regular expression with a named group. Both name the samples the same way.
    from msmu._read_write._local_curation import _DeclaredNames
    from msmu._read_write._rule_curation import _RuleDeclaration, compose_quantity_curation

    declaration = _RuleDeclaration.from_mapping(
        "test/wide.json",
        {
            "software_version_pattern": "^1",
            "shape": "wide",
            "axis": {"obs_keys": ["sample"], "var_keys": ["ProForma_peptidoform"]},
            "measurements": {
                "primary_layer": "Intensity",
                "layers": [{"name": "Intensity", "source": "Intensity {sample}", "roles": ["abundance"]}],
            },
            "columns": {
                "var": [
                    {"name": "Sequence", "source": "Sequence", "required": True},
                    {"name": "ProForma_peptidoform", "inputs": ["Sequence"], "how": "proforma_sequence"},
                ]
            },
        },
    )
    header = ["Sequence", "Intensity A.raw", "Intensity B.raw", "Identification type A.raw"]
    quantity = compose_quantity_curation(
        software_name="Test",
        slug="test",
        declaration=declaration,
        names=_DeclaredNames(declaration),
        header=header,
        rule_level="peptide",
        provenance={},
        names_used_key="declared_names",
        fallback_to_primary_layer=False,
    )

    assert quantity is not None
    assert quantity.sample_columns == {"Intensity A.raw": "A.raw", "Intensity B.raw": "B.raw"}
    assert quantity.feature_key == {"peptide": "Sequence"}
    assert quantity.samples_are == "run"


# --- MaxQuant: the shipped evidence documents against read_maxquant ------------------------------------


def _dense(X) -> np.ndarray:
    return np.asarray(X.todense() if hasattr(X, "todense") else X, dtype=float)


def test_read_search_result_equals_read_maxquant_lfq(tmp_path):
    path = _maxquant_evidence(tmp_path / "evidence.txt")
    reference = mm.read_maxquant(str(path), label="label_free", acquisition="dda")
    curated = mm.read_search_result(str(path), software="maxquant")
    reference_psm, curated_psm = reference["psm"], curated["psm"]

    # The second peptide of a chimeric spectrum is left out, as read_maxquant leaves it out.
    assert reference_psm.shape[1] == curated_psm.shape[1] == 5
    assert curated_psm.uns["curation"]["source"] == "msmu"
    assert curated_psm.uns["curation"]["excluded_rows"] == {"Type": ["MULTI-SECPEP"]}
    assert list(curated_psm.obs_names) == list(reference_psm.obs_names)
    # Rows keep the file order on both sides; the index conventions differ (run.scan vs run.peptide+charge).
    reference_var = reference_psm.var.reset_index(drop=True)
    curated_var = curated_psm.var.reset_index(drop=True)
    assert list(reference_var.columns) == list(curated_var.columns)
    for column in reference_var.columns:
        _assert_same_values(reference_var[column], curated_var[column], column)
    assert curated_var["proteins"].tolist()[2] == "decoy_P10003"  # the decoy row took Leading proteins (coalesce)
    # The razor protein is the engine's assignment, parsed and decoy-prefixed like the accessions.
    assert curated_var["engine_protein_group"].tolist()[:3] == ["P10000", "P10001", "decoy_P10003"]
    assert curated_var["score"].tolist() == [100.0, 101.0, 103.0, 104.0, 105.0]
    # read_maxquant sums Intensity per peptide and run into a peptide modality; the curated read keeps
    # it per evidence row in psm, and the sums agree.
    assert "peptide" not in curated.mod
    rows = curated_var[["filename", "peptide"]].copy()
    rows["intensity"] = np.nansum(_dense(curated_psm.X), axis=0)
    ours = rows.groupby(["peptide", "filename"])["intensity"].sum().unstack("filename")
    theirs = pd.DataFrame(_dense(reference["peptide"].X).T, index=reference["peptide"].var_names, columns=reference["peptide"].obs_names)
    assert list(ours.index) == list(theirs.index)
    assert np.allclose(np.nan_to_num(ours[theirs.columns].to_numpy()), np.nan_to_num(theirs.to_numpy()))


def test_read_search_result_equals_read_maxquant_tmt(tmp_path):
    path = _maxquant_evidence(tmp_path / "evidence.txt", channels=6)
    reference = mm.read_maxquant(str(path), label="tmt", acquisition="dda")["psm"]
    curated = mm.read_search_result(str(path), software="maxquant")["psm"]

    assert list(curated.obs_names) == list(reference.obs_names) == ["TMT126", "TMT127", "TMT128", "TMT129", "TMT130", "TMT131"]
    assert curated.uns["label"] == "tmt"
    assert curated.uns["curation"]["quantity"]["rule"] == "maxquant/tmt.json"
    assert "intensity" not in curated.uns["curation"]["columns"]  # the channels outrank the MS1 intensity
    reference_var = reference.var.reset_index(drop=True)
    curated_var = curated.var.reset_index(drop=True)
    for column in reference_var.columns:
        _assert_same_values(reference_var[column], curated_var[column], column)
    assert np.allclose(_dense(curated.X), _dense(reference.X), equal_nan=True)


# --- FragPipe: the shipped psm.tsv documents against read_fragpipe -------------------------------------


def test_read_search_result_equals_read_fragpipe_tmt(tmp_path):
    path = _fragpipe_psm(tmp_path / "psm.tsv", channels=("126", "127N", "128C"))
    reference = mm.read_fragpipe(str(path), label="tmt", acquisition="dda")["psm"]
    curated = mm.read_search_result(str(path), software="fragpipe")["psm"]

    assert list(curated.obs_names) == list(reference.obs_names) == ["TMT126", "TMT127N", "TMT128C"]
    assert list(curated.var_names) == list(reference.var_names)  # run.scan on both sides, from the spectrum id
    assert list(reference.var.columns) == list(curated.var.columns)
    for column in reference.var.columns:
        _assert_same_values(reference.var[column], curated.var[column], column)
    assert curated.var["peptide"].tolist()[1] == "PEPTIDEKB"  # empty Modified Peptide -> Peptide
    assert curated.var["proteins"].tolist()[0] == "P11111;P44444;P55555"  # Protein + Mapped Proteins
    assert curated.var["engine_protein_group"].tolist()[0] == "P11111"  # the razor protein alone
    assert curated.var["rt"].tolist()[0] == 10.0  # seconds -> minutes
    assert np.allclose(_dense(curated.X), _dense(reference.X), equal_nan=True)
    assert curated.uns["label"] == "tmt"

def test_read_search_result_marks_a_fragpipe_decoy_among_the_mapped_proteins(tmp_path):
    """The shipped rule marks the decoy tag on ``Protein`` + ``Mapped Proteins`` joined, as read_fragpipe does."""
    path = _fragpipe_psm(tmp_path / "psm.tsv", channels=("126", "127N", "128C"))
    table = pd.read_csv(path, sep="\t")
    table.loc[3, "Mapped Proteins"] = "rev_sp|P44444|D_HUMAN"  # a target razor protein, a decoy among the mapped ones
    table.to_csv(path, sep="\t", index=False)

    curation = local_curation("fragpipe", _header(path))
    assert curation.decoy == Marking(
        "Protein", prefix="rev_", separator=";", combine=Combine("join", ("Protein", "Mapped Proteins"))
    )

    reference = mm.read_fragpipe(str(path), label="tmt", acquisition="dda")["psm"]
    curated = mm.read_search_result(str(path), software="fragpipe")["psm"]
    assert curated.var["decoy"].tolist() == reference.var["decoy"].tolist() == [0, 0, 0, 1, 0, 0]
    assert curated.var["proteins"].tolist() == reference.var["proteins"].tolist()
    assert curated.uns["curation"]["columns"]["decoy"] == "Protein"
    assert curated.uns["curation"]["combined"]["decoy"] == {"how": "join", "columns": ["Protein", "Mapped Proteins"]}


def test_read_search_result_equals_read_fragpipe_lfq(tmp_path):
    psm = _fragpipe_psm(tmp_path / "psm.tsv")
    quantity = _fragpipe_combined_modified_peptide(tmp_path / "combined_modified_peptide.tsv")
    reference = mm.read_fragpipe(str(psm), label="label_free", acquisition="dda", quantification_file=str(quantity))
    curated = mm.read_search_result(str(psm), software="fragpipe", quantification_file=str(quantity))

    assert list(curated.mod) == list(reference.mod) == ["psm", "peptide"]
    for modality in ("psm", "peptide"):
        assert list(curated[modality].obs_names) == list(reference[modality].obs_names), modality
        assert list(curated[modality].var_names) == list(reference[modality].var_names), modality
        assert np.allclose(_dense(curated[modality].X), _dense(reference[modality].X), equal_nan=True), modality
    assert curated["psm"].uns["curation"]["quantity"]["rule"] == "fragpipe/lfq.json"


def test_a_more_specific_wide_layer_keeps_its_columns():
    from msmu._read_write._local_curation import _DeclaredNames, _local_document
    from msmu._read_write._rule_curation import _RuleDeclaration, compose_quantity_curation, flatten_level

    document = _local_document("fragpipe/lfq.json")
    table = document["tables"][0]
    declaration = _RuleDeclaration.from_mapping("fragpipe/lfq.json", flatten_level(document, table, "peptidoform"))
    header = ["Peptide Sequence", "Modified Sequence", "A Intensity", "A MaxLFQ Intensity", "A Spectral Count", "B Intensity"]
    quantity = compose_quantity_curation(
        software_name="FragPipe",
        slug="fragpipe",
        declaration=declaration,
        names=_DeclaredNames(declaration),
        header=header,
        rule_level="peptidoform",
        provenance={},
        names_used_key="declared_names",
        fallback_to_primary_layer=False,
    )

    assert quantity is not None
    assert quantity.sample_columns == {"A Intensity": "A", "B Intensity": "B"}


# --- DelPi: the shipped documents against read_delpi and the current output ---------------------------


def _delpi_table(path: Path) -> Path:
    """Six rows of the earlier DelPi output (``ms2_area``, ``posterior_error``, ``is_decoy`` as 0/1), the
    sequences between DelPi's cleavage markers: ``_`` or ``<`` (the protein's N-terminus) before,
    ``.`` or ``>`` (its C-terminus) after."""
    runs = ["runA", "runA", "runA", "runB", "runB", "runB"]
    pd.DataFrame(
        {
            "run_name": runs,
            "pmsm_index": [str(i + 1) for i in range(6)],
            "fasta_id": ["sp|P11111|A_HUMAN", "sp|P22222|B_HUMAN", "sp|P33333|C_HUMAN"] * 2,
            "peptide": ["_PEPTIDEKA.", "<PEPTIDEKB.", "_PEPTIDEKC>"] * 2,
            "modified_sequence": ["_PEPT(UniMod:4)IDEKA.", "<PEPTIDEKB.", "_PEPTIDEKC>"] * 2,
            "frame_num": [100 + i for i in range(6)],
            "precursor_charge": [2, 2, 3, 2, 2, 3],
            "sequence_length": [9] * 6,
            "posterior_error": [0.01] * 6,
            "global_precursor_q_value": [0.001] * 6,
            "score": [10.0 + i for i in range(6)],
            "is_decoy": [0, 0, 0, 0, 0, 1],
            "ms2_area": [1000.0 * (i + 1) for i in range(6)],
        }
    ).to_csv(path, sep="\t", index=False)
    return path


def test_read_search_result_equals_read_delpi(tmp_path):
    path = _delpi_table(tmp_path / "delpi.tsv")
    reference = mm.read_delpi(str(path))["psm"]
    curated = mm.read_search_result(str(path), software="delpi")["psm"]

    assert curated.uns["curation"]["rule"] == "delpi/v1.json"
    # The cleavage markers are removed as read_delpi removes them; the modification stays.
    assert curated.var["peptide"].tolist()[:3] == ["PEPT(UniMod:4)IDEKA", "PEPTIDEKB", "PEPTIDEKC"]
    assert curated.var["stripped_peptide"].tolist()[:3] == ["PEPTIDEKA", "PEPTIDEKB", "PEPTIDEKC"]
    assert curated.uns["curation"]["sequence_delimiters"] == {"peptide": {"leading": ["_", "<"], "trailing": [".", ">"]}}
    assert list(curated.var_names) == list(reference.var_names)  # run.pmsm_index, the rule's own key
    assert list(curated.obs_names) == list(reference.obs_names)
    assert list(reference.var.columns) == list(curated.var.columns)
    for column in reference.var.columns:
        _assert_same_values(reference.var[column], curated.var[column], column)
    # The curated read stores the observed cells sparsely; read_delpi writes NaN for the absent ones.
    assert np.allclose(_dense(curated.X), np.nan_to_num(_dense(reference.X)))
    assert np.array_equal(_dense(curated.X) != 0, np.isfinite(_dense(reference.X)))
    for key in ("level", "search_engine", "quantification", "label", "acquisition"):
        assert curated.uns[key] == reference.uns[key], key


def _without_delpi_markers(sequences: pl.Series) -> list[str]:
    return sequences.str.replace(r"^[_<]", "").str.replace(r"[.>]$", "").to_list()


def test_read_search_result_reads_the_current_delpi_output():
    """``pmsm_results.tsv``: the quantity is ``ms2_quantity``, the retention time ``observed_rt`` in
    seconds, the engine's group ``protein_group``, the decoy flag true/false, and the sequences are
    written between cleavage markers, which the earlier reader removed too."""
    raw = pl.read_csv(DELPI_RESULTS, separator="\t")
    mdata = mm.read_search_result(str(DELPI_RESULTS), software="delpi", extra_columns=["master_protein"])
    psm = mdata["psm"]

    assert psm.uns["curation"]["rule"] == "delpi/rules.json"
    assert (psm.uns["quantification"], psm.uns["acquisition"], psm.uns["level"]) == ("delpi", "dia", "precursor")
    assert psm.shape == (raw["run_name"].n_unique(), raw.height)
    assert list(psm.var_names) == (raw["run_name"] + "." + raw["pmsm_index"].cast(pl.Utf8)).to_list()
    columns = psm.uns["curation"]["columns"]
    assert columns["intensity"] == "ms2_quantity"
    assert columns["rt_seconds"] == "observed_rt"
    assert (columns["proteins"], columns["engine_protein_group"]) == ("fasta_id", "protein_group")
    assert "PEP" not in psm.var.columns

    X = _dense(psm.X)
    assert int((X != 0).sum()) == raw.filter(pl.col("ms2_quantity") > 0).height
    first = raw.row(0, named=True)
    assert X[list(psm.obs_names).index(first["run_name"]), 0] == pytest.approx(first["ms2_quantity"], rel=1e-6)
    assert psm.var["rt"].iloc[0] == pytest.approx(first["observed_rt"] / 60.0)
    assert psm.var["score"].tolist() == pytest.approx(raw["score"].to_list())
    assert psm.var["q_value"].tolist() == pytest.approx(raw["global_precursor_q_value"].to_list())
    assert psm.var["scan_num"].tolist() == raw["frame_num"].to_list()

    # _FSSTAEAK. (internal), <(UniMod:1)MQGSVTEFLKPR. (protein N-terminus), _ALLAAFDFPFRK> (C-terminus)
    assert psm.var["peptide"].tolist() == _without_delpi_markers(raw["modified_sequence"])
    assert psm.var["stripped_peptide"].tolist() == _without_delpi_markers(raw["peptide"])
    assert psm.var["peptide_length"].tolist() == raw["sequence_length"].to_list()
    assert "(UniMod:1)MQGSVTEFLKPR" in psm.var["peptide"].tolist()
    assert psm.uns["curation"]["sequence_delimiters"] == {"peptide": {"leading": ["_", "<"], "trailing": [".", ">"]}}
    # One protein per row in this sample, so the engine's group is the accession itself.
    assert psm.var["engine_protein_group"].tolist() == psm.var["proteins"].tolist()
    assert psm.var["master_protein"].tolist() == raw["master_protein"].to_list()
    assert int(psm.var["decoy"].sum()) == 0

    peptide = mm.pp.to_peptide(mdata)["peptide"]
    assert set(peptide.var_names) == set(_without_delpi_markers(raw["modified_sequence"]))


def test_a_delpi_decoy_is_marked_from_its_true_false_flag(tmp_path):
    table = pl.read_csv(DELPI_RESULTS, separator="\t")
    path = tmp_path / "pmsm_results.tsv"
    table.with_columns(
        pl.when(pl.int_range(pl.len()) < 2).then(pl.lit(True)).otherwise(pl.col("is_decoy")).alias("is_decoy")
    ).write_csv(path, separator="\t")

    psm = mm.read_search_result(str(path), software="delpi")["psm"]

    assert psm.var["decoy"].tolist()[:3] == [1, 1, 0]
    assert all(protein.startswith("decoy_") for protein in psm.var["proteins"].tolist()[:2])
    assert all(group.startswith("decoy_") for group in psm.var["engine_protein_group"].tolist()[:2])
    assert not psm.var["proteins"].iloc[2].startswith("decoy_")


def test_the_delpi_documents_are_told_apart_by_the_quantity_column_each_requires(tmp_path):
    current = pl.read_csv(DELPI_RESULTS, separator="\t")
    assert local_curation("delpi", current.columns).rule_path == "delpi/rules.json"
    assert local_curation("delpi", _header(_delpi_table(tmp_path / "earlier.tsv"))).rule_path == "delpi/v1.json"

    neither = tmp_path / "neither.tsv"
    current.drop("ms2_quantity").write_csv(neither, separator="\t")
    assert local_curation("delpi", _header(neither)) is None
    assert shipped_documents_misfit("delpi", _header(neither)) == {
        "delpi/rules.json": "it has no ['ms2_quantity']",
        "delpi/v1.json": "it has no ['ms2_area']",
    }
    assert shipped_documents_misfit("delpi", current.columns) == {}  # one document fits
    with pytest.raises(ValueError, match=r"none of msmu's rule documents for 'delpi' fits this table.*ms2_quantity.*ms2_area"):
        mm.read_search_result(str(neither), software="delpi")


def test_a_rule_whose_quantity_column_the_table_lacks_says_so(caplog):
    """A declared quantity layer the table has no column of used to be passed over in silence."""
    from msmu._read_write._local_curation import _DeclaredNames
    from msmu._read_write._rule_curation import _Resolver, _RuleDeclaration, _intensity_column

    declaration = _RuleDeclaration.from_mapping(
        "some/rules.json",
        {
            "software_version_pattern": "^.*$",
            "axis": {"obs_keys": ["run"], "var_keys": ["id"]},
            "measurements": {
                "primary_layer": "intensity",
                "layers": [{"name": "intensity", "source": "area", "roles": ["abundance"]}],
            },
            "columns": {"obs": [{"name": "run", "source": "run"}], "var": [{"name": "id", "source": "id", "required": True}]},
        },
    )
    header = frozenset({"run", "id", "peptide"})
    resolver = _Resolver(names=_DeclaredNames(declaration), declaration=declaration, header=header, accepts_msmu_names=True)

    with caplog.at_level("WARNING"):
        assert _intensity_column(resolver, fallback_to_primary_layer=False) == (None, None, ())
    assert "some/rules.json reads the quantity from 'area'" in caplog.text
    assert "no quantity" in caplog.text


# --- the engine readers share the vocabulary, its order and extra_columns ------------------------------


def test_engine_readers_write_the_shared_vocabulary_in_its_order():
    from msmu._read_write._base_reader import VAR_COLUMNS_IN_ORDER

    psm = mm.read_sage(str(SAGE_RESULTS), label="label_free")["psm"]
    expected = [name for name in VAR_COLUMNS_IN_ORDER if name in psm.var.columns]
    assert list(psm.var.columns) == expected
    assert "semi_enzymatic" not in psm.var.columns  # Sage's own column is an extra now


def test_engine_readers_carry_extra_columns_like_read_search_result():
    old = mm.read_sage(str(SAGE_RESULTS), label="label_free", extra_columns=["semi_enzymatic", "rank"])["psm"]
    new = mm.read_search_result(str(SAGE_RESULTS), software="sage", extra_columns=["semi_enzymatic", "rank"])["psm"]

    assert list(old.var.columns)[-2:] == ["semi_enzymatic", "rank"]
    assert list(old.var.columns) == list(new.var.columns)
    assert old.var["semi_enzymatic"].tolist() == new.var["semi_enzymatic"].tolist()
    assert "search_result" not in old.varm


def test_read_search_result_extra_columns_refuse_the_decoy_name_a_shared_name_and_a_bare_string(tmp_path):
    table = pl.read_csv(SAGE_RESULTS, separator="\t", infer_schema_length=0)
    table = table.with_columns(pl.lit("0").alias("decoy"), pl.col("rt").alias("a/b"), pl.col("rt").alias("a_b"))
    path = tmp_path / "results.sage.tsv"
    table.write_csv(path, separator="\t")

    with pytest.raises(ValueError, match="'decoy' is a name the reader already writes"):
        mm.read_search_result(str(path), software="sage", extra_columns=["decoy"])
    with pytest.raises(ValueError, match="'a/b' and 'a_b' would both be carried as 'a_b'"):
        mm.read_search_result(str(path), software="sage", extra_columns=["a/b", "a_b"])
    with pytest.raises(TypeError, match="list of column names"):
        mm.read_search_result(str(path), software="sage", extra_columns="rank")


def test_read_search_result_refuses_a_quantification_file_for_channels_inside_the_table(tmp_path):
    path = _maxquant_evidence(tmp_path / "evidence.txt", channels=6)
    with pytest.raises(ValueError, match="leave quantification_file out"):
        mm.read_search_result(str(path), software="maxquant", quantification_file=str(path))


def test_local_curation_says_why_a_shipped_rule_declines(caplog):
    header = [column for column in _sage_header() if column != "peptide"]
    assert local_curation("sage", header) is None
    assert "does not fit this table" in caplog.text
    assert "'peptide'" in caplog.text
