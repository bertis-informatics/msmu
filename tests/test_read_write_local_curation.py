"""The rule documents msmu ships and the Sage PSM read they drive; no APB package is needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

import msmu as mm
from msmu._read_write._curation import Marking
from msmu._read_write._local_curation import (
    LOCAL_RULES,
    MSMU_ONLY_DOCUMENTS,
    RULE_DOCUMENTS_PACKAGE,
    _local_document,
    local_curation,
    local_quantity_curation,
)

from test_read_write_curated_reader import _assert_same_values, requires_apb

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SAGE_RESULTS = DATA_DIR / "sage_lfq" / "sage" / "results.sage.tsv"
SAGE_LFQ_QUANTITY = DATA_DIR / "sage_lfq" / "sage" / "lfq.tsv"
SAGE_TMT_RESULTS = DATA_DIR / "sage_tmt" / "sage" / "results.sage.tsv"
SAGE_TMT_QUANTITY = DATA_DIR / "sage_tmt" / "sage" / "tmt.tsv"
DIANN_REPORT = DATA_DIR / "diann_dia" / "diann" / "report.parquet"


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


# The table each upstream-meant document is compiled against by apb2, as the upstream fixture would be.
def _sample_table(document_path: str, tmp_path: Path) -> Path:
    if document_path == "sage/rules.json":
        return SAGE_RESULTS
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
    assert compiled == ["sage/rules.json"]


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
    curated = mm.read_search_result(str(SAGE_RESULTS), software="sage", extra_columns=["semi_enzymatic"])["psm"]

    assert list(curated.var_names) == list(reference.var_names)
    assert list(curated.obs_names) == list(reference.obs_names)
    assert set(curated.var.columns) == set(reference.var.columns)
    for column in reference.var.columns:
        _assert_same_values(reference.var[column], curated.var[column], column)
    assert curated.X.shape == reference.X.shape
    assert np.isnan(curated.X).all()
    assert np.isnan(reference.X).all()
    for key in ("level", "search_engine", "quantification", "label", "acquisition"):
        assert curated.uns[key] == reference.uns[key], key
    assert curated.uns["curation"]["source"] == "msmu"
    assert curated.uns["curation"]["columns"]["feature_id"] == "scannr"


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
        str(SAGE_TMT_RESULTS),
        software="sage",
        quantification_file=str(SAGE_TMT_QUANTITY),
        extra_columns=["semi_enzymatic"],
    )
    curated = curated_mdata["psm"]

    assert list(curated_mdata.mod) == ["psm"]
    assert list(curated.obs_names) == ["TMT126", "TMT127", "TMT128", "TMT129", "TMT130", "TMT131"]
    assert list(curated.obs_names) == list(reference.obs_names)
    assert list(curated.var_names) == list(reference.var_names)
    assert set(curated.var.columns) == set(reference.var.columns)
    for column in reference.var.columns:
        _assert_same_values(reference.var[column], curated.var[column], column)
    assert np.allclose(np.asarray(curated.X, dtype=float), np.asarray(reference.X, dtype=float), equal_nan=True)
    for key in ("level", "search_engine", "quantification", "label", "acquisition"):
        assert curated.uns[key] == reference.uns[key], key
    assert curated.uns["label"] == "tmt"
    quantity_record = curated.uns["curation"]["quantity"]
    assert quantity_record["samples_are"] == "channel"
    assert quantity_record["feature_key"] == {"filename": "filename", "scan_num": "scannr"}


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
