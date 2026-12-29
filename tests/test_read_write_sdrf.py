from msmu._provenance import get_log
import io
import logging

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from mudata import MuData

import msmu as mm
from msmu._preprocessing import _meta as meta_module
from msmu._preprocessing import add_meta
from msmu._read_write import _reader_registry as rr
from msmu._tools import _sdrf_pipelines as sdrf_tools


def _make_mdata(obs_index: list[str]) -> MuData:
    obs = pd.DataFrame(index=obs_index)
    var = pd.DataFrame(index=["feature_1"])
    x = np.ones((len(obs_index), 1))
    return MuData({"psm": AnnData(X=x, obs=obs, var=var)})


def _write_sdrf(tmp_path, content: str):
    path = tmp_path / "sample.sdrf.tsv"
    path.write_text(content)
    return path


def _last_cmd_entry(mdata: MuData) -> dict[str, object]:

    return get_log(mdata)["events"][-1]


class _FakeValidationError:
    def __init__(self, message: str, error_type: int | None):
        self.message = message
        self.error_type = error_type


def test_read_sdrf_preserves_pandas_headers_and_duplicate_suffixes(tmp_path):
    path = _write_sdrf(
        tmp_path,
        "\t".join(
            [
                "source name",
                "assay name",
                "technology type",
                "characteristics[organism]",
                "characteristics[organism]",
                "comment[data file]",
            ]
        )
        + "\n"
        + "\t".join(
            [
                "sample_1",
                "assay_1",
                "mass spectrometry",
                "Homo sapiens",
                "human",
                "run_1.raw",
            ]
        )
        + "\n",
    )

    metadata = mm.read_sdrf(path, validate_sdrf=False)

    assert metadata.columns.tolist() == [
        "source name",
        "assay name",
        "technology type",
        "characteristics[organism]",
        "characteristics[organism].1",
        "comment[data file]",
    ]
    assert metadata.loc[0, "characteristics[organism]"] == "Homo sapiens"
    assert metadata.loc[0, "characteristics[organism].1"] == "human"


def test_registry_read_sdrf_exposes_public_parser(tmp_path):
    path = _write_sdrf(
        tmp_path,
        "\t".join(["source name", "assay name", "technology type"])
        + "\n"
        + "\t".join(["sample_1", "assay_1", "mass spectrometry"])
        + "\n",
    )

    metadata = rr.read_sdrf(path, validate_sdrf=False)

    assert metadata.loc[0, "source name"] == "sample_1"
    assert metadata.loc[0, "assay name"] == "assay_1"


def test_read_sdrf_preserves_empty_and_colliding_header_names(tmp_path):
    path = _write_sdrf(tmp_path, "source name\t\tcomment[x]\tcomment[x]\tcomment[x].1\n001\ta\tb\tc\td\n")

    metadata = mm.read_sdrf(path, validate_sdrf=False)

    assert metadata.columns.tolist() == ["source name", "Unnamed: 1", "comment[x]", "comment[x].2", "comment[x].1"]
    assert metadata.iloc[0].tolist() == ["001", "a", "b", "c", "d"]


def test_read_sdrf_preserves_literal_na_tokens_and_zero_padded_identifiers(tmp_path):
    path = _write_sdrf(
        tmp_path,
        "source name\tassay name\tfactor value[condition]\n"
        "001\t0001\tNA\n"
        "002\t0002\tNaN\n"
        "003\t0003\tnull\n"
        "004\t0004\t\n"
        '005\t0005\t""\n',
    )

    metadata = mm.read_sdrf(path, validate_sdrf=False)

    assert metadata["source name"].tolist() == ["001", "002", "003", "004", "005"]
    assert metadata["assay name"].tolist() == ["0001", "0002", "0003", "0004", "0005"]
    assert metadata["factor value[condition]"].iloc[:3].tolist() == ["NA", "NaN", "null"]
    assert metadata["factor value[condition]"].iloc[3:].isna().all()
    assert metadata.attrs == {}


def test_read_sdrf_reports_empty_source(tmp_path):
    path = _write_sdrf(tmp_path, "")

    with pytest.raises(ValueError, match="is empty"):
        mm.read_sdrf(path, validate_sdrf=False)


def test_read_sdrf_reads_url_like_sources_via_tabular_ingestion(monkeypatch):
    url = "https://example.test/sample.sdrf.tsv"
    content = (
        "\t".join(["source name", "assay name", "technology type"])
        + "\n"
        + "\t".join(["sample_1", "assay_1", "mass spectrometry"])
        + "\n"
    )
    opened: list[str] = []

    def fake_urlopen(source, **kwargs):
        opened.append(source)
        return io.BytesIO(content.encode())

    from msmu._core import _sources
    monkeypatch.setattr(_sources, "urlopen", fake_urlopen)

    metadata = mm.read_sdrf(url, validate_sdrf=False)

    assert metadata.loc[0, "source name"] == "sample_1"
    assert metadata.attrs == {}
    assert opened == [url]


def test_read_sdrf_validation_uses_explicit_path_without_storing_it(monkeypatch, tmp_path):
    path = _write_sdrf(tmp_path, "source name\n001\n")
    validated = []
    monkeypatch.setattr(sdrf_tools, "validate_sdrf_dataframe", lambda dataframe, **kwargs: validated.append(kwargs))

    metadata = meta_module.read_sdrf(path)

    assert metadata.attrs == {}
    assert validated[0]["source"] == str(path)


@pytest.mark.parametrize("operation", ["validate", "attach", "add-meta"])
def test_sdrf_dataframe_validation_ignores_source_attrs(monkeypatch, caplog, operation):
    metadata = pd.DataFrame({"source name": ["sample_1"], "comment[data file]": ["run_1.raw"]})
    metadata.attrs = {"sdrf_file": "legacy-source.tsv", "user_note": "keep"}
    validated = []
    monkeypatch.setattr(sdrf_tools, "validate_sdrf_dataframe", lambda dataframe, **kwargs: validated.append(kwargs))

    with caplog.at_level(logging.INFO, logger="msmu"):
        if operation == "validate":
            meta_module.validate_sdrf_file(metadata)
        elif operation == "attach":
            mm.pp.attach_sdrf(_make_mdata(["run_1.raw"]), metadata)
        else:
            add_meta(_make_mdata(["run_1.raw"]), metadata, format="sdrf", metadata_on="comment[data file]")

    assert validated[0]["source"] is None
    assert "Validating SDRF metadata for DataFrame." in caplog.text
    assert "legacy-source.tsv" not in caplog.text
    assert metadata.attrs == {"sdrf_file": "legacy-source.tsv", "user_note": "keep"}


def test_add_meta_sdrf_validates_through_pipeline_and_only_logs_validation_result(monkeypatch, tmp_path):
    path = _write_sdrf(
        tmp_path,
        "\t".join(["source name", "assay name", "technology type", "comment[data file]"])
        + "\n"
        + "\t".join(["sample_1", "assay_1", "mass spectrometry", "run_1.raw"])
        + "\n",
    )
    mdata = _make_mdata(["run_1.raw"])
    validated: list[dict[str, object]] = []

    def fake_validate(sdrf, *, source=None, template="ms-proteomics", skip_ontology=True):
        validated.append(
            {
                "sdrf": sdrf,
                "source": source,
                "template": template,
                "skip_ontology": skip_ontology,
            }
        )

    monkeypatch.setattr(sdrf_tools, "validate_sdrf_dataframe", fake_validate)

    out = add_meta(mdata, path, format="sdrf", metadata_on="comment[data file]")

    assert out.obs["source name"].tolist() == ["sample_1"]
    assert len(validated) == 1
    assert isinstance(validated[0]["sdrf"], pd.DataFrame)
    assert validated[0]["sdrf"].columns.tolist() == [
        "source name",
        "assay name",
        "technology type",
        "comment[data file]",
    ]
    assert validated[0]["source"] == str(path)
    assert "meta" not in out.uns
    assert "stdout" not in _last_cmd_entry(out)


def test_add_meta_sdrf_raw_dataframe_keeps_headers_before_matching(monkeypatch, tmp_path):
    path = _write_sdrf(
        tmp_path,
        "\t".join(
            [
                "source name",
                "assay name",
                "technology type",
                "comment[data file]",
                "factor value[condition]",
            ]
        )
        + "\n"
        + "\t".join(["sample_1", "assay_1", "mass spectrometry", "run_1.raw", "treated"])
        + "\n",
    )
    metadata = pd.read_csv(path, sep="\t")
    mdata = _make_mdata(["run_1.raw"])
    validated: list[dict[str, object]] = []

    def fake_validate_sdrf_file(sdrf_file, *, skip_ontology, source_name=None):
        validated.append(
            {
                "sdrf_file": sdrf_file,
                "skip_ontology": skip_ontology,
                "source_name": source_name,
            }
        )

    monkeypatch.setattr(meta_module, "validate_sdrf_file", fake_validate_sdrf_file)

    out = add_meta(mdata, metadata, format="sdrf", metadata_on="comment[data file]")

    assert out.obs["source name"].tolist() == ["sample_1"]
    assert out.obs["factor value[condition]"].tolist() == ["treated"]
    assert len(validated) == 1
    assert isinstance(validated[0]["sdrf_file"], pd.DataFrame)
    assert validated[0]["sdrf_file"].columns.tolist() == [
        "source name",
        "assay name",
        "technology type",
        "comment[data file]",
        "factor value[condition]",
    ]
    assert validated[0]["source_name"] is None


def test_add_meta_sdrf_defaults_to_metadata_index_when_metadata_on_is_omitted(tmp_path):
    path = _write_sdrf(
        tmp_path,
        "\t".join(["source name", "assay name", "technology type", "comment[data file]"])
        + "\n"
        + "\t".join(["sample_1", "assay_1", "mass spectrometry", "run_1.raw"])
        + "\n",
    )
    mdata = _make_mdata(["run_1"])

    with pytest.raises(
        ValueError,
        match="metadata could not be matched to psm\\.obs using metadata key 'index' and obs key 'index'",
    ):
        add_meta(mdata, path, format="sdrf", validate_sdrf=False)


def test_add_meta_sdrf_can_target_named_obs_column(tmp_path):
    path = _write_sdrf(
        tmp_path,
        "\t".join(
            [
                "source name",
                "assay name",
                "technology type",
                "comment[data file]",
                "factor value[condition]",
            ]
        )
        + "\n"
        + "\t".join(["sample_1", "assay_1", "mass spectrometry", "fileA.raw", "treated"])
        + "\n"
        + "\t".join(["sample_2", "assay_2", "mass spectrometry", "fileB.raw", "control"])
        + "\n",
    )
    mdata = _make_mdata(["sample_a", "sample_b"])
    mdata.mod["psm"].obs["run"] = ["fileA.raw", "fileB.raw"]

    out = add_meta(
        mdata,
        path,
        format="sdrf",
        metadata_on="comment[data file]",
        obs_columns="run",
        validate_sdrf=False,
    )

    assert out.obs["source name"].tolist() == ["sample_1", "sample_2"]
    assert out.obs["factor value[condition]"].tolist() == ["treated", "control"]


def test_tools_validate_sdrf_dataframe_uses_schema_validator(monkeypatch):
    schemas = pytest.importorskip("sdrf_pipelines.sdrf.schemas")
    sdrf_pkg = pytest.importorskip("sdrf_pipelines.sdrf.sdrf")
    calls: dict[str, object] = {}

    class FakeValidator:
        def __init__(self, registry):
            calls["registry"] = registry

        def validate(self, sdrf, template, use_ols_cache_only=False, skip_ontology=False):
            calls["sdrf"] = sdrf
            calls["template"] = template
            calls["use_ols_cache_only"] = use_ols_cache_only
            calls["skip_ontology"] = skip_ontology
            return []

    monkeypatch.setattr(schemas, "SchemaRegistry", lambda: "registry")
    monkeypatch.setattr(schemas, "SchemaValidator", FakeValidator)

    sdrf_tools.validate_sdrf_dataframe(
        pd.DataFrame({"source name": ["sample_1"], "assay name": ["assay_1"]}),
        source="inline",
    )

    assert isinstance(calls["sdrf"], sdrf_pkg.SDRFDataFrame)
    assert calls["sdrf"].columns == ["source name", "assay name"]
    assert calls["template"] == "ms-proteomics"
    assert calls["use_ols_cache_only"] is False
    assert calls["skip_ontology"] is True


def test_tools_validate_sdrf_dataframe_raises_for_pipeline_errors(monkeypatch):
    schemas = pytest.importorskip("sdrf_pipelines.sdrf.schemas")

    class FakeValidator:
        def __init__(self, registry):
            self.registry = registry

        def validate(self, sdrf, template, use_ols_cache_only=False, skip_ontology=False):
            return [
                _FakeValidationError("missing source name", logging.ERROR),
                _FakeValidationError("missing source name", logging.ERROR),
                _FakeValidationError("warning only", logging.WARNING),
            ]

    monkeypatch.setattr(schemas, "SchemaRegistry", lambda: object())
    monkeypatch.setattr(schemas, "SchemaValidator", FakeValidator)

    with pytest.raises(
        ValueError,
        match="SDRF validation failed for sample.sdrf.tsv: missing source name",
    ):
        sdrf_tools.validate_sdrf_dataframe(
            pd.DataFrame({"source name": ["sample_1"], "assay name": ["assay_1"]}),
            source="sample.sdrf.tsv",
            skip_ontology=False,
        )


_SDRF_MIN = (
    "source name\tcharacteristics[organism]\tcomment[data file]\tcomment[label]\n"
    "t0h\tHomo sapiens\trun1.mzML\tTMT126\n"
    "t1h\tHomo sapiens\trun1.mzML\tTMT127\n"
)


def test_attach_sdrf_stores_dataframe_in_uns_without_touching_obs():
    sdrf = pd.DataFrame({"source name": ["t0h", "t1h"], "comment[label]": ["TMT126", "TMT127"]})
    mdata = _make_mdata(["TMT126", "TMT127"])

    out = mm.pp.attach_sdrf(mdata, sdrf, validate=False)

    stored = out.uns["sdrf"]
    assert isinstance(stored, pd.DataFrame)
    assert list(stored.columns) == ["source name", "comment[label]"]
    assert stored.shape == (2, 2)
    # obs is left untouched -- the SDRF lives only in uns
    assert list(out.mod["psm"].obs.columns) == []
    # the input mdata is not mutated (attach copies)
    assert "sdrf" not in mdata.uns


def test_attach_sdrf_reads_path_and_stores_whole_table(tmp_path):
    path = _write_sdrf(tmp_path, _SDRF_MIN)

    out = mm.pp.attach_sdrf(_make_mdata(["TMT126", "TMT127"]), path, validate=False)

    stored = out.uns["sdrf"]
    assert stored.shape == (2, 4)
    assert list(stored.columns)[0] == "source name"
    assert stored.loc[0, "comment[label]"] == "TMT126"


def test_attach_sdrf_survives_h5mu_roundtrip(tmp_path):
    import mudata

    path = _write_sdrf(tmp_path, _SDRF_MIN)
    out = mm.pp.attach_sdrf(_make_mdata(["TMT126", "TMT127"]), path, validate=False)

    h5 = tmp_path / "attached.h5mu"
    out.write_h5mu(str(h5))
    restored = mudata.read_h5mu(str(h5)).uns["sdrf"]

    assert isinstance(restored, pd.DataFrame)
    assert restored.shape == (2, 4)
    assert list(restored.columns) == [
        "source name",
        "characteristics[organism]",
        "comment[data file]",
        "comment[label]",
    ]
    assert restored.loc[1, "comment[label]"] == "TMT127"


def test_attach_sdrf_validates_when_requested(monkeypatch):
    seen = {}

    def fake_validate(dataframe, **kwargs):
        seen["called"] = True

    monkeypatch.setattr(meta_module, "validate_sdrf_file", fake_validate)

    mm.pp.attach_sdrf(
        _make_mdata(["TMT126"]),
        pd.DataFrame({"source name": ["t0h"], "comment[label]": ["TMT126"]}),
        validate=True,
    )

    assert seen.get("called")


def test_attach_sdrf_rejects_non_mudata():
    with pytest.raises(TypeError, match="MuData"):
        mm.pp.attach_sdrf(pd.DataFrame({"a": [1]}), pd.DataFrame({"source name": ["t0h"]}), validate=False)


_SDRF_TMT_FRAC = pd.DataFrame(
    {
        "comment[label]": ["TMT126", "TMT127", "TMT126", "TMT127"],
        "source name": ["t0h", "t1h", "t0h", "t1h"],
        "comment[fraction identifier]": ["1", "1", "2", "2"],  # varies within a channel
    }
)


def _tmt_mdata_with_sdrf(sdrf: pd.DataFrame | None = None) -> MuData:
    mdata = _make_mdata(["TMT126", "TMT127"])
    mdata.mod["psm"].uns["label"] = "tmt"
    return mm.pp.attach_sdrf(mdata, _SDRF_TMT_FRAC if sdrf is None else sdrf, validate=False)


def test_apply_sdrf_projects_functional_columns_and_skips_varying():
    obs = mm.pp.apply_sdrf_to_obs(_tmt_mdata_with_sdrf()).mod["psm"].obs
    # one source name per channel -> projected
    assert list(obs["source name"]) == ["t0h", "t1h"]
    # fraction varies within a channel -> not projectable, stays only in uns
    assert "comment[fraction identifier]" not in obs.columns


def test_apply_sdrf_auto_key_tmt_vs_label_free():
    tmt = mm.pp.apply_sdrf_to_obs(_tmt_mdata_with_sdrf())
    assert list(tmt.mod["psm"].obs["source name"]) == ["t0h", "t1h"]

    # SDRF keeps file extensions; readers store bare stems -> apply strips the SDRF extension to match
    sdrf_lf = pd.DataFrame(
        {"comment[data file]": ["runA.mzML", "runB.mzML"], "source name": ["ctrl", "case"]}
    )
    m = mm.pp.attach_sdrf(_make_mdata(["runA", "runB"]), sdrf_lf, validate=False)
    lf = mm.pp.apply_sdrf_to_obs(m)  # no uns label -> defaults to comment[data file], extension-insensitive
    assert list(lf.mod["psm"].obs["source name"]) == ["ctrl", "case"]


def test_apply_sdrf_set_index_replaces_obs_index():
    out = mm.pp.apply_sdrf_to_obs(_tmt_mdata_with_sdrf(), set_index="source name")
    assert list(out.mod["psm"].obs.index) == ["t0h", "t1h"]


def test_apply_sdrf_set_index_relabels_obsm_frames_such_as_an_obs_filter():
    """An obs filter lives in obsm["filter"] with its own copy of the obs labels.

    Renaming obs has to carry it along -- otherwise the next copy of the modality fails on the
    mismatch. This is the TMT order: blank channels are filtered out first, because they have no
    sample name to index by, and only then are the observations renamed.
    """
    mdata = _tmt_mdata_with_sdrf()
    mdata.mod["psm"].obs["is_kept"] = True
    mdata = mm.pp.add_filter(mdata, modality="psm", column="is_kept", keep="eq", value=True, on="obs")
    mdata = mm.pp.apply_filter(mdata, modality="psm")

    out = mm.pp.apply_sdrf_to_obs(mdata, set_index="source name")

    assert list(out.mod["psm"].obsm["filter"].index) == ["t0h", "t1h"]
    out.copy()  # raised "value.index does not match parent's obs names" before the fix


def test_apply_sdrf_set_index_keeps_earlier_global_obs_columns_on_their_samples():
    mdata = mm.pp.add_meta(_tmt_mdata_with_sdrf(), pd.DataFrame({"batch": ["B1", "B2"]}, index=["TMT126", "TMT127"]))

    out = mm.pp.apply_sdrf_to_obs(mdata, set_index="source name")

    assert out.obs_names.tolist() == ["t0h", "t1h"]
    assert out.obs["batch"].tolist() == ["B1", "B2"]


def test_apply_sdrf_set_index_on_an_unprojected_column_says_it_must_be_projected():
    with pytest.raises(ValueError, match=r"not a column of psm\.obs; it must be a projected SDRF column"):
        mm.pp.apply_sdrf_to_obs(_tmt_mdata_with_sdrf(), set_index="comment[fraction identifier]")


def test_apply_sdrf_named_nonfunctional_column_raises():
    with pytest.raises(ValueError, match="not a function"):
        mm.pp.apply_sdrf_to_obs(_tmt_mdata_with_sdrf(), columns="comment[fraction identifier]")


def test_apply_sdrf_set_index_nonunique_raises():
    sdrf = pd.DataFrame({"comment[label]": ["TMT126", "TMT127"], "source name": ["dup", "dup"]})
    with pytest.raises(ValueError, match="not unique"):
        mm.pp.apply_sdrf_to_obs(_tmt_mdata_with_sdrf(sdrf), set_index="source name")


def test_apply_sdrf_requires_attached_sdrf():
    with pytest.raises(ValueError, match="No SDRF attached"):
        mm.pp.apply_sdrf_to_obs(_make_mdata(["TMT126"]))


def test_apply_sdrf_leaves_uns_sdrf_unchanged():
    mdata = _tmt_mdata_with_sdrf()
    out = mm.pp.apply_sdrf_to_obs(mdata)
    assert out.uns["sdrf"].shape == (4, 3)
    assert "comment[fraction identifier]" in out.uns["sdrf"].columns


def test_apply_sdrf_populates_mdata_level_obs():
    # projected columns must reach the MuData-level obs, not only the modality obs
    # (consumers such as correct_batch_effect read mdata.obs)
    out = mm.pp.apply_sdrf_to_obs(_tmt_mdata_with_sdrf())
    assert "source name" in out.obs.columns
    assert list(out.obs["source name"]) == ["t0h", "t1h"]


def test_apply_sdrf_warns_on_unmatched_obs_keys_it_keeps(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(
        meta_module.logger,
        "warning",
        lambda message, *args, **kwargs: seen.append(message % args if args else message),
    )
    sdrf = pd.DataFrame({"comment[label]": ["TMT126", "TMT127"], "source name": ["t0h", "t1h"]})
    mdata = _make_mdata(["TMT126", "TMT999"])  # TMT999 is absent from the SDRF
    mdata.mod["psm"].uns["label"] = "tmt"
    mdata = mm.pp.attach_sdrf(mdata, sdrf, validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata, drop_unmatched=False)

    assert any("absent from SDRF" in message for message in seen)
    assert out.mod["psm"].obs["source name"].iloc[0] == "t0h"
    assert pd.isna(out.mod["psm"].obs["source name"].iloc[1])


def test_apply_sdrf_composite_key_matches_channel_set():
    # obs are 'channel_set' (as produced by split_tmt); match on the (label, batch) composite key
    sdrf = pd.DataFrame(
        {
            "comment[label]": ["TMT126", "TMT127", "TMT126", "TMT127"],
            "comment[sample preparation batch]": ["set1", "set1", "set2", "set2"],
            "source name": ["a", "b", "c", "d"],
        }
    )
    mdata = _make_mdata(["TMT126_set1", "TMT127_set1", "TMT126_set2", "TMT127_set2"])
    mdata.mod["psm"].uns["label"] = "tmt"
    mdata = mm.pp.attach_sdrf(mdata, sdrf, validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata, on=["comment[label]", "comment[sample preparation batch]"])

    assert list(out.mod["psm"].obs["source name"]) == ["a", "b", "c", "d"]


def test_apply_sdrf_warns_split_needed_when_nothing_projects(monkeypatch):
    # multi-set TMT before split: obs are channels, SDRF spans channel x set -> nothing projectable
    seen: list[str] = []
    monkeypatch.setattr(
        meta_module.logger,
        "warning",
        lambda message, *args, **kwargs: seen.append(message % args if args else message),
    )
    sdrf = pd.DataFrame(
        {
            "comment[label]": ["TMT126", "TMT126", "TMT127", "TMT127"],
            "comment[sample preparation batch]": ["set1", "set2", "set1", "set2"],
            "source name": ["a", "b", "c", "d"],
        }
    )
    mdata = _make_mdata(["TMT126", "TMT127"])  # channels only, not yet split
    mdata.mod["psm"].uns["label"] = "tmt"
    mdata = mm.pp.attach_sdrf(mdata, sdrf, validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata)  # on=None -> comment[label]; each channel spans 2 sets -> all skip

    assert list(out.mod["psm"].obs.columns) == []  # nothing projected
    assert any("split_tmt" in message for message in seen)


def test_apply_sdrf_matches_filename_ignoring_extension():
    # readers store bare stems (e.g. DIA-NN "QExHF03751"); SDRF comment[data file] keeps ".mzML"
    sdrf = pd.DataFrame(
        {"comment[data file]": ["QExHF03751.mzML", "QExHF03753.mzML"], "source name": ["a", "b"]}
    )
    mdata = mm.pp.attach_sdrf(_make_mdata(["QExHF03751", "QExHF03753"]), sdrf, validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata)  # defaults to comment[data file], extension-insensitive

    assert list(out.mod["psm"].obs["source name"]) == ["a", "b"]
    # uns keeps the original filenames (with extension) -- only matching is normalised
    assert list(out.uns["sdrf"]["comment[data file]"]) == ["QExHF03751.mzML", "QExHF03753.mzML"]


# --- obs order ----------------------------------------------------------------------------------


def _label_free_sdrf(file_order: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "comment[data file]": [f"{name}.raw" for name in file_order],
            "source name": [f"sample_{name}" for name in file_order],
        }
    )


def test_apply_sdrf_orders_obs_by_sdrf_rows_by_default():
    # readers order obs alphabetically (DIA-NN) or by quant column; the SDRF carries the plate order
    mdata = _make_mdata(["cell_A3", "cells_A10", "ctrl_A1"])
    psm = mdata.mod["psm"]
    psm.X = np.array([[3.0], [10.0], [1.0]])
    psm.layers["raw"] = psm.X.copy()
    psm.obsm["filter"] = pd.DataFrame({"keep": [True, False, True]}, index=psm.obs_names)
    mdata = mm.pp.attach_sdrf(mdata, _label_free_sdrf(["ctrl_A1", "cell_A3", "cells_A10"]), validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata)

    psm = out.mod["psm"]
    assert list(psm.obs_names) == ["ctrl_A1", "cell_A3", "cells_A10"]
    assert list(out.obs_names) == ["ctrl_A1", "cell_A3", "cells_A10"]
    # rows travel with their names: X, layers and obsm stay aligned to obs
    assert psm.X[:, 0].tolist() == [1.0, 3.0, 10.0]
    assert psm.layers["raw"][:, 0].tolist() == [1.0, 3.0, 10.0]
    assert psm.obsm["filter"]["keep"].tolist() == [True, True, False]
    assert list(psm.obs["source name"]) == ["sample_ctrl_A1", "sample_cell_A3", "sample_cells_A10"]
    assert list(out.obs["source name"]) == ["sample_ctrl_A1", "sample_cell_A3", "sample_cells_A10"]
    assert list(out.uns["sdrf"]["comment[data file]"]) == ["ctrl_A1.raw", "cell_A3.raw", "cells_A10.raw"]


def test_apply_sdrf_orders_every_modality_together():
    obs = pd.DataFrame(index=["b", "a"])
    mdata = MuData(
        {
            "psm": AnnData(X=np.array([[2.0], [1.0]]), obs=obs.copy(), var=pd.DataFrame(index=["psm_1"])),
            "peptide": AnnData(X=np.array([[20.0], [10.0]]), obs=obs.copy(), var=pd.DataFrame(index=["peptide_1"])),
        }
    )
    mdata = mm.pp.attach_sdrf(mdata, _label_free_sdrf(["a", "b"]), validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata)

    assert list(out.obs_names) == ["a", "b"]
    assert list(out.mod["psm"].obs_names) == ["a", "b"]
    assert list(out.mod["peptide"].obs_names) == ["a", "b"]
    assert out.mod["psm"].X[:, 0].tolist() == [1.0, 2.0]
    assert out.mod["peptide"].X[:, 0].tolist() == [10.0, 20.0]


def test_apply_sdrf_keeps_unmatched_obs_after_matched_ones_in_their_own_order():
    mdata = _make_mdata(["blank_2", "a", "blank_1", "b"])
    mdata = mm.pp.attach_sdrf(mdata, _label_free_sdrf(["b", "a"]), validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata, drop_unmatched=False)

    assert list(out.mod["psm"].obs_names) == ["b", "a", "blank_2", "blank_1"]
    assert out.mod["psm"].obs["source name"].isna().tolist() == [False, False, True, True]


# --- observations absent from the SDRF ----------------------------------------------------------


@pytest.mark.parametrize("order_obs, expected", [(True, ["b", "a"]), (False, ["a", "b"])])
def test_apply_sdrf_removes_runs_absent_from_the_sdrf_and_names_them(caplog, order_obs, expected):
    mdata = _make_mdata(["blank_2", "a", "blank_1", "b"])
    mdata.mod["psm"].X = np.array([[20.0], [1.0], [10.0], [2.0]])
    mdata = mm.pp.attach_sdrf(mdata, _label_free_sdrf(["b", "a"]), validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata, order_obs=order_obs)

    assert list(out.obs_names) == list(out.mod["psm"].obs_names) == expected
    assert out.mod["psm"].X[:, 0].tolist() == [{"a": 1.0, "b": 2.0}[name] for name in expected]
    assert out.obs["source name"].notna().all()
    assert "removed 2 of 4 observation(s)" in caplog.text
    assert "['blank_2', 'blank_1']" in caplog.text
    assert list(mdata.obs_names) == ["blank_2", "a", "blank_1", "b"]


def _runs_mdata(x_by_modality: dict, var_by_modality: dict, label: str) -> MuData:
    mdata = MuData(
        {
            name: AnnData(X=x, obs=pd.DataFrame(index=["a", "b", "blank"]), var=var_by_modality[name])
            for name, x in x_by_modality.items()
        }
    )
    mdata.mod["psm"].uns["label"] = label
    return mm.pp.attach_sdrf(mdata, _label_free_sdrf(["b", "a"]), validate=False)


@pytest.mark.parametrize("matrix", ["identifications only", "dense", "sparse"])
def test_apply_sdrf_removes_the_variables_found_only_in_a_removed_run(matrix):
    psm_x = np.array([[1.0, np.nan, np.nan], [np.nan, 2.0, np.nan], [np.nan, np.nan, 3.0]])
    psm_x = {
        "identifications only": None,
        "dense": psm_x,
        "sparse": sp.csr_matrix(([1.0, 2.0, 3.0], ([0, 1, 2], [0, 1, 2])), shape=(3, 3)),
    }[matrix]
    peptide_x = np.array([[1.0, np.nan, np.nan], [2.0, np.nan, np.nan], [3.0, 4.0, np.nan]])
    mdata = _runs_mdata(
        {"psm": psm_x, "peptide": peptide_x},
        {
            "psm": pd.DataFrame({"filename": pd.Categorical(["a", "b", "blank"])}, index=["p1", "p2", "p3"]),
            "peptide": pd.DataFrame(index=["shared", "blank_only", "never_quantified"]),
        },
        label="label_free",
    )

    out = mm.pp.apply_sdrf_to_obs(mdata, set_index="source name")

    assert list(out.obs_names) == ["sample_b", "sample_a"]
    assert list(out.mod["psm"].var_names) == ["p1", "p2"]
    assert list(out.mod["peptide"].var_names) == ["shared", "never_quantified"]
    assert list(out.var_names) == ["p1", "p2", "shared", "never_quantified"]
    assert out.mod["peptide"].X[:, 0].tolist() == [2.0, 1.0]
    kept = mm.pp.apply_sdrf_to_obs(mdata, drop_unmatched=False)
    assert kept.n_vars == mdata.n_vars == 6


def test_apply_sdrf_keeps_the_only_identification_of_a_peptide_quantified_in_the_remaining_runs():
    mdata = _runs_mdata(
        {"psm": None, "peptide": np.array([[1.0, 5.0, np.nan], [2.0, 6.0, np.nan], [3.0, 7.0, 8.0]])},
        {
            "psm": pd.DataFrame(
                {
                    "filename": ["a", "blank", "blank", "blank"],
                    "peptide": ["AAK", "AAK", "CCR", "DDK"],
                },
                index=["AAK_a", "AAK_blank", "CCR_blank", "DDK_blank"],
            ),
            "peptide": pd.DataFrame(index=["AAK", "CCR", "DDK"]),
        },
        label="label_free",
    )

    out = mm.pp.apply_sdrf_to_obs(mdata)

    # CCR was matched between runs into a and b; AAK has another PSM and DDK no value left
    assert list(out.mod["psm"].var_names) == ["AAK_a", "CCR_blank"]
    assert list(out.mod["peptide"].var_names) == ["AAK", "CCR"]


def test_apply_sdrf_keeps_every_tmt_variable():
    mdata = _make_mdata(["TMT126", "TMT127", "TMT131"])
    psm = mdata.mod["psm"]
    psm.X = np.array([[np.nan], [np.nan], [1.0]])
    psm.uns["label"] = "tmt"
    psm.var["filename"] = "fraction_1"

    out = mm.pp.apply_sdrf_to_obs(mm.pp.attach_sdrf(mdata, _SDRF_TMT_FRAC, validate=False))

    assert out.mod["psm"].shape == (2, 1)


def test_apply_sdrf_set_index_works_with_an_empty_tmt_channel():
    mdata = _make_mdata(["TMT126", "TMT127", "TMT131"])
    mdata.mod["psm"].uns["label"] = "tmt"
    mdata = mm.pp.attach_sdrf(mdata, _SDRF_TMT_FRAC, validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata, set_index="source name")

    assert list(out.obs_names) == ["t0h", "t1h"]


def test_apply_sdrf_removes_nothing_when_nothing_matches(caplog):
    mdata = mm.pp.attach_sdrf(_make_mdata(["x", "y"]), _label_free_sdrf(["a", "b"]), validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata)

    assert list(out.obs_names) == ["x", "y"]
    assert "removed" not in caplog.text
    assert "absent from SDRF" in caplog.text


def test_apply_sdrf_keeps_modalities_on_the_same_samples_when_one_does_not_match():
    # a peptide modality has no uns["label"], so its channels are looked up among the data files
    obs = pd.DataFrame(index=["TMT126", "TMT127", "TMT131"])
    mdata = MuData(
        {
            name: AnnData(X=np.ones((3, 1)), obs=obs.copy(), var=pd.DataFrame(index=[f"{name}_1"]))
            for name in ("psm", "peptide")
        }
    )
    mdata.mod["psm"].uns["label"] = "tmt"
    sdrf = _SDRF_TMT_FRAC.assign(**{"comment[data file]": ["f1.raw", "f1.raw", "f2.raw", "f2.raw"]})
    mdata = mm.pp.attach_sdrf(mdata, sdrf, validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata)

    assert list(out.mod["psm"].obs_names) == list(out.mod["peptide"].obs_names) == ["TMT126", "TMT127"]


def test_apply_sdrf_order_obs_false_keeps_reader_order():
    mdata = mm.pp.attach_sdrf(_make_mdata(["a", "b"]), _label_free_sdrf(["b", "a"]), validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata, order_obs=False)

    assert list(out.mod["psm"].obs_names) == ["a", "b"]
    assert list(out.mod["psm"].obs["source name"]) == ["sample_a", "sample_b"]


def test_apply_sdrf_orders_by_first_sdrf_row_of_each_key():
    # fractionated TMT: each channel appears once per fraction; its first row decides the position
    mdata = _make_mdata(["TMT127", "TMT126"])
    mdata.mod["psm"].uns["label"] = "tmt"
    mdata = mm.pp.attach_sdrf(mdata, _SDRF_TMT_FRAC, validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata)

    assert list(out.mod["psm"].obs_names) == ["TMT126", "TMT127"]
    assert list(out.mod["psm"].obs["source name"]) == ["t0h", "t1h"]


def test_apply_sdrf_set_index_renames_the_reordered_obs():
    mdata = _make_mdata(["a", "b"])
    mdata.mod["psm"].X = np.array([[1.0], [2.0]])
    mdata.mod["psm"].obsm["filter"] = pd.DataFrame({"keep": [True, False]}, index=["a", "b"])
    mdata = mm.pp.attach_sdrf(mdata, _label_free_sdrf(["b", "a"]), validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata, set_index="source name")

    psm = out.mod["psm"]
    assert list(psm.obs_names) == ["sample_b", "sample_a"]
    assert list(out.obs_names) == ["sample_b", "sample_a"]
    assert psm.X[:, 0].tolist() == [2.0, 1.0]
    assert list(psm.obsm["filter"].index) == ["sample_b", "sample_a"]
    assert psm.obsm["filter"]["keep"].tolist() == [False, True]


def test_apply_sdrf_composite_key_orders_channel_set_obs():
    sdrf = pd.DataFrame(
        {
            "comment[label]": ["TMT126", "TMT127", "TMT126", "TMT127"],
            "comment[sample preparation batch]": ["set2", "set2", "set1", "set1"],
            "source name": ["a", "b", "c", "d"],
        }
    )
    mdata = _make_mdata(["TMT126_set1", "TMT127_set1", "TMT126_set2", "TMT127_set2"])
    mdata.mod["psm"].uns["label"] = "tmt"
    mdata = mm.pp.attach_sdrf(mdata, sdrf, validate=False)

    out = mm.pp.apply_sdrf_to_obs(mdata, on=["comment[label]", "comment[sample preparation batch]"])

    assert list(out.mod["psm"].obs_names) == ["TMT126_set2", "TMT127_set2", "TMT126_set1", "TMT127_set1"]
    assert list(out.mod["psm"].obs["source name"]) == ["a", "b", "c", "d"]
