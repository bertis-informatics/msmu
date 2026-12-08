import shutil
from pathlib import Path

import pytest

import msmu as mm

SAGE_TMT_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "sage_tmt" / "sage"


def test_search_reader_sources_live_only_in_provenance_and_relocate(tmp_path):
    identification = Path(shutil.copy(SAGE_TMT_DIRECTORY / "results.sage.tsv", tmp_path))
    quantification = Path(shutil.copy(SAGE_TMT_DIRECTORY / "tmt.tsv", tmp_path))
    with mm.pv.options(hashing=True):
        original = mm.read_search_result(identification, software="sage", quantification_file=quantification)
        original = mm.pp.log2_transform(original, modality="psm")
        digest = mm.pv.compute_hash(original)
        reader_event = mm.pv.get_log(original)["events"][0]
        assert reader_event["outputs"][0]["hash"]["normalization"] == "msmu-v2"
        assert reader_event["parameters"]["identification_file"]["path"] == str(identification)
        assert reader_event["parameters"]["quantification_file"]["path"] == str(quantification)

        replacements = {}
        for source in (identification, quantification):
            moved = tmp_path / f"moved-{source.name}"
            source.rename(moved)
            replacements[str(source)] = moved

        replayed = mm.pv.replay(original, sources=replacements)
        namespace = {}
        exec(mm.pv.to_script(original, sources=replacements), namespace)

    for result in (original, replayed, namespace["mdata"]):
        assert mm.pv.compute_hash(result) == digest
        for owner in (result, *result.mod.values()):
            assert "identification_file" not in owner.uns
            assert "quantification_file" not in owner.uns

    with replacements[str(quantification)].open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="hash mismatch at read_search_result"):
        mm.pv.replay(original, sources=replacements)
    with pytest.raises(ValueError, match="hash mismatch at read_search_result"):
        exec(mm.pv.to_script(original, sources=replacements), {})
