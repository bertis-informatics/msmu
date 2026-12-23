from pathlib import Path

from msmu._provenance import get_log
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from mudata import MuData

from msmu._preprocessing._infer_protein import (
    _classify_peptide_type,
    _make_peptide_map,
    _make_protein_map,
    infer_protein,
)
from msmu._utils.protein import select_repr_protein, select_representative

DIANN_TUTORIAL_REPORT = Path(__file__).resolve().parent.parent / "data" / "diann_dia" / "diann" / "report.parquet"


def _make_peptide_mdata(*, modality: str = "peptide") -> MuData:
    obs = pd.DataFrame(index=["s1", "s2"])
    var = pd.DataFrame(
        {
            "stripped_peptide": ["pep1", "pep2"],
            "proteins": ["P1", "P2"],
        },
        index=["f1", "f2"],
    )
    adata = AnnData(X=np.array([[1.0, 2.0], [3.0, 4.0]]), obs=obs, var=var)

    return MuData({modality: adata})


def _make_target_and_decoy_peptide_mdata(
    peptides: list[str], proteins: list[str], decoy: list[int], engine_protein_groups: list[str] | None = None
) -> MuData:
    var = pd.DataFrame(
        {"stripped_peptide": peptides, "proteins": proteins, "decoy": decoy},
        index=[f"f{position}" for position in range(len(peptides))],
    )
    if engine_protein_groups is not None:
        var["engine_protein_group"] = engine_protein_groups
    adata = AnnData(X=np.ones((2, len(peptides))), obs=pd.DataFrame(index=["s1", "s2"]), var=var)
    return MuData({"peptide": adata})


def test_select_representative_prefers_swissprot_canonical():
    entry_type_by_accession = {"P1": "sp", "P2-2": "sp", "P3": "tr"}
    assert select_representative("P1,P2-2;P3", entry_type_by_accession) == "P1"


def test_select_representative_falls_back_to_isoform_then_trembl():
    entry_type_by_accession = {"P2-2": "sp", "P3": "tr"}
    assert select_representative("P3,P2-2", entry_type_by_accession) == "P2-2"
    assert select_representative("P3", entry_type_by_accession) == "P3"


def test_select_representative_uses_contaminant_behavior():
    assert select_representative("Cont_C1", {"Cont_C1": "contam_sp"}) == "Cont_C1"


def test_select_representative_ranks_contaminant_below_swissprot():
    """A Hao-style contaminant carries the ``sp`` database tag, so it must not outrank a target."""
    assert select_representative("Cont_C1,P1", {"Cont_C1": "sp", "P1": "sp"}) == "P1"


def test_select_representative_ranks_a_decoy_group_on_its_target_accessions():
    entry_type_by_accession = {"P1": "tr", "P2": "sp"}
    assert select_representative("decoy_P1,decoy_P2", entry_type_by_accession) == "decoy_P2"


def test_select_representative_names_the_proteins_missing_from_the_fasta():
    with pytest.raises(ValueError, match=r"\['Cont_C9'\].*search"):
        select_representative("P1,Cont_C9", {"P1": "sp"})


def test_select_repr_protein_selects_for_target_and_decoy_rows():
    protein_adata = AnnData(
        X=np.ones((1, 2)),
        obs=pd.DataFrame(index=["s1"]),
        var=pd.DataFrame({"decoy": [0, 1]}, index=["P1,P2", "decoy_P1,decoy_P2"]),
    )
    mdata = MuData({"protein": protein_adata})
    mdata.uns["protein_info"] = pd.DataFrame({"Entry Type": ["tr", "sp"]}, index=["P1", "P2"])

    selected = select_repr_protein(mdata, modality="protein")

    assert selected["protein"].var["repr_protein"].tolist() == ["P2", "decoy_P2"]


def test_select_repr_protein_without_protein_info_raises_value_error():
    protein_adata = AnnData(X=np.ones((1, 1)), obs=pd.DataFrame(index=["s1"]), var=pd.DataFrame(index=["P1"]))
    with pytest.raises(ValueError, match="attach_fasta"):
        select_repr_protein(MuData({"protein": protein_adata}), modality="protein")


def test_make_peptide_map_groups():
    df = pd.DataFrame({"peptide": ["p1", "p1", "p2"], "protein": ["A", "B", "C"]})
    peptide_map = _make_peptide_map(df)
    assert peptide_map.loc[peptide_map["peptide"] == "p1", "protein_group"].iloc[0] == "A;B"


def test_make_protein_map_flags():
    initial = pd.DataFrame({"protein": ["A", "B", "C"]})
    subset_map = {"B": "A"}
    indist_map = {}
    subsum_map = {"C": "A"}
    protein_map = _make_protein_map(initial, subset_map, indist_map, subsum_map)
    assert bool(protein_map.loc[protein_map["initial_protein"] == "B", "subsetted"].iloc[0]) is True


def test_infer_protein_honours_the_deprecated_modality_argument_with_a_warning():
    mdata = _make_peptide_mdata(modality="phospho_site")

    with pytest.warns(DeprecationWarning, match="modality argument is deprecated"):
        out = infer_protein(mdata, modality="phospho_site")

    assert out.mod["phospho_site"].var["protein_group"].tolist() == ["P1", "P2"]
    assert out.mod["phospho_site"].var["peptide_type"].tolist() == ["unique", "unique"]
    assert set(out.uns) >= {"peptide_map", "protein_map"}


def test_infer_protein_warns_on_the_deprecated_column_arguments_and_reads_the_same_columns():
    mdata = _make_peptide_mdata()

    with pytest.warns(DeprecationWarning, match="protein_colname argument is deprecated"):
        out = infer_protein(mdata, protein_colname="proteins", peptide_colname="stripped_peptide")

    assert out.mod["peptide"].var["protein_group"].tolist() == infer_protein(mdata).mod["peptide"].var["protein_group"].tolist()


def test_infer_protein_refuses_an_unknown_method():
    with pytest.raises(ValueError, match="method should be 'parsimony' or 'engine'"):
        infer_protein(_make_peptide_mdata(), method="razor")


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        # parsimony: the row of a peptide shared by two groups contains both groups
        (["A,B", "C", "A,B;C"], ["unique", "unique", "shared"]),
        # an engine's superset row next to the smaller group that explains its peptides
        (["P1", "P1;P2"], ["unique", "shared"]),
        (["P1;P2;P3;P4", "P1;P2", "P3;P4"], ["shared", "unique", "unique"]),
        # groups that overlap without one containing the other
        (["P1;P2", "P2;P3"], ["unique", "unique"]),
    ],
)
def test_classify_peptide_type_marks_a_group_containing_another_group_as_shared(groups, expected):
    assert _classify_peptide_type(pd.Series(groups)).tolist() == expected


def test_infer_protein_engine_keeps_the_engine_groups_and_classifies_them():
    mdata = _make_target_and_decoy_peptide_mdata(
        peptides=["pep1", "pep2", "pep3", "dpep1"],
        proteins=["P1;P9", "P1;P2", "P3;P4;P9", "decoy_P1"],  # not read: the engine's groups stand
        decoy=[0, 0, 0, 1],
        engine_protein_groups=["P1", "P1;P2", "P3;P4", "decoy_P1"],
    )

    out = infer_protein(mdata, method="engine")

    var = out.mod["peptide"].var
    # A protein group's members are joined by "," as parsimony joins them; the shared peptides' group keeps ";".
    assert var["protein_group"].tolist() == ["P1", "P1;P2", "P3,P4", "decoy_P1"]
    assert var["peptide_type"].tolist() == ["unique", "shared", "unique", "unique"]
    assert out.uns["peptide_map"].set_index("peptide")["protein_group"].to_dict() == {
        "pep1": "P1",
        "pep2": "P1;P2",
        "pep3": "P3,P4",
    }
    # Every accession with its protein group. P1;P2 is the shared peptides' group, so it is not a
    # group of P1, and P2, with no group of its own, has no row.
    assert list(zip(out.uns["protein_map"]["initial_protein"], out.uns["protein_map"]["protein_group"])) == [
        ("P1", "P1"),
        ("P3", "P3,P4"),
        ("P4", "P3,P4"),
    ]


def test_infer_protein_engine_lists_an_accession_with_every_group_that_contains_no_other():
    """P1;P2 and P2;P3 overlap without one explaining the other, so both are protein groups of P2."""
    mdata = _make_target_and_decoy_peptide_mdata(
        peptides=["pep1", "pep2"], proteins=["P1;P2", "P2;P3"], decoy=[0, 0], engine_protein_groups=["P1;P2", "P2;P3"]
    )

    protein_map = infer_protein(mdata, method="engine").uns["protein_map"]

    assert list(zip(protein_map["initial_protein"], protein_map["protein_group"])) == [
        ("P1", "P1,P2"),
        ("P2", "P1,P2"),
        ("P2", "P2,P3"),
        ("P3", "P2,P3"),
    ]


def test_infer_protein_engine_classifies_decoy_groups_apart_from_the_targets():
    # The decoy's group carries the target's accession, as DIA-NN reports it: it must not make pep1 shared.
    mdata = _make_target_and_decoy_peptide_mdata(
        peptides=["pep1", "dpep1"], proteins=["P1;P2", "P1"], decoy=[0, 1], engine_protein_groups=["P1;P2", "P1"]
    )

    var = infer_protein(mdata, method="engine").mod["peptide"].var

    assert var["peptide_type"].tolist() == ["unique", "unique"]


def test_infer_protein_engine_names_the_readers_when_the_column_is_missing():
    with pytest.raises(ValueError, match="no 'engine_protein_group' column.*read_diann.*method='parsimony'"):
        infer_protein(_make_peptide_mdata(), method="engine")


def test_infer_protein_engine_refuses_a_peptide_without_a_group_and_the_hinted_filter_removes_it():
    from msmu._preprocessing._filter import filter as filter_features

    mdata = _make_target_and_decoy_peptide_mdata(
        peptides=["pep1", "pep2", "pep3", "pep4"],
        proteins=["P1", "P2", "P3", "P4"],
        decoy=[0, 0, 0, 0],
        # DIA-NN reported no group for pep2 and pep3 (PG.Q.Value 1): read_diann writes the empty
        # string it finds in the report, a table built by hand may hold a null.
        engine_protein_groups=["P1", None, "", "P4"],
    )

    with pytest.raises(ValueError, match="2 peptides of peptide have no 'engine_protein_group'.*keep='ne', value=''"):
        infer_protein(mdata, method="engine")

    filtered = filter_features(mdata, "peptide", on="var", column="engine_protein_group", keep="ne", value="")
    out = infer_protein(filtered, method="engine")
    assert out.mod["peptide"].var["protein_group"].tolist() == ["P1", "P4"]


def test_infer_protein_engine_refuses_a_bare_decoy_prefix_as_a_group():
    # A reader that prefixed the decoys before parsing left "decoy_" where a decoy's group was empty.
    mdata = _make_target_and_decoy_peptide_mdata(
        peptides=["pep1", "dpep1"], proteins=["P1", "decoy_P1"], decoy=[0, 1], engine_protein_groups=["P1", "decoy_"]
    )

    with pytest.raises(ValueError, match="1 peptides of peptide have no 'engine_protein_group'.*value='decoy_'"):
        infer_protein(mdata, method="engine")


def test_infer_protein_on_the_tutorial_report_keeps_the_parsimony_types_and_the_engine_groups():
    import msmu as mm

    mdata = mm.pp.to_peptide(mm.read(str(DIANN_TUTORIAL_REPORT), software="diann"), calculate_q=False)

    parsimony = mm.pp.infer_protein(mdata).mod["peptide"].var
    # The rule reproduces the former ";" test on parsimony's own output.
    former_rule = parsimony["protein_group"].map(lambda group: "shared" if ";" in str(group) else "unique")
    assert parsimony["peptide_type"].tolist() == former_rule.tolist()

    engine = mm.pp.infer_protein(mdata, method="engine").mod["peptide"].var
    # The engine's groups, with "," between the members of a protein group.
    shared = engine["peptide_type"] == "shared"
    assert engine.loc[~shared, "protein_group"].tolist() == engine.loc[~shared, "engine_protein_group"].str.replace(";", ",").tolist()
    assert engine.loc[shared, "protein_group"].tolist() == engine.loc[shared, "engine_protein_group"].tolist()
    assert set(engine["peptide_type"]) <= {"unique", "shared"}


def test_infer_protein_logs_protein_inference_stats(caplog):
    caplog.set_level("INFO", logger="msmu")
    mdata = _make_peptide_mdata()

    out = infer_protein(mdata)

    entry = get_log(out)["events"][0]
    assert entry["function"] == "infer_protein"
    assert "stdout" not in entry
    stdout = caplog.text
    assert "Initial proteins: 2" in stdout
    assert "Removed indistinguishable: 0" in stdout
    assert "Removed subsettable: 0" in stdout
    assert "Removed subsumable: 0" in stdout


def test_infer_protein_annotates_decoy_rows_and_maps_only_the_targets():
    mdata = _make_target_and_decoy_peptide_mdata(
        peptides=["pep1", "pep2", "dpep1"], proteins=["P1", "P2", "decoy_P1"], decoy=[0, 0, 1]
    )

    out = infer_protein(mdata)

    var = out.mod["peptide"].var
    assert var["protein_group"].tolist() == ["P1", "P2", "decoy_P1"]
    assert var["peptide_type"].tolist() == ["unique", "unique", "unique"]
    assert sorted(out.uns["peptide_map"]["peptide"]) == ["pep1", "pep2"]
    assert sorted(out.uns["protein_map"]["initial_protein"]) == ["P1", "P2"]


def test_infer_protein_keeps_decoy_groups_apart_from_target_groups():
    """The decoy flag, not the accession, separates the inferences.

    Here the decoy carries a target accession, as DIA-NN reports it. Inferred together, the decoy
    peptide would make P2 a subset of P1 and shrink the target group to P1.
    """
    mdata = _make_target_and_decoy_peptide_mdata(peptides=["pep1", "dpep1"], proteins=["P1;P2", "P1"], decoy=[0, 1])

    var = infer_protein(mdata).mod["peptide"].var

    assert var["protein_group"].tolist() == ["P1,P2", "P1"]
    assert var["peptide_type"].tolist() == ["unique", "unique"]


def test_infer_protein_refuses_a_decoy_group_named_like_a_target_group():
    """to_protein groups by name, so the two would become one protein row flagged as a decoy.

    msmu's readers prefix decoy accessions; a modality built elsewhere may carry the target's.
    """
    mdata = _make_target_and_decoy_peptide_mdata(peptides=["pep1", "dpep1"], proteins=["P1", "P1"], decoy=[0, 1])

    with pytest.raises(ValueError, match="share their name with a target group"):
        infer_protein(mdata)


def test_infer_protein_missing_peptide_modality_raises():
    mdata = _make_peptide_mdata(modality="psm")

    with pytest.raises(ValueError, match="Modality 'peptide' not found"):
        infer_protein(mdata)


def test_infer_protein_missing_required_columns_raises():
    mdata = _make_peptide_mdata()
    mdata.mod["peptide"].var = pd.DataFrame({"proteins": ["P1", "P2"]}, index=["f1", "f2"])

    with pytest.raises(ValueError, match="Required columns missing"):
        infer_protein(mdata)
