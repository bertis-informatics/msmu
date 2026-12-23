"""The contaminant flag a reader sets on PSMs reaches the peptide, protein and PTM site tables."""

import pandas as pd
from anndata import AnnData
from mudata import MuData

import msmu as mm
from msmu._preprocessing._summarisation import _names_a_contaminant


def _psm_mdata() -> MuData:
    var = pd.DataFrame(
        {
            "peptide": ["PEPA", "PEPA", "PEPB", "PEPC", "PEPD", "DECA"],
            "stripped_peptide": ["PEPA", "PEPA", "PEPB", "PEPC", "PEPD", "DECA"],
            # PEPD is shared by P3 and a contaminant; parsimony gives it to P3, which stays a target protein.
            "proteins": ["P1", "P1", "Cont_P2", "P3", "P3;Cont_P2", "decoy_P9"],
            "pep": [0.01, 0.02, 0.03, 0.04, 0.05, 0.5],
            "decoy": [0, 0, 0, 0, 0, 1],
            "contaminant": [0, 0, 1, 0, 1, 0],
        },
        index=["f0", "f1", "f2", "f3", "f4", "f5"],
    )
    adata = AnnData(X=None, obs=pd.DataFrame(index=["s1", "s2"]), var=var)
    adata.uns["label"] = "label_free"
    return MuData({"psm": adata})


def test_a_peptide_is_a_contaminant_when_one_of_its_psms_is():
    peptide = mm.pp.to_peptide(_psm_mdata())["peptide"]

    assert peptide.var["contaminant"].to_dict() == {"DECA": 0, "PEPA": 0, "PEPB": 1, "PEPC": 0, "PEPD": 1}


def test_a_protein_group_is_a_contaminant_when_it_names_a_contaminant_accession():
    mdata = mm.pp.infer_protein(mm.pp.to_peptide(_psm_mdata()))

    protein = mm.pp.to_protein(mdata)["protein"]

    assert protein.var["contaminant"].to_dict() == {"Cont_P2": 1, "P1": 0, "P3": 0, "decoy_P9": 0}
    columns = protein.var.columns.tolist()
    assert columns.index("contaminant") == columns.index("decoy") + 1


def test_rollup_without_a_contaminant_column_flags_nothing():
    mdata = _psm_mdata()
    mdata.mod["psm"].var = mdata["psm"].var.drop(columns="contaminant")

    mdata = mm.pp.infer_protein(mm.pp.to_peptide(mdata))

    assert "contaminant" not in mdata["peptide"].var.columns
    assert "contaminant" not in mm.pp.to_protein(mdata)["protein"].var.columns


def test_names_a_contaminant_reads_every_accession_of_a_group_or_site():
    assert _names_a_contaminant("P1,Cont_P2;P3", site=False)
    assert _names_a_contaminant("decoy_Cont_P2", site=False)
    assert not _names_a_contaminant("P1,P3", site=False)
    assert _names_a_contaminant("P1|S8;Cont_P2|S30", site=True)
    assert not _names_a_contaminant("P1|S8", site=True)
