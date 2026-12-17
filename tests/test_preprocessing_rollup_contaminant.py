"""The contaminant flag a reader sets on PSMs reaches the peptide and protein tables."""

import pandas as pd
from anndata import AnnData
from mudata import MuData

import msmu as mm


def _psm_mdata() -> MuData:
    var = pd.DataFrame(
        {
            "peptide": ["PEPA", "PEPA", "PEPB", "PEPC", "DECA"],
            "stripped_peptide": ["PEPA", "PEPA", "PEPB", "PEPC", "DECA"],
            "proteins": ["P1", "P1", "Cont_P2", "P3", "decoy_P9"],
            "PEP": [0.01, 0.02, 0.03, 0.04, 0.5],
            "decoy": [0, 0, 0, 0, 1],
            "contaminant": [0, 0, 1, 0, 0],
        },
        index=["f0", "f1", "f2", "f3", "f4"],
    )
    adata = AnnData(X=None, obs=pd.DataFrame(index=["s1", "s2"]), var=var)
    adata.uns["label"] = "label_free"
    return MuData({"psm": adata})


def test_contaminant_flag_reaches_peptides_and_proteins():
    mdata = mm.pp.to_peptide(_psm_mdata())
    assert mdata["peptide"].var["contaminant"].to_dict() == {"PEPA": 0, "PEPB": 1, "PEPC": 0, "DECA": 0}

    protein = mm.pp.to_protein(mm.pp.infer_protein(mdata))["protein"]
    assert protein.var["contaminant"].to_dict() == {"Cont_P2": 1, "P1": 0, "P3": 0, "decoy_P9": 0}


def test_rollup_without_a_contaminant_column_flags_nothing():
    mdata = _psm_mdata()
    mdata.mod["psm"].var = mdata["psm"].var.drop(columns="contaminant")

    peptide = mm.pp.to_peptide(mdata)["peptide"]

    assert "contaminant" not in peptide.var.columns
