"""The evidence counts the rollups write next to the aggregated identifications.

`to_peptide` counts a peptide's precursors (distinct charges), the runs that identify it and, for a DDA
or TMT `psm` modality, its PSMs. A DIA `psm` row is one run's precursor, so DIA gets no PSM count. Of
the rows, those with an observed value after the purity and `top_n` masks are the quantification
inputs: counted in `.var` and per sample in a layer. `to_protein` counts the peptides it quantified
from, in `.var` and per sample, and the runs identifying any of its peptides.
"""

import numpy as np
import pytest
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from mudata import MuData

import msmu as mm

RUNS = ["run1", "run2"]


def _psm_var() -> pd.DataFrame:
    """PEPA: three PSMs of charges 2, 2 and 3 in two runs; PEPB one PSM; decoy DECA one PSM."""
    return pd.DataFrame(
        {
            "peptide": ["PEPA", "PEPA", "PEPA", "PEPB", "DECA"],
            "stripped_peptide": ["PEPA", "PEPA", "PEPA", "PEPB", "DECA"],
            "proteins": ["P1", "P1", "P1", "P1", "decoy_P9"],
            "filename": ["run1", "run1", "run2", "run2", "run1"],
            "charge": [2, 2, 3, 2, 2],
            "PEP": [0.01, 0.02, 0.03, 0.04, 0.5],
            "decoy": [0, 0, 0, 0, 1],
        },
        index=["f0", "f1", "f2", "f3", "f4"],
    )


def _lfq_psm_mdata(acquisition: str) -> MuData:
    """A long label-free `psm` modality, one value per row in the row's own run."""
    var = _psm_var()
    run_positions = pd.Index(RUNS).get_indexer(var["filename"])
    values = sp.csr_matrix(
        (np.array([10.0, 12.0, 20.0, 30.0, 5.0], dtype="float32"), (run_positions, np.arange(len(var)))),
        shape=(len(RUNS), len(var)),
    )
    adata = AnnData(X=values, obs=pd.DataFrame(index=RUNS), var=var)
    adata.uns.update({"label": "label_free", "acquisition": acquisition})
    return MuData({"psm": adata})


def test_dda_peptides_count_psms_precursors_runs_and_quantification_inputs():
    peptide = mm.pp.to_peptide(_lfq_psm_mdata("dda"))["peptide"]

    assert peptide.var_names.tolist() == ["DECA", "PEPA", "PEPB"]
    assert peptide.var["count_psm"].tolist() == [1, 3, 1]
    assert peptide.var["count_psm_quantified"].tolist() == [1, 3, 1]
    assert peptide.var["count_precursor"].tolist() == [1, 2, 1]
    assert peptide.var["count_run"].tolist() == [1, 2, 1]
    assert "count_precursor_quantified" not in peptide.var.columns
    # PEPA: two PSMs in run1, one in run2.
    np.testing.assert_array_equal(peptide.layers["count_psm"], [[1, 2, 0], [0, 1, 1]])


def test_dia_rows_are_counted_as_precursors_not_psms():
    peptide = mm.pp.to_peptide(_lfq_psm_mdata("dia"))["peptide"]

    assert "count_psm" not in peptide.var.columns
    assert peptide.var["count_precursor"].tolist() == [1, 2, 1]
    assert peptide.var["count_precursor_quantified"].tolist() == [1, 2, 1]
    assert peptide.var["count_run"].tolist() == [1, 2, 1]
    assert [name for name in peptide.layers.keys() if name is not None] == ["count_precursor"]
    np.testing.assert_array_equal(peptide.layers["count_precursor"], [[1, 2, 0], [0, 1, 1]])


def test_tmt_psms_masked_by_purity_are_identified_but_not_quantification_inputs():
    var = _psm_var().assign(purity=[0.9, 0.5, 0.9, 0.9, 0.9])
    channels = ["126", "127"]
    values = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [1.5, 2.5, np.nan, 4.5, 5.5]])
    adata = AnnData(X=values, obs=pd.DataFrame(index=channels), var=var)
    adata.uns.update({"label": "tmt", "acquisition": "dda"})

    peptide = mm.pp.to_peptide(MuData({"psm": adata}), purity_threshold=0.7)["peptide"]

    # f1 fails the purity threshold: still a PSM of PEPA, but none of its values is used.
    assert peptide.var["count_psm"].tolist() == [1, 3, 1]
    assert peptide.var["count_psm_quantified"].tolist() == [1, 2, 1]
    # In channel 127, f2 has no value either.
    np.testing.assert_array_equal(peptide.layers["count_psm"], [[1, 2, 1], [1, 1, 1]])


def _peptide_mdata_for_protein() -> MuData:
    """Peptides of P1 (three) and P2 (one) with their PSMs, the runs being the samples."""
    psm_var = pd.DataFrame(
        {
            "peptide": ["PA", "PB", "PB", "PC", "PD"],
            "filename": ["run1", "run1", "run2", "run3", "run3"],
        },
        index=["f0", "f1", "f2", "f3", "f4"],
    )
    psm = AnnData(X=None, obs=pd.DataFrame(index=["run1", "run2", "run3"]), var=psm_var)
    peptide_var = pd.DataFrame(
        {
            "stripped_peptide": ["PA", "PB", "PC", "PD"],
            "protein_group": ["P1", "P1", "P1", "P2"],
            "peptide_type": ["unique"] * 4,
            "decoy": [0, 0, 0, 0],
        },
        index=["PA", "PB", "PC", "PD"],
    )
    # PC has no value: identified in run3 only by a PSM without a quantification.
    values = np.array([[10.0, 1.0, np.nan, 7.0], [11.0, 2.0, np.nan, np.nan], [12.0, np.nan, np.nan, 8.0]])
    peptide = AnnData(X=values, obs=pd.DataFrame(index=["run1", "run2", "run3"]), var=peptide_var)
    return MuData({"psm": psm, "peptide": peptide})


def test_protein_counts_quantified_peptides_per_sample_and_runs_of_its_peptides():
    protein = mm.pp.to_protein(_peptide_mdata_for_protein(), calculate_q=False)["protein"]

    assert protein.var_names.tolist() == ["P1", "P2"]
    assert protein.var.columns.tolist()[:3] == ["count_stripped_peptide", "count_peptide_quantified", "count_run"]
    assert protein.var["count_stripped_peptide"].tolist() == [3, 1]
    assert protein.var["count_peptide_quantified"].tolist() == [2, 1]
    # P1's peptides are identified in run1 (PA, PB), run2 (PB) and run3 (PC): three runs.
    assert protein.var["count_run"].tolist() == [3, 1]
    np.testing.assert_array_equal(protein.layers["count_peptide"], [[2, 1], [2, 0], [1, 1]])


def test_protein_counts_only_the_top_n_peptides_as_quantification_inputs():
    protein = mm.pp.to_protein(_peptide_mdata_for_protein(), top_n=1, calculate_q=False)["protein"]

    # PA outranks PB; the identification counts keep every peptide.
    assert protein.var["count_stripped_peptide"].tolist() == [3, 1]
    assert protein.var["count_peptide_quantified"].tolist() == [1, 1]
    np.testing.assert_array_equal(protein.layers["count_peptide"], [[1, 1], [1, 0], [1, 1]])


def test_protein_without_a_psm_modality_has_no_run_count():
    mdata = _peptide_mdata_for_protein()
    without_psm = MuData({"peptide": mdata["peptide"].copy()})

    protein = mm.pp.to_protein(without_psm, calculate_q=False)["protein"]

    assert "count_run" not in protein.var.columns
    assert protein.var["count_peptide_quantified"].tolist() == [2, 1]


def test_identifications_without_quantification_get_counts_but_no_count_layers():
    mdata = _lfq_psm_mdata("dda")
    mdata["psm"].X = None

    peptide = mm.pp.to_peptide(mdata)["peptide"]

    assert peptide.X is None
    assert peptide.var["count_psm"].tolist() == [1, 3, 1]
    assert peptide.var["count_run"].tolist() == [1, 2, 1]
    assert "count_psm_quantified" not in peptide.var.columns
    assert [name for name in peptide.layers.keys() if name is not None] == []


def _peptide_mdata_for_residual() -> MuData:
    """P1: two peptides rising by 2 and 4 plus one seen in one sample; P2: a single peptide."""
    peptide_var = pd.DataFrame(
        {
            "stripped_peptide": ["PA", "PB", "PC", "PD"],
            "protein_group": ["P1", "P1", "P1", "P2"],
            "peptide_type": ["unique"] * 4,
            "decoy": [0, 0, 0, 0],
        },
        index=["PA", "PB", "PC", "PD"],
    )
    values = np.array([[20.0, 25.0, 18.0, 30.0], [22.0, 29.0, np.nan, 31.0]])
    peptide = AnnData(X=values, obs=pd.DataFrame(index=["run1", "run2"]), var=peptide_var)
    return MuData({"peptide": peptide})


@pytest.mark.parametrize("agg_method", ["median", "mean", "median_polish", "directlfq", "robust"])
def test_protein_residual_measures_the_disagreement_of_its_peptides(agg_method):
    protein = mm.pp.to_protein(_peptide_mdata_for_residual(), agg_method=agg_method, calculate_q=False)["protein"]

    columns = protein.var.columns.tolist()
    assert columns.index("rollup_residual") == columns.index("count_peptide_quantified") + 1
    change = protein.X[1, 0] - protein.X[0, 0]
    # PA rises by 2 and PB by 4; each is off the protein's change by half of its distance to it.
    # PC has one value and says nothing about the change.
    expected = np.median([abs(2 - change) / 2] * 2 + [abs(4 - change) / 2] * 2)
    assert protein.var.loc["P1", "rollup_residual"] == pytest.approx(expected)
    # A single peptide leaves nothing to measure.
    assert protein.var.loc["P2", "rollup_residual"] == 0.0


def test_protein_residual_is_zero_for_peptides_that_agree():
    mdata = _peptide_mdata_for_residual()
    mdata["peptide"].X[1, 1] = 27.0  # PB now rises by 2, as PA does

    protein = mm.pp.to_protein(mdata, agg_method="robust", calculate_q=False)["protein"]

    assert protein.var.loc["P1", "rollup_residual"] == pytest.approx(0.0, abs=1e-9)


def test_protein_residual_is_not_added_for_a_sum_or_without_quantification():
    summed = mm.pp.to_protein(_peptide_mdata_for_residual(), agg_method="sum", calculate_q=False)["protein"]
    assert "rollup_residual" not in summed.var.columns

    mdata = _peptide_mdata_for_residual()
    without_values = AnnData(X=None, obs=mdata["peptide"].obs.copy(), var=mdata["peptide"].var.copy())
    protein = mm.pp.to_protein(MuData({"peptide": without_values}), calculate_q=False)["protein"]
    assert "rollup_residual" not in protein.var.columns
