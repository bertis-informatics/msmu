"""Rollups of identifications without quantification, and what a rollup reports where nothing was observed.

A PSM table may carry identifications only (``.X is None``). Its peptides and protein groups are still
worth building -- with their PEP, q-value and PSM count -- so the rollups aggregate the identifications
and leave ``.X`` as ``None`` at every level.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from mudata import MuData

import msmu as mm

SAMPLES = ["s1", "s2"]


def _psm_var() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "peptide": ["PEPA", "PEPA", "PEPB", "DECA"],
            "stripped_peptide": ["PEPA", "PEPA", "PEPB", "DECA"],
            "proteins": ["P1", "P1", "P2", "decoy_P9"],
            "pep": [0.01, 0.02, 0.03, 0.5],
            "decoy": [0, 0, 0, 1],
        },
        index=["f0", "f1", "f2", "f3"],
    )


def _psm_mdata(X) -> MuData:
    adata = AnnData(X=X, obs=pd.DataFrame(index=SAMPLES), var=_psm_var())
    adata.uns["label"] = "label_free"
    return MuData({"psm": adata})


def test_to_peptide_summarises_identifications_when_x_is_none():
    peptide = mm.pp.to_peptide(_psm_mdata(None))["peptide"]

    assert peptide.X is None
    assert list(peptide.obs_names) == SAMPLES
    assert peptide.var.loc["PEPA", "count_psm"] == 2
    assert peptide.var.loc["PEPA", "pep"] == pytest.approx(0.01)
    assert "q_value" in peptide.var.columns


@pytest.mark.parametrize("agg_method", ["median", "median_polish", "directlfq", "robust"])
def test_to_protein_keeps_x_none_through_the_whole_rollup(agg_method):
    mdata = mm.pp.infer_protein(mm.pp.to_peptide(_psm_mdata(None)))

    protein = mm.pp.to_protein(mdata, agg_method=agg_method)["protein"]

    assert protein.X is None
    assert protein.var.loc["P1", "count_psm"] == 2
    assert protein.var.loc["decoy_P9", "decoy"] == 1
    assert "q_value" in protein.var.columns


def test_top_n_without_quantification_says_why_it_cannot_rank():
    with pytest.raises(ValueError, match="no quantification"):
        mm.pp.to_peptide(_psm_mdata(None), top_n=1)


def _observed_only_sparse(values: np.ndarray) -> sp.csc_matrix:
    """Sparse matrix storing the observed (non-NaN) cells only, as msmu stores block-diagonal PSMs."""
    matrix = sp.csc_matrix(np.nan_to_num(values))
    matrix.eliminate_zeros()
    return matrix


@pytest.mark.parametrize("is_sparse", [False, True], ids=["dense", "sparse"])
def test_sum_over_no_observation_is_missing_not_zero(is_sparse):
    values = np.array([[1.0, np.nan, 3.0, 4.0], [np.nan, np.nan, 5.0, 6.0]])
    X = _observed_only_sparse(values) if is_sparse else values

    peptide = mm.pp.to_peptide(_psm_mdata(X), agg_method="sum", calculate_q=False)["peptide"]
    quant = pd.DataFrame(np.asarray(peptide.X), index=peptide.obs_names, columns=peptide.var_names)

    assert quant.loc["s1", "PEPA"] == 1.0
    assert np.isnan(quant.loc["s2", "PEPA"])
    assert quant.loc["s2", "PEPB"] == 5.0


def test_existing_sparse_peptide_quantification_keeps_absent_cells_missing():
    mdata = _psm_mdata(None)
    peptide_quant = _observed_only_sparse(np.array([[7.0, np.nan], [np.nan, 8.0]]))
    mdata.mod["peptide"] = AnnData(
        X=peptide_quant, obs=pd.DataFrame(index=SAMPLES), var=pd.DataFrame(index=["PEPA", "PEPB"])
    )
    mdata.update()

    peptide = mm.pp.to_peptide(mdata, calculate_q=False)["peptide"]
    quant = pd.DataFrame(np.asarray(peptide.X), index=peptide.obs_names, columns=peptide.var_names)

    assert quant.loc["s1", "PEPA"] == 7.0
    assert np.isnan(quant.loc["s1", "PEPB"])
    assert np.isnan(quant.loc["s2", "PEPA"])
    assert np.isnan(quant.loc["s2", "DECA"])


def test_to_ptm_without_protein_info_names_the_missing_fasta():
    mdata = mm.pp.to_peptide(_psm_mdata(None))
    with pytest.raises(KeyError, match="attach_fasta"):
        mm.pp.to_ptm(mdata, modi_name="phospho", modification="[+79.97]")


def test_to_ptm_builds_sites_from_identifications_when_x_is_none():
    var = pd.DataFrame(
        {"stripped_peptide": ["SPGSPVLR"], "proteins": ["P1"], "count_psm": [3]}, index=["SPGS[+79.97]PVLR"]
    )
    mdata = MuData({"peptide": AnnData(X=None, obs=pd.DataFrame(index=SAMPLES), var=var)})
    mdata.uns["protein_info"] = pd.DataFrame({"Sequence": ["MAAASPGSPVLRKKQ"]}, index=["P1"])

    site = mm.pp.to_ptm(mdata, modi_name="phospho", modification="[+79.97]")["phospho_site"]

    assert site.X is None
    assert list(site.var_names) == ["P1|S8"]
    assert site.var.loc["P1|S8", "count_psm"] == 3


def _protein_mdata_without_quantification() -> MuData:
    var = pd.DataFrame({"count_psm": [1, 2, 3]}, index=["P1", "P2", "P3"])
    obs = pd.DataFrame(
        {"condition": ["a", "a", "b", "b"], "batch": ["x", "y", "x", "y"]}, index=["s1", "s2", "s3", "s4"]
    )
    mdata = MuData({"protein": AnnData(X=None, obs=obs, var=var)})
    mdata.obs["condition"] = obs["condition"]
    mdata.obs["batch"] = obs["batch"]
    return mdata


@pytest.mark.parametrize(
    "step",
    [
        lambda m: mm.pp.log2_transform(m, modality="protein"),
        lambda m: mm.pp.normalize(m, modality="protein", method="median"),
        lambda m: mm.pp.scale_data(m, modality="protein"),
        lambda m: mm.pp.correct_batch_effect(m, modality="protein", method="median_center", batch_key="batch"),
        lambda m: mm.pp.calculate_missingness(m, modality="protein"),
        lambda m: mm.pp.collapse_obs(m, sample_key="condition"),
        lambda m: mm.tl.pca(m, modality="protein"),
        lambda m: mm.tl.run_de(m, modality="protein", category="condition", ctrl="a", expr="b"),
        lambda m: mm.pl.plot_intensity(m, modality="protein", groupby="condition"),
    ],
    ids=[
        "log2_transform",
        "normalize",
        "scale_data",
        "correct_batch_effect",
        "calculate_missingness",
        "collapse_obs",
        "pca",
        "run_de",
        "plot_intensity",
    ],
)
def test_steps_that_need_intensities_say_the_modality_has_none(step):
    mdata = _protein_mdata_without_quantification()

    with pytest.raises(ValueError, match=r"\.X is None"):
        step(mdata)

    assert mdata["protein"].X is None  # left as it was, not filled with NaN


def _id_only_psm(X) -> MuData:
    var = pd.DataFrame(
        {
            "filename": ["r1", "r1", "r2", "r2", "r2"],
            "decoy": [0, 0, 0, 0, 1],
            "charge": [2, 3, 2, 2, 3],
        },
        index=[f"f{i}" for i in range(5)],
    )
    obs = pd.DataFrame({"filename": ["r1", "r2"]}, index=["r1", "r2"])
    adata = AnnData(X=X, obs=obs, var=var)
    adata.uns["search_engine"] = "sage"
    mdata = MuData({"psm": adata})
    mdata.obs["filename"] = obs["filename"]
    return mdata


def _bars(fig) -> list[tuple[list, list]]:
    return [(list(trace.x), list(trace.y)) for trace in fig.data]


@pytest.mark.parametrize(
    "plot",
    [
        lambda m: mm.pl.plot_id(m, modality="psm", groupby="filename", include_decoy=True),
        lambda m: mm.pl.plot_var(m, modality="psm", var_column="charge", groupby="filename"),
    ],
    ids=["plot_id", "plot_var"],
)
def test_count_plots_count_identifications_without_quantification(plot):
    # Counted from the annotation, exactly as for a quantification matrix with no observed value.
    all_missing = np.full((2, 5), np.nan, dtype=np.float32)

    assert _bars(plot(_id_only_psm(None))) == _bars(plot(_id_only_psm(all_missing)))
