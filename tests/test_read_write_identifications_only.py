"""A read of identifications only leaves the modality's ``.X`` as ``None`` (BID-590).

``.X is None`` is msmu's "no quantification" contract (BID-585). The readers used to give a modality
without quantification a run x feature matrix of NaN; they now leave ``.X`` as ``None``, keep the
observations, and the rest of msmu either works on the identifications or says what is missing.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from mudata import MuData

import msmu as mm

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SAGE_RESULTS = DATA_DIR / "sage_lfq" / "sage" / "results.sage.tsv"
SAGE_LFQ_QUANTITY = DATA_DIR / "sage_lfq" / "sage" / "lfq.tsv"


@pytest.fixture(scope="module")
def identifications_only() -> MuData:
    return mm.read(str(SAGE_RESULTS), software="sage")


@pytest.fixture(scope="module")
def identifications_with_peptide_quantification() -> MuData:
    return mm.read(str(SAGE_RESULTS), software="sage", quantification_file=str(SAGE_LFQ_QUANTITY))


def test_a_read_of_identifications_only_leaves_x_none_and_keeps_the_runs(identifications_only: MuData):
    psm = identifications_only["psm"]
    run_names = psm.var["filename"].unique().tolist()

    assert psm.X is None
    assert list(psm.obs_names) == [str(run_name) for run_name in run_names]
    assert psm.n_vars > 0


def test_the_psm_of_a_peptide_quantification_read_has_no_x_and_the_peptide_samples(
    identifications_with_peptide_quantification: MuData,
):
    psm = identifications_with_peptide_quantification["psm"]
    peptide = identifications_with_peptide_quantification["peptide"]

    assert psm.X is None
    assert list(psm.obs_names) == list(peptide.obs_names)
    assert peptide.X is not None


def test_identifications_only_round_trip_through_h5mu(identifications_only: MuData, tmp_path: Path):
    h5mu_path = tmp_path / "identifications_only.h5mu"
    identifications_only.write(h5mu_path)

    reread = mm.read_h5mu(h5mu_path)["psm"]

    assert reread.X is None
    assert list(reread.obs_names) == list(identifications_only["psm"].obs_names)
    assert list(reread.var_names) == list(identifications_only["psm"].var_names)


def test_rollups_summarise_the_identifications_of_a_read_without_quantification(identifications_only: MuData):
    mdata = mm.pp.to_peptide(identifications_only)
    mdata = mm.pp.infer_protein(mdata)
    mdata = mm.pp.to_protein(mdata)

    assert mdata["peptide"].X is None
    assert mdata["protein"].X is None
    assert mdata["peptide"].n_vars > 0
    assert mdata["protein"].n_vars > 0


def test_a_step_that_needs_intensities_says_the_modality_has_none(identifications_only: MuData):
    with pytest.raises(ValueError, match="no quantification|has none"):
        mm.pp.log2_transform(identifications_only, modality="psm")


def test_to_readable_returns_the_identifications_when_there_is_no_quantification(identifications_only: MuData):
    readable = mm.io.to_readable(identifications_only, modality="psm")

    pd.testing.assert_frame_equal(readable, identifications_only["psm"].var)


def test_a_layer_filter_on_a_modality_without_x_filters_the_variables():
    q_values = np.array([[0.001, 0.5, np.nan], [np.nan, 0.002, 0.3]])
    adata = AnnData(
        X=None,
        obs=pd.DataFrame(index=["run_a", "run_b"]),
        var=pd.DataFrame({"decoy": [0, 0, 0]}, index=["f0", "f1", "f2"]),
        layers={"q_value": q_values},
    )

    filtered = mm.pp.filter(MuData({"psm": adata}), "psm", on="layers", column="q_value", keep="le", value=0.01)

    assert filtered["psm"].X is None
    assert list(filtered["psm"].var_names) == ["f0", "f1"]
