"""The rollup a call gets when `agg_method` is left out."""

import inspect

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from mudata import MuData

import msmu as mm

SAMPLES = ["s1", "s2", "s3"]
PHOSPHO = "[+79.9663]"
# Charge 2 of AAK is ten log2 units above charge 3, and missing in s2: a median of the charges drops
# there, a matrix rollup follows the charge seen in all three samples. DDK is missing in s2 as well,
# so the median of the protein's peptides moves there too.
PRECURSOR_VALUES = np.array(
    [
        [30.0, 20.0, 25.0, 22.0, 28.0],
        [np.nan, 20.5, 25.5, 22.5, np.nan],
        [30.2, 20.2, 25.2, 22.2, 28.2],
    ]
)


def _precursor_mdata(values: np.ndarray = PRECURSOR_VALUES, label: str = "label_free") -> MuData:
    var = pd.DataFrame(
        {
            "peptide": ["AAK", "AAK", "CCR", "CCR", "DDK"],
            "stripped_peptide": ["AAK", "AAK", "CCR", "CCR", "DDK"],
            "proteins": ["P1", "P1", "P1", "P1", "P1"],
            "decoy": [0, 0, 0, 0, 0],
        },
        index=["AAK2", "AAK3", "CCR2", "CCR3", "DDK2"],
    )
    adata = AnnData(X=values.copy(), obs=pd.DataFrame(index=SAMPLES[: values.shape[0]]), var=var)
    adata.uns.update({"level": "precursor", "label": label, "acquisition": "dia"})
    return MuData({"precursor": adata})


def _peptide_values(mdata: MuData, **kwargs) -> pd.DataFrame:
    return mm.pp.to_peptide(mdata, calculate_q=False, **kwargs)["peptide"].to_df()


@pytest.mark.parametrize("rollup", [mm.pp.to_peptide, mm.pp.to_protein, mm.pp.to_ptm])
def test_no_rollup_names_a_method_in_its_signature(rollup):
    assert inspect.signature(rollup).parameters["agg_method"].default is None


def test_label_free_log2_data_is_rolled_up_with_robust(caplog):
    with caplog.at_level("INFO", logger="msmu"):
        default = _peptide_values(_precursor_mdata())

    pd.testing.assert_frame_equal(default, _peptide_values(_precursor_mdata(), agg_method="robust"))
    assert "to_peptide: agg_method not given; using 'robust'." in caplog.text
    # The charge state missing in s2 does not pull the peptide down there, as the median does.
    median = _peptide_values(_precursor_mdata(), agg_method="median")
    assert default.loc["s2", "AAK"] - default.loc["s1", "AAK"] == pytest.approx(0.5, abs=0.2)
    assert median.loc["s2", "AAK"] - median.loc["s1", "AAK"] == pytest.approx(-4.5)


def test_linear_intensities_fall_back_to_the_median_and_say_so(caplog):
    linear = np.power(2.0, PRECURSOR_VALUES)

    with caplog.at_level("INFO", logger="msmu"):
        default = _peptide_values(_precursor_mdata(linear))

    pd.testing.assert_frame_equal(default, _peptide_values(_precursor_mdata(linear), agg_method="median"))
    assert "look like linear intensities; using 'median'" in caplog.text
    assert "Apply log2_transform first" in caplog.text


def test_a_single_sample_falls_back_to_the_median(caplog):
    one_sample = PRECURSOR_VALUES[:1]

    with caplog.at_level("INFO", logger="msmu"):
        default = _peptide_values(_precursor_mdata(one_sample))

    pd.testing.assert_frame_equal(default, _peptide_values(_precursor_mdata(one_sample), agg_method="median"))
    assert "a single sample; using 'median'" in caplog.text


def test_tmt_uses_robust(caplog):
    with caplog.at_level("INFO", logger="msmu"):
        default = _peptide_values(_precursor_mdata(label="tmt"))

    pd.testing.assert_frame_equal(default, _peptide_values(_precursor_mdata(label="tmt"), agg_method="robust"))
    assert "using 'robust'" in caplog.text


def _with_protein_groups(mdata: MuData) -> MuData:
    peptide_var = mdata["peptide"].var
    peptide_var["protein_group"] = peptide_var["proteins"]
    peptide_var["peptide_type"] = "unique"
    return mdata


@pytest.mark.parametrize("label", ["label_free", "tmt"])
def test_to_protein_uses_robust_whatever_the_label(label):
    expected = "robust"
    mdata = _with_protein_groups(mm.pp.to_peptide(_precursor_mdata(label=label), agg_method="median", calculate_q=False))

    default = mm.pp.to_protein(mdata, calculate_q=False)["protein"].to_df()

    explicit = mm.pp.to_protein(mdata, agg_method=expected, calculate_q=False)["protein"].to_df()
    pd.testing.assert_frame_equal(default, explicit)
    assert not np.allclose(default, mm.pp.to_protein(mdata, agg_method="median", calculate_q=False)["protein"].to_df())


def _site_mdata(label: str | None) -> MuData:
    """Two peptidoforms of site P1|S5; the brighter one is missing in s2."""
    var = pd.DataFrame(
        {
            "peptide": [f"S{PHOSPHO}PGSPVLR", f"S{PHOSPHO}PGSPVLRK"],
            "stripped_peptide": ["SPGSPVLR", "SPGSPVLRK"],
            "proteins": ["P1", "P1"],
            "count_psm": [5, 2],
        }
    ).set_index("peptide", drop=False)
    var.index.name = None
    values = np.array([[26.0, 20.0], [np.nan, 20.6], [26.3, 20.1]])
    adata = AnnData(X=values, obs=pd.DataFrame(index=SAMPLES), var=var)
    if label is not None:
        adata.uns["label"] = label
    mdata = MuData({"peptide": adata})
    mdata.uns["protein_info"] = pd.DataFrame({"Sequence": ["SPGSPVLRKAAA"]}, index=["P1"])
    return mdata


@pytest.mark.parametrize("label", [None, "label_free", "tmt"])
def test_to_ptm_uses_robust(label):
    expected = "robust"
    default = mm.pp.to_ptm(_site_mdata(label), modi_name="phospho", modification=PHOSPHO)["phospho_site"].to_df()

    explicit = mm.pp.to_ptm(_site_mdata(label), modi_name="phospho", modification=PHOSPHO, agg_method=expected)
    pd.testing.assert_frame_equal(default, explicit["phospho_site"].to_df())


def test_identifications_without_quantification_are_still_rolled_up():
    mdata = _precursor_mdata()
    mdata.mod["precursor"] = AnnData(X=None, obs=mdata["precursor"].obs, var=mdata["precursor"].var)
    mdata["precursor"].uns.update({"level": "precursor", "label": "label_free", "acquisition": "dia"})

    peptide = mm.pp.to_peptide(mdata, calculate_q=False)["peptide"]

    assert peptide.X is None
    assert list(peptide.var_names) == ["AAK", "CCR", "DDK"]


def _two_protein_peptide_mdata() -> MuData:
    """Peptides of two protein groups, named so that sorting the groups by name reverses their order."""
    values = np.array(
        [
            [20.0, 22.0, 30.0, 31.0],
            [20.5, 22.4, 33.0, 34.2],
            [21.0, 23.1, 36.0, 37.1],
        ]
    )
    var = pd.DataFrame(
        {
            "stripped_peptide": ["AAK", "CCR", "DDK", "EEK"],
            "proteins": ["P1", "P1", "P2", "P2"],
            "protein_group": ["P1", "P1", "P2", "P2"],
            "peptide_type": ["unique"] * 4,
            "decoy": [0, 0, 0, 0],
        },
        index=["AAK", "CCR", "DDK", "EEK"],
    )
    adata = AnnData(X=values, obs=pd.DataFrame(index=SAMPLES), var=var)
    adata.uns.update({"level": "peptide"})
    return MuData({"peptide": adata})


@pytest.mark.parametrize("agg_method", [None, "robust", "median_polish", "directlfq", "median"])
def test_to_protein_follows_a_categorical_protein_group(agg_method):
    """A `protein_group` read back from an h5mu file is categorical, its categories in any order."""
    mdata = _two_protein_peptide_mdata()
    expected = mm.pp.to_protein(mdata, agg_method=agg_method, calculate_q=False)["protein"].to_df()
    peptide_var = mdata["peptide"].var
    peptide_var["protein_group"] = pd.Categorical(peptide_var["protein_group"], categories=["P2", "P1"])

    protein = mm.pp.to_protein(mdata, agg_method=agg_method, calculate_q=False)["protein"].to_df()

    protein.columns = protein.columns.astype(str)
    pd.testing.assert_frame_equal(protein[["P1", "P2"]], expected[["P1", "P2"]], check_column_type=False)


def test_to_protein_runs_on_a_peptide_modality_read_back_from_h5mu(tmp_path):
    mdata = _two_protein_peptide_mdata()
    expected = mm.pp.to_protein(mdata, calculate_q=False)["protein"].to_df()
    mdata.write_h5mu(tmp_path / "peptides.h5mu")

    protein = mm.pp.to_protein(mm.read_h5mu(tmp_path / "peptides.h5mu"), calculate_q=False)["protein"].to_df()

    protein.columns = protein.columns.astype(str)
    pd.testing.assert_frame_equal(protein[["P1", "P2"]], expected[["P1", "P2"]], check_column_type=False)
