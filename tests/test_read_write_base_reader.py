from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from msmu._read_write._base_reader import SearchResultReader, SearchResultSettings


class DummyReader(SearchResultReader):
    def __init__(
        self,
        identification_df: pd.DataFrame,
        quant_df: pd.DataFrame | None = None,
        *,
        ident_quant_merged: bool = False,
        quant_level: str | None = None,
    ):
        super().__init__()
        self._identification_df = identification_df
        self._quant_df = quant_df
        self._feature_rename_dict = {
            "Protein": "proteins",
            "Peptide": "peptide",
            "Stripped": "stripped_peptide",
            "Filename": "filename",
            "ScanNum": "scan_num",
            "Charge": "charge",
            "PeptideLength": "peptide_length",
            "Decoy": "decoy",
        }
        self.used_feature_cols = self.used_feature_cols + ["decoy"]
        self.search_settings = SearchResultSettings(
            search_engine="dummy",
            quantification=None if quant_level is None else "dummy",
            label=None,
            acquisition=None,
            identification_file=Path("dummy.csv"),
            identification_df=identification_df,
            identification_level="psm",
            quantification_file=Path("dummy_quant.csv") if quant_level is not None else None,
            quantification_df=quant_df,
            quantification_level=quant_level,
            ident_quant_merged=ident_quant_merged,
        )

    def _import_search_results(self) -> dict:
        # Production feeds the reader a polars identification frame (the registry converts the input
        # via SearchResultDataFrameConverter); mirror that so the varm seam in _make_mudata_input
        # receives polars. The quant frame stays pandas -- DummyReader uses the base (pandas)
        # quantification normalisation, not a polars quant hook.
        import polars as pl

        return {
            "identification": pl.from_pandas(self._identification_df),
            "quantification": self._quant_df,
        }

    def _make_needed_columns_for_identification(self, identification_df: pd.DataFrame) -> pd.DataFrame:
        # The real readers' _make_needed_columns_for_identification consumes the polars frame and
        # returns pandas (the downstream _make_unique_index is pandas-only); mirror that here.
        return identification_df.to_pandas()

    def _extract_quant_from_raw(self, raw_identification_df: pd.DataFrame) -> pd.DataFrame:
        if self._quant_df is None:
            raise ValueError("quant_df is required when ident/quant are merged")
        return self._quant_df


@pytest.fixture
def identification_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Protein": ["P1", "P2"],
            "Peptide": ["AA", "BB"],
            "Stripped": ["AA", "BB"],
            "Filename": ["file1.raw", "file2.raw"],
            "ScanNum": [1, 2],
            "Charge": [2, 3],
            "PeptideLength": [2, 2],
            "Decoy": [0, 1],
        }
    )


def test_make_mudata_input_keeps_decoys_next_to_the_targets(identification_df: pd.DataFrame):
    reader = DummyReader(identification_df, quant_df=None, quant_level=None)
    mudata_input = reader._make_mudata_input()
    identifications = mudata_input.norm_identification_df
    assert identifications.index.tolist() == ["file1.raw.1", "file2.raw.2"]
    assert identifications["decoy"].tolist() == [0, 1]
    # Only the decoy row takes the decoy prefix; the row name stays as the engine gives it.
    assert identifications["proteins"].tolist() == ["P1", "decoy_P2"]
    assert mudata_input.norm_quant_df is None


def test_build_mudata_feature_only(identification_df: pd.DataFrame):
    reader = DummyReader(identification_df, quant_df=None, quant_level=None)
    mudata_input = reader._make_mudata_input()
    mdata = reader._build_mudata(mudata_input)
    assert "psm" in mdata.mod
    assert mdata.mod["psm"].var.index.tolist() == ["file1.raw.1", "file2.raw.2"]
    assert "search_result" not in mdata.mod["psm"].varm
    assert "decoy" not in mdata.mod["psm"].uns


@pytest.mark.parametrize(
    "engine_decoy_flags", [[False, True, False], [0.0, 1.0, None]], ids=["boolean", "float_with_missing"]
)
def test_reader_stores_the_decoy_flag_as_integers_and_a_missing_flag_as_a_target(
    identification_df: pd.DataFrame, engine_decoy_flags
):
    three_rows = pd.concat([identification_df, identification_df.iloc[[0]].assign(ScanNum=3)], ignore_index=True)
    three_rows["Decoy"] = pd.Series(engine_decoy_flags, dtype=object)

    identifications = DummyReader(three_rows)._make_mudata_input().norm_identification_df

    assert identifications["decoy"].tolist() == [0, 1, 0]
    assert pd.api.types.is_integer_dtype(identifications["decoy"])


def test_build_mudata_with_quantification(identification_df: pd.DataFrame):
    quant_df = pd.DataFrame(
        {
            "s1": [1.0, 2.0],
            "s2": [0.0, 3.0],
        },
        index=["file1.raw.1", "file2.raw.2"],
    )
    reader = DummyReader(
        identification_df,
        quant_df=quant_df,
        quant_level="psm",
    )
    mudata_input = reader._make_mudata_input()
    mdata = reader._build_mudata(mudata_input)
    assert mdata.mod["psm"].X.shape == (2, 2)
    assert np.isnan(mdata.mod["psm"].X[1, 0])
    # The decoy PSM keeps its quantification.
    np.testing.assert_array_equal(mdata.mod["psm"].X[:, 1], [2.0, 3.0])


@pytest.mark.parametrize("quant_order", [[0, 1], [1, 0]], ids=["same_order", "reordered"])
def test_build_mudata_aligns_a_sparse_quantity_whatever_its_feature_order(
    identification_df: pd.DataFrame, quant_order: list[int]
):
    # The curated reader builds the sparse quantity in the identification's order, so the reader takes
    # it as it is; a quantity in another order is still aligned by name.
    import scipy.sparse as sp

    from msmu._core._blockdiag import SparseQuantFrame
    from msmu._read_write._base_reader import MuDataInput

    reader = DummyReader(identification_df, quant_df=None, quant_level="psm")
    identifications = reader._make_mudata_input().norm_identification_df
    features = identifications.index.tolist()  # ["file1.raw.1", "file2.raw.2"]
    values = np.array([[1.0, 0.0], [0.0, 3.0]])  # (features x samples) in identification order
    quantity = SparseQuantFrame(
        matrix=sp.csr_matrix(values[quant_order]),
        index=pd.Index([features[i] for i in quant_order]),
        columns=pd.Index(["s1", "s2"]),
    )

    psm = reader._build_mudata(MuDataInput(norm_identification_df=identifications, norm_quant_df=quantity))["psm"]

    assert psm.var_names.tolist() == features
    assert psm.obs_names.tolist() == ["s1", "s2"]
    np.testing.assert_array_equal(psm.X.toarray(), values.T)
