from collections.abc import Collection, Sequence
from pathlib import Path
from urllib.parse import urlsplit
from typing import Literal
from dataclasses import dataclass
from typing import Callable

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import polars as pl

# from pyteomics import mzid

from ..logging_utils import get_logger
from .._core._blockdiag import SparseQuantFrame
from .._core._sources import is_url, open_source
from .._core._tabular import read_delimited, read_delimited_header
from .._utils._anndata import ACCESSION_COLUMN_PREFERENCE, DECOY_COLUMN
from .._utils.fasta import add_decoy_prefix
from .._utils.peptide import (
    _calc_exp_mz,
    _count_missed_cleavages,
    _get_peptide_length,
    _make_stripped_peptide,
)


logger = get_logger(__name__)

# The readers are polars-only: csv/tsv/parquet are parsed with polars (multi-threaded), the
# identification frame stays polars through the reader transforms, and it converts to pandas once at
# the AnnData boundary. Every reader (Sage, DIA-NN, MaxQuant, FragPipe, DELPI) implements the polars
# transforms. The converter coerces a DataFrame passed directly (the ``read_*`` DataFrame-input API)
# to polars at the read boundary (see ``_read_file``), so the transforms always receive polars.

# The ``.var`` columns every reader writes, in this order, whatever the engine: the eight columns
# every reader has, then the ones an engine provides, so the first eight positions are the same in
# every table. A column outside this vocabulary (an engine's own, carried with ``extra_columns``)
# follows them.
VAR_COLUMNS_IN_ORDER: tuple[str, ...] = (
    "proteins",
    "peptide",
    "stripped_peptide",
    "filename",
    "charge",
    "peptide_length",
    "decoy",
    "contaminant",
    "engine_protein_group",
    "scan_num",
    "missed_cleavages",
    "expmass",
    "calcmass",
    "rt",
    "pep",
    "score",
    "q_value",
)


def _extra_column_values(column: pl.Series) -> pd.api.extensions.ExtensionArray:
    """A raw column as ``.var`` holds it. A Boolean column with missing values becomes pandas'
    nullable booleans; every other column converts as polars does, where a string column's
    missing values are NaN however many there are. ``to_numpy`` left both a column of only
    missing values and a Boolean column with any as Python objects, which h5mu cannot write."""
    if column.dtype == pl.Boolean and column.null_count():
        return pd.array(column.to_list(), dtype="boolean")
    return column.to_pandas().array


@dataclass
class SearchResultSettings:
    """
    Dataclass to store search result settings.

    Attributes:
        search_engine: Name of the search engine used (e.g., "sage", "maxquant").
        quantification: Name of the quantification tool used (e.g., "sage", "maxquant", or None).
        label: Labeling method used (e.g., "tmt", "label_free").
        identification_file: identification file path.
        identification_level: Level of the identification data (e.g., "psm", "precursor", "peptide", "protein").
        quantification_file: identification file path (if applicable).
        quantification_level: Level of the quantification data (e.g., "psm", "precursor", "peptide", "protein", or None).
        ident_quant_merged: Indicates if identification and quantification are merged in a single file.
    """

    search_engine: str
    quantification: str | None
    label: Literal["tmt", "label_free"] | None
    acquisition: Literal["dda", "dia"] | None
    identification_file: list[str | Path | None]
    identification_df: pd.DataFrame
    identification_level: Literal["psm", "precursor", "peptide", "protein"]
    quantification_file: list[str | Path | None]
    quantification_df: pd.DataFrame | None
    quantification_level: Literal["psm", "precursor", "peptide", "protein"] | None
    ident_quant_merged: bool


@dataclass
class MuDataInput:
    """
    Dataclass to store inputs for creating a MuData object.

    Attributes:
        norm_identification_df: Normalized identification DataFrame (``.var``).
        norm_quant_df: Normalized quantification DataFrame (``.X``).
    """

    norm_identification_df: pd.DataFrame
    norm_quant_df: pd.DataFrame | None


class SearchResultDataFrameConverter:
    """
    Base class for converting search result DataFrames into a format suitable for MuData.

    This class provides methods for normalizing identification and quantification DataFrames,
    as well as building the final MuData object. Inherited classes should implement specific
    logic for handling different search engine outputs.
    """

    def _convert_to_path(self, file_path: str | Path | pd.DataFrame) -> Path:
        if isinstance(file_path, str):
            if file_path.startswith(("http://", "https://", "ftp://")):
                return file_path
            else:
                return Path(file_path)
        elif isinstance(file_path, Path) or isinstance(file_path, pd.DataFrame):
            return file_path
        else:
            raise ValueError("file_path should be a string, Path object, or DataFrame.")

    def _convert_to_string(self, file_path: Path | None) -> str | None:
        if file_path is None:
            return None
        elif isinstance(file_path, str):
            return file_path
        elif isinstance(file_path, Path):
            return str(file_path)
        else:
            raise ValueError("file_path should be a Path object, or DataFrame.")

    @staticmethod
    def _suffix(file_path: str | Path) -> str:
        return Path(urlsplit(file_path).path if is_url(file_path) else file_path).suffix.lower()

    @classmethod
    def _read_header(cls, file_path: str | Path | pd.DataFrame) -> list[str]:
        """A source's column names, as :meth:`_read_file` names them, without reading its rows."""
        if isinstance(file_path, pd.DataFrame):
            return [str(column) for column in file_path.columns]
        suffix = cls._suffix(file_path)
        with open_source(file_path) as source:
            if suffix == ".csv":
                return read_delimited_header(source, separator=",")
            if suffix in (".tsv", ".tab", ".psm", ".txt"):
                return read_delimited_header(source, separator="\t")
            if suffix == ".parquet":
                return pl.read_parquet_schema(source).names()
        raise ValueError(f"Unknown file type: {suffix}")

    def header(self, file_paths: list[str | Path | pd.DataFrame]) -> list[str]:
        """The merged table's column names, in the order :meth:`convert` gives them: each source's
        header in turn, a name already seen kept where it first appeared."""
        names: dict[str, None] = {}
        for file_path in file_paths:
            names.update(dict.fromkeys(self._read_header(self._convert_to_path(file_path))))
        return list(names)

    @classmethod
    def _read_file(cls, file_path: str | Path, columns: Collection[str] | None = None):
        """Read a source into a polars DataFrame (the reader path is polars-only).

        csv/tsv/parquet are read natively with polars; a DataFrame passed directly (the ``read_*``
        DataFrame-input API) is coerced to polars so the downstream reader transforms -- which are
        polars -- receive a polars frame. ``infer_schema_length=None`` scans every row for dtype
        inference (matching pandas' whole-file scan) so a column that only widens past the first
        100 rows -- e.g., integer scans then a float -- does not hard-fail; ``null_values`` aligns
        the missing-token set with pandas through the shared text reader.

        ``columns`` reads only the source's columns among them, in the source's order; a name the
        source does not have is skipped (a multi-file input may lack an optional column in one file).

        Returns a tuple of the file path (``None`` for a DataFrame input) and the polars frame.
        """
        if columns is not None:
            wanted = set(columns)
            present = [name for name in cls._read_header(file_path) if name in wanted]
        if isinstance(file_path, pd.DataFrame):
            if columns is not None:
                file_path = file_path.loc[:, [column for column in file_path.columns if str(column) in wanted]]
            return None, pl.from_pandas(file_path)

        suffix = cls._suffix(file_path)
        with open_source(file_path) as source:
            if suffix == ".csv":
                native_df = read_delimited(source, separator=",", columns=present if columns is not None else None)
            elif suffix in (".tsv", ".tab", ".psm", ".txt"):
                native_df = read_delimited(source, separator="\t", columns=present if columns is not None else None)
            elif suffix == ".parquet":
                native_df = pl.read_parquet(source, columns=present if columns is not None else None)
            else:
                raise ValueError(f"Unknown file type: {suffix}")
        return file_path, native_df

    def _read_files(
        self, file_paths: list[Path | pd.DataFrame], max_workers: int, columns: Collection[str] | None = None
    ):
        """Read every input with polars and merge into a single polars DataFrame.

        polars is internally multi-threaded, so the files are read in-process (no ProcessPool) and
        concatenated with polars -- the frame never touches pandas until the reader's AnnData
        boundary. ``max_workers`` is accepted for API compatibility but unused (polars parallelises
        internally).

        ``diagonal_relaxed`` unions columns (missing -> null) AND relaxes dtypes, matching pandas'
        concat: multi-file inputs with an optional column (e.g., DIA-NN with/without Decoy) merge
        instead of raising the schema-mismatch error ``vertical_relaxed`` would.
        """
        if columns is None:
            # A subclass's _read_file (MaxQuant's) may take the path alone.
            results = [self.__class__._read_file(fp) for fp in file_paths]
        else:
            results = [self.__class__._read_file(fp, columns) for fp in file_paths]
        frames = [result[1] for result in results]
        merged_df = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
        merged_file_path = [result[0] for result in results if result[0] is not None]
        return merged_file_path, merged_df

    def convert(
        self,
        file_paths: list[str | Path | pd.DataFrame],
        max_workers: int = 4,
        columns: Collection[str] | None = None,
    ):
        """Read a list of file paths (or DataFrames) into a single merged polars DataFrame.

        Parameters:
            file_paths: file paths or DataFrames to read and merge.
            max_workers: accepted for API compatibility; unused (polars parallelises internally).
            columns: read only these columns (those a source has); ``None`` reads every column.

        Returns:
            A tuple of the merged file path(s) and the merged polars DataFrame.
        """
        file_paths_ = [self._convert_to_path(fp) for fp in file_paths]
        merged_file_path, merged_df = self._read_files(file_paths=file_paths_, max_workers=max_workers, columns=columns)
        merged_file_path = [self._convert_to_string(fp) for fp in merged_file_path]

        logger.debug("Files imported and merged into DataFrame with shape %s.", merged_df.shape)

        return merged_file_path, merged_df


class SearchResultReader:
    """
    Base class for reading and processing search engine results.

    Attributes:
        search_settings: Settings for the search results.
        used_feature_cols: List of columns to be used in the feature DataFrame.
        base_level: Base level of the data (e.g., "psm" or "precursor").
        _feature_rename_dict: Dictionary for renaming feature columns.

    Methods:
        read() -> md.MuData:
            Reads and processes the search results into a MuData object.
    """

    def __init__(self, extra_columns: Sequence[str] | None = ()) -> None:
        self.search_settings: SearchResultSettings
        # Vendor columns to carry into .var under their own names, beyond the ones the reader
        # writes; validated against the table's header when it is read (raw name -> .var name).
        if isinstance(extra_columns, str):
            raise TypeError("extra_columns takes a list of column names, not one name")
        self._extra_columns: tuple[str, ...] = tuple(dict.fromkeys(extra_columns or ()))
        self._extra_column_names: dict[str, str] = {}

        self._calc_exp_mz: Callable = _calc_exp_mz
        self._count_missed_cleavages: Callable = _count_missed_cleavages
        self._make_stripped_peptide: Callable = _make_stripped_peptide
        self._get_peptide_length: Callable = _get_peptide_length

        self.used_feature_cols: list[str] = [
            "proteins",
            "peptide",
            "stripped_peptide",
            "filename",
            "scan_num",
            "charge",
            "peptide_length",
        ]


    @staticmethod
    def _make_unique_index(input_df: pd.DataFrame) -> pd.DataFrame:
        # Callers pass a freshly-built frame they own, so mutate in place. The old
        # defensive `input_df.copy()` materialized a third full copy of the multi-GB
        # identification frame at the read peak (measured: it owns ~13 GB of the
        # normalise spike). set_index returns a new frame that shares column blocks,
        # so the only added allocation here is the single tmp_index column.
        input_df["tmp_index"] = input_df["filename"] + "." + input_df["scan_num"].astype(str)
        return input_df.set_index("tmp_index", drop=True).rename_axis(index=None)

    def _extra_column_names_for(self, header: frozenset[str]) -> dict[str, str]:
        """Raw column -> the ``.var`` name an extra column is carried under; refuses a column the
        table does not have, a name the reader writes (``decoy`` is written last), and two columns
        that would be carried under one name."""
        reserved_names = set(self.used_feature_cols) | {DECOY_COLUMN}
        # A vendor's own "PEP" is the posterior error probability the reader writes as "pep".
        if "pep" in reserved_names:
            reserved_names.add("PEP")
        carried: dict[str, str] = {}
        for raw_column in self._extra_columns:
            if raw_column not in header:
                raise ValueError(f"extra column {raw_column!r} is not in the table header")
            if raw_column in reserved_names:
                raise ValueError(
                    f"extra column {raw_column!r} is a name the reader already writes to .var; it is there already"
                )
            # Later steps read the accessions from the first of these columns they find, so a raw
            # column carried under one of them would be read in place of the parsed accessions.
            if raw_column in ACCESSION_COLUMN_PREFERENCE:
                raise ValueError(
                    f"extra column {raw_column!r} is a name msmu reads protein accessions from "
                    f"({', '.join(ACCESSION_COLUMN_PREFERENCE)}); the engine's protein group is carried as "
                    "'engine_protein_group'"
                )
            # h5py uses "/" as its group separator, so such a name could not be written.
            var_name = raw_column.replace("/", "_")
            if var_name in carried.values():
                taken_by = next(column for column, name in carried.items() if name == var_name)
                raise ValueError(f"extra columns {taken_by!r} and {raw_column!r} would both be carried as {var_name!r}")
            carried[raw_column] = var_name
        return carried

    def _carry_extra_columns(self, identification_df, norm_identification_df: pd.DataFrame) -> pd.DataFrame:
        """Append the extra columns to the feature frame from the raw table, row for row: every
        reader builds its feature frame in the raw table's row order."""
        if not self._extra_columns:
            return norm_identification_df
        if not self._extra_column_names:
            self._extra_column_names = self._extra_column_names_for(frozenset(identification_df.columns))
            self.used_feature_cols.extend(self._extra_column_names.values())
        for raw_column, var_name in self._extra_column_names.items():
            norm_identification_df[var_name] = _extra_column_values(identification_df.get_column(raw_column))
        return norm_identification_df

    def _import_search_results(self) -> dict:
        output_dict: dict = dict()

        output_dict["identification"] = self.search_settings.identification_df
        output_dict["quantification"] = self.search_settings.quantification_df

        return output_dict

    def _extract_quant_from_raw(self, raw_identification_df: pd.DataFrame) -> pd.DataFrame:
        """Build the quantification frame directly from the raw merged frame.

        Used by merged readers that build the feature frame fresh: the feature
        frame carries identification columns only, so quantification is extracted
        from the raw frame (indexed to match the feature frame) instead of being
        split back out of the normalized frame.
        """
        raise NotImplementedError(
            "_extract_quant_from_raw must be implemented by merged readers that build the feature frame fresh."
        )

    def _make_needed_columns_for_identification(self, identification_df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError(
            "_make_needed_columns_for_identification method needs to be implemented in inherited class."
        )

    def _normalise_identification_df(self, identification_df: pd.DataFrame) -> pd.DataFrame:
        # All readers build the feature frame on a fresh DataFrame, reading the raw frame
        # read-only, so it is passed directly without a defensive copy -- the raw frame
        # stays intact to serve varm or be freed.
        norm_identification_df = self._make_needed_columns_for_identification(
            identification_df
        )  # this will be method overriden in inherited class
        norm_identification_df = norm_identification_df.rename(columns=self._feature_rename_dict)
        norm_identification_df = self._carry_extra_columns(identification_df, norm_identification_df)
        norm_identification_df = self._make_unique_index(norm_identification_df)

        return norm_identification_df

    def _make_needed_columns_for_quantification(self, quantification_df: pd.DataFrame) -> pd.DataFrame:
        # flow through function, can be overriden in inherited class
        return quantification_df

    def _make_rename_dict_for_obs(self, quantification_df: pd.DataFrame) -> dict:
        # flow through function, can be overriden in inherited class
        return dict()

    def _normalise_quantification_df(self, quantification_df: pd.DataFrame) -> pd.DataFrame:
        # A sparse block-diagonal quant carrier already stores observed cells only (0/NaN are
        # absent), so the column rename / replace(0, NaN) below do not apply -- pass it through.
        if isinstance(quantification_df, SparseQuantFrame):
            # Correct only when this reader does not customise the quantification hooks (DIA-NN, the
            # sole sparse producer today, overrides neither). Guard so a reader that DOES override
            # them cannot later emit a sparse carrier and have its rename/select silently skipped.
            overrides_quant_hooks = (
                type(self)._make_needed_columns_for_quantification
                is not SearchResultReader._make_needed_columns_for_quantification
                or type(self)._make_rename_dict_for_obs is not SearchResultReader._make_rename_dict_for_obs
            )
            if overrides_quant_hooks:
                raise NotImplementedError(
                    f"{type(self).__name__} customises a quantification hook but emitted a "
                    "SparseQuantFrame; the sparse path does not apply those hooks yet."
                )
            return quantification_df
        # The quantification frame is never stored (varm holds the identification raw,
        # not this), so it can be mutated directly -- no defensive copy. Readers whose
        # _make_needed_columns_for_quantification needs its own copy still make one.
        norm_quant_df = self._make_needed_columns_for_quantification(
            quantification_df
        )  # this will be method overriden in inherited classs
        quant_rename_dict = self._make_rename_dict_for_obs(
            norm_quant_df
        )  # this will be method overriden in inherited class
        norm_quant_df = norm_quant_df.rename(columns=quant_rename_dict)
        norm_quant_df = norm_quant_df.replace(0, np.nan)

        return norm_quant_df

    def _make_mudata_input(self) -> MuDataInput:
        """
        Creates a MuDataInput object holding the normalized psm (.var) and quantification (.X) DataFrames.

        Returns:
            MuDataInput: A MuDataInput object with the normalized data.
        """
        raw_dict: dict = self._import_search_results()
        # The raw frame is read only; nothing of it is kept beyond the columns .var takes.
        raw_identification_df: pd.DataFrame = raw_dict["identification"]

        norm_identification_df: pd.DataFrame = self._normalise_identification_df(raw_identification_df)
        if self.search_settings.ident_quant_merged:
            # Feature frame is built fresh (identification columns only); extract
            # quantification straight from the raw frame.
            quantification_df = self._extract_quant_from_raw(raw_identification_df)
        else:
            quantification_df = raw_dict["quantification"] if self.search_settings.quantification is not None else None

        # Decoys stay in the feature table next to the targets, marked by the decoy column.
        if DECOY_COLUMN not in self.used_feature_cols:
            self.used_feature_cols.append(DECOY_COLUMN)

        # One column order whatever the engine: the shared vocabulary first, an engine's own after.
        used_feature_cols = list(dict.fromkeys(self.used_feature_cols))
        used_feature_cols = [name for name in VAR_COLUMNS_IN_ORDER if name in used_feature_cols] + [
            name for name in used_feature_cols if name not in VAR_COLUMNS_IN_ORDER
        ]
        norm_identification_df = self._mark_decoy_features(norm_identification_df.loc[:, used_feature_cols])

        norm_quant_df = self._normalise_quantification_df(quantification_df) if quantification_df is not None else None

        mudata_input: MuDataInput = MuDataInput(
            norm_identification_df=norm_identification_df,  # var
            norm_quant_df=norm_quant_df,  # X
        )

        return mudata_input

    @staticmethod
    def _mark_decoy_features(norm_identification_df: pd.DataFrame) -> pd.DataFrame:
        """Store the decoy column as 0/1 and prefix the accessions of the decoy rows.

        Engines give the flag as integers, floats or booleans. A missing flag, from a file without
        the engine's decoy column in a multi-file read, counts as a target.
        """
        is_decoy = norm_identification_df[DECOY_COLUMN].eq(1).fillna(False).to_numpy(dtype=bool)
        norm_identification_df[DECOY_COLUMN] = is_decoy.astype(int)
        # The decoy column decides the name: an engine that does not tag decoy entries, such as
        # DIA-NN, would otherwise give a decoy the accession of its target.
        accession_columns = ["proteins"]
        if "engine_protein_group" in norm_identification_df.columns:
            accession_columns.append("engine_protein_group")
        for column in accession_columns:
            norm_identification_df.loc[is_decoy, column] = norm_identification_df.loc[is_decoy, column].map(
                add_decoy_prefix, na_action="ignore"
            )

        return norm_identification_df

    def _update_default_adata_uns(self, adata: ad.AnnData) -> ad.AnnData:
        adata.uns.update(
            {
                "level": self.search_settings.identification_level,
                "search_engine": self.search_settings.search_engine,
                "quantification": self.search_settings.quantification,
                "label": self.search_settings.label,
                "acquisition": self.search_settings.acquisition,
            }
        )
        return adata

    def _build_identification_only_adata(self, identification_df: pd.DataFrame, obs_names: list) -> ad.AnnData:
        """Build a modality of identifications only: ``.X`` is ``None``, the observations still listed.

        ``.X is None`` is msmu's "no quantification" contract (the rollups summarise identifications
        alone; steps that need intensities refuse it). The observations come from the runs or samples
        the read found, so ``.obs`` is the same as when the modality carries a quantification.
        """
        identification_only_adata = ad.AnnData(
            X=None,
            obs=pd.DataFrame(index=pd.Index([str(name) for name in obs_names])),
            var=identification_df,
        )
        identification_only_adata = self._update_default_adata_uns(identification_only_adata)
        logger.info(
            "The %s modality holds identifications only (.X is None); its identifications are in .var.",
            self.search_settings.identification_level,
        )
        return identification_only_adata

    def _build_mudata(self, mudata_input: MuDataInput) -> md.MuData:
        adata_dict = {}

        # both feature and quantification are available in the same level
        if self.search_settings.quantification_level == self.search_settings.identification_level:
            if isinstance(mudata_input.norm_quant_df, SparseQuantFrame):
                sparse_quant = mudata_input.norm_quant_df
                ident = mudata_input.norm_identification_df
                if ident.index.equals(sparse_quant.index):
                    # Built from one table in one order (the curated reader): take both as they are
                    # instead of hashing millions of feature names to align them.
                    mod_adata = ad.AnnData(
                        X=sparse_quant.matrix.T.tocsr(),
                        obs=pd.DataFrame(index=sparse_quant.columns),
                        var=ident,
                    )
                else:
                    common_index = ident.index.intersection(sparse_quant.index)
                    mod_adata = ad.AnnData(
                        X=sparse_quant.anndata_x(common_index),  # (samples x features) sparse, no dense pivot
                        obs=pd.DataFrame(index=sparse_quant.columns),
                        var=ident.loc[common_index, :],
                    )
            else:
                common_index = mudata_input.norm_identification_df.index.intersection(
                    mudata_input.norm_quant_df.index
                )
                # float32 to match msmu's .X convention (the quantification builder below, the
                # sparse branch above, and read_diann's sparse output are all float32); without this
                # the dense same-level path was the lone float64 producer.
                mod_adata = ad.AnnData(mudata_input.norm_quant_df.loc[common_index, :].T.astype(np.float32))
                mod_adata.var = mudata_input.norm_identification_df.loc[common_index, :]

            mod_adata = self._update_default_adata_uns(mod_adata)

            if self.search_settings.quantification_level in ["psm", "precursor"]:
                adata_dict["psm"] = mod_adata
            else:
                adata_dict[self.search_settings.quantification_level] = mod_adata

        # only feature is available
        elif self.search_settings.quantification_level is None:
            run_names = mudata_input.norm_identification_df["filename"].unique().tolist()
            mod_adata = self._build_identification_only_adata(mudata_input.norm_identification_df, run_names)

            adata_dict["psm"] = mod_adata

        # feature and quantification are available in different levels
        # (e.g., feature: psm, quantification: peptide)
        else:
            sample_names = mudata_input.norm_quant_df.columns.tolist()
            feat_adata = self._build_identification_only_adata(mudata_input.norm_identification_df, sample_names)

            if self.search_settings.identification_level in ["psm", "precursor"]:
                adata_dict["psm"] = feat_adata
            else:
                adata_dict[self.search_settings.identification_level] = feat_adata

            quant_adata = ad.AnnData(mudata_input.norm_quant_df.T.astype(np.float32))
            quant_adata.uns.update(
                {
                    "level": self.search_settings.quantification_level,
                }
            )
            if self.search_settings.quantification_level in ["psm", "precursor"]:
                adata_dict["psm"] = quant_adata
            else:
                adata_dict[self.search_settings.quantification_level] = quant_adata

        mdata: md.MuData = md.MuData(adata_dict)

        return mdata

    def read(self) -> md.MuData:
        """
        Reads and processes the search results into a MuData object.

        Returns:
            A MuData object containing the processed search results.
        """
        mudata_input: MuDataInput = self._make_mudata_input()
        mdata: md.MuData = self._build_mudata(mudata_input=mudata_input)

        return mdata
