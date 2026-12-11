from collections.abc import Sequence
from pathlib import Path
import pandas as pd
import polars as pl
import numpy as np
import scipy.sparse as sp

from ._base_reader import SearchResultReader, SearchResultSettings
from .._core._blockdiag import SparseQuantFrame
from .._utils.fasta import parse_uniprot_accession_group
from ._curated_reader import select_q_value_column

# DIA-NN's precursor q-values in the order the reader takes them, as `read`'s rule curation orders them.
DIANN_Q_VALUE_CANDIDATES: tuple[str, ...] = ("Global.Q.Value", "Lib.Q.Value", "Q.Value")


class DiannReader(SearchResultReader):
    """
    Reader for DIA-NN output files.

    Parameters:
        identification_file (str | Path): Path to the DIA-NN output directory.
    """

    def __init__(
        self,
        identification_file: str | Path,
        identification_df: pd.DataFrame,
        extra_columns: Sequence[str] = (),
    ) -> None:
        super().__init__(extra_columns=extra_columns)
        self.search_settings: SearchResultSettings = SearchResultSettings(
            search_engine="diann",
            quantification="diann",
            label="label_free",
            acquisition="dia",
            identification_file=identification_file,
            identification_df=identification_df,
            identification_level="precursor",
            quantification_file=None,
            quantification_df=None,
            quantification_level="precursor",
            ident_quant_merged=True,
        )

        self.used_feature_cols.extend(
            [
                "engine_protein_group",
                "rt",
                "decoy",
                "contaminant",
                "PEP",
                "q_value",
            ]
        )

        self.used_feature_cols.remove("scan_num")

        # The raw column read as q_value; chosen from the table in _make_needed_columns_for_identification.
        self._q_value_source: str = "Global.Q.Value"

    @property
    def _feature_rename_dict(self):
        rename_dict = {
            "Modified.Sequence": "peptide",
            "Stripped.Sequence": "stripped_peptide",
            "Run": "filename",
            "Precursor.Charge": "charge",
            "Decoy": "decoy",
            self._q_value_source: "q_value",
            "RT": "rt",
            # "Precursor.Mass": "calcmass",
        }

        return rename_dict

    @staticmethod
    def _make_unique_index(input_df: pd.DataFrame) -> pd.DataFrame:
        df = input_df.copy()
        df["tmp_index"] = df["filename"] + "." + df["Precursor.Id"]
        df = df.set_index("tmp_index", drop=True).rename_axis(index=None)

        return df

    def _extract_quant_from_raw(self, raw_identification_df: pd.DataFrame):
        # DIA-NN's precursor quant is block-diagonal: the feature id "Run.Precursor.Id" encodes
        # the run, so each precursor feature carries a value in exactly one run column and is NaN
        # in every other -- a (n_precursor_obs x n_run) matrix with ~one non-null per row. Rather
        # than materialise that as a dense pivot (~0.5% filled), build only the observed cells as
        # a COO/CSR sparse matrix.
        # Pull only the three columns this needs, as pandas, then build the COO below.
        raw_identification_df = raw_identification_df.select(
            ["Run", "Precursor.Id", "Precursor.Quantity"]
        ).to_pandas()
        features = (raw_identification_df["Run"] + "." + raw_identification_df["Precursor.Id"]).to_numpy()
        runs = raw_identification_df["Run"].to_numpy()
        values = raw_identification_df["Precursor.Quantity"].to_numpy(dtype=float)

        # Each row is a distinct feature; place its value in its run column. 0/NaN are treated as
        # absent (matching the historical dense pivot's replace(0, np.nan)).
        # factorize hashes the runs, then sorts only the distinct names; np.unique sorted every row's
        # string, seconds on a multi-million-row report. Same order and codes.
        run_codes, sample_index = pd.factorize(runs, sort=True)
        observed = np.isfinite(values) & (values != 0)
        row = np.arange(len(features))[observed]
        col = run_codes[observed]
        matrix = sp.coo_matrix(
            (values[observed], (row, col)),
            shape=(len(features), len(sample_index)),
            dtype=np.float32,
        ).tocsr()
        return SparseQuantFrame(matrix=matrix, index=pd.Index(features), columns=pd.Index(sample_index))

    def _make_needed_columns_for_identification(self, identification_df: pd.DataFrame) -> pd.DataFrame:
        """Build the feature frame on a FRESH DataFrame (identification columns only), reading the
        raw frame read-only so it stays intact for varm (or to be freed), with polars expressions
        converted to pandas once. Quantification is taken from the raw frame by
        _extract_quant_from_raw.

        polars has no lookbehind, so the tryptic missed-cleavage count ``(?<=[KR])(?!P)`` is the
        equivalent ``count("[KR]") - count("[KR]P")``; accession parsing is deduplicated via
        ``replace_strict`` over unique protein-id strings.
        """
        # The feature id is the run and the precursor, so a run read from two files repeats it; the
        # sparse assembly below would fail on the repeated index with a pandas error that names
        # neither the run nor the files.
        repeated_rows = identification_df.filter((pl.col("Run") + "." + pl.col("Precursor.Id")).is_duplicated())
        if repeated_rows.height:
            repeated_runs = repeated_rows.get_column("Run").unique().sort().to_list()
            raise ValueError(
                f"{repeated_rows.height} rows repeat a run and precursor (runs: {repeated_runs}); a run must be in "
                f"one file only. Files read: {self.search_settings.identification_file}"
            )
        # The q-value column, chosen as `read` chooses it: DIA-NN's experiment-wide Global.Q.Value, which
        # DIA-NN recommends filtering on, else the library's Lib.Q.Value, else the run-specific Q.Value.
        # The candidates are cast to float before summing: a non-MBR run can leave Lib.Q.Value entirely
        # empty, which polars types as String.
        q_value_source = select_q_value_column(identification_df, DIANN_Q_VALUE_CANDIDATES)
        if q_value_source is None:
            raise ValueError(f"The DIA-NN report has none of the q-value columns {list(DIANN_Q_VALUE_CANDIDATES)}.")
        self._q_value_source = q_value_source
        # DIA-NN reports decoys only when run with --report-decoys.
        has_decoy_column = "Decoy" in identification_df.columns

        # An empty Protein.Ids cell (a tsv report) is null: it stays null in proteins and counts as no
        # contaminant, as the rule document reads it.
        uniq = identification_df.select("Protein.Ids").unique().to_series().drop_nulls().to_list()
        parsed_by_group = {value: parse_uniprot_accession_group(value) for value in uniq}
        accession_map = {group: accession for group, (accession, _) in parsed_by_group.items()}
        contaminant_map = {group: int(is_contaminant) for group, (_, is_contaminant) in parsed_by_group.items()}
        # DIA-NN's own protein group, parsed to the same accession form as the accessions.
        # A precursor DIA-NN assigned to no group has a null here; it stays null.
        unique_groups = identification_df.select("Protein.Group").unique().to_series().drop_nulls().to_list()
        group_accession_map = {value: parse_uniprot_accession_group(value)[0] for value in unique_groups}
        exprs = [
            pl.col("Protein.Ids").replace_strict(accession_map).alias("proteins"),
            pl.col("Protein.Group").replace_strict(group_accession_map).alias("engine_protein_group"),
            pl.col("Protein.Ids").replace_strict(contaminant_map).cast(pl.Int64).fill_null(0).alias("contaminant"),
            (
                pl.col("Stripped.Sequence").str.count_matches("[KR]")
                - pl.col("Stripped.Sequence").str.count_matches("[KR]P")
            ).cast(pl.Int64).alias("missed_cleavages"),
            pl.col("Stripped.Sequence").str.len_chars().cast(pl.Int64).alias("peptide_length"),
            pl.col("PEP"),
            pl.col("Modified.Sequence"),  # -> peptide
            pl.col("Stripped.Sequence"),  # -> stripped_peptide
            pl.col("Run"),  # -> filename
            # DIA-NN's parquet stores the charge as a float; read it as an integer as `read` does.
            pl.col("Precursor.Charge").cast(pl.Int64, strict=False),  # -> charge
            pl.col("RT"),  # -> rt
            pl.col("Precursor.Id"),  # for _make_unique_index (dropped at subset)
            pl.col(q_value_source),  # -> q_value
        ]
        if has_decoy_column:
            exprs.append(pl.col("Decoy"))  # -> decoy
        feature_df = identification_df.select(exprs).to_pandas()
        if not has_decoy_column:
            feature_df["decoy"] = 0
        return feature_df


class DiannProteinGroupReader(SearchResultReader):
    def __init__(self, search_dir: str | Path) -> None:
        super().__init__()
        raise NotImplementedError("DIA-NN protein group reader is not implemented yet.")
