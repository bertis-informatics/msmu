from collections.abc import Sequence
from pathlib import Path
from typing import Literal
import pandas as pd
import polars as pl

from . import label_info
from ._base_reader import SearchResultReader, SearchResultSettings
from .._utils.fasta import parse_uniprot_accession_group

# psm.tsv has no decoy column, so decoys are recognised by the tag FragPipe puts in front of
# decoy entries in its protein database.
FRAGPIPE_DECOY_TAG = "rev_"


class FragPipeReader(SearchResultReader):
    def __init__(
        self,
        identification_file: str | Path,
        identification_df: pd.DataFrame,
        quantification_file: str | Path | None = None,
        quantification_df: pd.DataFrame | None = None,
        label: Literal["tmt", "label_free"] | None = None,
        extra_columns: Sequence[str] = (),
    ) -> None:
        super().__init__(extra_columns=extra_columns)
        self.search_settings: SearchResultSettings = SearchResultSettings(
            search_engine="fragpipe",
            quantification="fragpipe",
            label=label,
            acquisition="dda",
            identification_file=identification_file,
            identification_df=identification_df,
            identification_level="psm",
            quantification_file=quantification_file if quantification_file is not None else None,
            quantification_df=quantification_df if quantification_df is not None else None,
            quantification_level=None,
            ident_quant_merged=True,
        )
        self._feature_rename_dict: dict = {
            "Charge": "charge",
            "Peptide Length": "peptide_length",
            "Number of Missed Cleavages": "missed_cleavages",
            "Peptide": "stripped_peptide",
            "Calculated Peptide Mass": "calcmass",
            "observed mass": "expmass",
            "Hyperscore": "score",
        }

        self.desc_cols = [
            "Spectrum",
            "Spectrum File",
            "Peptide",
            "Modified Peptide",
            "Extended Peptide",
            "Prev AA",
            "Next AA",
            "Peptide Length",
            "Charge",
            "Retention",
            "Observed Mass",
            "Calibrated Observed Mass",
            "Observed M/Z",
            "Calibrated Observed M/Z",
            "Calculated Peptide Mass",
            "Calculated M/Z",
            "Delta Mass",
            "Expectation",
            "Hyperscore",
            "Nextscore",
            "PeptideProphet Probability",
            "Number of Enzymatic Termini",
            "Number of Missed Cleavages",
            "Protein Start",
            "Protein End",
            "Intensity",
            "Assigned Modifications",
            "Observed Modifications",
            "Compensation Voltage",
            "Purity",
            "Is Unique",
            "Protein",
            "Protein ID",
            "Entry Name",
            "Gene",
            "Protein Description",
            "Mapped Genes",
            "Mapped Proteins",
            "Quan Usage",
            "stripped_peptide",
            "peptide_length",
            "missed_cleavages",
            "charge",
            "decoy",
            "filename",
            "scan_num",
            "proteins",
            "peptide",
        ]

        self.used_feature_cols.extend(
            [
                "engine_protein_group",
                "rt",
                "calcmass",
                "expmass",
                "missed_cleavages",
                "decoy",
                "contaminant",
                "score",
            ]
        )

    def _make_needed_columns_for_identification(self, identification_df: pd.DataFrame) -> pd.DataFrame:
        """Build the feature frame on a FRESH DataFrame (read the raw frame read-only so it stays
        intact for varm or to be freed), with polars expressions converted to pandas once.
        Quantification (TMT channels) is taken from the raw frame by
        TmtFragPipeReader._extract_quant_from_raw; carry-through columns keep their raw names and
        are renamed by _normalise_identification_df.

        proteins = (``Protein`` + ``Mapped Proteins``) tokens, whitespace-stripped, the literal
        ``"nan"`` (``astype(str)`` of a missing value) dropped, joined with ``;`` -- so a null
        column must first become ``"nan"`` (``fill_null("nan")``) to match. scan_num goes through
        int (``00123`` -> ``123``).
        """
        # Fail loud on a Spectrum from which no scan number can be parsed (null, or not the expected
        # "file.scan.scan.charge" shape), the way the old pandas int(x.split(".")[1]) did -- otherwise
        # the polars split nulls filename/scan, the index float-promotes, and features are silently
        # dropped at the ident/quant intersection.
        invalid_spectrum = identification_df.filter(
            pl.col("Spectrum").str.split(".").list.get(1, null_on_oob=True).cast(pl.Int64, strict=False).is_null()
        )
        if invalid_spectrum.height > 0:
            raise ValueError(
                "FragPipe Spectrum has no parseable scan number (expected 'file.scan.scan.charge'): "
                f"{invalid_spectrum['Spectrum'].head(3).to_list()}"
            )

        combined = (
            pl.col("Protein").cast(pl.Utf8).fill_null("nan")
            + pl.lit(",")
            + pl.col("Mapped Proteins").cast(pl.Utf8).fill_null("nan")
        )
        proteins_expr = (
            combined.str.split(",")
            .list.eval(pl.element().str.strip_chars())
            .list.eval(pl.element().filter(pl.element() != "nan"))
            .list.join(";")
        )
        # Accessions are parsed off the joined column, so the dedup that every other reader does
        # over distinct groups needs it materialised first.
        uniq = identification_df.select(proteins_expr.alias("proteins")).to_series().unique().to_list()
        parsed_by_group = {group: parse_uniprot_accession_group(group) for group in uniq if group is not None}
        accession_map = {group: accession for group, (accession, _) in parsed_by_group.items()}
        contaminant_map = {group: int(is_contaminant) for group, (_, is_contaminant) in parsed_by_group.items()}
        # FragPipe's razor protein, the one its quantification credits, parsed like the accessions.
        unique_razor = identification_df.select("Protein").to_series().unique().to_list()
        razor_accession_map = {group: parse_uniprot_accession_group(group)[0] for group in unique_razor if group is not None}
        out = identification_df.select(
            pl.col("Spectrum").str.split(".").list.get(0).alias("filename"),
            pl.col("Spectrum").str.split(".").list.get(1).cast(pl.Int64).alias("scan_num"),
            proteins_expr.replace_strict(accession_map, default=None).alias("proteins"),
            pl.col("Protein").replace_strict(razor_accession_map, default=None).alias("engine_protein_group"),
            proteins_expr.replace_strict(contaminant_map, default=0).cast(pl.Int64).alias("contaminant"),
            # Read the tag off the unparsed column: the parser removes it from the accession.
            proteins_expr.str.contains(FRAGPIPE_DECOY_TAG, literal=True).cast(pl.Int64).alias("decoy"),
            pl.col("Modified Peptide").fill_null(pl.col("Peptide")).alias("peptide"),
            (pl.col("Retention") / 60.0).alias("rt"),  # convert to minutes
            pl.col("Peptide"),  # -> stripped_peptide
            pl.col("Charge"),  # -> charge
            pl.col("Peptide Length"),  # -> peptide_length
            pl.col("Number of Missed Cleavages"),  # -> missed_cleavages
            pl.col("Calculated Peptide Mass"),  # -> calcmass
            pl.col("observed mass"),  # -> expmass
            pl.col("Hyperscore"),  # -> score
        )
        return out.to_pandas()


class TmtFragPipeReader(FragPipeReader):
    def __init__(
            self, 
            identification_file: str | Path, 
            identification_df: pd.DataFrame,
            extra_columns: Sequence[str] = (),
            ) -> None:
        super().__init__(
            identification_file=identification_file,
            identification_df=identification_df,
            label="tmt",
            extra_columns=extra_columns,
        )
        self.search_settings.quantification_level = "psm"

    def _extract_quant_from_raw(self, raw_identification_df: pd.DataFrame) -> pd.DataFrame:
        # Real TMT channels only: raw columns that are neither FragPipe descriptors
        # (desc_cols) nor identification columns the reader renames (_feature_rename_dict
        # keys, e.g., "observed mass"). Sourcing from the raw frame -- where those columns
        # still carry their descriptor names -- avoids the old split's leak of renamed
        # identification cols (rt/calcmass/expmass/score) into quant. Re-indexed via
        # _make_unique_index (filename.scan_num) to align with the fresh feature frame.

        non_quant_cols = set(self.desc_cols) | set(self._feature_rename_dict.keys())
        quant_cols = [c for c in raw_identification_df.columns if c not in non_quant_cols]

        # index == pandas _make_unique_index output: filename + "." + str(int(scan)) -- the
        # int() strips leading zeros ("00123" -> "123"), so cast through Int64 before Utf8.
        return (
            raw_identification_df.select(
                (
                    pl.col("Spectrum").str.split(".").list.get(0)
                    + pl.lit(".")
                    + pl.col("Spectrum").str.split(".").list.get(1).cast(pl.Int64).cast(pl.Utf8)
                ).alias("tmp_index"),
                *[pl.col(col) for col in quant_cols],
            )
            .to_pandas()
            .set_index("tmp_index")
            .rename_axis(index=None)
        )

    def _make_rename_dict_for_obs(self, quantification_df: pd.DataFrame) -> dict:
        # FragPipe TMT channels arrive as bare reporter labels ("126", "127N"); prefix to SDRF form.
        return {col: label_info.to_sdrf_channel_label(col) for col in quantification_df.columns}


class LfqFragPipeReader(FragPipeReader):
    def __init__(
        self,
        identification_file: str | Path,
        identification_df: pd.DataFrame,
        quantification_file: str | Path | None = None,
        quantification_df: pd.DataFrame | None = None,
        extra_columns: Sequence[str] = (),
    ) -> None:
        super().__init__(
            identification_file=identification_file,
            identification_df=identification_df,
            quantification_file=quantification_file,
            quantification_df=quantification_df,
            extra_columns=extra_columns,
        )
        self.search_settings.label = "label_free"
        self.search_settings.ident_quant_merged = False

        self.used_feature_cols.extend(
            [
                "rt",
                "calcmass",
            ]
        )

        if quantification_file is not None:
            self.search_settings.quantification_level = "peptide"
        else:
            self.search_settings.quantification = None

    def _make_needed_columns_for_quantification(self, quantification_df: pd.DataFrame) -> pd.DataFrame:
        # Small peptide x sample table; convert to pandas and share one tail (the
        # Modified-Sequence-indexed intensity columns).
        quantification_df = quantification_df.to_pandas()
        quantification_df = quantification_df.set_index("Modified Sequence", drop=True).rename_axis(index=None).copy()
        intensity_cols = [col for col in quantification_df.columns if col.endswith(" Intensity")]
        quantification_df = quantification_df[intensity_cols]

        return quantification_df

    def _make_rename_dict_for_obs(self, quantification_df):
        original_cols = quantification_df.columns.tolist()
        rename_dict = {col: col.removesuffix(" Intensity") for col in original_cols}

        return rename_dict
