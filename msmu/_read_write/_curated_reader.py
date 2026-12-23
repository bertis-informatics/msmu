"""A long-table reader driven by a :class:`~msmu._read_write._curation.ColumnCuration`.

The engine-specific readers (``DiannReader`` and the like) hard-code which raw column is the run,
the peptide, the charge, the decoy flag and the quantity. This reader takes those decisions from a
``ColumnCuration`` instead, so one class reads every vendor whose table has one row per run and
feature, and the curation can come from APB's reviewed rule documents and catalog entries or from
a local document. Everything after the column mapping (the unique feature index, the decoy marking,
the block-diagonal sparse ``.X`` and the ``psm`` modality) is the base reader's and is unchanged.
A PSM table (one row per run and scan) is indexed ``<run>.<scan>`` and carries no quantity, so its
``.X`` is ``None`` as the DDA readers leave it; a precursor table is indexed ``<run>.<peptide><charge>``.
A separate wide quantity table (Sage's ``lfq.tsv`` or ``tmt.tsv``), described by a
:class:`~msmu._read_write._curation.QuantityCuration`, is indexed the same way and becomes the
``.X`` of the ``psm`` (reporter ions per channel) or of a ``peptide`` modality, as the Sage reader
builds them.
``.var`` holds the curated columns and, like every reader's, the ``extra_columns`` asked for.

Every decision that depends on the table (which q-value column holds values, whether decoys are
marked, which columns ``.var`` will have) is made once, in ``__init__``; the read hooks only apply
them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp

from .._core._blockdiag import SparseQuantFrame
from .._utils._filenames import MS_EXTENSION_REGEX, strip_ms_extensions
from .._utils.fasta import parse_uniprot_accession_group
from .._utils.peptide import parse_modified_peptide
from ..logging_utils import get_logger
from . import label_info
from ._base_reader import VAR_COLUMNS_IN_ORDER, SearchResultReader, SearchResultSettings
from ._curation import LOG10_PEP, RT_SECONDS, ColumnCuration, Combine, Marking, QuantityCuration, SequenceDelimiters

# The unique feature index travels through the identification frame under this name until
# ``_make_unique_index`` consumes it.
FEATURE_INDEX_WORKING_COLUMN = "_curated_feature_index"

logger = get_logger(__name__)

# A modification tag in any vendor notation: ``(UniMod:4)``, ``[+57.0215]``, ``(Acetyl (Protein N-term))``.
_INNERMOST_TAG = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")

# The optional members of the shared ``.var`` vocabulary (``VAR_COLUMNS_IN_ORDER``): present only when the
# curation names a source for them. APB's catalog has terms for ``rt``, ``pep`` and the q-value; the
# PSM-level columns (``scan_num``, ``missed_cleavages``, ``score``, ``expmass``, ``calcmass``) come from a
# rule document that declares them; ``engine_protein_group`` from one whose ``protein_assignment``
# is a column of its own next to the accessions.
OPTIONAL_VAR_COLUMNS: frozenset[str] = frozenset(
    {"engine_protein_group", "scan_num", "missed_cleavages", "expmass", "calcmass", "rt", "pep", "score", "q_value"}
)
# A text scan column is one of two shapes, found once from its values. An mzML native id
# ("controllerType=0 controllerNumber=1 scan=30069", as Sage copies it) is reduced to its scan
# number; a spectrum id ("<run>.<scan>.<scan>.<charge>", as FragPipe writes it) gives the scan
# and, when the rule names it as the run column too, the run.
SCAN_NUMBER_TOKEN = r"scan=(\d+)"
SPECTRUM_ID_PATTERN = r"^(.+)\.(\d+)\.\d+\.\d+$"
ScanStyle = Literal["number", "native_id", "spectrum_id"]
# The PEP is read from the first of these the curation maps; the second holds its log10. The
# retention time likewise, the second holding seconds.
PEP_SOURCE_KEYS: tuple[str, ...] = ("pep", LOG10_PEP)
RT_SOURCE_KEYS: tuple[str, ...] = ("rt", RT_SECONDS)
# A channel named by its reporter ion already ("126", "127N", "134C"), as FragPipe names its columns.
_REPORTER_LABEL = re.compile(r"^1[23]\d[NC]?$")


def stripped_sequence_by_peptide(modified_peptides: list[str]) -> dict[str, str]:
    """The unmodified sequence of each modified peptide string, whatever notation the vendor writes.

    Only uppercase letters outside a modification tag are residues, so ``AC(UniMod:4)S`` (DIA-NN),
    ``_(Acetyl (Protein N-term))AAK_`` (MaxQuant) and ``n[43]AAK`` (FragPipe) all strip correctly;
    a bare ``[^A-Z]`` regex would keep the ``U`` and ``M`` of ``UniMod``. A string the peptide parser
    rejects (DIA-NN writes some decoy sequences as ``^PEPTIDEK``) is stripped by removing its
    tags and keeping the uppercase letters, so a vendor's marker never stops a read.
    """
    stripped: dict[str, str] = {}
    unparsed: list[str] = []
    for modified_peptide in modified_peptides:
        try:
            stripped[modified_peptide] = "".join(
                residue.residue for residue in parse_modified_peptide(modified_peptide)
            )
        except ValueError:
            stripped[modified_peptide] = _letters_outside_tags(modified_peptide)
            unparsed.append(modified_peptide)
    if unparsed:
        logger.debug(
            "%d modified sequences were stripped by removing tags, not parsed (first: %r)",
            len(unparsed),
            unparsed[0],
        )
    return stripped


def _letters_outside_tags(modified_peptide: str) -> str:
    """Uppercase letters left after every (nested) modification tag is removed."""
    text = modified_peptide
    while (shorter := _INNERMOST_TAG.sub("", text)) != text:
        text = shorter
    return "".join(character for character in text if "A" <= character <= "Z")


def select_q_value_column(frame: pl.DataFrame, candidates: Sequence[str]) -> str | None:
    """The q-value column to read: the first candidate in the table that holds any non-zero value,
    else the last candidate in the table.

    A candidate of zeros yields to the next one (DIA-NN writes its library q-value as all zeros when
    match-between-runs is off); a table whose only candidate is all zeros (a small AlphaDIA export,
    say) still gets that column rather than none.
    """
    present = [candidate for candidate in candidates if candidate in frame.columns]
    if not present:
        return None
    for candidate in present:
        total = frame.select(pl.col(candidate).cast(pl.Float64, strict=False).sum()).item()
        if total:
            return candidate
    return present[-1]


class CuratedLongReader(SearchResultReader):
    """Read a long vendor table (one row per run and feature) with the columns a curation names.

    Parameters:
        identification_file: The file(s) the identification frame was read from, for provenance.
        identification_df: The merged polars frame of the vendor table.
        curation: Which raw column is which, and how decoys, contaminants and missing quantities
            are marked.
        extra_columns: Vendor columns to carry into ``.var`` under their own names, beyond the
            curated ones. A ``/`` in a name becomes ``_`` so the file can be written.
        quantification_file: The file(s) a separate wide quantity table was read from, for provenance.
        quantification_df: That table as a polars frame.
        quantity: Its curation: which columns key a row, which are the samples and what they are.
    """

    def __init__(
        self,
        identification_file: str | Path | list,
        identification_df: pl.DataFrame,
        curation: ColumnCuration,
        extra_columns: Sequence[str] = (),
        quantification_file: str | Path | list | None = None,
        quantification_df: pl.DataFrame | None = None,
        quantity: QuantityCuration | None = None,
    ) -> None:
        super().__init__(extra_columns=extra_columns)
        if "peptide" not in curation.identification:
            raise ValueError(f"{curation.rule_path}: the curation names no peptide column")
        if (quantity is None) != (quantification_df is None):
            raise ValueError("a quantity table and its curation come together")
        # Quantity columns declared without a feature key sit in the identification table itself;
        # reporter-ion channels there outrank the table's own intensity column, as the TMT readers
        # read MaxQuant's and FragPipe's tables.
        self.embedded_quantity: bool = quantity is not None and not quantity.feature_key
        if quantity is not None and curation.intensity_column is not None and not self.embedded_quantity:
            raise ValueError(
                f"{curation.rule_path}: the identification table carries the quantity; no quantification file applies"
            )
        self.curation = curation
        self.quantity = quantity
        if identification_df.height == 0:
            files = identification_file if isinstance(identification_file, list) else [identification_file]
            raise ValueError(f"the table has no rows, only a header: {', '.join(str(file) for file in files)}")
        identification_df = self._without_excluded_rows(identification_df)
        if self.embedded_quantity:
            quantification_df = identification_df
        header = frozenset(identification_df.columns)

        # Decisions that depend on the table, made once here.
        self.q_value_column: str | None = select_q_value_column(identification_df, curation.q_value_candidates)
        self.decoy_marking: Marking | None = self._marking_in_table(curation.decoy, header)
        self.contaminant_marking: Marking | None = self._marking_in_table(curation.contaminant, header)
        self.scan_style: ScanStyle = self._scan_style(identification_df, curation.identification.get("scan_num"))
        if curation.feature_id_column is not None:
            null_keys = identification_df.get_column(curation.feature_id_column).null_count()
            if null_keys:
                raise ValueError(
                    f"{curation.rule_path}: {null_keys} rows have no {curation.feature_id_column!r}, the column that "
                    "identifies a feature within a run"
                )
        self.duplicate_feature_rows: int = _repeated_rows(identification_df, self._plain_feature_index_expression())
        self.quantity_scan_style: ScanStyle = "number"
        if quantity is not None and quantification_df is not None and not self.embedded_quantity:
            self.quantity_scan_style = self._scan_style(quantification_df, quantity.feature_key.get("scan_num"))
            repeated_keys = _repeated_rows(quantification_df, self._quantity_index_expression())
            if repeated_keys:
                raise ValueError(
                    f"{quantity.rule_path}: {repeated_keys} rows of the quantity table repeat a {quantity.level} key"
                    + ("; charge states must be combined into one row per peptide" if quantity.level == "peptide" else "")
                )
            if quantity.level == "psm" and self.duplicate_feature_rows:
                # A scan's reporter intensities belong to one PSM; copying them onto every PSM of the
                # scan would count one spectrum under several peptides.
                raise ValueError(
                    f"{curation.rule_path}: {self.duplicate_feature_rows} rows repeat a run's scan, and "
                    f"{quantity.rule_path} has one row per scan; read one PSM per spectrum "
                    "(Sage writes several with report_psms > 1)"
                )

        has_merged_quantity = curation.intensity_column is not None and not self.embedded_quantity
        if has_merged_quantity or self.embedded_quantity:
            quantification_level = curation.identification_level
        else:
            quantification_level = quantity.level if quantity is not None else None
        self.search_settings: SearchResultSettings = SearchResultSettings(
            search_engine=curation.software_slug,
            quantification=curation.software_slug if quantification_level is not None else None,
            label="tmt" if quantity is not None and quantity.samples_are == "channel" else "label_free",
            acquisition=curation.acquisition,
            identification_file=identification_file,  # type: ignore[arg-type]
            identification_df=identification_df,  # type: ignore[arg-type]
            identification_level=curation.identification_level,
            quantification_file=quantification_file,  # type: ignore[arg-type]
            quantification_df=quantification_df,  # type: ignore[arg-type]
            quantification_level=quantification_level,
            ident_quant_merged=has_merged_quantity,
        )

        present_optional = {
            name
            for name in OPTIONAL_VAR_COLUMNS
            if (name == "q_value" and self.q_value_column is not None)
            or (name == "pep" and any(key in curation.identification for key in PEP_SOURCE_KEYS))
            or (name == "rt" and any(key in curation.identification for key in RT_SOURCE_KEYS))
            or name in curation.identification
        }
        self.used_feature_cols = [
            name for name in VAR_COLUMNS_IN_ORDER if name not in OPTIONAL_VAR_COLUMNS or name in present_optional
        ]
        # Decided here, with the table's header, like every other decision; the base reader appends
        # the columns when it builds the feature frame.
        self._extra_column_names = self._extra_column_names_for(header)
        self.used_feature_cols.extend(self._extra_column_names.values())

    # --- decisions -------------------------------------------------------------------------------

    @staticmethod
    def _marking_in_table(marking: Marking | None, header: frozenset[str]) -> Marking | None:
        return marking if marking is not None and marking.column in header else None

    @staticmethod
    def _marked(marking: Marking, frame: pl.DataFrame) -> pl.Expr:
        return marking.boolean_expression(frame.schema[marking.column])

    def _without_excluded_rows(self, frame: pl.DataFrame) -> pl.DataFrame:
        """The table without the rows the curation excludes (MaxQuant's ``MULTI-SECPEP`` evidence)."""
        for raw_column, values in self.curation.excluded_rows.items():
            frame = frame.filter(~pl.col(raw_column).cast(pl.Utf8).is_in(list(values)).fill_null(False))
        return frame

    @staticmethod
    def _scan_style(frame: pl.DataFrame, scan_column: str | None) -> ScanStyle:
        """How a table writes its scan: as numbers, as mzML native ids, or as spectrum ids. A text
        column that is neither is refused, as the Sage and FragPipe readers refuse it, rather than
        nulling the index."""
        if scan_column is None or frame.schema[scan_column] != pl.String:
            return "number"
        values = frame.get_column(scan_column).drop_nulls()
        if values.str.contains(r"^\d+$").all():
            return "number"
        if values.str.contains(SCAN_NUMBER_TOKEN).all():
            return "native_id"
        if values.str.contains(SPECTRUM_ID_PATTERN).all():
            return "spectrum_id"
        offending = values.filter(~(values.str.contains(SCAN_NUMBER_TOKEN) | values.str.contains(SPECTRUM_ID_PATTERN)))
        raise ValueError(
            f"scan column {scan_column!r} is neither a number, an mzML native id ('scan=<number>') nor a spectrum "
            f"id ('<run>.<scan>.<scan>.<charge>'): {offending.head(3).to_list()}"
        )

    @staticmethod
    def _source_expression(
        msmu_name: str,
        raw_column: str,
        combined: Mapping[str, Combine],
        delimited: Mapping[str, SequenceDelimiters] | None = None,
    ) -> pl.Expr:
        """The raw column behind a msmu column, or the combination of raw columns the curation says
        the reader must build (:class:`~msmu._read_write._curation.Combine`), without the delimiters
        the vendor writes around a sequence (:class:`~msmu._read_write._curation.SequenceDelimiters`)."""
        combine = combined.get(msmu_name)
        source = pl.col(raw_column) if combine is None else combine.expression()
        delimiters = (delimited or {}).get(msmu_name)
        return source if delimiters is None else delimiters.expression(source)

    def _identification_source(self, msmu_name: str) -> pl.Expr:
        return self._source_expression(
            msmu_name, self.curation.identification[msmu_name], self.curation.combined, self.curation.delimited
        )

    def resolved_columns(self) -> dict[str, str]:
        """msmu column -> the raw column it was read from, as decided for this table."""
        curation = self.curation
        columns: dict[str, str] = {"filename": curation.run_column, **curation.identification}
        if self.q_value_column is not None:
            columns["q_value"] = self.q_value_column
        if curation.intensity_column is not None and not self.embedded_quantity:
            columns["intensity"] = curation.intensity_column
        if self.decoy_marking is not None:
            columns["decoy"] = self.decoy_marking.column
        if self.contaminant_marking is not None:
            columns["contaminant"] = self.contaminant_marking.column
        columns["feature_id"] = curation.feature_id_column or "+".join(
            curation.identification[name] for name in ("peptide", "charge") if name in curation.identification
        )
        return columns

    # --- hooks the base reader calls -------------------------------------------------------------

    @property
    def _feature_rename_dict(self) -> dict[str, str]:
        """Nothing to rename: the identification frame is built under msmu's names from the start.

        A raw -> msmu dictionary here would be applied by the base reader to that frame, and would
        rename a carried raw column whose name happens to be a msmu name (``proteins``, ``Run``
        carried as an extra column), so the record of the mapping lives in ``.uns["curation"]``.
        """
        return {}

    def _make_needed_columns_for_identification(self, identification_df: pl.DataFrame) -> pd.DataFrame:
        """Build the feature frame fresh under msmu's column names, reading the raw frame read-only."""
        expressions: list[pl.Expr] = [
            self._run_name_expression().alias("filename"),
            *self._sequence_expressions(identification_df),
            self._decoy_expression(identification_df),
            *self._protein_expressions(identification_df),
            *self._scalar_expressions(),
            self._feature_index_expression().alias(FEATURE_INDEX_WORKING_COLUMN),
        ]
        return identification_df.select(expressions).to_pandas()

    def _make_unique_index(self, input_df: pd.DataFrame) -> pd.DataFrame:
        return input_df.set_index(FEATURE_INDEX_WORKING_COLUMN, drop=True).rename_axis(index=None)

    def _extract_quant_from_raw(self, raw_identification_df: pl.DataFrame) -> SparseQuantFrame:
        """The block-diagonal quantity: each feature is observed in its own run only, so build the
        observed cells as a sparse matrix instead of a dense pivot."""
        curation = self.curation
        selected = raw_identification_df.select(
            self._run_name_expression().alias("run"),
            self._feature_index_expression().alias("feature"),
            pl.col(curation.intensity_column).cast(pl.Float64, strict=False).alias("value"),
        ).to_pandas()
        features = selected["feature"].to_numpy()
        runs = selected["run"].to_numpy()
        values = selected["value"].to_numpy(dtype=float)

        observed = np.isfinite(values)
        if curation.missing_at_or_below is not None:
            observed &= values > curation.missing_at_or_below
        for sentinel in curation.missing_sentinels:
            observed &= values != sentinel

        # factorize hashes the runs, then sorts only the distinct names; np.unique sorted every row's
        # string, seconds on a multi-million-row report. Same order and codes.
        run_codes, sample_index = pd.factorize(runs, sort=True)
        row = np.arange(len(features))[observed]
        column = run_codes[observed]
        matrix = sp.coo_matrix(
            (values[observed], (row, column)),
            shape=(len(features), len(sample_index)),
            dtype=np.float32,
        ).tocsr()
        return SparseQuantFrame(matrix=matrix, index=pd.Index(features), columns=pd.Index(sample_index))

    def _update_default_adata_uns(self, adata: ad.AnnData) -> ad.AnnData:
        adata = super()._update_default_adata_uns(adata)
        adata.uns["curation"] = {
            **self.curation.provenance,
            "columns": self.resolved_columns(),
            "extra_columns": list(self._extra_column_names),
            "duplicate_feature_rows": self.duplicate_feature_rows,
        }
        combined = dict(self.curation.combined)
        for name, marking in (("decoy", self.decoy_marking), ("contaminant", self.contaminant_marking)):
            if marking is not None and marking.combine is not None:
                combined[name] = marking.combine
        if combined:
            adata.uns["curation"]["combined"] = {
                name: {"how": combine.how, "columns": list(combine.columns)} for name, combine in combined.items()
            }
        if self.curation.excluded_rows:
            adata.uns["curation"]["excluded_rows"] = {
                column: list(values) for column, values in self.curation.excluded_rows.items()
            }
        if self.curation.delimited:
            adata.uns["curation"]["sequence_delimiters"] = {
                name: {"leading": list(delimiters.leading), "trailing": list(delimiters.trailing)}
                for name, delimiters in self.curation.delimited.items()
            }
        if self.quantity is not None:
            adata.uns["curation"]["quantity"] = {
                **self.quantity.provenance,
                "feature_key": dict(self.quantity.feature_key),
                "samples_are": self.quantity.samples_are,
                # Pairs, not a dict: a raw column name may hold a "/", which h5py forbids in a key.
                "sample_columns": [[raw, sample] for raw, sample in self.quantity.sample_columns.items()],
            }
        return adata

    # --- a separate quantity table (the base reader's quantification hooks) --------------------------

    def _normalise_quantification_df(self, quantification_df):
        # The merged path (DIA-NN) emits the sparse carrier, which needs no hook; only a separate
        # quantity table goes through the hooks below.
        if isinstance(quantification_df, SparseQuantFrame):
            return quantification_df
        return super()._normalise_quantification_df(quantification_df)

    def _make_needed_columns_for_quantification(self, quantification_df: pl.DataFrame) -> pd.DataFrame:
        """The quantity table as features x samples under the identification's index: the feature key
        becomes the same ``<run>.<scan>`` or peptide index the identification frame has, the sample
        columns keep the names the rule's capture gives them, and the layer's missing values are NaN."""
        quantity = self.quantity
        assert quantity is not None
        samples: list[pl.Expr] = []
        for raw_column, sample in quantity.sample_columns.items():
            value = pl.col(raw_column).cast(pl.Float64, strict=False)
            if quantity.missing_at_or_below is not None:
                value = pl.when(value <= quantity.missing_at_or_below).then(None).otherwise(value)
            for sentinel in quantity.missing_sentinels:
                value = pl.when(value == sentinel).then(None).otherwise(value)
            samples.append(value.alias(sample))
        frame = quantification_df.select(self._quantity_index_expression().alias(FEATURE_INDEX_WORKING_COLUMN), *samples)
        return frame.to_pandas().set_index(FEATURE_INDEX_WORKING_COLUMN, drop=True).rename_axis(index=None)

    def _quantity_key_expressions(self) -> list[pl.Expr]:
        """What identifies a row of a separate quantity table, as msmu names it."""
        quantity = self.quantity
        assert quantity is not None
        if quantity.level == "psm":
            return [
                self._run_name_expression(quantity.feature_key["filename"]),
                self._scan_number_expression(quantity.feature_key["scan_num"], self.quantity_scan_style),
            ]
        return [self._source_expression("peptide", quantity.feature_key["peptide"], quantity.combined).cast(pl.Utf8)]

    def _quantity_index_expression(self) -> pl.Expr:
        if self.embedded_quantity:
            return self._feature_index_expression()
        keys = self._quantity_key_expressions()
        if len(keys) == 1:
            return keys[0]
        run, scan = keys
        return run + "." + scan.cast(pl.Utf8)

    def _make_rename_dict_for_obs(self, quantification_df: pd.DataFrame) -> dict:
        """Sample names as msmu names its observations: runs without their MS extensions, isobaric
        channels as SDRF labels (``TMT126``, ...) in their order in the table."""
        quantity = self.quantity
        assert quantity is not None
        samples = list(quantification_df.columns)
        if quantity.samples_are == "channel":
            if all(_REPORTER_LABEL.match(sample) for sample in samples):
                return {sample: label_info.to_sdrf_channel_label(sample) for sample in samples}
            plex = getattr(label_info, f"Tmt{len(samples)}", None)
            if plex is None:
                raise ValueError(f"{quantity.rule_path}: {len(samples)} channels match no TMT plex msmu knows")
            return {sample: label_info.to_sdrf_channel_label(reporter) for sample, reporter in zip(samples, plex.label)}
        return {sample: strip_ms_extensions(sample) for sample in samples}

    # --- expression builders ---------------------------------------------------------------------

    def _sequence_expressions(self, identification_df: pl.DataFrame) -> list[pl.Expr]:
        """``peptide``, ``stripped_peptide`` and ``peptide_length``."""
        mapping = self.curation.identification
        peptide = self._identification_source("peptide")
        if "stripped_peptide" in mapping:
            stripped = self._identification_source("stripped_peptide").alias("stripped_peptide")
        else:
            # The vendor reports no stripped sequence: strip the modified one, once per distinct string.
            unique_peptides = identification_df.select(peptide.alias("peptide")).unique().to_series().drop_nulls().to_list()
            stripped = peptide.replace_strict(stripped_sequence_by_peptide(unique_peptides), default=None).alias(
                "stripped_peptide"
            )
        return [
            peptide.alias("peptide"),
            stripped,
            stripped.str.len_chars().cast(pl.Int64).alias("peptide_length"),
        ]

    def _decoy_expression(self, identification_df: pl.DataFrame) -> pl.Expr:
        """``decoy`` as 0/1; all 0 when the table marks no decoys."""
        if self.decoy_marking is None:
            return pl.lit(0, dtype=pl.Int64).alias("decoy")
        return self._marked(self.decoy_marking, identification_df).cast(pl.Int64).alias("decoy")

    def _protein_expressions(self, identification_df: pl.DataFrame) -> list[pl.Expr]:
        """``proteins`` (accessions parsed from the vendor's protein group) and ``contaminant``
        (a contaminant accession, or the vendor's own contaminant mark)."""
        mapping = self.curation.identification
        if "proteins" in mapping:
            protein_source = self._identification_source("proteins")
            unique_groups = identification_df.select(protein_source.alias("proteins")).unique().to_series().to_list()
            # An empty string is no group (DIA-NN's parquet writes one where its tsv has a null); it
            # is read as missing, not as the accession "".
            parsed_by_group = {value: parse_uniprot_accession_group(value) for value in unique_groups if value}
            accession_map = {group: accession for group, (accession, _) in parsed_by_group.items()}
            contaminant_map = {group: int(is_contaminant) for group, (_, is_contaminant) in parsed_by_group.items()}
            proteins = protein_source.replace_strict(accession_map, default=None).alias("proteins")
            contaminant = protein_source.replace_strict(contaminant_map, default=0).cast(pl.Int64).fill_null(0)
        else:
            proteins = pl.lit(None, dtype=pl.Utf8).alias("proteins")
            contaminant = pl.lit(0, dtype=pl.Int64)
        if self.contaminant_marking is not None:
            marked = self._marked(self.contaminant_marking, identification_df)
            contaminant = (contaminant.cast(pl.Boolean) | marked).cast(pl.Int64)
        expressions = [proteins, contaminant.alias("contaminant")]
        if "engine_protein_group" in mapping:
            group_source = self._identification_source("engine_protein_group")
            unique_groups = identification_df.select(group_source.alias("group")).unique().to_series().to_list()
            group_accession_map = {value: parse_uniprot_accession_group(value)[0] for value in unique_groups if value}
            expressions.append(group_source.replace_strict(group_accession_map, default=None).alias("engine_protein_group"))
        return expressions

    def _scalar_expressions(self) -> list[pl.Expr]:
        """``charge`` as an integer whatever the table's dtype (DIA-NN's parquet stores it as a float), then
        each optional column the curation maps and the q-value, when the table provides it."""
        mapping = self.curation.identification
        expressions: list[pl.Expr] = []
        if "charge" in mapping:
            expressions.append(pl.col(mapping["charge"]).cast(pl.Int64, strict=False).alias("charge"))
        else:
            expressions.append(pl.lit(None, dtype=pl.Int64).alias("charge"))
        for msmu_column in VAR_COLUMNS_IN_ORDER:
            if msmu_column not in OPTIONAL_VAR_COLUMNS or msmu_column == "engine_protein_group":
                continue  # the engine's group is parsed with the accessions (_protein_expressions)
            if msmu_column == "scan_num" and "scan_num" in mapping:
                expressions.append(self._scan_number_expression(mapping["scan_num"]).alias("scan_num"))
            elif msmu_column == "pep" and "pep" not in mapping and LOG10_PEP in mapping:
                expressions.append((pl.lit(10.0) ** pl.col(mapping[LOG10_PEP])).alias("pep"))
            elif msmu_column == "rt" and "rt" not in mapping and RT_SECONDS in mapping:
                expressions.append((pl.col(mapping[RT_SECONDS]) / 60.0).alias("rt"))
            elif msmu_column in mapping:
                expressions.append(self._identification_source(msmu_column).alias(msmu_column))
        if self.q_value_column is not None:
            expressions.append(pl.col(self.q_value_column).alias("q_value"))
        return expressions

    def _scan_number_expression(self, scan_column: str, style: ScanStyle | None = None) -> pl.Expr:
        """The scan number as an integer: the number itself, the ``scan=`` token of an mzML native id,
        or the scan field of a spectrum id."""
        style = self.scan_style if style is None else style
        if style == "native_id":
            return pl.col(scan_column).str.extract(SCAN_NUMBER_TOKEN, 1).cast(pl.Int64)
        if style == "spectrum_id":
            return pl.col(scan_column).str.extract(SPECTRUM_ID_PATTERN, 2).cast(pl.Int64)
        return pl.col(scan_column).cast(pl.Int64, strict=False)

    def _run_name_expression(self, run_column: str | None = None) -> pl.Expr:
        """The run as msmu names it everywhere: the file name without its directory and MS extensions.
        A rule that names the spectrum id column as the run column (FragPipe's ``Spectrum``) gets the
        run from the id's run field."""
        column = self.curation.run_column if run_column is None else run_column
        name = pl.col(column).cast(pl.Utf8)
        if column == self.curation.identification.get("scan_num") and self.scan_style == "spectrum_id":
            name = name.str.extract(SPECTRUM_ID_PATTERN, 1)
        return name.str.split("/").list.last().str.replace(MS_EXTENSION_REGEX, "")

    def _feature_id_expression(self) -> pl.Expr:
        """What identifies a feature within a run: a PSM's scan number (else the rule's feature key),
        a precursor's peptide and charge.

        The charge is written as an integer whatever the table's dtype (DIA-NN's parquet stores
        it as a float), so ``AC(UniMod:4)SK`` with charge 2 is ``AC(UniMod:4)SK2`` everywhere.
        """
        mapping = self.curation.identification
        if self.curation.feature_id_column is not None:
            if self.curation.feature_id_column == mapping.get("scan_num"):
                return self._scan_number_expression(self.curation.feature_id_column).cast(pl.Utf8)
            return pl.col(self.curation.feature_id_column).cast(pl.Utf8)
        peptide = self._identification_source("peptide").cast(pl.Utf8)
        if "charge" in mapping:
            return peptide + pl.col(mapping["charge"]).cast(pl.Int64, strict=False).cast(pl.Utf8)
        return peptide

    def _plain_feature_index_expression(self) -> pl.Expr:
        """``<run>.<feature id>``: the index of a row whose run holds the feature once."""
        return self._run_name_expression() + "." + self._feature_id_expression()

    def _feature_index_expression(self) -> pl.Expr:
        """``<run>.<feature id>``, with ``.<n>`` appended to rows that repeat a run's feature.

        Tables such as MaxQuant's ``evidence.txt`` hold several rows for one precursor in one run;
        they are kept, as the DDA readers keep several PSMs of one precursor, and told apart by
        their order of appearance. Repeats are rows that spell the same index, so two runs whose
        names differ only around a ``.`` cannot share one. A table without repeats (decided once
        in ``__init__``) gets the plain index, as the engine-specific reader builds it, and skips
        the numbering: its window functions group the whole table by the index twice, once for
        the feature frame and once for the quantity.
        """
        plain = self._plain_feature_index_expression()
        if not self.duplicate_feature_rows:
            return plain
        occurrence = (pl.int_range(pl.len()).over(plain) + 1).cast(pl.Utf8)
        return pl.when(pl.len().over(plain) > 1).then(plain + "." + occurrence).otherwise(plain)


def _repeated_rows(frame: pl.DataFrame, key: pl.Expr) -> int:
    """Rows of ``frame`` whose ``key`` another row shares, counting every such row.

    ``n_unique`` decides whether any key repeats at about the cost of the window count it replaced;
    ``is_duplicated``, slower on a long string key, counts the rows only when one does.
    """
    if frame.select(key.n_unique()).item() == frame.height:
        return 0
    return int(frame.select(key.is_duplicated().sum()).item())
