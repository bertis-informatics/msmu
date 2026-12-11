"""The column curation a msmu reader runs on: what a vendor table's columns mean, by msmu's names.

A curation says which raw column is the run, the peptide, the charge, the proteins, the decoy flag,
the identification scores and the quantity, how decoys, contaminants and missing quantities are
marked, and whether the rows are PSMs (run x scan) or precursors (run x peptidoform x charge). A
*provider* fills it in: :mod:`._apb_curation` from APB's reviewed rule documents and catalog
entries, :mod:`._local_curation` from the rule documents msmu ships. The reader
(:mod:`._curated_reader`) only ever sees this object, so it does not know where the curation came
from. Nothing here imports APB.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import polars as pl

Acquisition = Literal["dda", "dia"]
IdentificationLevel = Literal["psm", "precursor"]
# What a quantity table's columns are: runs (label-free) or isobaric channels (TMT).
SampleAxis = Literal["run", "channel"]
# The modality a quantity table belongs to: the PSMs themselves, or peptides summarised by the engine.
QuantityLevel = Literal["psm", "peptide"]
# The ``identification`` key of a PEP the vendor writes as its log10 (Sage's ``posterior_error``);
# the reader converts it to the PEP.
LOG10_PEP = "log10_PEP"
# The ``identification`` key of a retention time the vendor writes in seconds (FragPipe's
# ``Retention``); the reader converts it to minutes, msmu's unit.
RT_SECONDS = "rt_seconds"


def software_slug(software_name: str) -> str:
    """apb2's software slug: lowercase alphanumerics only (``"DIA-NN"`` -> ``"diann"``)."""
    return re.sub(r"[^a-z0-9]", "", software_name.lower())


# A comma-separated list inside one value of a joined column (FragPipe's ``Mapped Proteins``).
_COMMA_LIST_SEPARATOR = re.compile(r"\s*,\s*")


@dataclass(frozen=True)
class Combine:
    """A column the rule computes from several raw columns, which the reader executes.

    ``coalesce`` takes the first non-null value across ``columns`` (FragPipe's ``Modified Peptide``
    is empty for an unmodified peptide, whose sequence is then ``Peptide``); ``join`` joins the
    non-empty values with ``separator`` (FragPipe's ``Protein`` and ``Mapped Proteins`` make one
    protein group), and a comma-separated list inside a value is joined with the same separator.
    """

    how: Literal["coalesce", "join"]
    columns: tuple[str, ...]
    separator: str = ";"

    def expression(self) -> pl.Expr:
        """The combined value as text."""
        columns = [pl.col(column).cast(pl.Utf8) for column in self.columns]
        if self.how == "coalesce":
            return pl.coalesce(columns)
        members = pl.concat_list([column.fill_null("") for column in columns]).list.eval(
            pl.element()
            .filter(pl.element().str.strip_chars() != "")
            .str.strip_chars()
            .str.replace_all(_COMMA_LIST_SEPARATOR.pattern, self.separator)
        )
        return members.list.join(self.separator)


@dataclass(frozen=True)
class SequenceDelimiters:
    """Characters a vendor writes around a sequence that are not part of it, which the reader removes:
    one leading character of ``leading`` and one trailing character of ``trailing``.

    DelPi writes the cleavage context around its peptides: ``_`` before and ``.`` after an internal
    peptide, ``<`` before the protein's first peptide and ``>`` after its last, so ``_PEPTIDEK.``,
    ``<PEPTIDEK.`` and ``_PEPTIDEK>`` are all the sequence ``PEPTIDEK``.
    """

    leading: tuple[str, ...] = ()
    trailing: tuple[str, ...] = ()

    def expression(self, column: pl.Expr) -> pl.Expr:
        """The text of ``column`` without its delimiters."""
        text = column.cast(pl.Utf8)
        if self.leading:
            text = text.str.replace("^[" + "".join(re.escape(character) for character in self.leading) + "]", "")
        if self.trailing:
            text = text.str.replace("[" + "".join(re.escape(character) for character in self.trailing) + "]$", "")
        return text


# How a rule names the values of a true/false column, or of a 0/1 column it marks as true/false.
_BOOLEAN_VALUES = {"true": True, "1": True, "false": False, "0": False}


@dataclass(frozen=True)
class Marking:
    """How a vendor marks a decoy or contaminant row, as apb2's rule declares it.

    ``equals`` marks a row whose value equals it; ``prefix`` marks a row whose value, or any member
    of its ``separator``-joined list, starts with it. A null value never marks a row. When the rule
    marks a column it computes from several raw columns (FragPipe's decoy tag anywhere in
    ``Protein`` + ``Mapped Proteins``), ``combine`` is that computation and ``column`` its first
    raw column.
    """

    column: str
    equals: str | None = None
    prefix: str | None = None
    separator: str | None = None
    combine: Combine | None = None

    def boolean_expression(self, column_dtype: pl.DataType) -> pl.Expr:
        """A polars expression that is ``True`` on marked rows of ``column`` (of the combined text
        when the marking combines columns; ``column_dtype`` is then not consulted)."""
        column = pl.col(self.column)
        if self.combine is not None:
            column, column_dtype = self.combine.expression(), pl.Utf8
        if self.equals is not None:
            equals_lowercase = self.equals.strip().lower()
            if column_dtype == pl.Boolean and equals_lowercase not in _BOOLEAN_VALUES:
                raise ValueError(
                    f"marking of {self.column!r} compares a true/false column with {self.equals!r}; "
                    "only true, false, 1 and 0 name its values"
                )
            return self._equals_expression(column, column_dtype, self.equals).fill_null(False)
        if self.prefix is None:
            raise ValueError(f"marking of {self.column!r} declares neither equals nor prefix")
        text = column.cast(pl.Utf8)
        if self.separator is None:
            return text.str.starts_with(self.prefix).fill_null(False)
        return (
            text.str.split(self.separator)
            .list.eval(pl.element().str.strip_chars().str.starts_with(self.prefix))
            .list.any()
            .fill_null(False)
        )

    @staticmethod
    def _equals_expression(column: pl.Expr, column_dtype: pl.DataType, equals: str) -> pl.Expr:
        equals_lowercase = equals.strip().lower()
        if column_dtype == pl.Boolean:
            # A true/false column marked "1": DelPi's rule names its flag's values as numbers.
            return column == _BOOLEAN_VALUES[equals_lowercase]
        if column_dtype.is_numeric():
            if equals_lowercase in ("true", "false"):
                # A 0/1 column marked "true": DIA-NN writes its Decoy flag as a number in parquet.
                return column.cast(pl.Boolean) == _BOOLEAN_VALUES[equals_lowercase]
            return column == float(equals)
        return column.cast(pl.Utf8) == equals


@dataclass(frozen=True)
class ColumnCuration:
    """What a msmu reader needs to know about one vendor table, by msmu column name.

    ``identification_level`` says what a row is: a PSM (``psm``, one row per run and scan) or a
    precursor (``precursor``, one row per run, peptidoform and charge). ``identification`` maps
    msmu's column names (``peptide``, ``stripped_peptide``, ``proteins``, ``charge``, and the
    optional ``PEP``, ``rt``, ``scan_num``, ``missed_cleavages``, ``score``, ``expmass``,
    ``calcmass``; ``log10_PEP`` for a PEP the vendor writes as its log10) to raw vendor columns; a
    name the provider cannot map is absent, and the reader leaves that column out.
    ``feature_id_column`` is the raw column that identifies a feature within a run: a PSM's scan
    number (else the rule's feature key), or a precursor table's own key column when the rule
    names a plain one (DelPi's ``pmsm_index``); ``None`` when the reader derives it from the
    peptide and charge. ``q_value_candidates`` are raw columns in priority order, the first with
    any value wins; ``intensity_column`` is the raw quantity column with its missing-value
    convention, ``None`` for a table without a quantity (a PSM table); ``decoy`` and
    ``contaminant`` are how the vendor marks those rows, ``None`` when the table does not.
    ``combined`` says which identification columns the reader builds from several raw columns
    (:class:`Combine`); ``delimited`` which sequence columns the vendor writes between characters
    that are not part of the sequence (:class:`SequenceDelimiters`); ``excluded_rows`` names raw
    columns and the values whose rows are left out before anything is read (MaxQuant's
    ``Type == MULTI-SECPEP``).
    """

    software_name: str
    software_slug: str
    rule_path: str
    software_version_pattern: str
    acquisition: Acquisition | None
    identification_level: IdentificationLevel
    run_column: str
    feature_id_column: str | None
    identification: Mapping[str, str]
    q_value_candidates: tuple[str, ...]
    intensity_column: str | None
    missing_at_or_below: float | None
    missing_sentinels: tuple[float, ...]
    decoy: Marking | None
    contaminant: Marking | None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    combined: Mapping[str, Combine] = field(default_factory=dict)
    delimited: Mapping[str, SequenceDelimiters] = field(default_factory=dict)
    excluded_rows: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def raw_columns(self) -> set[str]:
        """Every raw column the reader may look at, so the table can be read without the rest: the
        run, the identification sources and the columns combined into them, the q-value candidates,
        the feature key, the quantity, the decoy and contaminant flags and the excluded rows' columns."""
        columns = {self.run_column, *self.identification.values(), *self.q_value_candidates, *self.excluded_rows}
        columns.update(column for column in (self.feature_id_column, self.intensity_column) if column is not None)
        for marking in (self.decoy, self.contaminant):
            if marking is not None:
                columns.add(marking.column)
                if marking.combine is not None:
                    columns.update(marking.combine.columns)
        for combine in self.combined.values():
            columns.update(combine.columns)
        return columns


@dataclass(frozen=True)
class QuantityCuration:
    """A wide quantity table read next to an identification table: features in rows, samples in columns.

    ``feature_key`` maps msmu's names to the raw columns that identify a row (``peptide`` for a
    peptide table, ``filename`` and ``scan_num`` for a PSM table), so the reader builds the same
    index as the identification side and the two meet; ``level`` is the modality the quantity
    belongs to. ``sample_columns`` maps each raw sample column, in table order, to the name the
    rule's capture gives it, and ``samples_are`` says whether those are runs (label-free) or
    isobaric channels (TMT); the missing-value convention is the quantity layer's. An empty
    ``feature_key`` means the quantity columns sit in the identification table itself (MaxQuant's
    ``Reporter intensity corrected N``), so its rows are the identification's rows.
    """

    software_name: str
    software_slug: str
    rule_path: str
    software_version_pattern: str
    level: QuantityLevel
    feature_key: Mapping[str, str]
    sample_columns: Mapping[str, str]
    samples_are: SampleAxis
    missing_at_or_below: float | None
    missing_sentinels: tuple[float, ...]
    provenance: Mapping[str, Any] = field(default_factory=dict)
    combined: Mapping[str, Combine] = field(default_factory=dict)

    def raw_columns(self) -> set[str]:
        """Every raw column the reader may look at: the feature key, the columns combined into it
        and the sample columns."""
        columns = {*self.feature_key.values(), *self.sample_columns}
        for combine in self.combined.values():
            columns.update(combine.columns)
        return columns


def parse_missing_values(declared: Sequence[object] | None) -> tuple[float | None, tuple[float, ...]]:
    """Split a rule's ``missing_values`` into an at-or-below threshold and exact sentinels.

    apb2 accepts exact numbers and at most one ``"<=<number>"`` threshold.
    """
    threshold: float | None = None
    sentinels: list[float] = []
    for value in declared or ():
        if isinstance(value, str) and value.strip().startswith("<="):
            threshold = float(value.strip()[2:])
        elif isinstance(value, (int, float, str)):
            sentinels.append(float(value))
        else:
            raise ValueError(f"unsupported missing_values entry {value!r}")
    return threshold, tuple(sentinels)
