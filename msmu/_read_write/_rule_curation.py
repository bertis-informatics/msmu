"""Composing a :class:`~msmu._read_write._curation.ColumnCuration` from a rule document in apb2's schema.

A rule document says which raw vendor column is which: the ``source`` of every declared column and
layer, the run key, the quantity layers with their missing-value convention, and how the vendor
marks decoys and contaminants. What a declared name *means* is a second lookup, the *names*:
apb-catalog's entries for a rule apb2 packages (:mod:`._apb_curation`), the names the document
itself fixes for a rule msmu ships (:mod:`._local_curation`). This module holds what the two
providers share, in three hops:

    meaning (catalog set:key) -> the rule's declared name -> the raw column of the vendor table

Nothing here imports APB.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..logging_utils import get_logger
from ._curation import (
    LOG10_PEP,
    RT_SECONDS,
    Acquisition,
    ColumnCuration,
    Combine,
    IdentificationLevel,
    Marking,
    QuantityCuration,
    SequenceDelimiters,
    parse_missing_values,
)

logger = get_logger(__name__)

CATALOG_SET_APB = "apb_alpha"
CATALOG_SET_ABUNDANCE = "abundance_alpha"
CATALOG_SET_CONFIDENCE = "confidence_alpha"
CATALOG_SET_ENTRAPMENT = "proteobench_entrapment_alpha"
CATALOG_SET_CHROMATOGRAPHY = "chromatography_alpha"

# The quantity to read, most raw first: the unnormalised MS2 quantity, a quantity whose
# normalisation the catalog does not state (apb2 reads it as the vendor wrote it), an MS1
# quantity; and a run-setting-normalised value last. Spectronaut, FragPipe and AlphaDIA report
# only the last kind.
INTENSITY_KEY_PRIORITY: tuple[str, ...] = (
    "intensity",
    "intensity_norm_unknown",
    "intensity_ms1",
    "intensity_norm_settings",
)

SEQUENCE_COMPUTATIONS: frozenset[str] = frozenset({"proforma_sequence", "stripped_sequence"})
# apb2 computations the reader executes itself, on the raw columns they name.
COMBINING_COMPUTATIONS: Mapping[str, str] = {"coalesce": "coalesce", "join_nonempty": "join"}

# apb2's quantification levels, lowest first. A reader takes the lowest level a long table declares.
LEVEL_ORDER: tuple[str, ...] = ("psm", "peptidoform_ion", "peptidoform", "peptide", "protein", "gene")

# msmu columns the catalog has no term for; a rule msmu ships declares them under msmu's own names.
MSMU_NAMED_COLUMNS: tuple[str, ...] = ("scan_num", "missed_cleavages", "score", "expmass", "calcmass")


def msmu_level(rule_level: str) -> IdentificationLevel:
    """msmu's identification level of an apb2 level: ``psm`` rows are run x scan, every other long
    level is run x precursor."""
    return "psm" if rule_level == "psm" else "precursor"


# --- Reading a rule document ------------------------------------------------------------------------


def tables_of_shape(document: Mapping[str, Any], shape: str) -> list[Mapping[str, Any]]:
    """The document's tables of ``shape`` (``long`` or ``wide``), in document order."""
    return [table for table in document.get("tables", []) if table.get("input", {}).get("shape", "long") == shape]


def declaring_table(document: Mapping[str, Any], level: str, *, shape: str | None = None) -> Mapping[str, Any] | None:
    """The document's first table (of ``shape``, when given) that declares ``level``."""
    tables = document.get("tables", []) if shape is None else tables_of_shape(document, shape)
    for table in tables:
        if level in table.get("levels", {}):
            return table
    return None


def ordered_levels(table: Mapping[str, Any]) -> list[str]:
    """The levels one table declares, lowest first by :data:`LEVEL_ORDER`."""
    declared = table.get("levels", {})
    return [level for level in LEVEL_ORDER if level in declared]


def table_signature(document: Mapping[str, Any], level: str) -> Mapping[str, Any] | None:
    """The ``input.without_parameter_file`` signature of the table that declares ``level``."""
    table = declaring_table(document, level)
    if table is None:
        return None
    return table.get("input", {}).get("without_parameter_file")


def level_source_prefix(document: Mapping[str, Any], level: str) -> str | None:
    """The ``source_prefix`` a multi-table document puts before a level's sources (MaxQuant's
    ``evidence.``), which the flattened declaration keeps in the sources but does not state."""
    table = declaring_table(document, level)
    if table is None:
        return None
    return table.get("levels", {}).get(level, {}).get("source_prefix")


def lowest_level(document: Mapping[str, Any], *, shape: str | None = None) -> str | None:
    """The lowest level the document's tables declare, by :data:`LEVEL_ORDER`; only the tables of
    ``shape`` when one is given."""
    declared = {
        level
        for table in document.get("tables", [])
        if shape is None or table.get("input", {}).get("shape", "long") == shape
        for level in table.get("levels", {})
    }
    for level in LEVEL_ORDER:
        if level in declared:
            return level
    return None


def lowest_long_level(document: Mapping[str, Any]) -> str | None:
    """The lowest level any long table of the document declares."""
    return lowest_level(document, shape="long")


def flatten_level(document: Mapping[str, Any], table: Mapping[str, Any], level: str) -> dict[str, Any]:
    """One level of one table of a rule document, in the flattened shape apb2's
    ``packaged_rule_declarations`` returns: the table's ``base`` merged under the level's block,
    the column defaults applied."""
    base = table.get("base", {})
    defaults = base.get("defaults", {})
    level_block = table["levels"][level]
    columns: dict[str, list[dict[str, Any]]] = {}
    for slot in ("obs", "var"):
        declared = list(base.get("columns", {}).get(slot, [])) + list(level_block.get("columns", {}).get(slot, []))
        columns[slot] = [{**defaults.get(slot, {}), **column} for column in declared]
    return {
        "software_version_pattern": document["software_version_pattern"],
        "shape": table.get("input", {}).get("shape", "long"),
        "axis": {**base.get("axis", {}), **level_block.get("axis", {})},
        "measurements": {**base.get("measurements", {}), **level_block.get("measurements", {})},
        "columns": columns,
        "forbidden_columns": list(table.get("input", {}).get("without_parameter_file", {}).get("forbidden_columns", [])),
        "source_prefix": level_block.get("source_prefix"),
    }


def _plain_source(declared: Mapping[str, Any], source_prefix: str | None) -> str | None:
    source = declared.get("source")
    if not isinstance(source, str):
        return None
    if source_prefix and source.startswith(source_prefix):
        return source[len(source_prefix) :]
    return source


@dataclass(frozen=True)
class _RuleDeclaration:
    """One flattened rule level as ``packaged_rule_declarations`` returns it, indexed by name."""

    rule_path: str
    software_version_pattern: str
    shape: str
    columns_by_name: Mapping[str, Mapping[str, Any]]
    layers_by_name: Mapping[str, Mapping[str, Any]]
    obs_keys: tuple[str, ...]
    var_keys: tuple[str, ...]
    primary_layer: str | None
    forbidden_columns: tuple[str, ...]
    source_prefix: str | None
    # A name declared more than once, each for a software version (MaxQuant's ``Reverse`` became
    # ``Decoy`` in 2.8); ``column_for`` and ``layer_for`` pick the declaration whose source the table has.
    column_variants: Mapping[str, tuple[Mapping[str, Any], ...]] = field(default_factory=dict)
    layer_variants: Mapping[str, tuple[Mapping[str, Any], ...]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, rule_path: str, text: str, source_prefix: str | None = None) -> _RuleDeclaration:
        return cls.from_mapping(rule_path, json.loads(text), source_prefix)

    @classmethod
    def from_mapping(
        cls, rule_path: str, declaration: Mapping[str, Any], source_prefix: str | None = None
    ) -> _RuleDeclaration:
        columns = declaration.get("columns", {})
        column_variants: dict[str, list[Mapping[str, Any]]] = {}
        for slot in ("obs", "var"):
            for column in columns.get(slot, []):
                if "name" in column:
                    column_variants.setdefault(column["name"], []).append(column)
        columns_by_name = {name: variants[0] for name, variants in column_variants.items()}
        measurements = declaration.get("measurements", {})
        layer_variants: dict[str, list[Mapping[str, Any]]] = {}
        for layer in measurements.get("layers", []):
            layer_variants.setdefault(layer["name"], []).append(layer)
        layers_by_name = {name: variants[0] for name, variants in layer_variants.items()}
        axis = declaration.get("axis", {})
        return cls(
            rule_path=rule_path,
            software_version_pattern=declaration["software_version_pattern"],
            shape=declaration.get("shape", "long"),
            columns_by_name=columns_by_name,
            layers_by_name=layers_by_name,
            obs_keys=tuple(axis.get("obs_keys", [])),
            var_keys=tuple(axis.get("var_keys", [])),
            primary_layer=measurements.get("primary_layer"),
            forbidden_columns=tuple(declaration.get("forbidden_columns", [])),
            source_prefix=declaration.get("source_prefix") or source_prefix,
            column_variants={name: tuple(variants) for name, variants in column_variants.items() if len(variants) > 1},
            layer_variants={name: tuple(variants) for name, variants in layer_variants.items() if len(variants) > 1},
        )

    def column_for(self, canonical_name: str, header: frozenset[str]) -> Mapping[str, Any] | None:
        """The declaration of a name; of several (one per software version), the one whose raw
        source the table has, else the first."""
        variants = self.column_variants.get(canonical_name)
        if variants:
            for variant in variants:
                source = _plain_source(variant, self.source_prefix)
                if source is not None and source in header:
                    return variant
        return self.columns_by_name.get(canonical_name)

    def layer_for(self, canonical_name: str, header: frozenset[str]) -> Mapping[str, Any] | None:
        """The declaration of a layer; of several (one per software version), the one whose raw
        source the table has, else the first."""
        variants = self.layer_variants.get(canonical_name)
        if variants:
            for variant in variants:
                source = _plain_source(variant, self.source_prefix)
                if source is not None and source in header:
                    return variant
        return self.layers_by_name.get(canonical_name)

    def required_sources(self) -> list[str]:
        """The raw columns the table must have: every required column declared once; a column
        declared per version counts as a requirement only when none of its variants is required-free
        -- the header decides among them, so none of them can be demanded by name."""
        return [
            source
            for name, column in self.columns_by_name.items()
            if name not in self.column_variants
            and column.get("required")
            and (source := _plain_source(column, self.source_prefix)) is not None
        ]

    def required_layer_sources(self) -> list[str]:
        """The raw columns the table must have for its layers: every required layer declared once.
        A document that requires its quantity layer fits only the tables that carry that column,
        which tells two generations of one engine's output apart (DelPi's ``ms2_quantity`` and
        ``ms2_area``)."""
        return [
            source
            for name, layer in self.layers_by_name.items()
            if name not in self.layer_variants
            and layer.get("required")
            and (source := _plain_source(layer, self.source_prefix)) is not None
        ]

    def raw_source(self, canonical_name: str, header: frozenset[str], depth: int = 0) -> str | None:
        """The raw column behind a declared name, through computed columns' inputs."""
        if depth > 8:
            return None
        layer = self.layer_for(canonical_name, header)
        if layer is not None:
            return _plain_source(layer, self.source_prefix)
        column = self.column_for(canonical_name, header)
        if column is None:
            return None
        plain = _plain_source(column, self.source_prefix)
        if plain is not None:
            return plain
        computation = column.get("how")
        inputs: list[str] = list(column.get("inputs", []))
        if computation in SEQUENCE_COMPUTATIONS and inputs:
            return self.raw_source(inputs[0], header, depth + 1)
        if computation in ("coalesce", "join_nonempty"):
            for input_name in inputs:
                candidate = self.raw_source(input_name, header, depth + 1)
                if candidate is not None and candidate in header:
                    return candidate
            return self.raw_source(inputs[0], header, depth + 1) if inputs else None
        return None

    def is_plain_column(self, canonical_name: str) -> bool:
        """Whether a declared name is a raw column (a ``source``), not a computation."""
        column = self.columns_by_name.get(canonical_name)
        return column is not None and _plain_source(column, self.source_prefix) is not None

    def combine_for(self, canonical_name: str, header: frozenset[str], depth: int = 0) -> Combine | None:
        """The :class:`Combine` the reader must execute for a declared name: the ``coalesce`` or
        ``join_nonempty`` computation behind it (through a sequence computation's input), when more
        than one of its inputs is in the header."""
        if depth > 8:
            return None
        column = self.columns_by_name.get(canonical_name)
        if column is None:
            return None
        computation = column.get("how")
        inputs: list[str] = list(column.get("inputs", []))
        if computation in SEQUENCE_COMPUTATIONS and inputs:
            return self.combine_for(inputs[0], header, depth + 1)
        if computation not in COMBINING_COMPUTATIONS:
            return None
        columns = tuple(
            raw
            for raw in (self.raw_source(input_name, header, depth + 1) for input_name in inputs)
            if raw is not None and raw in header
        )
        if len(columns) < 2:
            return None
        return Combine(
            how=COMBINING_COMPUTATIONS[computation],  # type: ignore[arg-type]
            columns=columns,
            separator=str(column.get("separator", ";")),
        )

    def delimiters_for(self, canonical_name: str, depth: int = 0) -> SequenceDelimiters | None:
        """The :class:`SequenceDelimiters` the raw column behind a declared name is written between
        (through a sequence computation's input), from the column's ``sequence_delimiters``: a
        declaration of msmu's, for a document msmu ships."""
        if depth > 8:
            return None
        column = self.columns_by_name.get(canonical_name)
        if column is None:
            return None
        computation = column.get("how")
        inputs: list[str] = list(column.get("inputs", []))
        if computation in SEQUENCE_COMPUTATIONS and inputs:
            return self.delimiters_for(inputs[0], depth + 1)
        declared = column.get("sequence_delimiters")
        if not isinstance(declared, Mapping):
            return None
        return SequenceDelimiters(
            leading=tuple(str(character) for character in declared.get("leading", [])),
            trailing=tuple(str(character) for character in declared.get("trailing", [])),
        )

    def charge_source_of_ion(self, ion_name: str, peptidoform_name: str | None, header: frozenset[str]) -> str | None:
        """The charge input of a ``proforma_ion`` computation.

        apb2 requires the charge input to be an integer column, so that is the first test; failing
        a declared type, the input that is neither the peptidoform nor a sequence computation is the
        charge. i2MassChroQ's peptidoform is a raw column, not a computation, so the type test is
        what tells its two inputs apart.
        """
        ion = self.columns_by_name.get(ion_name)
        if ion is None or ion.get("how") != "proforma_ion":
            return None
        candidates = [
            input_name
            for input_name in ion.get("inputs", [])
            if input_name != peptidoform_name
            and self.columns_by_name.get(input_name, {}).get("how") not in SEQUENCE_COMPUTATIONS
        ]
        integer_candidates = [
            input_name for input_name in candidates if self.columns_by_name.get(input_name, {}).get("type") == "integer"
        ]
        chosen = (integer_candidates or candidates or [None])[0]
        return self.raw_source(chosen, header) if chosen is not None else None

    def marking(self, canonical_name: str, header: frozenset[str]) -> Marking | None:
        """The decoy or contaminant marking a flag column declares, ``None`` for ``unmarked``."""
        column = self.columns_by_name.get(canonical_name)
        if column is None or column.get("how") not in ("decoy", "contaminant"):
            return None
        inputs = list(column.get("inputs", []))
        if not inputs:
            return None
        raw = self.raw_source(inputs[0], header)
        if raw is None or raw not in header:
            return None
        return Marking(
            column=raw,
            equals=column.get("equals"),
            prefix=column.get("prefix"),
            separator=column.get("separator"),
            combine=self.combine_for(inputs[0], header),
        )


# --- Meaning -> declared name -> raw column -----------------------------------------------------------


class Names(Protocol):
    """Which declared name of the rule carries a catalog meaning, in a slot (``var`` or ``layers``)."""

    used: list[str]

    def name_for(self, set_name: str, key: str, slot: str) -> str | None: ...

    def unit_for(self, set_name: str, key: str, slot: str) -> str | None:
        """The catalog's ``unit`` qualifier of the entry :meth:`name_for` resolves to (``second``,
        ``minute``, ``irt``, ``unknown``), or ``None`` where the names say nothing of a unit."""
        ...


@dataclass(frozen=True)
class _Resolver:
    """Meaning -> declared name -> raw column, for one table: the names, the rule, the header.

    ``accepts_msmu_names`` is set for a rule msmu ships, whose document may declare a column or
    layer under msmu's own name (:data:`MSMU_NAMED_COLUMNS`, ``charge``, :data:`LOG10_PEP`); a
    packaged APB rule's names mean nothing to msmu by themselves.
    """

    names: Names
    declaration: _RuleDeclaration
    header: frozenset[str]
    accepts_msmu_names: bool = False

    def raw_for(self, set_name: str, key: str, slot: str) -> str | None:
        """The raw column that carries ``set_name:key`` in ``slot``, when the table has it."""
        canonical = self.names.name_for(set_name, key, slot)
        if canonical is None:
            return None
        raw = self.declaration.raw_source(canonical, self.header)
        return raw if raw is not None and raw in self.header else None

    def plain_raw_for(self, set_name: str, key: str, slot: str) -> str | None:
        """Like :meth:`raw_for`, but only when the canonical column *is* a raw column, not a value
        apb2 computes from one. A stripped sequence apb2 computes from the modified sequence has no
        raw column of its own; the reader computes it too."""
        canonical = self.names.name_for(set_name, key, slot)
        if canonical is None:
            return None
        declared = self.declaration.columns_by_name.get(canonical, {})
        if declared.get("how") is not None:
            return None
        raw = self.declaration.raw_source(canonical, self.header)
        return raw if raw is not None and raw in self.header else None

    def first_raw_for(self, *lookups: tuple[str, str, str]) -> str | None:
        """The first of several ``(set, key, slot)`` lookups the table satisfies."""
        for set_name, key, slot in lookups:
            raw = self.raw_for(set_name, key, slot)
            if raw is not None:
                return raw
        return None

    def msmu_named_raw(self, msmu_name: str) -> str | None:
        """The raw column of a column or layer declared under msmu's own name, when accepted."""
        if not self.accepts_msmu_names:
            return None
        raw = self.declaration.raw_source(msmu_name, self.header)
        return raw if raw is not None and raw in self.header else None

    def combine_for(self, *lookups: tuple[str, str, str]) -> Combine | None:
        """The :class:`Combine` behind the first of several lookups the table satisfies."""
        for set_name, key, slot in lookups:
            canonical = self.names.name_for(set_name, key, slot)
            if canonical is None or self.raw_for(set_name, key, slot) is None:
                continue
            return self.declaration.combine_for(canonical, self.header)
        return None

    def delimiters_for(self, set_name: str, key: str, slot: str) -> SequenceDelimiters | None:
        """The :class:`SequenceDelimiters` of the column a lookup resolves to, when the table has it."""
        canonical = self.names.name_for(set_name, key, slot)
        if canonical is None or self.raw_for(set_name, key, slot) is None:
            return None
        return self.declaration.delimiters_for(canonical)


def _identification_columns(
    resolver: _Resolver,
) -> tuple[dict[str, str], dict[str, Combine], dict[str, SequenceDelimiters]]:
    """msmu identification column -> raw column, for every one the names and the table provide; the
    columns the reader builds from several raw columns; the sequence columns it strips of the
    vendor's delimiters."""
    identification: dict[str, str] = {}
    combined: dict[str, Combine] = {}
    delimited: dict[str, SequenceDelimiters] = {}
    peptide = resolver.raw_for(CATALOG_SET_APB, "peptidoform", "var")
    if peptide is not None:
        identification["peptide"] = peptide
        peptide_combine = resolver.combine_for((CATALOG_SET_APB, "peptidoform", "var"))
        if peptide_combine is not None:
            combined["peptide"] = peptide_combine
        peptide_delimiters = resolver.delimiters_for(CATALOG_SET_APB, "peptidoform", "var")
        if peptide_delimiters is not None:
            delimited["peptide"] = peptide_delimiters
    stripped_peptide = resolver.plain_raw_for(CATALOG_SET_APB, "peptide", "var")
    if stripped_peptide is not None:
        identification["stripped_peptide"] = stripped_peptide
        stripped_delimiters = resolver.delimiters_for(CATALOG_SET_APB, "peptide", "var")
        if stripped_delimiters is not None:
            delimited["stripped_peptide"] = stripped_delimiters
    ion_name = resolver.names.name_for(CATALOG_SET_APB, "peptidoform_ion", "var")
    peptidoform_name = resolver.names.name_for(CATALOG_SET_APB, "peptidoform", "var")
    charge = (
        resolver.declaration.charge_source_of_ion(ion_name, peptidoform_name, resolver.header) if ion_name else None
    )
    if charge is None or charge not in resolver.header:
        # A PSM table declares no ion, so its charge is a plain column.
        charge = resolver.msmu_named_raw("charge")
    if charge is not None:
        identification["charge"] = charge
    protein_lookups = ((CATALOG_SET_APB, "fasta_accessions", "var"), (CATALOG_SET_APB, "protein_assignment", "var"))
    proteins = resolver.first_raw_for(*protein_lookups)
    proteins_combine = resolver.combine_for(*protein_lookups) if proteins is not None else None
    if proteins is not None:
        identification["proteins"] = proteins
        if proteins_combine is not None:
            combined["proteins"] = proteins_combine
    # The engine's own protein group (``protein_assignment``) is carried when it is a column of its
    # own next to the accessions: another raw column (DIA-NN's ``Protein.Group`` beside
    # ``Protein.Ids``, MaxQuant's razor protein beside ``Proteins``), or one column of the list the
    # accessions are joined from (FragPipe's ``Protein`` in ``Protein`` + ``Mapped Proteins``). The
    # accessions' own raw column, or a coalesce that falls back to it, is the accessions again.
    engine_group_lookup = (CATALOG_SET_APB, "protein_assignment", "var")
    engine_protein_group = resolver.raw_for(*engine_group_lookup)
    accessions_are_joined = proteins_combine is not None and proteins_combine.how == "join"
    if engine_protein_group is not None and (engine_protein_group != proteins or accessions_are_joined):
        identification["engine_protein_group"] = engine_protein_group
        engine_group_combine = resolver.combine_for(engine_group_lookup)
        if engine_group_combine is not None:
            combined["engine_protein_group"] = engine_group_combine
    posterior_error = resolver.first_raw_for(
        (CATALOG_SET_CONFIDENCE, "pep", "layers"), (CATALOG_SET_CONFIDENCE, "pep", "var")
    )
    if posterior_error is not None:
        identification["PEP"] = posterior_error
    else:
        log10_pep = resolver.msmu_named_raw(LOG10_PEP)
        if log10_pep is not None:
            identification[LOG10_PEP] = log10_pep
    retention_time, retention_unit = _retention_time(resolver)
    if retention_time is not None:
        # msmu's ``rt`` is in minutes; a retention time the catalog records in seconds (AlphaDIA's
        # ``precursor.rt.observed``) goes to the seconds key, which the reader divides by 60.
        if retention_unit == "second":
            identification[RT_SECONDS] = retention_time
        else:
            if retention_unit not in (None, "minute"):
                logger.warning(
                    "%s: the catalog gives the retention time %r the unit %r; rt is read as written, not as minutes",
                    resolver.declaration.rule_path,
                    retention_time,
                    retention_unit,
                )
            identification["rt"] = retention_time
    else:
        retention_seconds = resolver.msmu_named_raw(RT_SECONDS)
        if retention_seconds is not None:
            identification[RT_SECONDS] = retention_seconds
    for msmu_name in MSMU_NAMED_COLUMNS:
        raw = resolver.msmu_named_raw(msmu_name)
        if raw is not None:
            identification[msmu_name] = raw
    return identification, combined, delimited


def _retention_time(resolver: _Resolver) -> tuple[str | None, str | None]:
    """The raw retention-time column, as a run layer or a feature column, and its catalog unit."""
    for slot in ("layers", "var"):
        raw = resolver.raw_for(CATALOG_SET_CHROMATOGRAPHY, "retention_time", slot)
        if raw is not None:
            return raw, resolver.names.unit_for(CATALOG_SET_CHROMATOGRAPHY, "retention_time", slot)
    return None, None


def _q_value_candidates(resolver: _Resolver) -> tuple[str, ...]:
    """Raw q-value columns in priority order: the identification q-value as a feature column (an
    experiment-wide q-value, DIA-NN's ``Global.Q.Value``), then the library q-value, then the
    identification q-value as a layer (run-specific). The reader takes the first that holds any value.

    The experiment-wide q-value comes before the library's: DIA-NN recommends filtering on
    ``Global.Q.Value`` since 2.5.0 (its library q-value, ``Lib.Q.Value``, is no longer among the
    recommended filters), and a report is often already cut at ``Lib.Q.Value <= 0.01``."""
    candidates: list[str] = []
    for candidate in (
        resolver.first_raw_for((CATALOG_SET_ENTRAPMENT, "q_value", "var"), (CATALOG_SET_CONFIDENCE, "q_value", "var")),
        resolver.first_raw_for(
            (CATALOG_SET_ENTRAPMENT, "library_q_value", "var"), (CATALOG_SET_CONFIDENCE, "library_q_value", "var")
        ),
        resolver.raw_for(CATALOG_SET_CONFIDENCE, "q_value", "layers"),
    ):
        if candidate is not None and candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)


def _quantity_layer_name(
    declaration: _RuleDeclaration, names: Names, header: frozenset[str], *, fallback_to_primary_layer: bool
) -> str | None:
    """The declared layer that holds the quantity: by :data:`INTENSITY_KEY_PRIORITY` through the
    names, else the layer whose ``roles`` say ``abundance``, else (when asked) the rule's primary
    layer. A long table's layer must name a column of the header; a wide table's layer names a
    pattern, which :func:`compose_quantity_curation` matches against the header."""
    for intensity_key in INTENSITY_KEY_PRIORITY:
        canonical = names.name_for(CATALOG_SET_ABUNDANCE, intensity_key, "layers")
        if canonical is None:
            continue
        if declaration.shape != "long":
            return canonical
        raw = declaration.raw_source(canonical, header)
        if raw is not None and raw in header:
            return canonical
    for name, layer in declaration.layers_by_name.items():
        if "abundance" in layer.get("roles", []):
            return name
    return declaration.primary_layer if fallback_to_primary_layer else None


def _intensity_column(
    resolver: _Resolver, *, fallback_to_primary_layer: bool
) -> tuple[str | None, float | None, tuple[float, ...]]:
    """The raw quantity column of a long table with the missing-value convention its layer
    declares; ``None`` when the table holds no quantity, as a PSM table does. A table that lacks
    the column the rule's quantity layer names is read without a quantity, with a warning: the
    rule was written for another output of the engine."""
    declaration = resolver.declaration
    layer_name = _quantity_layer_name(
        declaration, resolver.names, resolver.header, fallback_to_primary_layer=fallback_to_primary_layer
    )
    intensity_column = declaration.raw_source(layer_name, resolver.header) if layer_name else None
    if intensity_column is None:
        return None, None, ()
    if intensity_column not in resolver.header:
        logger.warning(
            "%s reads the quantity from %r, which this table has no column of; the read carries no quantity",
            declaration.rule_path,
            intensity_column,
        )
        return None, None, ()
    layer_declaration = declaration.layer_for(layer_name or "", resolver.header) or {}
    missing_at_or_below, missing_sentinels = parse_missing_values(layer_declaration.get("missing_values"))
    return intensity_column, missing_at_or_below, missing_sentinels


def compose_curation(
    *,
    software_name: str,
    slug: str,
    declaration: _RuleDeclaration,
    resolver: _Resolver,
    rule_level: str,
    acquisition: Acquisition | None,
    intensity: tuple[str | None, float | None, tuple[float, ...]],
    provenance: Mapping[str, Any],
    names_used_key: str,
    excluded_rows: Mapping[str, tuple[str, ...]] | None = None,
) -> ColumnCuration:
    """The curation of one table from its resolved names.

    A PSM table is identified within a run by its scan number when the rule declares one, else by
    the rule's feature key; a precursor table by its feature key when the rule names a plain
    column for it, else by peptide and charge, which the reader derives. The names the resolver
    used (catalog entry ids, or a shipped document's declared names) are recorded in the
    provenance under ``names_used_key``.
    """
    header = resolver.header
    identification, combined, delimited = _identification_columns(resolver)
    level = msmu_level(rule_level)
    feature_id_column: str | None = None
    if level == "psm":
        feature_id_column = identification.get("scan_num")
        if feature_id_column is None and declaration.var_keys:
            feature_id_column = declaration.raw_source(declaration.var_keys[0], header)
        if feature_id_column is None or feature_id_column not in header:
            raise ValueError(f"{declaration.rule_path}: a PSM table needs a scan number or feature key column")
    elif declaration.var_keys and declaration.is_plain_column(declaration.var_keys[0]):
        raw_key = declaration.raw_source(declaration.var_keys[0], header)
        feature_id_column = raw_key if raw_key is not None and raw_key in header else None
    intensity_column, missing_at_or_below, missing_sentinels = intensity
    return ColumnCuration(
        software_name=software_name,
        software_slug=slug,
        rule_path=declaration.rule_path,
        software_version_pattern=declaration.software_version_pattern,
        acquisition=acquisition,
        identification_level=level,
        run_column=declaration.raw_source(declaration.obs_keys[0], header) or declaration.obs_keys[0],
        feature_id_column=feature_id_column,
        identification=identification,
        q_value_candidates=_q_value_candidates(resolver),
        intensity_column=intensity_column,
        missing_at_or_below=missing_at_or_below,
        missing_sentinels=missing_sentinels,
        decoy=declaration.marking("apb_Decoy", header),
        contaminant=declaration.marking("apb_Contaminant", header),
        provenance={**provenance, names_used_key: list(dict.fromkeys(resolver.names.used))},
        combined=combined,
        delimited=delimited,
        excluded_rows=dict(excluded_rows or {}),
    )


# --- A wide quantity table next to the identification -----------------------------------------------

_TEMPLATE_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _sample_pattern(source: str, obs_key: str | None) -> str:
    """A wide layer's ``source`` as a regular expression: a template's ``{sample}`` placeholder
    becomes a named group over the whole column name; a source already written as a regular
    expression is used as it is."""
    if _TEMPLATE_PLACEHOLDER.search(source) is None:
        return source
    pieces: list[str] = []
    position = 0
    for match in _TEMPLATE_PLACEHOLDER.finditer(source):
        pieces.append(re.escape(source[position : match.start()]))
        pieces.append(f"(?P<{match.group(1)}>.+)")
        position = match.end()
    pieces.append(re.escape(source[position:]))
    return "^" + "".join(pieces) + "$"


def compose_quantity_curation(
    *,
    software_name: str,
    slug: str,
    declaration: _RuleDeclaration,
    names: Names,
    header: Sequence[str],
    rule_level: str,
    provenance: Mapping[str, Any],
    names_used_key: str,
    fallback_to_primary_layer: bool,
) -> QuantityCuration | None:
    """The curation of a wide quantity table (features in rows, samples in columns), or ``None``
    when no column of the header is a sample column of its quantity layer.

    In a wide rule the quantity layer's ``source`` is a pattern over the header, written either as
    a template (``Intensity {sample}``, as MaxQuant's and FragPipe's rules do) or as a regular
    expression with a named group (``^(?P<sample>.+)\\.mzML$``, as Sage's does); the columns it
    matches are the samples, named by the capture the rule's observation key names (``sample``
    for runs, ``channel`` for isobaric channels). The table's feature keys name the row: the
    peptidoform (read as msmu's ``peptide``) or, for a PSM table, ``filename`` and ``scan_num``.
    A channel table that declares no feature key is the identification table itself (MaxQuant's
    reporter columns), whose rows are the identification's. A table keyed by the precursor ion is
    refused for now: its quantity would belong to a precursor modality.
    """
    header_set = frozenset(str(column) for column in header)
    layer_name = _quantity_layer_name(declaration, names, header_set, fallback_to_primary_layer=fallback_to_primary_layer)
    if layer_name is None:
        return None
    layer = declaration.layers_by_name.get(layer_name, {})
    pattern = layer.get("source")
    if not isinstance(pattern, str):
        return None
    obs_key = declaration.obs_keys[0] if declaration.obs_keys else None
    compiled = re.compile(_sample_pattern(pattern, obs_key))
    # A column that another wide layer's pattern also names belongs to that layer when its pattern is
    # the more specific one ("{sample} MaxLFQ Intensity" over "{sample} Intensity").
    other_patterns = [
        re.compile(_sample_pattern(other["source"], obs_key))
        for name, other in declaration.layers_by_name.items()
        if name != layer_name and isinstance(other.get("source"), str) and len(other["source"]) > len(pattern)
    ]
    sample_columns: dict[str, str] = {}
    for column in header:
        match = compiled.search(str(column))
        if match is None or any(other.search(str(column)) for other in other_patterns):
            continue
        captured = match.groupdict().get(obs_key) if obs_key else None
        sample_columns[str(column)] = captured if captured is not None else str(column)
    if not sample_columns:
        return None

    peptidoform_name = names.name_for(CATALOG_SET_APB, "peptidoform", "var")
    ion_name = names.name_for(CATALOG_SET_APB, "peptidoform_ion", "var")
    samples_are = "channel" if obs_key == "channel" else "run"
    feature_key: dict[str, str] = {}
    combined: dict[str, Combine] = {}
    for key in declaration.var_keys:
        if key == ion_name:
            raise NotImplementedError(
                f"{declaration.rule_path}: a quantity table keyed by the precursor ion (level {rule_level!r}) "
                "is not supported yet; it would belong to a precursor modality"
            )
        if key == peptidoform_name:
            msmu_name = "peptide"
        elif key in ("filename", "scan_num"):
            msmu_name = key
        else:
            raise ValueError(f"{declaration.rule_path}: unsupported feature key {key!r} of a quantity table")
        raw = declaration.raw_source(key, header_set)
        if raw is None or raw not in header_set:
            raise ValueError(f"{declaration.rule_path}: feature key {key!r} names no column of the quantity table")
        feature_key[msmu_name] = raw
        key_combine = declaration.combine_for(key, header_set)
        if key_combine is not None:
            combined[msmu_name] = key_combine
    if "scan_num" in feature_key and "filename" not in feature_key:
        raise ValueError(f"{declaration.rule_path}: a PSM quantity table needs filename and scan_num as its keys")
    if not feature_key and samples_are != "channel":
        raise ValueError(f"{declaration.rule_path}: a quantity table of runs declares no feature key")

    missing_at_or_below, missing_sentinels = parse_missing_values(layer.get("missing_values"))
    return QuantityCuration(
        software_name=software_name,
        software_slug=slug,
        rule_path=declaration.rule_path,
        software_version_pattern=declaration.software_version_pattern,
        level="peptide" if feature_key and "scan_num" not in feature_key else "psm",
        feature_key=feature_key,
        sample_columns=sample_columns,
        samples_are=samples_are,
        missing_at_or_below=missing_at_or_below,
        missing_sentinels=missing_sentinels,
        provenance={**provenance, names_used_key: list(dict.fromkeys(names.used))},
        combined=combined,
    )
