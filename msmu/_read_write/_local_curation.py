"""Column curation from the rule documents msmu ships, for tables APB packages no rule for.

A document here is in apb2's rule schema, so it can be contributed upstream unchanged; until then
msmu reads it itself. What its names mean needs no catalog: apb2's schema fixes the names of the
computed columns (``ProForma_peptidoform``, ``ProForma_peptide``, ``ProForma_ion``, ``apb_Decoy``,
``apb_Contaminant``), a column's ``roles`` say whether it holds the protein accessions or the
quantity, and the columns msmu reads beyond those (``rt``, ``PEP``, ``q_value``, ``scan_num``,
``missed_cleavages``, ``score``, ``expmass``, ``calcmass``; ``log10_PEP`` for a PEP written as its
log10) are declared under msmu's own names. The first documents are Sage's: ``results.sage.tsv``, a
PSM table (one row per run and scan), and ``tmt.tsv``, its reporter-ion quantity per PSM and
channel, which apb2 cannot model yet and so sits in a document of its own. Nothing here imports APB.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any

from ..logging_utils import get_logger
from ._curation import Acquisition, ColumnCuration, QuantityCuration, software_slug
from ._rule_curation import (
    CATALOG_SET_ABUNDANCE,
    CATALOG_SET_APB,
    CATALOG_SET_CHROMATOGRAPHY,
    CATALOG_SET_CONFIDENCE,
    _Resolver,
    _RuleDeclaration,
    _intensity_column,
    compose_curation,
    compose_quantity_curation,
    declaring_table,
    flatten_level,
    level_source_prefix,
    lowest_long_level,
    ordered_levels,
    tables_of_shape,
)

RULE_DOCUMENTS_PACKAGE = "msmu._read_write._rules"

# Catalog key -> the column name apb2's schema fixes for it, so a document needs no catalog entry.
FIXED_COLUMN_NAME_BY_KEY: Mapping[str, str] = {
    "peptide": "ProForma_peptide",
    "peptidoform_ion": "ProForma_ion",
    "decoy": "apb_Decoy",
    "contaminant": "apb_Contaminant",
}

logger = get_logger(__name__)


@dataclass(frozen=True)
class LocalRule:
    """The rule documents msmu ships for one software: their paths under :data:`RULE_DOCUMENTS_PACKAGE`,
    the acquisition their tables come from, and the rows the reader leaves out (raw column -> values),
    two things apb2 keeps outside the document. apb2 allows one table per level, so a table it cannot
    model yet (Sage's ``tmt.tsv``, PSMs by isobaric channel) is a document of its own, kept apart
    from the one meant for upstream."""

    software_name: str
    documents: tuple[str, ...]
    acquisition: Acquisition | None
    exclude_rows: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


LOCAL_RULES: Mapping[str, LocalRule] = {
    "sage": LocalRule(software_name="Sage", documents=("sage/rules.json", "sage/tmt.json"), acquisition="dda"),
    # evidence.txt as msmu's MaxQuant reader reads it: APB packages a rule for the same table, but
    # without the scan, score and missed-cleavage columns msmu shows, and MaxQuant's second peptide
    # of a chimeric spectrum (MULTI-SECPEP) is left out as that reader leaves it out.
    "maxquant": LocalRule(
        software_name="MaxQuant",
        documents=("maxquant/rules.json", "maxquant/tmt.json"),
        acquisition="dda",
        exclude_rows={"Type": ("MULTI-SECPEP",)},
    ),
    # psm.tsv has no run column: the run and the scan both come from the spectrum id, which apb2
    # cannot express, so the identification document stays msmu's own; the TMT channels sit in the
    # same table (reporter labels as column names), the label-free quantity in combined_modified_peptide.tsv.
    "fragpipe": LocalRule(
        software_name="FragPipe",
        documents=("fragpipe/rules.json", "fragpipe/tmt.json", "fragpipe/lfq.json"),
        acquisition="dda",
    ),
    # Bertis's own DIA engine: a precursor table keyed by run and pmsm_index, as read_delpi indexes it.
    # Two generations of its output, told apart by the quantity column each document requires:
    # pmsm_results.tsv (ms2_quantity) and the earlier table read_delpi reads (ms2_area).
    "delpi": LocalRule(software_name="DelPi", documents=("delpi/rules.json", "delpi/v1.json"), acquisition="dia"),
}

# Documents not meant for upstream as they are. A table of PSMs by isobaric channel needs an axis
# apb2 does not have (its wide capture must be the ``sample``, and a level belongs to one table);
# FragPipe's psm.tsv has no run column, so its run comes from the spectrum id, which apb2 cannot
# express; DelPi is Bertis's own engine. Every other shipped document compiles under apb2.
MSMU_ONLY_DOCUMENTS: frozenset[str] = frozenset(
    {
        "sage/tmt.json",
        "maxquant/tmt.json",
        "fragpipe/rules.json",
        "fragpipe/tmt.json",
        "fragpipe/lfq.json",
        "delpi/rules.json",
        "delpi/v1.json",
    }
)


def shipped_software() -> list[str]:
    """The software slugs msmu ships rule documents for."""
    return sorted(LOCAL_RULES)


@lru_cache(maxsize=None)
def _local_document(document: str) -> dict[str, Any]:
    return json.loads(resources.files(RULE_DOCUMENTS_PACKAGE).joinpath(document).read_text(encoding="utf-8"))


class _DeclaredNames:
    """The names a rule msmu ships gives its columns: apb2's fixed names for the computed columns,
    ``roles`` for the accessions and the quantity, msmu's names for the rest."""

    def __init__(self, declaration: _RuleDeclaration) -> None:
        self._columns = declaration.columns_by_name
        self._layers = declaration.layers_by_name
        self.used: list[str] = []

    def name_for(self, set_name: str, key: str, slot: str) -> str | None:
        name = self._lookup(set_name, key, slot)
        if name is not None:
            self.used.append(name)
        return name

    def unit_for(self, set_name: str, key: str, slot: str) -> str | None:
        # A rule msmu ships names its retention time ``rt`` (minutes) or ``rt_seconds``.
        return None

    def _lookup(self, set_name: str, key: str, slot: str) -> str | None:
        declared = self._layers if slot == "layers" else self._columns
        if set_name == CATALOG_SET_APB and slot == "var":
            if key == "peptidoform":
                return self._column_with(lambda column: column.get("how") == "proforma_sequence")
            if key in ("fasta_accessions", "protein_assignment"):
                return self._column_with(lambda column: key in column.get("roles", []))
            name = FIXED_COLUMN_NAME_BY_KEY.get(key)
            return name if name in self._columns else None
        if set_name == CATALOG_SET_ABUNDANCE and slot == "layers" and key == "intensity":
            for name, layer in self._layers.items():
                if "abundance" in layer.get("roles", []):
                    return name
            return "intensity" if "intensity" in self._layers else None
        if set_name == CATALOG_SET_CONFIDENCE and key in ("pep", "q_value"):
            name = "PEP" if key == "pep" else "q_value"
            return name if name in declared else None
        if set_name == CATALOG_SET_CHROMATOGRAPHY and key == "retention_time":
            return "rt" if "rt" in declared else None
        return None

    def _column_with(self, predicate) -> str | None:
        for name, column in self._columns.items():
            if predicate(column):
                return name
        return None


def _long_table_documents(
    rule: LocalRule, header_set: frozenset[str], version: str | None
) -> Iterator[tuple[str, str | None, _RuleDeclaration | None, str | None]]:
    """Each document of a shipped rule, with the level and declaration of its long table and the
    reason it does not fit the header (``None`` when it does): its version pattern rejects the
    version, it declares no long table, the table lacks a column it requires (a Sage ``lfq.tsv`` is
    not a ``results.sage.tsv``; DelPi's current output has no ``ms2_area``), or the table has a
    column it forbids."""
    for document_path in rule.documents:
        document = _local_document(document_path)
        if version is not None and re.search(document["software_version_pattern"], version) is None:
            yield document_path, None, None, f"its version pattern {document['software_version_pattern']!r} rejects {version!r}"
            continue
        level = lowest_long_level(document)
        if level is None:
            yield document_path, None, None, "it declares no long table"
            continue
        table = declaring_table(document, level, shape="long")
        declaration = _RuleDeclaration.from_mapping(
            document_path, flatten_level(document, table, level), level_source_prefix(document, level)
        )
        required = (*declaration.required_sources(), *declaration.required_layer_sources())
        missing = [source for source in required if source not in header_set]
        if missing:
            yield document_path, level, declaration, f"it has no {missing}"
            continue
        forbidden = [column for column in declaration.forbidden_columns if column in header_set]
        if forbidden:
            yield document_path, level, declaration, f"it has {forbidden}"
            continue
        yield document_path, level, declaration, None


def shipped_documents_misfit(software: str, header: Sequence[str], *, version: str | None = None) -> dict[str, str]:
    """Why each rule document msmu ships for ``software`` does not fit the header, by document; empty
    when msmu ships none or one fits. The reader names these when no rule reads a table."""
    rule = LOCAL_RULES.get(software_slug(software))
    if rule is None:
        return {}
    header_set = frozenset(str(column) for column in header)
    reasons = {
        document_path: reason
        for document_path, _, _, reason in _long_table_documents(rule, header_set, version)
        if reason is not None
    }
    return reasons if len(reasons) == len(rule.documents) else {}


def local_curation(software: str, header: Sequence[str], *, version: str | None = None) -> ColumnCuration | None:
    """The curation of a table from the rule document msmu ships for ``software``, or ``None`` when
    msmu ships none for it, its version pattern rejects ``version``, or its table does not fit the
    header (a Sage ``lfq.tsv`` is not a ``results.sage.tsv``).

    The table is read at the lowest level the document declares; a ``psm`` level makes a PSM read
    (one row per run and scan). Of several documents for one software, the first that fits the
    header is read, so a document that requires its quantity column reads only the output that
    carries that column.
    """
    slug = software_slug(software)
    rule = LOCAL_RULES.get(slug)
    if rule is None:
        return None
    header_set = frozenset(str(column) for column in header)
    for document_path, level, declaration, reason in _long_table_documents(rule, header_set, version):
        if reason is not None:
            logger.warning("msmu's %s rule %s does not fit this table: %s", rule.software_name, document_path, reason)
            continue
        assert level is not None and declaration is not None

        resolver = _Resolver(
            names=_DeclaredNames(declaration), declaration=declaration, header=header_set, accepts_msmu_names=True
        )
        return compose_curation(
            software_name=rule.software_name,
            slug=slug,
            declaration=declaration,
            resolver=resolver,
            rule_level=level,
            acquisition=rule.acquisition,
            intensity=_intensity_column(resolver, fallback_to_primary_layer=False),
            provenance=_provenance(rule, document_path, declaration, level, version),
            names_used_key="declared_names",
            excluded_rows=rule.exclude_rows,
        )
    return None


def _provenance(
    rule: LocalRule, document_path: str, declaration: _RuleDeclaration, level: str, version: str | None
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "source": "msmu",
        "software": rule.software_name,
        "rule": document_path,
        "software_version_pattern": declaration.software_version_pattern,
        "level": level,
    }
    if version is not None:
        provenance["software_version"] = version
    return provenance


def local_quantity_curation(
    software: str, header: Sequence[str], *, version: str | None = None
) -> QuantityCuration | None:
    """The curation of a wide quantity table from the rule document msmu ships for ``software``
    (Sage's ``tmt.tsv``), or ``None`` when msmu ships none, its version pattern rejects
    ``version``, or no wide table of the document fits the header."""
    slug = software_slug(software)
    rule = LOCAL_RULES.get(slug)
    if rule is None:
        return None
    header_set = frozenset(str(column) for column in header)
    for document_path in rule.documents:
        document = _local_document(document_path)
        if version is not None and re.search(document["software_version_pattern"], version) is None:
            continue
        for table in tables_of_shape(document, "wide"):
            for level in ordered_levels(table):
                declaration = _RuleDeclaration.from_mapping(
                    document_path, flatten_level(document, table, level), level_source_prefix(document, level)
                )
                if any(source not in header_set for source in declaration.required_sources()):
                    continue
                try:
                    quantity = compose_quantity_curation(
                        software_name=rule.software_name,
                        slug=slug,
                        declaration=declaration,
                        names=_DeclaredNames(declaration),
                        header=header,
                        rule_level=level,
                        provenance=_provenance(rule, document_path, declaration, level, version),
                        names_used_key="declared_names",
                        fallback_to_primary_layer=False,
                    )
                except NotImplementedError:
                    continue
                if quantity is not None:
                    return quantity
    return None
