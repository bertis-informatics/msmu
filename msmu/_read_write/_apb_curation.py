"""Column curation for msmu's readers, taken from APB's reviewed data.

APB (anndata-omics-bridge) publishes two kinds of curation as data. apb2's rule documents say which
raw vendor column is which: the ``source`` of every canonical column, the run key, the quantity
layers with their missing-value convention, and how a vendor marks decoys and contaminants.
apb-catalog's entries say what each canonical name means: a ``q_value`` of the identification
stage, an unnormalised ``intensity``, the ProForma peptidoform. This module composes the two into
the :class:`~msmu._read_write._curation.ColumnCuration` a msmu reader needs, with the composer in
:mod:`._rule_curation`:

    meaning (catalog set:key) -> APB's canonical name -> the raw column of the vendor table

Only APB's name lookups are used: ``apb2.api.get_rules``, ``apb2.api.packaged_rule_declarations``
and ``apb_catalog.api.catalog_table``. apb2's parser, which pivots a vendor table into an
ion-by-run matrix, is never called; msmu keeps its own long ``psm`` layout and reads the file
itself. The APB packages are imported on use only.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib import metadata, resources
from typing import Any

import polars as pl

from ._curation import Acquisition, ColumnCuration, QuantityCuration, software_slug
from ._rule_curation import (
    CATALOG_SET_CHROMATOGRAPHY,
    _Resolver,
    _RuleDeclaration,
    _intensity_column,
    compose_curation,
    compose_quantity_curation,
    level_source_prefix,
    lowest_level,
    lowest_long_level,
    ordered_levels,
    table_signature,
    tables_of_shape,
)

# Every packaged rule is assigned to one or both of these in apb2's catalog.json.
RULE_CATEGORIES: tuple[str, ...] = ("DDA", "DIA")


# --- APB lookups: the only calls into the packages, cached and imported on first use ------------


def _load_apb_modules() -> tuple[Any, Any]:
    # apb-catalog imports apb2, pydantic and cyclopts (measured 0.95 s cold on 0.1.6; 2.9 s on
    # 0.1.5, which also loaded DuckDB), so the import happens here, on first use, never at
    # ``import msmu``.
    import apb2.api as apb2_api
    import apb_catalog.api as apb_catalog_api

    return apb2_api, apb_catalog_api


@lru_cache(maxsize=1)
def _packaged_rule_declarations() -> dict[tuple[str, str], tuple[str, ...]]:
    apb2_api, _ = _load_apb_modules()
    return apb2_api.packaged_rule_declarations()


@lru_cache(maxsize=1)
def _catalog_table() -> pl.DataFrame:
    _, apb_catalog_api = _load_apb_modules()
    return apb_catalog_api.catalog_table()


@lru_cache(maxsize=1)
def _software_rules_by_slug() -> dict[str, tuple[str, dict[str, Any], dict[str, set[str]]]]:
    """Per software slug: its name, its rule variants by rule path, and each rule's categories."""
    apb2_api, _ = _load_apb_modules()
    by_slug: dict[str, tuple[str, dict[str, Any], dict[str, set[str]]]] = {}
    for category in RULE_CATEGORIES:
        for software_rules in apb2_api.get_rules(category):
            slug = software_slug(software_rules.software_name)
            _, variants, categories = by_slug.setdefault(slug, (software_rules.software_name, {}, {}))
            for variant in software_rules.variants:
                variants.setdefault(variant.rule, variant)
                categories.setdefault(variant.rule, set()).add(category)
    return by_slug


@lru_cache(maxsize=None)
def _raw_rule_document(rule_path: str) -> dict[str, Any]:
    """The rule document as apb2 packages it; the flattened declarations leave out its ``input`` block."""
    documents = resources.files("apb2.parserV2.vendor_parse_rules.documents")
    return json.loads(documents.joinpath(rule_path).read_text(encoding="utf-8"))


def _installed_version(distribution_name: str) -> str:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return "unknown"


def packaged_software() -> list[str]:
    """The software slugs apb2 packages rules for."""
    return sorted(_software_rules_by_slug())


# --- Choosing the rule variant ------------------------------------------------------------------


def _select_variant(
    software_name: str,
    variants: Mapping[str, Any],
    level: str | None,
    header: frozenset[str],
    version: str | None,
) -> tuple[_RuleDeclaration, str]:
    """The one packaged rule variant of ``software_name`` that accepts the table, and its level.

    Without a level, each variant is read at the lowest level its long tables declare (a wide-only
    variant at its lowest level, so that the caller can refuse it by shape). The variant whose
    required sources are all in the header and whose forbidden columns and table signature agree;
    a version narrows the variants to those whose version pattern matches it.
    """
    declarations = _packaged_rule_declarations()
    accepted: list[tuple[_RuleDeclaration, str]] = []
    considered: list[str] = []
    for rule_path, variant in variants.items():
        document = _raw_rule_document(rule_path)
        variant_level = level if level is not None else (lowest_long_level(document) or lowest_level(document))
        if variant_level is None or variant_level not in variant.levels:
            continue
        considered.append(f"{rule_path} ({variant.software_version_pattern})")
        if version is not None and re.search(variant.software_version_pattern, version) is None:
            continue
        texts = declarations.get((rule_path, variant_level))
        if not texts:
            continue
        declaration = _RuleDeclaration.from_json(rule_path, texts[0], level_source_prefix(document, variant_level))
        if any(source not in header for source in declaration.required_sources()):
            continue
        if any(column in header for column in declaration.forbidden_columns):
            continue
        signature = table_signature(document, variant_level) or {}
        if any(column not in header for column in signature.get("required_columns", [])):
            continue
        if any(column in header for column in signature.get("forbidden_columns", [])):
            continue
        accepted.append((declaration, variant_level))
    if not accepted:
        raise ValueError(
            f"no apb2 rule for {software_name!r}"
            + (f" at level {level!r}" if level is not None else "")
            + " accepts this table"
            + (f" with version {version!r}" if version else "")
            + f"; packaged variants: {considered or 'none'}"
        )
    if len(accepted) > 1:
        paths = [declaration.rule_path for declaration, _ in accepted]
        raise ValueError(f"{software_name!r} matches several apb2 rules {paths}; pass version= to choose one")
    return accepted[0]


def _acquisition(document: Mapping[str, Any], level: str, header: frozenset[str], categories: set[str]) -> Acquisition | None:
    signature = table_signature(document, level) or {}
    method = signature.get("acquisition_method")
    if isinstance(method, Mapping):
        if any(column in header for column in method.get("DDA_if_any_column", [])):
            return "dda"
        otherwise = str(method.get("otherwise", "unknown")).lower()
        if otherwise in ("dda", "dia"):
            return otherwise
        # ``otherwise: unknown`` (DIA-NN 1.8/1.9 rules): the catalog's categories decide below.
    if categories == {"DIA"}:
        return "dia"
    if categories == {"DDA"}:
        return "dda"
    return None


# --- Catalog names --------------------------------------------------------------------------------

# The unit of each catalog retention time, by source and canonical name. apb-catalog 0.1.6 and 0.1.7
# record it as the ``qualifier.unit`` column; 0.1.8 dropped the qualifier columns and states the unit
# only in prose (a field's ``basis``). Where the catalog table has no ``qualifier.unit``, these
# values, copied from apb-catalog 0.1.7, stand in, so AlphaDIA's seconds are still read as seconds.
# A retention time missing here has no unit and is read as minutes, as before units were read.
_RETENTION_TIME_UNITS: dict[tuple[str, str], str] = {
    ("AlphaDIA", "rt_observed"): "second",
    ("AlphaDIA", "precursor_rt_observed"): "second",
    ("AlphaPept", "rt"): "unknown",
    ("DIA-NN", "RT"): "minute",
    ("FragPipe", "Apex_Retention_Time"): "unknown",
    ("MaxQuant", "Retention_time"): "minute",
    ("MetaMorpheus", "Peak_RT_Apex"): "minute",
    ("MSAngel", "elution_time"): "minute",
    ("MSAngel", "master_elution_time"): "minute",
    ("PEAKS", "RT_mean"): "minute",
    ("ProlineStudio", "elution_time"): "minute",
    ("ProlineStudio", "master_elution_time"): "minute",
    ("Spectronaut", "EG_ApexRT"): "minute",
}


class _CatalogNames:
    """Name lookups in the catalog table for one software version and level."""

    def __init__(self, software_name: str, software_version_pattern: str, level: str) -> None:
        table = _catalog_table()
        self._software_name = software_name
        self._rows = table.filter(
            (pl.col("source") == software_name)
            & (pl.col("software_version_pattern") == software_version_pattern)
            & (pl.col("level") == level)
        )
        self.used: list[str] = []

    def name_for(self, set_name: str, key: str, slot: str) -> str | None:
        rows = self._entries(set_name, key, slot)
        if rows is None:
            return None
        self.used.append(str(rows["entry_id"][0]))
        return str(rows["name"][0])

    def unit_for(self, set_name: str, key: str, slot: str) -> str | None:
        rows = self._entries(set_name, key, slot)
        if rows is None:
            return None
        if "qualifier.unit" in rows.columns:
            unit = rows["qualifier.unit"][0]
            return None if unit is None else str(unit)
        if set_name == CATALOG_SET_CHROMATOGRAPHY and key == "retention_time":
            # apb-catalog 0.1.8+: no unit column; msmu's copy of the units stands in.
            return _RETENTION_TIME_UNITS.get((self._software_name, str(rows["name"][0])))
        return None

    def _entries(self, set_name: str, key: str, slot: str) -> pl.DataFrame | None:
        """The catalog rows for one meaning, the minute entry first where a slot has several."""
        rows = self._rows.filter((pl.col("set") == set_name) & (pl.col("key") == key) & (pl.col("slot") == slot))
        if rows.height == 0:
            return None
        if slot == "layers" and rows.height > 1 and "qualifier.unit" in rows.columns:
            minutes = rows.filter(pl.col("qualifier.unit") == "minute")
            if minutes.height > 0:
                rows = minutes
        return rows


# --- The provider ---------------------------------------------------------------------------------


def apb_curation(
    software: str,
    header: Sequence[str],
    *,
    level: str | None = None,
    version: str | None = None,
) -> ColumnCuration:
    """Compose the column curation of one vendor table from apb2's rule and apb-catalog's entries.

    Parameters:
        software: The software that wrote the table, as apb2 names it (case and punctuation are
            ignored: ``"DIA-NN"`` and ``"diann"`` are the same).
        header: The table's column names.
        level: The apb2 quantification level to read; by default the lowest level the rule's long
            table declares (``peptidoform_ion`` for a precursor report).
        version: The software version, when the header alone cannot tell the rule variants apart.

    Returns:
        The curation, with its provenance (rule path, version pattern, catalog entries used).
    """
    header_set = frozenset(str(column) for column in header)
    rules_by_slug = _software_rules_by_slug()
    slug = software_slug(software)
    if slug not in rules_by_slug:
        raise ValueError(f"apb2 packages no rule for {software!r}; known software: {sorted(rules_by_slug)}")
    software_name, variants, categories_by_rule = rules_by_slug[slug]
    declaration, rule_level = _select_variant(software_name, variants, level, header_set, version)
    if declaration.shape != "long":
        raise NotImplementedError(
            f"{software_name} {declaration.rule_path} is a {declaration.shape} table; "
            "the curated reader handles long tables (one row per run and feature) only"
        )
    if not declaration.obs_keys:
        raise ValueError(f"{declaration.rule_path} declares no observation key")

    resolver = _Resolver(
        names=_CatalogNames(software_name, declaration.software_version_pattern, rule_level),
        declaration=declaration,
        header=header_set,
    )
    intensity = _intensity_column(resolver, fallback_to_primary_layer=True)
    if intensity[0] is None:
        raise ValueError(f"{declaration.rule_path}: no quantity column of the table is in the header")

    provenance: dict[str, Any] = {
        "source": "apb",
        "software": software_name,
        "rule": declaration.rule_path,
        "software_version_pattern": declaration.software_version_pattern,
        "level": rule_level,
        "apb_catalog_version": _installed_version("apb-catalog"),
        "apb2_version": _installed_version("apb2"),
    }
    if version is not None:
        provenance["software_version"] = version

    document = _raw_rule_document(declaration.rule_path)
    return compose_curation(
        software_name=software_name,
        slug=slug,
        declaration=declaration,
        resolver=resolver,
        rule_level=rule_level,
        acquisition=_acquisition(document, rule_level, header_set, categories_by_rule.get(declaration.rule_path, set())),
        intensity=intensity,
        provenance=provenance,
        names_used_key="catalog_entry_ids",
    )


def apb_quantity_curation(
    software: str,
    header: Sequence[str],
    *,
    version: str | None = None,
) -> QuantityCuration:
    """Compose the curation of a wide quantity table (Sage's ``lfq.tsv``) from apb2's rule for
    ``software``: the first wide table, lowest level first, whose required columns are in the
    header and whose quantity pattern matches some of its columns.

    A level keyed by the precursor ion is passed over for the next one, so Sage's ``lfq.tsv`` is
    read at its peptide level.
    """
    header_set = frozenset(str(column) for column in header)
    rules_by_slug = _software_rules_by_slug()
    slug = software_slug(software)
    if slug not in rules_by_slug:
        raise ValueError(f"apb2 packages no rule for {software!r}; known software: {sorted(rules_by_slug)}")
    software_name, variants, _ = rules_by_slug[slug]
    declarations = _packaged_rule_declarations()
    passed_over: list[str] = []
    for rule_path, variant in variants.items():
        if version is not None and re.search(variant.software_version_pattern, version) is None:
            continue
        document = _raw_rule_document(rule_path)
        for table in tables_of_shape(document, "wide"):
            for level in ordered_levels(table):
                texts = declarations.get((rule_path, level))
                if not texts:
                    continue
                declaration = _RuleDeclaration.from_json(rule_path, texts[0], level_source_prefix(document, level))
                if declaration.shape != "wide":
                    continue
                if any(source not in header_set for source in declaration.required_sources()):
                    continue
                names = _CatalogNames(software_name, declaration.software_version_pattern, level)
                try:
                    quantity = compose_quantity_curation(
                        software_name=software_name,
                        slug=slug,
                        declaration=declaration,
                        names=names,
                        header=header,
                        rule_level=level,
                        provenance={
                            "source": "apb",
                            "software": software_name,
                            "rule": rule_path,
                            "software_version_pattern": declaration.software_version_pattern,
                            "level": level,
                            "apb_catalog_version": _installed_version("apb-catalog"),
                            "apb2_version": _installed_version("apb2"),
                        },
                        names_used_key="catalog_entry_ids",
                        fallback_to_primary_layer=True,
                    )
                except NotImplementedError as error:
                    passed_over.append(str(error))
                    continue
                if quantity is not None:
                    return quantity
    raise ValueError(
        f"no apb2 rule for {software_name!r} describes this quantity table"
        + (f" with version {version!r}" if version else "")
        + (f"; passed over: {passed_over}" if passed_over else "")
    )
