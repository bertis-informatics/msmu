from pathlib import Path
from typing import Literal
import mudata as md
import pandas as pd

from ..logging_utils import get_logger
from ._apb_curation import apb_curation, apb_quantity_curation, packaged_software
from ._local_curation import local_curation, local_quantity_curation, shipped_documents_misfit, shipped_software
from ._base_reader import SearchResultDataFrameConverter
from ._curated_reader import CuratedLongReader
from ._curation import software_slug
from ._diann import DiannReader
from ._sage import LfqSageReader, TmtSageReader
from ._maxquant import MaxTmtReader, MaxLfqReader, MaxQuantDataFrameConverter
from ._fragpipe import TmtFragPipeReader, LfqFragPipeReader
from ._delpi import DelpiReader
from .._preprocessing._meta import read_sdrf as _read_sdrf
from .._utils._deprecation import warn_deprecated

from .._core._provenance import log_provenance

logger = get_logger(__name__)


def _warn_deprecated_reader(function_name: str, replacement_call: str) -> None:
    warn_deprecated(
        f"{function_name} is deprecated and will be removed in the next breaking release; "
        f"use {replacement_call} instead."
    )


def _as_file_list(identification_file: str | Path | list) -> list:
    if isinstance(identification_file, list):
        return identification_file
    if isinstance(identification_file, (str, Path)):
        return [identification_file]
    raise ValueError("Argument identification_file should be a string, Path, or list of strings/Paths.")


def _check_software_is_known(software: str) -> None:
    """Refuse a software no rule document covers, naming the ones that are covered: the documents
    msmu ships and apb2's packaged rules."""
    slug = software_slug(software)
    if slug in shipped_software():
        return
    packaged = packaged_software()
    if slug not in packaged:
        raise ValueError(
            f"no rule document for {software!r}: msmu ships documents for {shipped_software()}, "
            f"apb2 packages rules for {packaged}"
        )


@log_provenance(file_inputs=("identification_file", "quantification_file"))
def read(
    identification_file: str | Path | list,
    software: str,
    *,
    quantification_file: str | Path | list | None = None,
    version: str | None = None,
    extra_columns: list[str] | None = None,
) -> md.MuData:
    """
    Reads a search engine's long result table (one row per run and feature) with the columns a rule
    document names, and returns a `MuData` object. The result equals the engine-specific readers' on
    DIA-NN 1.8 and 1.9 reports, Sage TMT and LFQ results, MaxQuant TMT `evidence.txt`, FragPipe
    `psm.tsv` and DelPi tables; a MaxQuant LFQ `evidence.txt` keeps each PSM's `Intensity` in `psm`
    where `read_maxquant` sums it into a `peptide` modality. The `software` names, the rule
    documents msmu ships and their `version` values are stable from 0.5.0, so a recorded history
    replays as it was read.

    The column mapping comes from a rule document for `software`: one msmu ships (Sage
    `results.sage.tsv`, MaxQuant `evidence.txt`, FragPipe `psm.tsv`, DelPi), else apb2's with
    apb-catalog's entries (DIA-NN, Spectronaut, AlphaDIA, ...). It says which
    column is the run, the peptide, the charge, the proteins, the decoy flag, the identification
    scores and the quantity, so no engine-specific reader is needed. The table is read by msmu into
    the long `psm` layout; APB's parser is not used, and the raw table is not kept in `.varm`. A
    PSM table (run x scan) is indexed `run.scan`, a precursor table (run x peptidoform x charge)
    `run.peptidecharge`. `.var` has the same columns whatever the software: `proteins`, `peptide`,
    `stripped_peptide`, `filename`, `charge`, `peptide_length`, `decoy` and `contaminant` always,
    then `engine_protein_group`, `scan_num`, `missed_cleavages`, `expmass`, `calcmass`, `rt`, `pep`,
    `score`, `q_value` when the rule names a source for them (`extra_columns` carries anything
    else). `q_value` is the run-specific q-value when the table has one (DIA-NN's `Q.Value`,
    Spectronaut's `EG.Qvalue`), else the experiment-wide or library one; DIA-NN's `Global.Q.Value`
    and `Global.PG.Q.Value` come with `extra_columns`. A quantity the
    engine writes to a separate wide table is read with `quantification_file`, described by the
    same rule document: Sage's `tmt.tsv` becomes the `.X` of `psm` (one observation per channel,
    `TMT126`, ...), its `lfq.tsv` a `peptide` modality, as `read_sage` builds them. Reporter-ion
    channels written into the identification table itself (MaxQuant's `Reporter intensity
    corrected N`, FragPipe's `126`, `127N`, ...) are read without a second file.

    Parameters:
        identification_file: Path or URL to the vendor table (DIA-NN `report.parquet`, Spectronaut
            report, Sage `results.sage.tsv`, ...), or a list of files.
        software: The software that wrote the table (`'diann'`, `'spectronaut'`, `'alphadia'`,
            `'sage'`, ...). Case and punctuation are ignored.
        quantification_file: Path or URL to the engine's separate quantity table (Sage `tmt.tsv` or
            `lfq.tsv`), or a list of files. Not for a table that carries its quantity itself.
        version: The software version, when the header alone cannot tell the rule variants apart.
        extra_columns: Vendor columns to carry into `.var` under their own names, beyond the
            curated ones (for example `["Precursor.Mz", "Proteotypic"]`). A column the reader
            already writes, such as `pep`, is refused, and so is a name msmu reads accessions from
            (`protein_group`); a `/` in a name becomes `_`.

    Returns:
        A `MuData` object with the `psm` modality.
    """
    _check_software_is_known(software)
    identification_files = _as_file_list(identification_file)
    converter = SearchResultDataFrameConverter()
    # The rule is chosen from the header alone, so the table is then read with only the columns the
    # rule looks at (and the extra columns asked for): a DIA-NN report has ~70 columns, ~12 used.
    header = converter.header(identification_files)

    curation = local_curation(software, header, version=version)
    if curation is None:
        try:
            curation = apb_curation(software, header, version=version)
        except ValueError as error:
            # msmu ships documents for this software, and none fits the table: say why each does
            # not, rather than that APB has no rule for it.
            misfits = shipped_documents_misfit(software, header, version=version)
            if not misfits:
                raise
            reasons = "; ".join(f"{document}: {reason}" for document, reason in misfits.items())
            raise ValueError(
                f"none of msmu's rule documents for {software!r} fits this table ({reasons}), and APB has none: {error}"
            ) from error
    logger.info(
        "Curated %s read with rule %s (%s)",
        curation.software_name,
        curation.rule_path,
        curation.software_version_pattern,
    )

    # Reporter-ion channels inside the identification table (MaxQuant, FragPipe) come from a channel
    # document of the same software that declares no feature key; they are read with the table.
    embedded = None
    if quantification_file is None:
        embedded = local_quantity_curation(software, header, version=version)
        if embedded is not None and embedded.feature_key:
            embedded = None
    columns = curation.raw_columns() | set(extra_columns or ())
    if embedded is not None:
        columns |= embedded.raw_columns()
    identification_file_, identification_df_ = converter.convert(identification_files, columns=columns)
    logger.debug("Read %d of the table's %d columns.", len(identification_df_.columns), len(header))

    quantification_file_, quantification_df_, quantity = None, None, None
    if quantification_file is not None:
        quantification_file_, quantification_df_ = SearchResultDataFrameConverter().convert(
            _as_file_list(quantification_file)
        )
        quantity = local_quantity_curation(software, quantification_df_.columns, version=version)
        if quantity is None:
            quantity = apb_quantity_curation(software, quantification_df_.columns, version=version)
        if not quantity.feature_key:
            raise ValueError(
                f"{quantity.rule_path} reads the quantity from columns of the identification table itself; "
                "leave quantification_file out"
            )
        logger.info("Quantity table read with rule %s at level %s", quantity.rule_path, quantity.level)
    elif embedded is not None:
        quantification_file_, quantification_df_, quantity = identification_file_, identification_df_, embedded
        logger.info("Quantity columns read from the identification table with rule %s", embedded.rule_path)

    mdata = CuratedLongReader(
        identification_file=identification_file_,
        identification_df=identification_df_,
        curation=curation,
        extra_columns=extra_columns or (),
        quantification_file=quantification_file_,
        quantification_df=quantification_df_,
        quantity=quantity,
    ).read()
    return mdata



@log_provenance(file_inputs=("identification_file", "quantification_file"))
def read_sage(
    identification_file: str | Path,
    label: Literal["tmt", "label_free"],
    quantification_file: str | Path | None = None,
    extra_columns: list[str] | None = None,
) -> md.MuData:
    """
    Deprecated; use [`read`][msmu.read] with `software="sage"` and the same
    `quantification_file`.

    Reads Sage output and returns a `MuData` object.

    Parameters:
        identification_file: Path or URL to `results.sage.tsv`, or a list of input files.
        label: Label for the Sage output (`'tmt'` or `'label_free'`).
        quantification_file: Path or URL to `tmt.tsv` (required for TMT) or `lfq.tsv`.
            Omit for an identification-only label-free import. A list of files is also accepted.
        extra_columns: Vendor columns to carry into `.var` under their own names (a `/` in a name becomes `_`).

    Returns:
        A `MuData` object containing the Sage data.
    """
    _warn_deprecated_reader(
        "read_sage",
        'read(identification_file, software="sage"'
        + (", quantification_file=quantification_file)" if quantification_file is not None else ")"),
    )
    identification_files = []
    if isinstance(identification_file, list):
        identification_files = identification_file
    elif isinstance(identification_file, (str, Path)):
        identification_files = [identification_file]
    else:
        raise ValueError("Argument identification_file should be a string, Path, or list of strings/Paths.")

    if quantification_file is not None:
        if isinstance(quantification_file, list):
            quantification_files = quantification_file
        elif isinstance(quantification_file, (str, Path)):
            quantification_files = [quantification_file]
        else:
            raise ValueError("Argument quantification_file should be a string, Path, or list of strings/Paths.")
    else:
        if label == "tmt":
            logger.error("Quantification file is required for TMT-labeled Sage data.")
            raise ValueError("Quantification file is required for TMT-labeled Sage data.")

        quantification_files = []
        quantification_file_, quantification_df_ = None, None
        logger.debug("No Sage quantification file provided for label-free input.")

    logger.info(f"Reading SAGE Identification data: {len(identification_files)} file(s)")
    identification_file_, identification_df_ = SearchResultDataFrameConverter().convert(identification_files)

    if quantification_files:
        logger.info(f"Reading SAGE Quantification data: {len(quantification_files)} file(s)")
        quantification_file_, quantification_df_ = SearchResultDataFrameConverter().convert(quantification_files)
    else:
        logger.debug("Skipping Sage quantification import because no files were provided.")

    if label == "tmt":
        reader = TmtSageReader(
            identification_file=identification_file_,
            identification_df=identification_df_,
            quantification_file=quantification_file_,
            quantification_df=quantification_df_,
            extra_columns=extra_columns or (),

        )
    elif label == "label_free":
        reader = LfqSageReader(
            identification_file=identification_file_,
            identification_df=identification_df_,
            quantification_file=quantification_file_,
            quantification_df=quantification_df_,
            extra_columns=extra_columns or (),
        )
    else:
        raise ValueError("Argument label should be one of 'tmt', 'label_free'.")
    logger.debug("Selected Sage reader: %s", type(reader).__name__)

    mdata: md.MuData = reader.read()
    return mdata


@log_provenance(file_inputs=("identification_file",))
def read_diann(
    identification_file: str | Path | list,
    extra_columns: list[str] | None = None,
    level: Literal["precursor", "protein_group"] = "precursor",
) -> md.MuData:
    """
    Deprecated; use [`read`][msmu.read] with `software="diann"`.

    Reads DIA-NN output and returns a `MuData` object.

    The block-diagonal precursor quantification is stored as a `scipy` sparse ``.X``: the precursor
    pivot is ``(n_precursor_obs x n_run)`` with ~one non-null per row, so only the observed cells
    are built (no dense pivot). Downstream tools handle the sparse ``.X`` transparently (absent
    cells restored as `NaN`).

    `q_value` is the run-specific `Q.Value`; `Global.Q.Value`, `Global.PG.Q.Value` and the `Lib.*`
    q-values come with `extra_columns`.

    Parameters:
        identification_file: Path or URL to `report.tsv`/`report.parquet`, or a list of files.
        extra_columns: Vendor columns to carry into `.var` under their own names (a `/` in a name becomes `_`).
        level: Level of the output to read (`'precursor'` or `'protein_group'`).
            Note: `'protein_group'` is not yet implemented.

    Returns:
        A `MuData` object containing the DIA-NN data.
    """
    _warn_deprecated_reader("read_diann", 'read(identification_file, software="diann")')
    if level == "protein_group":
        raise NotImplementedError("Protein group level reading is not yet implemented.")

    identification_files = []
    if isinstance(identification_file, list):
        identification_files = identification_file
    elif isinstance(identification_file, (str, Path)):
        identification_files = [identification_file]
    else:
        raise ValueError("Argument identification_file should be a string, Path, or list of strings/Paths.")

    identification_file_, identification_df_ = SearchResultDataFrameConverter().convert(identification_files)

    mdata = DiannReader(
        identification_file=identification_file_,
        identification_df=identification_df_,
        extra_columns=extra_columns or (),
    ).read()
    return mdata


@log_provenance(file_inputs=("identification_file",))
def read_maxquant(
    identification_file: str | Path | list,
    label: Literal["tmt", "label_free"],
    acquisition: Literal["dda", "dia"],
    extra_columns: list[str] | None = None,
    _quantification: bool = True,
) -> md.MuData:
    """
    Deprecated; use [`read`][msmu.read] with `software="maxquant"`. It keeps a
    label-free table's `Intensity` in `psm`; [`to_peptide`][msmu.pp.to_peptide] builds the peptide table.

    Reads MaxQuant output and returns a `MuData` object.

    Parameters:
        identification_file: Path or URL to `evidence.txt`, or a list of files.
        label: Label type (`'tmt'` or `'label_free'`).
        acquisition: Acquisition method (`'dda'` or `'dia'`). Note: `'dia'` is not yet implemented.
        extra_columns: Vendor columns to carry into `.var` under their own names (a `/` in a name becomes `_`).
        _quantification: Whether to include quantification data. Default is `True`.

    Returns:
        A `MuData` object containing the MaxQuant data.
    """
    _warn_deprecated_reader(
        "read_maxquant",
        'read(identification_file, software="maxquant")'
        + (" and mm.pp.to_peptide for the peptide table" if label == "label_free" else ""),
    )
    identification_files = []
    if isinstance(identification_file, list):
        identification_files = identification_file
    elif isinstance(identification_file, (str, Path)):
        identification_files = [identification_file]
    else:
        raise ValueError("Argument identification_file should be a string, Path, or list of strings/Paths.")

    logger.info(f"Reading MaxQuant data from {len(identification_files)} file(s)")
    identification_file_, identification_df_ = MaxQuantDataFrameConverter().convert(identification_files)

    if label == "tmt" and acquisition == "dda":
        reader = MaxTmtReader(
            identification_file=identification_file_,
            identification_df=identification_df_,
            extra_columns=extra_columns or (),
        )
    elif label == "label_free" and acquisition == "dda":
        reader = MaxLfqReader(
            identification_file=identification_file_,
            identification_df=identification_df_,
            _quantification=_quantification,
            extra_columns=extra_columns or (),
        )
    elif label == "label_free" and acquisition == "dia":
        raise NotImplementedError("MaxQuant DIA reader is not yet implemented.")
    else:
        raise ValueError(
            "Argument label should be one of 'tmt', 'label_free' and acquisition should be one of 'dda', 'dia'."
        )
    logger.debug("Selected MaxQuant reader: %s", type(reader).__name__)

    mdata = reader.read()
    return mdata


@log_provenance(file_inputs=("identification_file", "quantification_file"))
def read_fragpipe(
    identification_file: str | Path | list,
    label: Literal["tmt", "label_free"],
    acquisition: Literal["dda", "dia"],
    quantification_file: str | Path | list | None = None,
    extra_columns: list[str] | None = None,
) -> md.MuData:
    """
    Deprecated; use [`read`][msmu.read] with `software="fragpipe"` and the same
    `quantification_file`.

    Reads FragPipe output and returns a `MuData` object.

    Parameters:
        identification_file: Path to the FragPipe PSM output file(s).
        label: Label type (`'tmt'` or `'label_free'`).
        acquisition: Acquisition method (`'dda'` or `'dia'`). Note: `'dia'` is not yet implemented.
        quantification_file: Path to `combined_modified_peptide.tsv` file(s) for LFQ intensities.
            Omit for an identification-only LFQ import. TMT intensities are read from the PSM file.
        extra_columns: Vendor columns to carry into `.var` under their own names (a `/` in a name becomes `_`).

    Returns:
        A `MuData` object containing the FragPipe data.
    """
    _warn_deprecated_reader(
        "read_fragpipe",
        'read(identification_file, software="fragpipe"'
        + (", quantification_file=quantification_file)" if quantification_file is not None else ")"),
    )
    identification_files = []
    if isinstance(identification_file, list):
        identification_files = identification_file
    elif isinstance(identification_file, (str, Path)):
        identification_files = [identification_file]
    else:
        raise ValueError("Argument identification_file should be a string, Path, or list of strings/Paths.")

    if quantification_file is not None:
        quantification_files = []
        if isinstance(quantification_file, list):
            quantification_files = quantification_file
        elif isinstance(quantification_file, (str, Path)):
            quantification_files = [quantification_file]
        else:
            raise ValueError("Argument quantification_file should be a string, Path, or list of strings/Paths.")

    logger.info(f"Reading FragPipe data from {len(identification_files)} identification file(s)")
    identification_file_, identification_df_ = SearchResultDataFrameConverter().convert(identification_files)

    if label == "tmt" and acquisition == "dda":
        reader = TmtFragPipeReader(
            identification_file=identification_file_,
            identification_df=identification_df_,
            extra_columns=extra_columns or (),
        )
    elif label == "label_free" and acquisition == "dda":
        if quantification_file is not None:
            logger.info(f"Reading FragPipe quantification data from {len(quantification_files)} quantification file(s)")
            quantification_file_, quantification_df_ = SearchResultDataFrameConverter().convert(quantification_files)
        else:
            quantification_file_, quantification_df_ = None, None

        reader = LfqFragPipeReader(
            identification_file=identification_file_,
            identification_df=identification_df_,
            extra_columns=extra_columns or (),
            quantification_file=quantification_file_,
            quantification_df=quantification_df_,
        )
    else:
        raise ValueError(
            "Argument label should be one of 'tmt', 'label_free' and acquisition should be one of 'dda', 'dia'."
        )

    mdata = reader.read()
    return mdata


@log_provenance(file_inputs=("identification_file",))
def read_delpi(identification_file: str | Path, extra_columns: list[str] | None = None) -> md.MuData:
    """
    Deprecated; use [`read`][msmu.read] with `software="delpi"`, which also reads
    DelPi's current output (`ms2_quantity`); this reader reads the earlier table (`posterior_error`, `ms2_area`).

    Reads a DELPI output file and returns a `MuData` object.

    Parameters:
        identification_file: Path to the DELPI output file.
        extra_columns: Vendor columns to carry into `.var` under their own names (a `/` in a name becomes `_`).

    Returns:
        A `MuData` object.
    """
    _warn_deprecated_reader("read_delpi", 'read(identification_file, software="delpi")')
    identification_files = []
    if isinstance(identification_file, list):
        identification_files = identification_file
    elif isinstance(identification_file, (str, Path)):
        identification_files = [identification_file]
    else:
        raise ValueError("Argument identification_file should be a string, Path, or list of strings/Paths.")

    identification_file_, identification_df_ = SearchResultDataFrameConverter().convert(identification_files)
    if "ms2_quantity" in identification_df_.columns:
        raise ValueError(
            "this is DelPi's current output (it has 'ms2_quantity'); read_delpi reads the earlier table with "
            "'posterior_error' and 'ms2_area'. Use read(identification_file, software='delpi')."
        )

    reader = DelpiReader(
        identification_file=identification_file_,
        identification_df=identification_df_,
        extra_columns=extra_columns or (),
    )

    mdata: md.MuData = reader.read()

    return mdata


def read_sdrf(
    sdrf_file: str | Path,
    *,
    validate_sdrf: bool = True,
) -> pd.DataFrame:
    """
    Reads tab-delimited SDRF metadata and returns a `DataFrame` ready for `.obs`.

    Parameters:
        sdrf_file: Path or URL to the SDRF file.
        validate_sdrf: Validate the SDRF with `sdrf-pipelines` if installed. Default is `True`.

    Parsed SDRF columns preserve normalized SDRF header text, including spaces
    and square brackets.
    """
    return _read_sdrf(sdrf_file, validate=validate_sdrf)


def read_h5mu(h5mu_file: str | Path) -> md.MuData:
    """
    Reads an h5mu file (HDF5) and preserves its stored provenance without adding an event.

    Parameters:
        h5mu_file: Path to the H5MU file.

    Returns:
        A `MuData` object.

    Notes:
        A file written before msmu 0.5 names the posterior error probability `PEP`; it is read as
        `pep`, in `.var` and in the layers, and a warning names the modalities renamed.
    """
    mdata = md.read_h5mu(h5mu_file)
    renamed = _rename_legacy_pep(mdata)
    if renamed:
        logger.warning(
            "Renamed 'PEP' to '%s' in %s: msmu 0.5 writes the posterior error probability in lower case. "
            "The next step records this as a change outside the workflow stored in the file.",
            PEP_NAME,
            ", ".join(renamed),
        )
    return mdata


# The posterior error probability, as `.var` column and layer, and its name before msmu 0.5.
PEP_NAME = "pep"
LEGACY_PEP_NAME = "PEP"


def _rename_legacy_pep(mdata: md.MuData) -> list[str]:
    """Rename the pre-0.5 `PEP` column and layer of every modality to `pep`; return the modalities renamed."""
    renamed = []
    for name, adata in mdata.mod.items():
        changed = False
        if LEGACY_PEP_NAME in adata.var.columns and PEP_NAME not in adata.var.columns:
            adata.var = adata.var.rename(columns={LEGACY_PEP_NAME: PEP_NAME})
            changed = True
        if LEGACY_PEP_NAME in adata.layers and PEP_NAME not in adata.layers:
            adata.layers[PEP_NAME] = adata.layers[LEGACY_PEP_NAME]
            del adata.layers[LEGACY_PEP_NAME]
            changed = True
        if changed:
            renamed.append(name)
    return renamed


#######################################################################
# Placeholder functions for future implementations
########################################################################
def read_comet():
    raise NotImplementedError


def read_protdiscov():
    raise NotImplementedError
