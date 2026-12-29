import numpy as np
import pandas as pd
import mudata as md
from pathlib import Path

from .._utils._anndata import _get_target_feature_mask, _require_columns
from .._utils._mudata import get_anndata_mod
from .._core._blockdiag import to_dense_df


def write_flashlfq_input(mdata: md.MuData, filename: str | Path) -> None:
    """
    Exports `MuData` psm object to FlashLFQ format.

    Parameters:
        mdata: `MuData` object containing the data to export.
        filename: Path to the output FlashLFQ file.

    Notes:
        Decoy PSMs (`.var["decoy"] == 1`) are left out.
    """
    required_column_dict: dict[str, str] = {
        "filename": "File Name",
        "rt": "Scan Retention Time",
        "charge": "Precursor Charge",
        "stripped_peptide": "Base Sequence",
        "peptide": "Full Sequence",
        "calcmass": "Peptide Monoisotopic Mass",
        "proteins": "Protein Accession",
    }

    psm_adata = get_anndata_mod(mdata, "psm")
    source_df: pd.DataFrame = psm_adata.var.loc[_get_target_feature_mask(psm_adata.var)].copy()

    _require_columns(source_df, columns=list(required_column_dict), context="psm.var")
    source_df = source_df[required_column_dict.keys()]
    source_df = source_df.rename(columns=required_column_dict)

    source_df.to_csv(filename, sep="\t", index=False)


def write_csv(
    mdata: md.MuData,
    modality: str,
    filename: str | Path,
    *,
    sep: str,
    include: str | list[str] | None = None,
    exclude: str | list[str] | None = None,
    quantification: bool = True,
) -> None:
    """
    Exports `MuData` modalities to CSV/TSV files.

    Parameters:
        mdata: `MuData` object containing the data to export.
        modality: The modality to export (e.g., `'psm'`, `'peptide'`, `'protein'`).
        filename: Path to the output file.
        sep: Separator for the output file (e.g., `','`, `'\t'`).
        include: List of columns to include.
        exclude: List of columns to exclude.
        quantification: Whether to include quantification data.

    Notes:
        The first column holds the feature names (`.var_names`), such as the protein group of a
        `protein` modality. It is named after the index (`.var.index.name`) when it has a name,
        `protein_group` for `protein` and `<modality>_id` otherwise.
    """
    df = to_readable(
        mdata,
        modality=modality,
        include=include,
        exclude=exclude,
        quantification=quantification,
    )
    df.to_csv(filename, sep=sep, index=True, index_label=_feature_column_name(df, modality))


# Name of the feature-name column a modality's CSV starts with, where `.var.index` has no name.
_FEATURE_COLUMN_NAMES: dict[str, str] = {"protein": "protein_group"}


def _feature_column_name(df: pd.DataFrame, modality: str) -> str:
    """Name the column that carries the feature names, unique among the exported columns."""
    name = str(df.index.name) if df.index.name is not None else _FEATURE_COLUMN_NAMES.get(modality, f"{modality}_id")
    while name in df.columns:
        name = f"{name}_id"
    return name


def write_pin(
    mdata: md.MuData,
    filename: str | Path,
) -> None:
    """
    Exports `MuData` psm object to Percolator input format.

    Parameters:
        mdata: `MuData` object containing the data to export.
        filename: Path to the output Percolator input file.
    """
    if filename is None:
        raise TypeError("filename must be an output file path, not None")

    pin_source_columns = [
        "filename",
        "scan_num",
        "charge",
        "peptide",
        "proteins",
        "calcmass",
        "expmass",
        "score",
        "peptide_length",
    ]

    psm_adata = get_anndata_mod(mdata, "psm")
    _require_columns(psm_adata.var, columns=pin_source_columns, context="psm.var")
    if not isinstance(psm_adata.var, pd.DataFrame):
        raise TypeError("psm_adata.var should be pandas DataFrame")

    pin_df = psm_adata.var[pin_source_columns].copy()
    pin_df["SpecId"] = pin_df.index.astype(str)
    pin_df["Spectra"] = pin_df.index.astype(str)
    pin_df["Label"] = np.where(_get_target_feature_mask(psm_adata.var), 1, -1)
    pin_df["ScanNr"] = pin_df["scan_num"].astype(int)
    pin_df["PepLen"] = pin_df["peptide_length"].astype(int)

    pin_df = pin_df.rename(
        columns={
            "filename": "FileName",
            "charge": "Charge",
            "peptide": "Peptide",
            "proteins": "Proteins",
            "calcmass": "CalcMass",
            "expmass": "ExpMass",
            "score": "XCorr",
        }
    )

    pin_req_columns = [
        "SpecId",
        "Label",
        "Peptide",
        "Proteins",
        "Charge",
        "ScanNr",
        "PepLen",
        "CalcMass",
        "ExpMass",
        "XCorr",
    ]
    pin_df = pin_df[pin_req_columns]

    pin_df.to_csv(filename, sep="\t", index=False)


def to_readable(
    mdata: md.MuData,
    modality: str,
    *,
    include: str | list[str] | None = None,
    exclude: str | list[str] | None = None,
    quantification: bool = True,
) -> pd.DataFrame:
    """Convert `MuData` modality to a human-readable format.

    Parameters:
        mdata: `MuData` object containing the data to convert.
        modality: The modality to convert (e.g., `'psm'`, `'peptide'`, `'protein'`).
        include: List of columns to include.
        exclude: List of columns to exclude.
        quantification: Whether to include quantification data. A modality of identifications only
            (`.X is None`, e.g., the `psm` of a label-free DDA read) has none, so only `.var` is returned.

    Returns:
        A `pandas` `DataFrame` in a human-readable format.
    """
    adata = get_anndata_mod(mdata, modality)
    df = adata.var.copy()

    if include is None and exclude is None and not quantification:
        return df

    if include:
        if isinstance(include, str):
            include = [include]
        df = df[include]
    if exclude:
        if isinstance(exclude, str):
            exclude = [exclude]
        df = df.drop(columns=exclude)
    if quantification and adata.X is not None:
        quant_df = to_dense_df(adata).T
        df = pd.concat([df, quant_df], axis=1)

    return df
