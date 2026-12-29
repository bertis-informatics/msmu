import os
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from tqdm import tqdm

# import concurrent.futures

import anndata as ad
import mudata as md

from .._core._provenance import log_provenance
from .._utils._mudata import copy_mudata
from .._utils._anndata import _require_columns
import plotly.graph_objects as go

if TYPE_CHECKING:
    import pyopenms as oms

# An mzML file is named after psm.var["filename"] plus this extension.
MZML_EXTENSION = ".mzML"


def _load_pyopenms():
    """Import pyopenms on use: it takes ~2.5 s to import and only the purity tools need it."""
    import pyopenms as oms

    return oms


class PurityResult:
    def __init__(self, purity: float, scan_num: int, filename: str):
        self.filename: list[str] = filename
        self.scan_num: list[int] = scan_num
        self.purity: list[float] = purity

    def __repr__(self) -> str:
        return f"PurityResult(purity={self.purity}, scan_num={self.scan_num}, filename='{self.filename}')"

    def to_df(self) -> pd.DataFrame:
        """
        Convert the PurityResult to a pandas DataFrame.

        Returns:
            pd.DataFrame: DataFrame containing purity, scan_num, and filename.
        """
        return pd.DataFrame(
            {
                "purity": self.purity,
                "scan_num": self.scan_num,
                "filename": self.filename,
            }
        )

    @property
    def _dummy_mdata(self) -> md.MuData:
        purity_df = self.to_df()
        purity_df.index = purity_df["filename"].str.removesuffix(MZML_EXTENSION) + purity_df["scan_num"].astype(str)

        purity_adata = ad.AnnData(purity_df[["purity"]].T, var=purity_df)
        purity_mdata = md.MuData({"psm": purity_adata})

        purity_mdata.mod["psm"].uns["filter"] = {"mdata": {"filter_purity": np.nan}}

        return purity_mdata

    def hist(self) -> go.Figure:
        # Plotting goes through the public facade, imported on use because the package root imports this module.
        from .. import pl

        return pl.plot_var(
            mdata=self._dummy_mdata,
            groupby="filename",
            ptype="hist",
            var_column="purity",
            obs_column="sample",
            yaxis_tickformat=",.2f",
        )

    def box(self) -> go.Figure:
        from .. import pl

        return pl.plot_var(
            mdata=self._dummy_mdata,
            groupby="filename",
            ptype="box",
            var_column="purity",
            obs_column="sample",
            yaxis_tickformat=",.2f",
        )


class PrecursorPurityCalculator:
    """
    A class to calculate precursor isolation purity from mzML files or MuData objects.
    This class can be initialized with a tolerance value and whether to use ppm for the calculation.
    This class is a wrapper around the OpenMS PrecursorPurity class and provides methods to calculate.
    pyopenms: https://pyopenms.readthedocs.io/en/latest/py-modindex.html#module-pyopenms.PrecursorPurity

    Attributes:
        tolerance: Tolerance for precursor purity calculation.
        unit_ppm: Whether to use ppm for tolerance.
        mzml: Path to the mzML file.
        exp: OpenMS MSExperiment object loaded from the mzML file.
        exp_src: Source path of the loaded MSExperiment.
        exp_mtime: Last modified time of the mzML file.
        lock: Thread lock for thread-safe access to the MSExperiment.
    """

    def __init__(self, tolerance: float = 20, unit_ppm: bool = True):
        oms = _load_pyopenms()

        self._tolerance = tolerance
        self._unit_ppm = unit_ppm

        self._mzml: Path | None = None
        self._exp: oms.MSExperiment | None = None
        self._exp_src: Path | None = None
        self._exp_mtime: float | None = None
        self._lock: Lock = Lock()
        self._var_df: pd.DataFrame | None = None

    @classmethod
    def from_mudata(cls, mdata: md.MuData, tolerance: float = 20.0, unit_ppm: bool = True):
        """
        Initialize PrecursorPurityCalculator from a MuData object.

        Parameters:
            mdata: MuData object containing PSM data.
            tolerance: Tolerance for precursor purity calculation.
            unit_ppm: Whether to use ppm for tolerance.
        """
        instance = cls(tolerance=tolerance, unit_ppm=unit_ppm)
        if "psm" not in mdata.mod:
            raise ValueError("MuData object must contain 'psm' layer with PSM data.")

        _require_columns(mdata.mod["psm"].var, columns=["filename", "scan_num"], context="psm.var")

        instance._var_df = mdata.mod["psm"].var.copy()

        return instance

    @property
    def tolerance(self) -> float:
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value: float):
        if value <= 0:
            raise ValueError("Tolerance must be a positive number.")
        self._tolerance = value

    @property
    def mzml(self) -> Path | None:
        return self._mzml

    @mzml.setter
    def mzml(self, value: str | Path):
        if isinstance(value, str):
            value = Path(value)
        if not value.exists():
            raise FileNotFoundError(f"The specified mzML file does not exist: {value}")

        with self._lock:
            self._exp = None
            self._exp_src = None
            self._exp_mtime = None

        self._mzml = value

    @property
    def exp(self) -> "oms.MSExperiment":
        with self._lock:
            mtime = os.path.getmtime(self._mzml)
            if (
                self._exp is None
                or self._exp_src != self._mzml
                or (self._exp_mtime is not None and self._exp_mtime != mtime)
            ):
                self._exp = self._import_mzml(self._mzml)
                self._exp_src = self._mzml
                self._exp_mtime = mtime

            return self._exp

    @property
    def ms2_indices(self) -> list[int]:
        if self._var_df is not None:
            ms2_indices = self._get_ms2_spectra_indices_from_mdata()
        else:
            ms2_indices = self._get_ms2_spectra_indices_from_mzml()

        return ms2_indices

    @property
    def ms2_scan_num(self) -> list[int]:
        return np.array(self.ms2_indices) + 1

    @staticmethod
    def _import_mzml(mzml_path: str | Path) -> "oms.MSExperiment":
        oms = _load_pyopenms()

        exp: oms.MSExperiment = oms.MSExperiment()
        oms.MzMLFile().load(str(mzml_path), exp)

        return exp

    def _get_ms2_spectra_indices_from_mdata(self) -> list[int]:
        ms2_spectra: list[int] = (
            self._var_df.loc[self._var_df["filename"] == self.mzml.name.removesuffix(MZML_EXTENSION), "scan_num"]
            .astype(int)
            .tolist()
        )
        ms2_spectra = [i - 1 for i in ms2_spectra]
        return ms2_spectra

    def _get_ms2_spectra_indices_from_mzml(self) -> list[int]:
        ms2_spectra: list = []
        for i in range(0, self.exp.getNrSpectra()):
            if self.exp[i].getMSLevel() == 2:
                ms2_spectra.append(i)

        return ms2_spectra

    def _get_ms1_spectrum(self, ms2_index):
        is_ms1 = False
        i = ms2_index
        while is_ms1 is False:
            if self.exp[i].getMSLevel() == 1:
                is_ms1 = True
            else:
                i -= 1

        ms1_spectrum = self.exp[i]

        return ms1_spectrum

    def _calculate_precursor_isolation_purity(self, ms2_index) -> float:
        oms = _load_pyopenms()

        precursor = self.exp[ms2_index].getPrecursors()[0]

        ms1_spectrum = self._get_ms1_spectrum(ms2_index=ms2_index)

        purity_score = oms.PrecursorPurity().computePrecursorPurity(
            ms1_spectrum, precursor, self.tolerance, self._unit_ppm
        )

        return purity_score.signal_proportion

    def calculate_precursor_isolation_purities(self) -> pd.DataFrame:
        purities: pd.DataFrame = pd.DataFrame(
            {
                "scan_num": self.ms2_scan_num,
                "scan_index": self.ms2_indices,
                "filename": self.mzml.name,
            }
        )
        purities["purity"] = purities["scan_index"].apply(self._calculate_precursor_isolation_purity)

        return purities[["filename", "scan_num", "purity"]].reset_index(drop=True)


def compute_precursor_isolation_purity_from_mzml(
    mzml_paths: str | Path | list, *, tolerance: float = 20.0, unit_ppm: bool = True
) -> PurityResult:
    """Calculate precursor isolation purity for MS2 scans in local mzML files.

    Parameters:
        mzml_paths: One local mzML path or a list of paths; files must exist.
        tolerance: Mass tolerance for matching precursor isotopes; default `20`.
        unit_ppm: `True` interprets tolerance in ppm; `False` uses absolute mass tolerance (Da).

    Returns:
        A `PurityResult` object, not a `DataFrame`. `.to_df()` returns columns `purity`, `scan_num`, and `filename`; `.hist()` and `.box()` return `plotly` figures.

    Notes:
        Requires [`pyopenms`](https://pyopenms.readthedocs.io/) (<a href="#ref-rost-2014">Röst et al., 2014</a>) at execution time. Input files are read, not modified. To attach results to PSM data, use [`compute_precursor_isolation_purity`][msmu.tl.compute_precursor_isolation_purity].

    Examples:
        ```python
        import msmu as mm
        result = mm.tl.compute_precursor_isolation_purity_from_mzml("sample.mzML")
        table = result.to_df()
        fig = result.hist()
        fig.show()
        ```

    References:
        <a id="ref-rost-2014"></a>

        > Röst, H. L., Schmitt, U., Aebersold, R., and Malmström, L.
        > pyOpenMS: a Python-based interface to the OpenMS mass-spectrometry algorithm library.
        > *Proteomics* 14(1), 74–77 (2014).
        > [https://doi.org/10.1002/pmic.201300246](https://doi.org/10.1002/pmic.201300246).
    """
    if isinstance(mzml_paths, (str, Path)):
        mzml_paths = [mzml_paths]
    if not isinstance(mzml_paths, list):
        raise TypeError("mzml_paths must be a string, Path, or list of strings/Paths.")

    calculator: PrecursorPurityCalculator = PrecursorPurityCalculator(tolerance=tolerance, unit_ppm=unit_ppm)
    purity_list: list = list()
    tqdm_iter = tqdm(mzml_paths, total=len(mzml_paths))
    for mzml_path in mzml_paths:
        tqdm_iter.set_description(f"Compute for {mzml_path}")
        if not isinstance(mzml_path, (str, Path)):
            raise TypeError("Each mzml_path must be a string or Path.")
        if not Path(mzml_path).exists():
            raise FileNotFoundError(f"The specified mzML file does not exist: {mzml_path}")

        calculator.mzml = mzml_path
        purities: pd.DataFrame = calculator.calculate_precursor_isolation_purities()
        purity_list.append(purities)

    purity_concatenated: pd.DataFrame = pd.concat(purity_list, ignore_index=True)
    purity_result: PurityResult = PurityResult(
        purity=purity_concatenated["purity"].to_list(),
        scan_num=purity_concatenated["scan_num"].tolist(),
        filename=purity_concatenated["filename"].tolist(),
    )

    return purity_result


@log_provenance(file_inputs=("mzml_paths",))
def compute_precursor_isolation_purity(
    mdata: md.MuData,
    mzml_paths: str | Path | list,
    *,
    tolerance: float = 20.0,
    unit_ppm: bool = True,
) -> md.MuData:
    """Calculate precursor isolation purity for PSMs in the given `MuData` object and mzML file.

    Parameters:
        mdata: `MuData` object containing PSM data.
        mzml_paths: Full path(s) to the mzML file.
        tolerance: Tolerance for precursor purity calculation. Default is `20`.
        unit_ppm: Whether to use ppm for tolerance. Default is `True`.

    Returns:
        `md.MuData`: `MuData` object containing purity results.

    Notes:
        Requires `psm.var` columns `filename` and `scan_num` and matching local mzML files. Returns a copy with scores in `psm.var["purity"]`; the input is unchanged. [`pyopenms`](https://pyopenms.readthedocs.io/) (<a href="#ref-rost-2014">Röst et al., 2014</a>) is loaded at execution time. For standalone results and plotting, see [`compute_precursor_isolation_purity_from_mzml`][msmu.tl.compute_precursor_isolation_purity_from_mzml].

    Examples:
        ```python
        import msmu as mm
        mdata = mm.tl.compute_precursor_isolation_purity(mdata, ["sample.mzML"])
        ```

    References:
        <a id="ref-rost-2014"></a>

        > Röst, H. L., Schmitt, U., Aebersold, R., and Malmström, L.
        > pyOpenMS: a Python-based interface to the OpenMS mass-spectrometry algorithm library.
        > *Proteomics* 14(1), 74–77 (2014).
        > [https://doi.org/10.1002/pmic.201300246](https://doi.org/10.1002/pmic.201300246).
    """

    if isinstance(mzml_paths, (str, Path)):
        mzml_paths: list = [mzml_paths]
    if not isinstance(mzml_paths, list):
        raise TypeError("mzml_paths must be a string, Path, or list of strings/Paths.")

    calculator: PrecursorPurityCalculator = PrecursorPurityCalculator.from_mudata(
        mdata, tolerance=tolerance, unit_ppm=unit_ppm
    )
    file_dict: dict = dict()
    for file in mdata.mod["psm"].var["filename"].unique():
        full_mzml = [x for x in mzml_paths if Path(x).name == f"{file}{MZML_EXTENSION}"]
        if not full_mzml:
            raise ValueError(f"File {file} not found in provided mzML paths.")
        if len(full_mzml) > 1:
            raise ValueError(f"Multiple mzML files found for {file}. Please provide unique paths.")
        file_dict[file] = full_mzml[0]

    purity_list: list = list()
    tqdm_iter = tqdm(file_dict.items(), total=len(file_dict))
    for filename, full_ in tqdm_iter:
        tqdm_iter.set_description(f"Compute for {filename}")

        if not isinstance(full_, (str, Path)):
            raise TypeError("Each mzml_path must be a string or Path.")
        calculator.mzml = full_
        purities: pd.DataFrame = calculator.calculate_precursor_isolation_purities()
        purity_list.append(purities)

    purity_concatenated: pd.DataFrame = pd.concat(purity_list, ignore_index=True)
    purity_result: PurityResult = PurityResult(
        purity=purity_concatenated["purity"].to_list(),
        scan_num=purity_concatenated["scan_num"].tolist(),
        filename=purity_concatenated["filename"].tolist(),
    )

    purity_result_df = purity_result.to_df()
    # Same "<filename>.<scan>" index as psm.var, so the purities align by name.
    purity_result_df["index"] = (
        purity_result_df["filename"].astype(str).str.removesuffix(MZML_EXTENSION)
        + "."
        + purity_result_df["scan_num"].astype(str)
    )
    purity_result_df = purity_result_df.set_index("index", drop=True)
    purity_result_df = purity_result_df.rename_axis(None)
    purity_result_df["scan_num"] = purity_result_df["scan_num"].astype(int)

    purity_mdata = copy_mudata(mdata)
    purity_mdata.mod["psm"].var["purity"] = purity_result_df["purity"]

    return purity_mdata
