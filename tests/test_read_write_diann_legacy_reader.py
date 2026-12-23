"""``read_diann`` on report tables the unified reader already handles: an empty ``Protein.Ids`` cell
and a run that appears in two files."""

from pathlib import Path

import polars as pl
import pytest

import msmu as mm

REPORT = Path(__file__).resolve().parents[1] / "data" / "diann_dia" / "diann" / "report.parquet"


def test_an_empty_protein_ids_cell_reads_as_no_protein(tmp_path):
    """A tsv report with an empty ``Protein.Ids`` cell used to raise from the accession parser."""
    raw = pl.read_parquet(REPORT).head(6)
    null_row = pl.int_range(pl.len()) == 1
    raw.with_columns(pl.when(null_row).then(None).otherwise(pl.col("Protein.Ids")).alias("Protein.Ids")).write_csv(
        tmp_path / "report.tsv", separator="\t"
    )

    psm = mm.read_diann(str(tmp_path / "report.tsv"))["psm"]

    assert psm.n_vars == 6
    assert psm.var["proteins"].isna().tolist() == [False, True, False, False, False, False]
    assert psm.var["contaminant"].tolist() == [0] * 6
    assert psm.var["engine_protein_group"].iloc[1] == raw["Protein.Group"][1]


def test_a_run_repeated_across_files_is_refused_naming_it(tmp_path):
    """The feature id is run and precursor, so a run in two files repeats it; the error names both."""
    raw = pl.read_parquet(REPORT)
    run = raw["Run"].unique().sort()[0]
    rows_of_run = raw.filter(pl.col("Run") == run)
    rows_of_run.head(20).write_csv(tmp_path / "part_a.tsv", separator="\t")
    rows_of_run.head(30).write_csv(tmp_path / "part_b.tsv", separator="\t")

    with pytest.raises(ValueError, match="repeat a run and precursor") as refused:
        mm.read_diann([str(tmp_path / "part_a.tsv"), str(tmp_path / "part_b.tsv")])
    assert run in str(refused.value)
    assert "part_a.tsv" in str(refused.value) and "part_b.tsv" in str(refused.value)


def test_the_parquet_charge_reads_as_integers():
    """DIA-NN's parquet stores ``Precursor.Charge`` as a float; ``read_diann`` reads integers, as ``read`` does."""
    assert pl.scan_parquet(REPORT).collect_schema()["Precursor.Charge"] == pl.Float64

    charge = mm.read_diann(str(REPORT))["psm"].var["charge"]

    assert charge.dtype.kind == "i"
    assert sorted(charge.unique().tolist()) == [2, 3, 4]
