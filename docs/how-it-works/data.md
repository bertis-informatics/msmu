# Data in msmu

In LC-MS/MS "shotgun" `proteomics`, data analysis typically follows a **hierarchical path**—starting from PSM-level data (PSM or precursor), progressing to peptides, and finally reaching proteins. Each stage introduces its own set of feature annotations, quantification matrices, and tool-specific metadata. As a result, shotgun proteomics data naturally form a **multi-level** and **multi-dimensional** structure: PSM/precursor, peptide, and protein; feature metadata; sample annotations; and QC metrics.

To manage these properties consistently, `msmu` adopts [`MuData`](https://mudata.readthedocs.io/en/latest/) from the `scverse` ecosystem as the fundamental data format. [`MuData`](https://mudata.readthedocs.io/en/latest/), together with its constituent [`AnnData`](https://anndata.readthedocs.io/en/stable/) objects, is widely used in scRNA-seq to manage complex data matrices and their associated metadata. The same structure fits proteomics naturally: identification-level attributes, quantification values, and sample information can all be stored cleanly and explored in an integrated way.

`msmu` works with data formatted as a [`MuData`](https://mudata.readthedocs.io/en/latest/) object composed of multiple [`AnnData`](https://anndata.readthedocs.io/en/stable/) modalities.
Therefore, understanding the usage of [`MuData`](https://mudata.readthedocs.io/en/latest/) and [`AnnData`](https://anndata.readthedocs.io/en/stable/) helps when working with `msmu`.

## MuData modalities

A `MuData` object used in `msmu` is organized by modalities, each corresponding to a specific processing level such as `psm`, `peptide`, and `protein`:

```python
mdata
```

```python
mdata["psm"]

# or
mdata["protein"]
```

As a general `AnnData` object, each individual modality contains `.X`, `.var`, `.varm`, `.obs`, `.obsm`, `.uns`, etc.

- `.X` is a matrix holding the **quantification** data. It is dense for peptide- and protein-level
  modalities, and sparse where features belong to one run or one plex (see
  [The quantification matrix](#the_quantification_matrix)). A modality of identifications only,
  such as the `psm` of a label-free DDA read, has no quantification: its `.X` is `None` and its
  identifications are in `.var`. `AnnData`'s `.to_df()` raises on it; read `.var`, or
  [`mm.io.to_readable()`](../reference/io/to_readable.md), which returns `.var` alone.
- `.var` is a `DataFrame` containing metadata of features for each level. As an example, `.var` in `psm` modality (for PSMs or precursors) contains information describing scan number, filename, PEP (`pep`), q-value, etc., with `filename.scan` as index.
- `.varm` is a dictionary-like structure to store additional per-feature matrices, such as boolean masks for filtering features.
- `.obs` is a `DataFrame` containing metadata of samples, such as sample name, condition, replicate number, etc., with `filename` or `channel` as index.
- `.obsm` is a dictionary-like structure to store additional per-sample matrices, such as PCA or UMAP coordinates.
- `.uns` is a dictionary-like structure to store unstructured annotations, such as the search engine and the labeling method.
- `.layers` is a dictionary-like structure to store additional per-feature quantification matrices, such as imputed values. Some functions in `msmu` provide options to read from or write to `.layers`.

![AnnData stores one quantification matrix and its annotations; MuData groups PSM, peptide, and protein modalities.](../assets/anndata-mudata-structure.svg){ width="100%" }

## Processing stages

![Search results become PSM, peptide, and protein modalities as processing progresses.](../assets/mudata-processing-stages.svg){ width="100%" }

*The raw, normalized, and batch-corrected layers in this schematic are optional snapshots. [`normalise`](../reference/pp/normalise.md) and [`correct_batch_effect`](../reference/pp/correct_batch_effect.md) update `.X` or a selected existing layer; they do not create those layers automatically.*

Save the current `.X` before processing and restore it later from the named layer:

```python
mdata = mm.dt.save_layer(mdata, modality="peptide", layer="raw")
mdata = mm.pp.log2_transform(mdata, modality="peptide")
mdata = mm.dt.load_layer(mdata, modality="peptide", layer="raw")
```

`save_layer` copies `.X` into the layer without changing `.X`. An existing layer raises an error unless `overwrite=True` is passed. `load_layer` copies the layer into `.X` without changing the layer or reverting other annotations. Both work in place, preserve dense or sparse storage, and record provenance. Backed `MuData` is unsupported; reopen it in memory with `mm.read_h5mu(path)` first.

## Data ingestion from DB search tools

Although different search tools return result files with heterogenous formats, their contents can typically be organized into two main conceptual parts to construct peptide- and protein-level data.

- Identification data - Identified features with associated annotations
- Quantification data - Quantitative values for features across samples

[`read`](../reference/read.md) extracts the essential columns required for QC and downstream processing and migrates them into the `.var` of the `psm` modality; a rule document per search engine names the columns, so `software` is the only engine-specific argument.

| Reader | Input | Options / quantification | Created modalities |
| --- | --- | --- | --- |
| [`read`](../reference/read.md) | Any long table a rule document describes: Sage `results.sage.tsv`, MaxQuant `evidence.txt`, FragPipe `psm.tsv`, DelPi `pmsm_results.tsv` (rules shipped with msmu); DIA-NN `report.parquet`, Spectronaut report, ... (APB's rules) | `software` names the writer; a PSM table is indexed by run and scan, a precursor table by run, peptide and charge; TMT channels in the table are read as such; `quantification_file` reads a separate quantity table (Sage `tmt.tsv`, `lfq.tsv`, FragPipe `combined_modified_peptide.tsv`) | `psm`; with a peptide quantity table also `peptide` |
| [`read_h5mu`](../reference/read_h5mu.md) | Saved `.h5mu` file | None | Preserves saved modalities |

Supply files, not output-directory placeholders. Identification-only LFQ imports do not
supply peptide intensities: add quantification with [`io.add_quant`](../reference/io/add_quant.md) as shown in the
[FlashLFQ section of the DDA-LFQ tutorial](../tutorials/dda-lfq.ipynb#optional-quantification-with-flashlfq) before quantitative analysis.

The engine-specific readers `read_sage`, `read_diann`, `read_maxquant`, `read_fragpipe` and
`read_delpi` are deprecated and go in the next breaking release; each warns with its replacement.
`read` gives the same result as each of them, with one difference: on a MaxQuant LFQ
`evidence.txt` it keeps each PSM's `Intensity` in `psm` (sparse, one run per PSM) and leaves the
peptide table to [`to_peptide`](../reference/pp/to_peptide.md), where `read_maxquant(label="label_free")`
sums the intensities per peptide and run into a `peptide` modality itself.

| Deprecated call | `read` |
| --- | --- |
| `read_sage(f, label="tmt", quantification_file=q)` | `read(f, software="sage", quantification_file=q)` |
| `read_sage(f, label="label_free", quantification_file=q)` | `read(f, software="sage", quantification_file=q)`; omit `q` for identification only |
| `read_diann(f)` | `read(f, software="diann")` |
| `read_maxquant(f, label="tmt", acquisition="dda")` | `read(f, software="maxquant")` |
| `read_maxquant(f, label="label_free", acquisition="dda")` | `read(f, software="maxquant")`, then `to_peptide` for the peptide table |
| `read_fragpipe(f, label="tmt", acquisition="dda")` | `read(f, software="fragpipe")` |
| `read_fragpipe(f, label="label_free", acquisition="dda", quantification_file=q)` | `read(f, software="fragpipe", quantification_file=q)` |
| `read_delpi(f)` | `read(f, software="delpi")`, which also reads DelPi's current output |

- Inputs
    - `identification_file`: A file path to identification data
    - `software`: the software that wrote the table (`sage`, `diann`, `maxquant`, `fragpipe`, `delpi`, or one apb2 packages a rule for)
    - `quantification_file`: A file path to quantification data (if applicable) (for tools outputting separate quantification files like Sage)
    - `version`: the software version, when the header alone cannot tell the rule variants apart
    - `extra_columns`: vendor columns to carry into `.var` under their own names, beyond the ones every reader writes (a `/` in a name becomes `_`)
- Output
    - `mudata`: Data ingested `MuData` object
- Columns migrated into `mdata["psm"].var`, in one order whatever the engine
    - always: `proteins`, `peptide`(modified), `stripped_peptide`, `filename`, `charge`, `peptide_length`, `decoy`, `contaminant`
    - when the engine provides them: `engine_protein_group`, `scan_num`, `missed_cleavages`, `expmass`, `calcmass`, `rt`, `pep`, `score`, `q_value`
    - anything else the engine writes: ask for it with `extra_columns`
- `proteins` holds parsed UniProt accessions in one canonical form across every reader,
  `[decoy_][Cont_]<accession>` (e.g., `P07339`, `Cont_P02769`, `decoy_P07339`), and `contaminant`
  flags whether any member of the group carried a contaminant marker. `decoy_` is set from the
  decoy column. See [Filter](filter.md#contaminants_and_decoys).
- `engine_protein_group` is the protein group the engine itself assigned, when it reports one
  next to the accessions: DIA-NN's `Protein.Group`, MaxQuant's `Leading razor protein`, FragPipe's
  `Protein`. Its accessions are parsed like `proteins`; the string is otherwise the engine's own.
  Sage and DelPi infer no proteins, so they have none. [`to_peptide`](../reference/pp/to_peptide.md)
  carries it; [`infer_protein`](../reference/pp/infer_protein.md) writes msmu's own `protein_group`.
- Decoy features stay in `.var`, marked by `decoy == 1`; `.uns["decoy"]` in older files is no
  longer read.
- Quantification data for **LFQ (DDA)** is stored in `peptide` modality.
- The raw search table is not kept; `extra_columns` carries the vendor columns you need.

```python
mdata = mm.read(
    "path/to/results.sage.tsv",
    software="sage",
    quantification_file="path/to/tmt.tsv",  # or lfq.tsv; omit for identification only
)

mdata = mm.read("path/to/report.parquet", software="diann")

mdata = mm.read("path/to/evidence.txt", software="maxquant")  # TMT channels or LFQ Intensity in psm

mdata = mm.read(
    "path/to/psm.tsv",
    software="fragpipe",
    quantification_file="path/to/combined_modified_peptide.tsv",  # LFQ; omit for TMT
)

mdata = mm.read("path/to/pmsm_results.tsv", software="delpi")
```

## The quantification matrix

Two different things leave a cell of `.X` empty. A **missing value** could have been measured but
was not; a **structurally absent** cell could never have carried a number, because the sample and
the feature belong to different acquisition units — a TMT reporter channel exists only for the PSMs
of its own plex. Which cells are measurable is fixed by the design before any data exists, so it
fixes both the shape of the matrix and how `msmu` stores it.

| Experiment | Quantification in | `.obs` (samples) | `.var` (features) | Design | `.X` |
| --- | --- | --- | --- | --- | --- |
| DDA, label-free | `peptide` | run | peptide | complete | dense |
| DDA, TMT — single plex | `psm` | channel | `filename.scan` | complete | dense |
| DDA, TMT — multi-plex | `psm` | `channel_set` | `filename.scan` | block diagonal | sparse |
| DIA — precursor level | `psm` | run | `run.precursor` | one cell per feature | sparse |
| DIA — precursor level, wide ([external file](#wide_precursor_input)) | `precursor` | run | precursor | complete | dense |

![](../assets/quant_matrix_forms.svg){ width="100%" }

*The matrices are drawn at one scale, and color marks the group a feature belongs to. The bar under
each one is the same grid seen as storage: the outline is every cell, the fill is what `.X` really
keeps — a dense array allocates every slot, including the struck-through empty ones, while a sparse
one keeps only the colored cells and stops. For label-free DDA the quantification arrives at peptide level, so the
`peptide` modality carries it and `psm` keeps identifications only, with `.X` left `None`.*

**Multi-plex TMT.** Before splitting, the observations are the `C` reporter channels, so row `126` stands for a
different sample in every plex. [`split_tmt()`](../reference/pp/split_tmt.md) relabels them into `C x n_set` distinct `channel_set`
samples; a cell is then measurable only when the sample and the PSM share a plex, which makes the
matrix **block diagonal** with `C x m_k` blocks and `1/n_set` of it measurable.

**DIA.** The feature id carries the run (`.var.index` is `run.precursor`), so a feature has **exactly one
measurable cell** — the degenerate case where every block is a single row, with `1/n_run`
measurable. Each report row maps to one cell, so [`read()`](../reference/read.md) writes them straight into the
sparse store and no wide table is built.

Both grouped forms keep only the observed cells, in a `scipy` sparse `.X`.

The sparsity is an implementation detail of the storage, not of the analysis. Every function that
reads `.X` goes through a sparse-aware path, so **absent cells stay `NaN` and are never read as a
measured zero** — preprocessing ([`log2_transform`](../reference/pp/log2_transform.md), [`normalise`](../reference/pp/normalise.md), [`scale_data`](../reference/pp/scale_data.md),
[`correct_batch_effect`](../reference/pp/correct_batch_effect.md), [`collapse_obs`](../reference/pp/collapse_obs.md)), summarization ([`to_peptide`](../reference/pp/to_peptide.md), [`to_protein`](../reference/pp/to_protein.md), [`to_ptm`](../reference/pp/to_ptm.md)),
statistics ([`run_de`](../reference/tl/run_de.md), [`corr`](../reference/tl/corr.md), [`pca`](../reference/tl/pca.md), [`umap`](../reference/tl/umap.md)), plotting, and the exporters all behave the same as on
a dense matrix. Normalization, scaling, and batch correction also return sparse output for sparse
input, so the saving is not spent at the first preprocessing step.

Summarization removes the grouping — a peptide is one feature across every run and plex, so its
cells are all measurable — and peptide- and protein-level modalities are dense again:

```python
mdata = mm.read("path/to/report.parquet", software="diann")
mdata["psm"].X          # <6x5038 sparse matrix ...>, 5,037 stored cells (16.7%)

mdata = mm.pp.to_peptide(mdata)
mdata["peptide"].X      # dense ndarray
```

To read the values out yourself, use [`mm.io.to_readable()`](../reference/io/to_readable.md), which restores absent cells as `NaN`.
`AnnData`'s own `mdata["psm"].to_df()` densifies a sparse `.X` with **zeros**, so absent
measurements silently become `0` intensities:

```python
mm.io.to_readable(mdata, modality="psm")   # absent cells -> NaN
mdata["psm"].to_df()                       # absent cells -> 0  (do not use on a sparse .X)
```

[`to_readable()`](../reference/io/to_readable.md) returns `.var` and the quantification side by side; narrow it with the optional
`include` / `exclude` (feature columns to keep or drop) and `quantification=False` (annotations
only).

## Wide precursor input

!!! warning "Experimental"
    No tool writes this layout yet, and it may change.

The readers lay DIA precursors out long (`psm`, one feature per run and precursor). A file written
by another tool can bring them wide instead, as a `precursor` modality with runs as samples and
precursors as features, loaded with [`read_h5mu`](../reference/read_h5mu.md). Per-run values sit
in matrices and `.var` keeps what the runs share:

| Part | Content |
| --- | --- |
| Modality name | `precursor`, in a `MuData` without a `psm` modality |
| `.obs` / `.var` | runs / precursors (targets and decoys) |
| `.X` | quantification; dense, `NaN` (not `0`) where the precursor has no value in the run |
| `.var` columns | `proteins`, `peptide`, `stripped_peptide`, `decoy`, and any other value shared by the runs |
| `.layers["q_value"]`, `.layers["pep"]` | identification scores per cell; dense, `NaN` where there is no identification |

The workflow differs from the long one in two places:

- **A score filter is a cell filter.** [`filter`](../reference/pp/filter.md) with `on="layers"`
  empties failing cells and removes the precursors left without one; see
  [Filter](filter.md#filtering_cells).
- **[`to_peptide`](../reference/pp/to_peptide.md) summarizes `precursor` when there is no `psm`.**
  The peptide `pep` is the best value of the `pep` layer over the peptide's precursors and runs,
  and q-values follow when decoys are present. A precursor is not a PSM, so `count_psm` is not
  produced; the precursors and runs are counted as from a DIA `psm` modality.

```python
mdata = mm.read_h5mu("path/to/wide_precursor.h5mu")
mdata = mm.pp.filter(
    mdata, modality="precursor", on="layers", column="q_value", keep="lt", value=0.01
)
mdata = mm.pp.log2_transform(mdata, modality="precursor")
mdata = mm.pp.to_peptide(mdata)
mdata = mm.pp.infer_protein(mdata)
mdata = mm.pp.to_protein(mdata)
```

Decoy accessions in `proteins` must differ from the targets' (e.g., `decoy_`-prefixed);
[`infer_protein`](../reference/pp/infer_protein.md) refuses a decoy group named like a target group.

## Returned objects and in-place changes

Keep the returned object when chaining processing steps:

```python
mdata = mm.pp.log2_transform(mdata, modality="peptide")
mdata = mm.pp.normalise(mdata, modality="peptide", method="median")
```

These functions copy the input, as do [`pp.filter`](../reference/pp/filter.md), [`pp.add_filter`](../reference/pp/add_filter.md), [`pp.apply_filter`](../reference/pp/apply_filter.md),
[`pp.attach_sdrf`](../reference/pp/attach_sdrf.md), [`pp.apply_sdrf_to_obs`](../reference/pp/apply_sdrf_to_obs.md), [`pp.infer_protein`](../reference/pp/infer_protein.md), [`pp.to_peptide`](../reference/pp/to_peptide.md),
[`pp.to_protein`](../reference/pp/to_protein.md), [`tl.pca`](../reference/tl/pca.md), and [`tl.umap`](../reference/tl/umap.md). Ignoring their return value discards the
processed copy. Consult the API reference for other operations rather than assuming
all functions have the same mutation behavior. In particular, [`pp.to_ptm`](../reference/pp/to_ptm.md) adds its
new PTM modality to the supplied `MuData` in place; copy first to preserve an
unmodified input.

[`dt.assign`](../reference/dt/assign.md), [`dt.map`](../reference/dt/map.md), [`dt.replace`](../reference/dt/replace.md),
[`dt.drop`](../reference/dt/drop.md), [`dt.save_layer`](../reference/dt/save_layer.md), and
[`dt.load_layer`](../reference/dt/load_layer.md) modify the supplied `MuData` **in place**
and return that same object. Copy first when you need an independent branch:

```python
branch = mdata.copy()
branch = mm.dt.assign(branch, "reviewed", True, modality="protein")
```

[`dt.concat`](../reference/dt/concat.md) returns a new combined `MuData`. [`tl.run_de`](../reference/tl/run_de.md) returns a result object and
records its execution history on the input `MuData`. Plotting returns a `plotly` figure;
export functions return tables or write files. Direct `pandas`/`numpy` assignments are
not automatically recorded; see [Provenance](provenance.md) for the supported boundaries.
