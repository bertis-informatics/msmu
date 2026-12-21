# Changelog

All notable changes to `msmu` are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Release versions are derived
from git tags via setuptools-scm.

## [Unreleased]

### Added

- **`agg_method="robust"` for `to_peptide`, `to_protein` and `to_ptm`.** A Huber M-estimation of the additive
  peptide + sample model (IRLS, tuning constant 1.345, MAD scale, as `MASS::rlm`; the robust
  summarization of Sticker et al. 2020 and `MsCoreUtils::robustSummary`). Unlike `median_polish`,
  peptides seen in one condition only cannot outvote the peptides that link the conditions, so a bait
  or a protein enriched in one group keeps its fold change (an interactome bait: +8.5 log2 where
  `median_polish` gave +0.7). Samples not linked to the rest are `NaN` by the same rules as
  `median_polish`; otherwise it matches `robustSummary`, including its level (the mean peptide effect).
- **`mm.pp.to_peptide` accepts the matrix rollups `median_polish`, `directlfq` and `robust`.** They fit a
  response factor per feature, so a peptide's value no longer jumps where a brighter charge state
  or PSM is observed in some samples only. The features are built for the call: label-free PSMs are
  combined per peptide and charge into precursors across runs; TMT PSMs are rolled up within each
  plex (align plexes afterwards, e.g. with `correct_batch_effect`); a wide `precursor` modality
  uses its precursors. A sparse PSM matrix is densified one peptide block at a time. `n_jobs`
  spreads the work over processes.
- **`to_protein` adds `.var["residual"]`.** The median absolute residual of a protein's
  peptides around its rolled-up profile, each peptide's own level removed, in the units of `.X`:
  how far the peptides disagree on the change between samples. Defined the same way for every
  `agg_method` (not added for `sum` or without quantification), and 0 where there is nothing to
  measure (a single peptide), so it is read together with `count_peptide_quantified`.
- **Rollups count their evidence in `.var` and per sample in layers.** `to_peptide` adds
  `count_precursor` (distinct charges), `count_run` and the rows used for the quantification after
  the purity and `top_n` masks (`count_psm_quantified`, or `count_precursor_quantified` for DIA and
  a wide `precursor` modality), with the same count per sample in the layer `count_psm` or
  `count_precursor`. `to_protein` adds `count_peptide_quantified` (after `top_n` and
  `shared_peptide`), the layer `count_peptide` and `count_run`, the runs identifying any of its
  peptides in the `psm` (or `precursor`) modality. A protein value from a single peptide in a sample
  is `layers["count_peptide"] == 1` there.
- **`mm.read` reads any long search-result table a rule document describes.**
  The column mapping comes from apb2's rule and apb-catalog's entries, or
  from a rule msmu ships in the same schema (Sage `results.sage.tsv`, MaxQuant `evidence.txt`,
  FragPipe `psm.tsv`, DelPi); msmu reads the file itself into `psm`, a PSM table indexed by run
  and scan, a precursor table by run, peptide and charge, with the same `.var` columns whatever
  the software and `extra_columns` for the rest. `quantification_file` reads a quantity the engine
  writes separately (Sage `tmt.tsv` into the `psm` channels, Sage `lfq.tsv` and FragPipe
  `combined_modified_peptide.tsv` into a `peptide` modality); TMT channels inside the table are
  read without it. The result equals the engine-specific readers' on DIA-NN reports, Sage TMT and
  LFQ results, MaxQuant TMT `evidence.txt`, FragPipe `psm.tsv` and DelPi tables; a MaxQuant LFQ
  `evidence.txt` keeps each PSM's `Intensity` in `psm`, where `read_maxquant` sums it per peptide
  and run into a `peptide` modality. The `software` names, the rule
  documents msmu ships and their `version` values are stable from this release; a later change
  comes as an alias, so a recorded history replays as it was read.
- **Readers carry the engine's own protein group as `engine_protein_group`** when the engine
  reports one next to the accessions (DIA-NN `Protein.Group`, MaxQuant `Leading razor protein`,
  FragPipe `Protein`; a rule document's `protein_assignment` column), parsed like `proteins`.
  `to_peptide` carries it to the peptide modality.
- **`mm.pp.infer_protein(method="engine")` uses the engine's protein groups.**
  `engine_protein_group` becomes `protein_group` with no accession removed and no groups merged,
  the route for a DIA-NN report without decoys. A group is written as parsimony writes one, its
  members joined by `,` (DIA-NN's `P1;P2` becomes `P1,P2`), so `;` means "several groups" whichever
  method made them. `protein_map` lists an accession with its protein
  groups; a group the engine wrote for shared peptides (`P1;P2` beside `P1`) stays in
  `peptide_map`, so `adjust_ptm_by_protein` divides a site by a protein group whether those
  peptides were kept or discarded. The default, `method="parsimony"`, is unchanged.
- **`mm.pp.to_protein(shared_peptide="keep")` rolls up every protein group.** The shared peptides
  become rows of their own, named by their group string; the default, `"discard"`, rolls up the
  unique peptides as before. The protein `.var` now carries `peptide_type` either way, so a kept
  result is reduced to the unique rows with `mm.pp.filter`.
- **`mm.pp.filter` filters in one call.** It evaluates one condition on `.var`, `.obs`, a
  `.varm` or `.obsm` table, or a layer (per cell, `on="layers"`) and removes what fails it;
  `include_decoy=False` keeps the decoys. The provenance log records the condition.
- **A wide `precursor` modality is summarized like `psm` (experimental).** `to_peptide` accepts a
  `precursor` modality from an external file, with identification scores per cell in the
  `q_value` and `PEP` layers, when there is no `psm`.
- **QC plots can show the decoys.** `plot_id`, `plot_intensity`, `plot_missingness` and `plot_var`
  take `include_decoy=True` to draw them in grey next to the targets.
- **`add_meta` can name the samples.** `set_index` replaces `.obs.index` with a column of the
  table or of `.obs`, as in `apply_sdrf_to_obs`.

### Changed

- **Rollups default to the robust summarization for label-free data.** `agg_method` of `to_peptide`,
  `to_protein` and `to_ptm` now defaults to `None` and is chosen from the data: `"robust"` for
  label-free log2 quantification of two or more samples; `"median"` where a matrix rollup does not
  apply (values that look like linear intensities, a single sample), with the reason logged. TMT
  keeps its defaults (`"median"`; `"median_polish"` in `to_ptm`) until the matrix rollups are checked
  on TMT data. A median moves with the features observed in each sample: over 14 DIA experiments,
  combining charge states by median shifted the protein profile by more than 1 log2 in 8.7% of the
  protein groups having a peptide with several charge states, against 0.5% with a matrix rollup.
  **Breaking**: a call without `agg_method` gives different values on label-free log2 data, leaves
  a sample no feature links to the others `NaN`, and is slower; pass `agg_method="median"`
  (`"median_polish"` for `to_ptm`) to keep the earlier result.
- **`agg_method="robust"` is several times faster.** Its least-squares step works on dense
  arrays for ordinary block sizes, the comparability check skips the graph search when one
  feature spans the samples, and groups of similar size are padded to a common shape and fitted
  together instead of one at a time. Results are unchanged (to 1e-7). On a DIA experiment of 9 runs
  and 139,205 peptides, `to_peptide` went from 68 s to 10 s and `to_protein` from 46 s to 6 s
  (`median`: 5.4 s and 4.5 s).
- **The posterior error probability is `pep`.** Readers, `to_peptide`, `to_protein` and `to_ptm`
  write the `.var` column `pep` (and a wide `precursor` modality's layer `pep`) where they wrote
  `PEP`, so every column msmu writes is lower case. **Breaking** for code that reads
  `var["PEP"]` or filters on `column="PEP"`. `read_h5mu` reads a file written earlier with `pep`
  and warns, and a recorded `filter(column="PEP")` replays on `pep`. A vendor's own `PEP` column is
  refused as an `extra_columns` entry, as msmu already writes it as `pep`.
- **Arguments after the data are keyword-only.** Every public `pp`, `tl`, `io`, `pl` and `utils`
  function takes its data positionally (`mdata`, the `modality`, a second object or file such as
  `global_mdata`, `quant_data`, `mzml_paths` or `filename`) and everything else by name:
  `mm.pp.normalise(mdata, "protein", method="median")`,
  `mm.tl.run_de(mdata, "protein", category="condition", ctrl="A", expr="B")`. **Breaking** for
  calls that passed the others by position, which raise `TypeError`; the order differed between
  functions (`normalise(mdata, method, modality)` against `correct_batch_effect(mdata, modality,
  method, ...)`), so a positional call was easy to get wrong. `normalise` now takes `modality`
  second. `plot_var` requires `var_column`. Recorded histories replay unchanged.
- **`correct_batch_effect` names its batch column `batch_key`.** It was `category`, the name
  `run_de` uses for the condition column it compares, so the same name meant two different
  columns. **Breaking**: `category=` raises `TypeError`; pass `batch_key=`. Histories recorded
  with `category` replay, and `to_script` writes `batch_key`.
- **msmu needs Python 3.13.** apb-catalog, now a required dependency, supports Python 3.13 and
  later only, so on Python 3.12 an installer fell back to msmu 0.4.5 without saying why.
- **Peptides, protein groups and PTM sites carry the `contaminant` flag.** A peptide is a
  contaminant when one of its PSMs is; a protein group or site when an accession in its name is
  (`Cont_`), as MaxQuant flags protein groups, so a target protein explaining a peptide it shares
  with a contaminant is not flagged. Contaminants are then filtered at every level with `mm.pp.filter`. The new column
  changes the output hash of those steps, so replay a history recorded earlier with `verify=False`.
- **`tl.umap` gives the same embedding on every call.** `random_state` defaults to `0`, as for
  `pca`, and with umap-learn 0.6 or later `compatibility_layout=True` keeps the layout of umap-learn
  0.5, which a later umap-learn release would otherwise change. A UMAP recorded without a seed
  could not be replayed.
- **A DIA `psm` modality gives no `count_psm`.** Its rows are one run's precursor each, so the
  former `count_psm` counted precursor-run pairs; `count_precursor` and `count_run` replace it, at
  the peptide and protein level (`to_ptm` drops it with them).
- **A read of identifications only leaves `.X` as `None`.** The `psm` of a label-free DDA read
  (Sage `results.sage.tsv`, with or without `lfq.tsv`, and any read without a quantification) held
  a run x PSM matrix of NaN; it now has no `.X`, msmu's "no quantification" contract, and the same
  `.obs` (runs, or the samples of the peptide quantification). The identifications are in `.var`,
  and `to_peptide`, `to_protein`, `plot_id`, `plot_var` and `mm.io.to_readable` work on them as
  before (`to_readable` returns `.var` alone). **Breaking:** `AnnData`'s own
  `mdata["psm"].to_df()` raises `ValueError: X is None` on such a modality instead of returning an
  all-NaN frame; read `mdata["psm"].var` for the identifications. A layer filter
  (`mm.pp.filter(..., on="layers")`) on a modality without `.X` filters its variables.
- **Rollups are faster and `top_n` no longer densifies a sparse PSM matrix.** The PEP of a
  group is taken with pandas' own minimum instead of a Python call per group (`to_peptide` on
  300k TMT PSMs: 12 s to 4.5 s). `top_n` scores features from the stored values of a sparse
  matrix (peak memory 5.1 GB to 0.47 GB on the same data). `to_protein` and `to_ptm` take
  `n_jobs`, which spreads `median_polish` and `directlfq` over worker processes (6000 groups:
  18 s to 6 s with 4 workers); the result does not depend on it.
- **`top_n` ranks after the purity filter and breaks ties.** A PSM masked by `purity_threshold`
  can no longer take a `top_n` place. Tied scores go to the lower `PEP`, then to the feature
  listed first, so a group keeps exactly `n` features; a tie used to rank both features half a
  place lower, and `top_n=1` could keep none.
- **DIA-NN's `q_value` is its run-specific `Q.Value`.** `read` and `read_diann` took the
  experiment-wide `Lib.Q.Value` when it held a non-zero value (taken as match-between-runs) and
  `Global.Q.Value` otherwise, though each row is one run's precursor. `q_value` is now that run's
  `Q.Value` whatever the search settings; `Global.Q.Value`, `Global.PG.Q.Value` and the `Lib.*`
  q-values are not read unless named in `extra_columns`. DIA-NN recommends filtering on `Q.Value`,
  `Global.Q.Value` and `Global.PG.Q.Value`, so carry the global ones to filter on them as well.
  `to_peptide` and `to_protein` calculate their q-values from `PEP` and are unchanged. Through
  `read`, a long table's run-specific q-value now comes before an experiment-wide or library one
  for every engine: Spectronaut 21 reads `EG.Qvalue` rather than `EG.LibraryQvalue`.
- **apb-catalog is a dependency.** `read` reads DIA-NN, Spectronaut and the other
  engines apb2 packages rules for without an extra; the `msmu[apb]` extra is gone.
- **Every reader writes the same `.var` columns in the same order.** `proteins`, `peptide`,
  `stripped_peptide`, `filename`, `charge`, `peptide_length`, `decoy`, `contaminant` always, then
  `engine_protein_group`, `scan_num`, `missed_cleavages`, `expmass`, `calcmass`, `rt`, `PEP`,
  `score`, `q_value` when the engine provides them; any other vendor column comes with the new
  `extra_columns` argument of
  every `read_*` (Sage's `semi_enzymatic` is one). `read_maxquant` now writes `score` and flags a
  contaminant from the accession markers too, as the other readers do.
- **The raw search table is no longer kept in `.varm["search_result"]`,** and `drop_search_result`
  is gone from `read_sage`, `read_diann`, `read_maxquant` and `read_delpi`. Objects and files are
  smaller; the vendor columns you need come through `extra_columns`.
- **`mm.pp.add_filter` and `mm.pp.apply_filter` are deprecated.** Both emit a
  `DeprecationWarning` and otherwise behave as before; use `mm.pp.filter`.
- **`mm.utils.reindex_obs` is deprecated.** It emits a `DeprecationWarning`; use `set_index` of
  `add_meta` or `apply_sdrf_to_obs`.
- **`apply_sdrf_to_obs(set_index=...)` always stores the sample names as strings.** It raises an
  error when the modalities would name the samples differently.
- **`peptide_type` is decided by one rule for every protein group.** A peptide is `shared` when
  another group's members are a strict subset of its group's, `unique` otherwise. On parsimony's
  own output this is the former `;` test, so nothing changes there; it also classifies an engine's
  groups (a DIA-NN row beside the smaller row that explains it is `shared`). The protein `.var`
  gains `peptide_type`, so a history recorded with an earlier version fails its output-hash check
  at `to_protein`; replay it with `verify=False`.
- **`infer_protein`'s `modality`, `protein_colname` and `peptide_colname` arguments are
  deprecated.** The peptide modality and its `stripped_peptide` and `proteins` columns are fixed;
  passing them emits a `DeprecationWarning` and otherwise behaves as before.
- **Decoys are `.var` rows next to the targets.** Readers keep them in `.var` (`decoy == 1`)
  instead of `.uns["decoy"]`, so filters and rollups treat them like targets. `.uns["decoy"]` in
  older files is no longer read.
- **Decoy accessions take the `decoy_` prefix, set from the decoy column.** The prefix used to be
  `rev_`, taken from the search engine's tag, so DIA-NN decoys had none.
- **Analyses of the quantification leave out decoys.** `pca`, `umap`, `corr`, `run_de`, `to_ptm`
  and the plots skip decoy features, and `adjust_ptm_by_protein` never divides by a decoy
  protein. `normalise` and `correct_batch_effect` compute from the targets and leave decoy
  values unchanged.
- **Rollups skip the identification columns their input lacks.** `to_peptide`, `to_protein` and
  `to_ptm` summarize without a missing `PEP` or `count_psm` instead of raising `KeyError`, and
  skip the q-values with a warning.
- **`read` numbers the feature index only when a run repeats a feature.** A table
  without repeats, such as a DIA-NN report, skips the numbering's window functions; the result is
  unchanged.
- **Reading a block-diagonal quantity skips aligning features that already line up.** When the
  feature table and the sparse quantity list the same features in the same order, as `read` builds
  them, the reader takes both as they are instead of matching millions of names; the result is
  unchanged.
- **`read` and `read_diann` number the runs without sorting every row.** The sample order comes
  from hashing the run names and sorting only the distinct ones, about 4 s faster on a
  2.8-million-row DIA-NN report; the order is unchanged.
- **`read` reads only the columns its rule looks at.** The rule is chosen from the table's header,
  then the table is read with the columns the rule names, the TMT channels in it and the
  `extra_columns` asked for, and no others: 12 of a DIA-NN report's 71. On a 2.8-million-row
  report the peak memory falls from about 3.0 to 2.1 GiB (parquet) and from 4.1 to 2.7 GiB (TSV);
  the result is unchanged.
- **Copying a `MuData` no longer rebuilds its bookkeeping.** Processing calls copy the parts as
  they are, and the calls that add or replace a modality rebuild it themselves. Large DIA
  pipelines run much faster.

### Deprecated

- **The engine-specific readers `read_sage`, `read_diann`, `read_maxquant`, `read_fragpipe` and
  `read_delpi`** warn and will be removed in the next breaking release; `read` reads
  the same tables, and the warning names the call. `read_delpi` refuses DelPi's current output
  (`ms2_quantity`) and points to `read(software="delpi")`.

### Removed

- **`mm.merge_mudata`,** deprecated since 0.4.0; use `mm.dt.concat`. A recorded history that
  calls it still replays.
- **`normalise`'s `batch_key`, `fraction_key` and `fraction` arguments;** use `group_obs` and
  `group_var` (`group_var="filename"` for `fraction=True`). A recorded history that passes them
  replays with the current names.
- **`run_de`'s `_force_resample` argument,** a testing switch, and the notice that limma became
  the default engine in 0.3.0.
- **The `mm.dt` decoy-table paths.** `dt.assign(on="decoy")` and the `"<modality>.decoy"` path of
  `dt.map`, `dt.replace` and `dt.drop` raise an error pointing to `<modality>.var`.

### Fixed

- **`write_csv` writes the feature names.** The first column holds `.var_names` (`protein_group`
  for a `protein` modality, `<modality>_id` otherwise); a protein table had no column naming its
  protein groups.
- **`run_de(expr=None)` leaves out samples without a group.** A sample whose `category` is missing
  was counted among "all other groups".
- **`to_ptm(top_n=...)` ranks the peptidoforms of each site.** It failed with `KeyError: 'ptm_site'`.
- **`mm.read` reads AlphaDIA's retention time in minutes with apb-catalog 0.1.8 and later.**
  apb-catalog 0.1.8 dropped the `qualifier.unit` column that said AlphaDIA 1.12/2.x write seconds,
  so `rt` came out in seconds. Where the catalog records no unit, msmu's own copy of the units
  (taken from apb-catalog 0.1.7) stands in; apb-catalog 0.1.6 and 0.1.7 are read as before.
- **`to_peptide`, `to_protein` and `to_ptm` summarise a modality without quantification.** A
  `.X` of `None` (a PSM table of identifications only) failed in `AnnData.to_df()`; the rollups now
  aggregate the identifications (PEP, q-value, counts) and leave `.X` as `None`. `top_n` says that
  it needs a quantification to rank by.
- **Steps that need intensities refuse a modality without quantification.** `log2_transform`,
  `normalize`, `scale_data`, `correct_batch_effect`, `calculate_missingness`, `collapse_obs` and
  the tools and plots that read `.X` raise a `ValueError` saying `.X is None`, instead of an
  `AttributeError` or "Must pass 2-d input". `log2_transform` no longer replaces a `None` `.X`
  with a matrix of NaN.
- **`plot_id` and `plot_var` count identifications without quantification.** A modality whose
  `.X` is `None` is counted from its annotation, as one with no observed value already was.
- **`agg_method="sum"` leaves a group with no observed value `NaN`.** It reported 0, which a log2
  transform turned into `-inf` and which otherwise read as a measured intensity. This changes the
  result of `sum` rollups wherever a group is missing in a sample.
- **`to_peptide` keeps the absent cells of an existing sparse peptide quantification missing**
  instead of reading them as 0.
- **`to_peptide` and `to_ptm` raise a `ValueError` / `KeyError` that names the problem** for an
  empty `.var` or a missing `protein_info`, instead of a bare `RuntimeError`.
- **`read_maxquant(label="tmt")` reads 0-based reporter columns.** MaxQuant before 1.6.3.3 numbers
  `Reporter intensity corrected` from 0; every channel was shifted by one label and the last kept
  its column name. The columns are named in the order of their number, as the rule document reads
  them.
- **`read_fragpipe` reads FragPipe's `Observed Mass` column.** It looked for `observed mass`, which
  no `psm.tsv` has, and refused every real file.
- **`read_diann` reads an empty `Protein.Ids` cell and names a run read from two files.** The empty
  cell raised from the accession parser; the repeated run raised a pandas indexing error and now a
  `ValueError` with the run and the files.
- **`read(software="delpi")` reads the current DelPi output.** The quantity comes
  from `ms2_quantity`, the retention time from `observed_rt`, the engine's protein group from
  `protein_group`, and the peptide is written without DelPi's cleavage markers (`_`, `<`, `.`,
  `>`; `to_ptm` could not parse a `<`); the earlier output (`ms2_area`) is read as before. A
  table with neither quantity column is refused, naming them.
- **A rule whose quantity column the table lacks says so.** `read` left the
  quantity empty and said nothing; it now warns with the column name.
- **A history that starts with `read` replays.** `replay` refused it as not
  starting with a file reader.
- **`read` records the acquisition of a DIA-NN 1.8/1.9 report.** The rule
  document leaves it `unknown`, so `uns["acquisition"]` was `None` where `read_diann` writes
  `dia`; the catalog's category now decides.
- **`read` and `read_diann` read the charge as an integer.** DIA-NN's parquet stores
  `Precursor.Charge` as a float, so `charge` came out `2.0, 3.0` from it and as integers from
  every other table.
- **`apply_sdrf_to_obs(set_index=...)` keeps the other `mdata.obs` columns.** Columns attached
  earlier, for example by `add_meta`, became missing in `mdata.obs` after the rename.
- **`compute_precursor_isolation_purity` keeps every mzML file name.** The extension was removed
  with `str.strip`, which also cut leading or trailing `m`, `z`, `M` and `L` letters, so files
  such as `MSK_run01.mzML` got no purity at all.
- **`select_repr_protein` handles decoy protein groups.** A decoy group is ranked on the
  accessions it was made from and keeps the `decoy_` prefix; a protein missing from the attached
  FASTA raises an error that names it.
- **`map_fasta` keeps the member order.** Values within a group follow the group's members
  instead of string-hash order, which changed between runs.
- **A `.varm` filter judges decoys on their own values.** It used to remove every decoy, so the
  next rollup calculated q-values without any.
- **A multi-file DIA-NN read keeps the rows of a file without a `Decoy` column.** They are read
  as targets instead of being dropped.
- **DIA-NN decoys no longer change the target protein groups.** They carried their target's
  accession, so `infer_protein` split proteins out of target groups.
- **Replacing a modality leaves the other modalities as they are.** When modalities share a
  feature name, filtering or rebuilding one modality could remove or reorder that feature in
  another.
- **A replaced peptide modality keeps the sample annotations.** `to_peptide` on DDA LFQ data
  dropped the `.obs` columns attached by `apply_sdrf_to_obs` or `add_meta`. Histories recorded
  on such data get a different peptide hash from `to_peptide` on.
- **Workflows resumed from a checkpoint replay with verification.** `to_peptide`, `to_protein`
  and `to_ptm` return a finished `MuData`, so writing or copying it before the next call no
  longer breaks `pv.replay(verify=True)`.

The `msmu-v2` hashing policy is unchanged, but the recorded output hashes of `to_peptide`,
`to_protein` and `to_ptm` now describe the finished object, so replaying a history recorded with
an earlier version fails its output-hash check at those steps. Use the recorded original
environment or regenerate the reference with the current version.

## [0.4.5] - 2026-10-28

### Changed

- **Documentation and tutorials follow the current workflows.** Standardize terminology,
  technical notation, citations, and DOI links; update supported search-tool information
  and framework figures. Add a Verification tutorial, start DE and PTM from processed
  checkpoints, and integrate FlashLFQ as an optional DDA-LFQ example. Remove Quick start
  and the standalone FlashLFQ tutorial.
- **Expected processing diagnostics use DEBUG.** Per-block normalization details and
  notices about SDRF columns that cannot be projected onto `.obs` no longer appear at
  the default logging level. Other warnings remain unchanged.

### Fixed

- **Loading H5MU preserves its recorded history.** `read_h5mu()` no longer adds a
  processing event, computes provenance hashes, or collects the current environment.
- **Relocating unchanged input files preserves newly recorded data hashes.** Readers
  keep source locations in provenance instead of duplicating them in search-result
  `.uns` or SDRF `DataFrame.attrs`. Local string file inputs are declared explicitly
  with `file_inputs`; URLs and `Path` objects remain detected directly. Custom
  `@mm.pv.log` functions must declare local string file arguments with
  `file_inputs=("argument_name",)`.

The `msmu-v2` hashing policy is unchanged, but removing duplicated source-path metadata
changes the content of newly imported data. Replaying an older checkpoint with the new
readers can therefore fail its recorded output-hash check. Use the recorded original
environment or regenerate the reference with the current version. Existing hashes are
not rewritten.

## [0.4.4] - 2026-10-21

### Changed

- **The Fulcher tutorial is organized into reproducible analysis steps.** Separate
  notebooks cover protein processing, imputation, RNA processing, multi-omics,
  export/validation and figures, with pinned requirements and a recorded workflow
  script. Tutorial pages provide notebook source links, and CI checks the strict
  documentation build and Quick Start.

### Fixed

- **Provenance hashes survive H5MU list-to-array conversions.** The new `msmu-v2`
  policy hashes global and modality `uns` lists as their H5MU array representation,
  including filter names and nested normalization sample lists. Metadata order,
  values and numeric array dtypes remain significant; stored data are unchanged.
  Historical hash policies retain their original definitions for verified replay
  and script export. Old checkpoints already affected by list conversions still
  require rerunning the original workflow; existing hashes are not rewritten.

- **Verify the current MuData before exporting a replay script.** `pv.to_script(mdata, verify=True)`
  rejects a content-hash mismatch with the last recorded output before creating or overwriting the script.
  The comparison uses the recorded hash policy; decoded logs and `verify=False` keep their existing behavior.

## [0.4.3] - 2026-10-15

### Fixed

- **CSV/TSV parsing uses Polars consistently.** FlashLFQ `io.add_quant`, metadata and SDRF
  now share the search-result readers' text parser, avoiding the pandas decimal-parsing
  differences observed between macOS and Linux before `add_quant` casts to float32. Matrix
  storage dtypes, provenance schema and the `msmu-v1` hash policy are unchanged. Corrected
  numeric values can produce different output hashes when replaying an older import; use
  the recorded original environment or regenerate the reference with the new parser.
  SDRF strings, empty values and duplicate/unnamed headers are preserved. General metadata
  follows Polars inference, including its handling of whitespace-padded numbers and blank rows.

## [0.4.2] - 2026-10-14

### Changed

- **`mm.pp.apply_sdrf_to_obs` puts obs in SDRF row order.** By default (`order_obs=True`) each
  observation takes the position of the first SDRF row carrying its match key, and every modality,
  the global `obs`, `.X`, layers and `obsm` move together. Observations absent from the SDRF keep
  their relative order after the matched ones and are still removed through `apply_filter`, not
  here. Readers used to decide the order (alphabetical for DIA-NN, quant-table columns for Sage and
  FragPipe) and plots turned it into their category order. `order_obs=False` keeps the reader's
  order.

## [0.4.1] - 2026-10-13

### Added

- **`mm.pp.calculate_missingness`.** Records, per feature, the number and ratio of samples
  without a value (`var["n_missing"]`, `var["missing_ratio"]`) and, with `group_obs`, a
  `missing_ratio_<level>` per group, counting absent and stored-NaN cells of a sparse `.X` alike.
  Decoys receive `0` / `0.0`, so a "missing at most" filter keeps them and the q-value counts stay
  intact. This replaces the hand-written `to_df().isna().sum()` and `dropna(how="all")` steps, which
  provenance could not record; the processing tutorial now drops empty features through it.
- **`mm.dt.save_layer` and `mm.dt.load_layer`.** `save_layer` copies a modality's `.X` into a
  named layer and `load_layer` copies a layer back into `.X`. Both are recorded in provenance,
  keep dense and sparse matrices as they are, and leave the source and destination independent.
  An existing layer is not overwritten unless `overwrite=True`, and a backed `MuData` is rejected
  with a clear error. The PTM tutorial takes its unadjusted snapshot with `save_layer`.
- **`mm.dt.drop` deletes table columns and mapping entries.** Besides `uns` entries, `drop` now
  removes `obs`/`var` columns, DataFrame columns inside `obsm`/`varm`, and entries of global or
  modality `obsm`/`varm` mappings, recording only the target and key for replay. `_log` and the
  global modality masks are protected; removing samples or features remains the job of
  `pp.apply_filter`, which keeps the aligned axes consistent.
- **`mm.dt` edits the decoy table.** `dt.assign` accepts `on="decoy"`, and the table path
  `<modality>.decoy` addresses `uns["decoy"]` in `dt.map`, `dt.replace` and `dt.drop`, so the
  columns a variable filter needs on both targets and decoys are recorded in provenance instead
  of being written by hand. `pp.add_filter` now refuses a variable filter whose column is missing
  from the decoy table with a message that names these calls, instead of a bare `KeyError`. The
  processing tutorial carries the cell annotation onto the PSM `var` and decoy table with `dt.map`.

### Changed

- **`import msmu` takes about a third of the time.** `umap-learn` and `inmoose` are imported when
  `tl.umap`, `pp.correct_batch_effect(method="combat")` or the limma engine run, not when the package
  is imported; on a laptop `import msmu` drops from about 5.7 s to 1.7 s. `polars`, a required
  dependency, is imported at module level in the readers instead of inside each function, and SDRF
  validation no longer describes `sdrf-pipelines` as an optional package -- it is a required
  dependency, so the `ImportError` branch is gone.
- **Median polish returns `NaN` where samples cannot be compared.** **Breaking** for values:
  `to_protein(agg_method="median_polish")` and `to_ptm` (its default rollup) now leave a sample
  `NaN` when none of the group's features observed in that sample is observed in at least one
  other sample and, when the observed samples split into groups that share no feature, keep the
  largest group and leave the others `NaN` (every sample when groups tie for largest). Any two
  non-`NaN` values of a feature are therefore on one common scale, and their differences are
  those of `medpolish` on the features observed in more than one sample; previously such samples
  were placed on the group's overall level, which reads as "unchanged". Groups whose every
  feature is observed in at least two samples are unaffected.
- **`to_protein` uses every unique peptide by default.** **Breaking** for callers that relied on
  the implicit `top_n=3`: pass `top_n=3` to keep the cut. The docstring already stated `None`;
  the default now matches it. A top-N cut ranks on a `NaN`-skipping median and so favours
  peptides observed in few samples, which are the ones median polish cannot compare.

### Fixed

- **Median polish no longer flattens the difference between samples when most peptides are
  observed in one sample.** A peptide observed in a single sample has a zero residual by
  construction and used to vote "no difference" in that sample's column median; with such
  peptides in the majority (e.g. 1 vs 1 LFQ without match-between-runs) both samples collapsed
  onto the overall level and the protein reported a log2 fold change of exactly 0. Those
  peptides now set the protein level only; the between-sample difference comes from the peptides
  observed in more than one sample.

## [0.4.0] - 2026-09-23

### Added

- **`normalise(method="pairwise_median")`** — between-sample normalisation that aligns
  samples on the features they observe in common: the median log2 difference over each pair's
  co-observed features, combined into zero-sum per-sample shifts. Sparse-native; a block whose
  samples share no feature raises a `ValueError` naming the sample pairs. Existing methods are
  unchanged.
- **`adata.uns["normalisation"]`** — every `normalise` call now records, per sample and block, the
  observed feature count, the applied shift and the observed-value median before and after; for
  `pairwise_median` also the pairwise median and shared-count matrices.
- **Structured provenance and replay (`mm.pv`).** Supported calls now record parameters, input
  lineage, execution environment and optional content hashes (enabled by default) in
  `mdata.uns["_log"]`. `get_log` inspects the history, `replay` verifies supported file-backed
  workflows, and `to_script` and `to_env` export scripts and environment version specifications.
- **Recordable data operations (`mm.dt`).** `assign`, `map`, `replace` and `drop` record
  table and metadata edits that can be replayed. `concat` combines two or more sample-aligned
  `MuData` inputs while retaining each input's provenance.
- **Explicit filter names.** `add_filter(name=...)` stores a stable name for a filter condition
  and rejects reuse of that name for a different condition.

### Changed

- **Provenance history uses `mdata.uns["_log"]` instead of `_cmd`.** **Breaking** for consumers
  of the old history format: existing `_cmd` records are not migrated or replayed by `mm.pv`.
- **Content hashes follow the fixed `msmu-v1` policy.** Floating-point values use 12
  significant digits; file bytes, axes and non-floating values are hashed exactly. The public
  option controls whether hashing is enabled, not the precision policy.
- **`mm.merge_mudata` delegates to `mm.dt.concat` and warns on use.** The concat contract
  requires at least two sample-aligned inputs; calls that previously passed one input need updating.
- **`mm.io.write_pin` now requires a filename.** **Breaking** for callers that omitted it to
  receive an in-memory DataFrame; the function writes a PIN file instead.
- **Automatic matrix-filter names include their source and key.** **Breaking** for workflows
  that select filters by the old generated names; use the new names or set an explicit `name`.
- **Documentation and validation were rebuilt.** Public API reference links, installation,
  tutorials and How it works guides now match the current package. PR CI checks a strict MkDocs
  build and executes Quick Start; other notebooks render from saved outputs.
- **A multiply modified peptidoform quantifies its site combination, not each site.** `to_ptm`
  gave a doubly phosphorylated peptide's value to both of its sites, so a site pooled singly and
  multiply modified peptidoforms and one measurement reached several sites. A multiply modified
  peptide's change cannot be attributed to one of its sites — the same problem a shared peptide
  poses in protein inference, and the same answer: it is reported as the group it belongs to.
  **Breaking**: by default (`multisite="combination"`) such a peptidoform becomes one feature named
  for its site set, `"P1|S12_S25"`, and no longer contributes to `"P1|S12"` or `"P1|S25"`. Every
  peptidoform then feeds exactly one feature; peptidoforms differing only in other modifications or
  missed cleavages still share one. `var["count_site"]` says how many sites a feature names, so
  `count_site == 1` selects the site table built from singly modified peptidoforms alone — what
  site-centric tools such as PTM-SEA read. `multisite="pool"` restores the previous behaviour. On a
  real TMTpro phospho run, two singly phosphorylated forms of one site agreed on the treatment
  effect (r = 0.80) where a single and a multiple form did not (r = 0.36), and 6.6% of pooled sites
  carried values identical to another site's. This is the convention of Spectrum Mill's phosphosite
  tables (CPTAC), TMT-Integrator's multi-site report and MSstatsPTM.
- **`adjust_ptm_by_protein` accepts the global dataset as an `.h5mu` path.** Passed as a `MuData`,
  the global container's own history merges into the result, and `mm.pv.replay` / `mm.pv.to_script`
  accept a second `MuData` input only for `concat` — so a PTM workflow could be reproduced only up
  to the adjustment. Passed as a path (`global_mdata=Path("global.h5mu")`), the file is recorded as an
  input with its content hash, like a reader's source file, and the whole workflow replays. Replay
  needs the original files either way, so this adds no requirement. Pass a `Path` rather than a
  `str` for the content hash: provenance treats a string as a file only when the parameter's name
  says so.
- **PTM adjustment finds its denominator by accession instead of by peptide.** A site's parent
  protein is now located by translating the accessions it was localised on through the *global*
  dataset's `uns["protein_map"]`, rather than by looking the PTM peptide up in the global peptide
  map. Under enrichment a phospho peptide is routinely absent from the global run while its protein
  is quantified there from other peptides, so the old lookup failed on the normal case — and failed
  loudly, aborting the whole run. The PTM container no longer needs `infer_protein` at all; see
  *Removed* for `propagated_from`.
- **PTM sites are localised from the peptide's own accessions.** `to_ptm` reads `proteins` instead
  of an inferred `protein_group`, so site ids no longer depend on which global dataset the PTM data
  happened to be processed alongside. **Breaking**: site ids are now flat — `"P1|S30;P2|S30;P3|S45"`
  where they previously nested a comma tier inside the semicolons — and, because the search engine's
  own accession list is used, a site may list accessions that the global parsimony had removed.
  Accessions are sorted, so a site's id no longer depends on the order the engine listed them in.
- **`adjust_ptm_by_protein` defaults to `method="ratio"`.** The previous default, `ridge`, both
  discarded every site with two or fewer paired observations and shrank its slope by
  `Sxx / (Sxx + alpha)`; with the hardcoded `alpha=100` and proteomics-scale variance that left a
  few percent of the slope, so the residual reduced to centring each site and no protein correction
  happened. `ridge` remains available and `alpha` is now reachable as `ridge_alpha`.
- **Adjustment no longer drops the sites it could not adjust.** The adjusted values replace the
  matrix that was read — `.X`, or `layers[layer]` when given — matching `log2_transform`,
  `normalise` and `correct_batch_effect`, so tools that default to `.X` see the adjusted data. A
  site without a valid denominator is set to `NaN` rather than left holding its raw abundance, so
  residuals and raw abundances never share a matrix. Every site gains `var["adjustment_status"]`,
  `var["denominator_group"]` and `var["is_protein_adjusted"]`, and the per-reason counts are logged
  — including a distinct status for accessions missing from the global FASTA, which means the two
  searches used different databases rather than that the protein went undetected.
- **`to_ptm`'s `modification` is matched as a whole tag and accepts several.** It is the tag exactly
  as written in `peptide` (`"[+79.9663]"`, `"(UniMod:21)"`), optionally qualified by its residue
  (`"S[167]"`), or a list of them summarised into one modality — FragPipe writes pS, pT and pY as
  three different residue masses. **Breaking**: matching is by equality with a whole tag, not by
  substring, so a fragment such as `"79.97"` is rejected. A modification that matches nothing now
  raises an error listing the tags the data does contain, instead of an unrelated pandas error.
- **`to_ptm` reports the peptide–protein matches the attached FASTA cannot reproduce.** An accession
  the FASTA does not hold, or whose sequence does not contain the peptide, is dropped from the site
  — silently until now, although it both loses sites and can turn a site whose accessions should
  span two protein groups into an adjusted one. The counts and examples are now a `WARNING`, with
  how many modified peptidoforms produced no site at all; missing contaminant accessions (`Cont_`)
  are reported at `INFO`, since search engines add contaminant entries a user FASTA routinely lacks.
- **`to_ptm` defaults to `agg_method="median_polish"`.** It models a per-peptidoform effect, so a
  site's value no longer moves when the set of peptidoforms supporting it changes between samples;
  for a site backed by a single peptidoform it is identical to `median`. Linear-looking input is
  warned about, since the additive rollups require log space.

### Fixed

- **The wheel contains only the `msmu` package.** Package discovery no longer includes the
  repository's data, documentation, tests or local scratch files in the installable wheel.
- **Tied PEPs receive the same target-decoy q-value.** Q-values are calculated at PEP-group
  boundaries, so equal-PEP rows no longer depend on their input order. Existing q-values and
  membership at a q-value cutoff can change.
- **Missing sample-group labels are rejected before normalisation.**
  `normalise(group_obs=...)` no longer silently processes incomplete groups.
- **Filter masks and decoys stay consistent.** Missing source values do not pass comparisons;
  unknown axes, missing requested filters and absent decoy conditions fail explicitly instead of
  partially filtering the data.
- **`apply_sdrf_to_obs(set_index=...)` carries the obs rename into `obsm`.** The obs filter that
  `add_filter` records in `obsm["filter"]` kept the old observation labels after the rename, and the
  next copy of the modality failed with "value.index does not match parent's obs names". That is
  the ordinary TMT order — blank channels have no sample name to index by, so they are filtered out
  first and the observations renamed afterwards — so every TMT run that named its samples hit it.
- **PTM site positions no longer count the letters inside modification tags.** `to_ptm` located a
  site by counting every letter before the modification, so each tag with letters in it —
  DIA-NN's `(UniMod:4)`, MaxQuant's `(Oxidation (M))` — pushed every later site further along the
  protein. Positions were right only for Sage's mass notation. Oxidised and unoxidised forms of one
  phosphopeptide split into two sites, and two genuinely different sites could merge into one.
  Peptides are now parsed into residues and tags, and each parse is checked against
  `stripped_peptide`; a notation msmu cannot read raises instead of producing misplaced sites. A
  target modification on the peptide N-terminus, which crashed with `IndexError`, is now placed on
  residue 1.
- **`modified_protein` keeps accessions that contain `|`.** It was cut from the site label at the
  first `|`, so a GENCODE or NCBI `gi|…` accession was truncated and its sites could never find a
  denominator in `adjust_ptm_by_protein`, which resolves from this column.
- **PSM counts are no longer multiplied by a site's accession count.** `to_ptm` summed `count_psm`
  after exploding each peptidoform over its accessions, inflating the count by that many times.
- **Matrix rollups no longer try to aggregate the grouping column.** `median_polish` and `directlfq`
  received the PTM path's `protein_site` column alongside the sample columns and failed on it.
- **`normalise` documentation** — the method list now includes `median_center`, and the
  how-it-works page no longer claims `method` defaults to `"median"` (it is required).

### Removed

- **`msmu.setup_logger` is no longer exported from the package root.** **Breaking** for callers
  importing it directly; default import-time console logging remains configured internally.
- **`infer_protein(propagated_from=...)`.** It copied another dataset's `peptide_map` and
  `protein_map` onto the container, and raised if any peptide was missing from the copied map — so it
  only ever ran when the target held no peptide the source lacked, which in practice meant the same
  data. Its one documented use, carrying a global dataset's grouping onto PTM data, is gone: PTM
  denominators are now resolved from the global `protein_map` directly. **Breaking**: passing
  `propagated_from` raises `TypeError`; drop the argument and pass the global `MuData` to
  `adjust_ptm_by_protein` instead.

### Notes

- Sites whose accessions span two or more *quantified* global protein groups are reported but left
  unadjusted. Their measured signal is a sum over those groups, and protein rollup values carry a
  per-protein offset that makes them incomparable across groups, so neither picking one group nor
  summing them yields a valid denominator. Accessions that the global dataset could not tell apart
  are a single group and remain adjustable.

## [0.3.2] - 2026-09-04

### Fixed

- **MuData 0.4 compatibility** — package initialisation and readers no longer call the removed
  `mudata.set_options`; the supported dependency range is now `mudata>=0.4.1,<0.5`.
- **Pandas 3 string metadata remains categorical** — `to_categorical` now handles both object and
  string dtypes while preserving missing values, so merged dataset labels support the `.cat`
  accessor again.
- **Plotly 7 map templates render correctly** — the default template uses `layout.map` instead of
  the legacy Mapbox layout entry.

### Changed

- **GitHub Actions use the current checkout and Python setup runtimes**, avoiding their Node.js 20
  deprecation warnings.
- **Pull requests are no longer tested a second time after merging** — `dev` and `main` remain PR
  targets, while `push` runs are reserved for release tags.

## [0.3.1] - 2026-08-11

### Fixed

- **Protein groups were destroyed when preprocessing a container read back from `.h5mu`** — saving
  stores `var` string columns as categorical, and on pandas 3 `.str.split` over a categorical
  returns the *repr* of the split list, so the following `explode` did nothing:
  `infer_protein` reported `protein_group` as `"['P0C7N9', 'D3Z016']"`, and the PTM path, which
  explodes twice, shredded it further into fragments like `"['A"`. An uninterrupted
  read-to-analysis run was unaffected, but any path through disk was — including
  `infer_protein(propagated_from=...)` and the PTM workflow's global reference container.

### Changed

- **Protein mapping and summarisation group only over values the data contains.** They previously
  opted into `groupby(observed=False)`, which emits a group for every unused category of a
  categorical key — an empty `uns['peptide_map']` entry and a phantom feature row quantified as `0`
  rather than missing. No route to that state through the public API is known, so this is hardening;
  it also matches pandas 3's own default.

## [0.3.0] - 2026-08-11

The headline changes are limma moderated-t differential expression (now the default), model-based
protein rollups, polars-native readers with sparse block-diagonal storage, SDRF-driven sample
metadata, one canonical accession form across readers, and sparse-in / sparse-out preprocessing.

### Added

- **limma moderated-t DE** (`stat_method="limma"`) — an empirical-Bayes engine with power at the
  three-to-four replicates typical of proteomics, where the permutation null is degenerate. Covers
  interaction / difference-in-differences and covariate designs; validated against R limma.
- **`p_adjust`** — selectable multiple-testing correction (R's `p.adjust` family), shared by both DE
  engines; the default `"auto"` keeps each engine's native behaviour.
- **Rollup methods `median_polish` and `directlfq`** for `to_protein` / `to_ptm` — both model
  per-peptide response factors, so every observed peptide contributes instead of a top-N subset.
  Both work in log2 space and drop fully-missing rows first.
- **Sparse block-diagonal `.X`** — DIA-NN precursors and `split_tmt` output keep only observed cells,
  where a dense pivot spends most of its memory on cells that can never be filled.
  `_core/_blockdiag.py` gives every consumer a sparse-aware path so absent cells stay NaN rather than
  reading as measured zeros: `log2_transform`, `normalise`, `scale_data`, `adjust_ptm_by_protein`,
  `correct_batch_effect`, `collapse_obs`, `split_tmt`, the `to_peptide` / `to_protein` / `to_ptm`
  rollups, `run_de`, `corr`, `pca`, `umap`, every `mm.pl.*` plot, and the exporters.
- **SDRF sample metadata** — `attach_sdrf` keeps the validated SDRF immutable in `uns`, where it
  survives `split_tmt` / `collapse_obs`; `apply_sdrf_to_obs` projects key-functional columns onto
  `obs` on demand, matching TMT channels or data files automatically.
- **`contaminant` column from every reader** (previously Sage and MaxQuant only).
- **`collapse_obs`** — aggregate observations such as technical replicates into one sample.
- **`normalise(method="total_sum")`** — constant-sum normalisation for per-sample loading
  differences, previously an unimplemented stub.
- **Grouped normalisation (`group_obs` / `group_var`)** — level plexes, batches or fractions among
  themselves before comparing them.
- **Automatic abundance-scale restore after batch correction** — correction subtracts, so the result
  no longer reads as an abundance; the per-feature scale is restored automatically (IRS for `gis`).
  A fully block-diagonal matrix is deliberately left reference-relative, ready to roll up.
- **`read_delpi`, `read_sdrf`, `write_pin`, io-level `add_quant`**, plus direct `DataFrame` inputs
  and `drop_search_result` for memory control.
- **`ndarray` support for `obsm` embeddings.**

### Changed

- **BREAKING — limma is the default DE engine**, so the default path can return significance at
  proteomics sample sizes. It requires an explicit `expr`; use a permutation method for "vs all
  other groups".
- **BREAKING — the permutation engines always permute.** `n_resamples` is a positive shuffle count
  (default `1000`), not an on/off switch.
- **BREAKING — the fold-change measure follows the test** (`welch` / `student` / `limma` mean-based,
  `wilcoxon` median-based), so effect size and significance describe the same quantity; previously
  `welch` tested the mean but reported a median fold change.
- **BREAKING — `min_pct` defaults to `0.0`** (estimability only). The old `0.5` silently dropped
  low-coverage features, disproportionately the significant ones; raise it from the coverage you
  observe (`pct_ctrl` / `pct_expr`), or pass `0.5` to restore the old default.
- **`run_de` restructured into explicit stages** (validation → test → fold change → fold-change
  guidance line) behind a shared engine interface, so the permutation-null guidance line
  (`fc_pct_*`) is computed independently of the engine and now applies to limma as well. It is drawn
  only for plain two-group main effects, not for interaction or covariate-adjusted contrasts.
- **BREAKING — one canonical accession form, `[rev_][Cont_]<accession>`.** Contaminant detection
  assumed a single spelling of the marker, so recognition depended on which contaminant FASTA the
  search used. Markers (`contam_`, `Cont_`, `CON__`) are now matched position-independently: the
  database field anywhere (decoy tags vary per engine and are a Sage config value, so they are never
  enumerated), the accession field from the start only, and the protein-name field never — so a real
  CONA_CANLI is not misread. A self-duplicated accession stays distinguishable
  (`Cont_P07339;P07339`). `parse_uniprot_accession_group` returns the flag with the accession, so
  readers no longer re-match markers on parsed strings. Removal behaviour is unchanged: the flag is
  recorded, dropping is left to protein-level evidence.
- **BREAKING — MaxQuant and FragPipe emit bare accessions** (`P10000`, not `sp|P10000|X0_HUMAN`),
  matching every other reader so accessions are comparable across engines. MaxQuant still takes its
  contaminant flag from its own "Potential contaminant" column — an explicit engine annotation
  outranks re-deriving one from a string.
- **BREAKING — `normalise(fraction=True)` is now `group_var="filename"`.** The parameters are named
  for what they do (normalise within an obs / var column group) rather than for one instance of it.
  `fraction` and the interim `batch_key` / `fraction_key` remain as warning aliases. `method` is
  also validated at runtime and typed as a `Literal`.
- **Normalisation, scaling and batch correction are sparse-in → sparse-out**, so a sparse container
  no longer reverts to dense at the first preprocessing step. Per-sample methods rescale blocks in
  place; `quantile`, `scale_data` and the NaN-preserving batch methods (`gis`, `median_center`,
  `continuous`) densify to compute but re-sparsify, since they leave the observed-cell pattern
  intact. ComBat stays dense — it replaces the whole array and may fill NaN. Each method's dense and
  sparse behaviour now lives together on the `Normalisation` object.
- **BREAKING — TMT channel labels in `obs` are `TMT126`-style**, so `obs` lines up with SDRF
  `comment[label]` without a translation table. LFQ is unchanged.
- **SDRF-driven `split_tmt`.** `split_tmt(map=None)`, the default, derives the filename → set map
  from the attached SDRF (`comment[data file]` → `set_key`, default
  `comment[sample preparation batch]`; any per-file-constant column may be named, since SDRF has no
  dedicated set column) and records the key in `uns`. `apply_sdrf_to_obs` reads it back and builds
  the `[comment[label], set_key]` composite automatically, so attach → split_tmt → apply needs no
  manual `on`.
- **Readers are polars-native and much lighter** — import peak memory, not analysis, was the limit on
  study size. `.X` is float32 throughout; passing a `DataFrame` still works.
- **BREAKING — public API relocations**, so each function sits where it belongs: `split_tmt` moves to
  `mm.pp` (now on the `psm` modality, emitting a sparse matrix), `add_quant` to `mm.io`. A `_core/`
  package holds shared helpers and plotting is split behind a facade.
- **BREAKING — Python >= 3.12, anndata >= 0.13.0, mudata >= 0.3.10** (the combination that writes
  `.h5mu` correctly on the pandas 3 stack), with new required dependencies polars, directlfq and
  sdrf-pipelines.
- **The plot style is applied per figure** instead of mutating Plotly's global default at import;
  `set_templates()` remains an explicit opt-in.
- **Batch-correction logging is per step** — `gis()` warns which features have no reference and
  become NaN, the restore step reports only what it restored.

### Removed

- **BREAKING — `measure` and `fdr` parameters of `run_de`.** The central tendency follows
  `stat_method` and the q-value method follows the engine; the correction family is now `p_adjust`.
- **BREAKING — the parametric two-sample path** (`n_resamples=None`), superseded by
  `stat_method="limma"`, which moderates the per-feature variance as well.
- **BREAKING — `rescale` parameter of `correct_batch_effect`**, replaced by automatic per-feature
  restore. There is deliberately no replacement knob — restoring against a feature's own level on a
  block-diagonal matrix would undo the correction.
- **BREAKING — `get_modality_dict` and `get_label` exports from `mm.utils`** (internal helpers).

### Fixed

- **Contaminants from the Hao Lab universal FASTA were never flagged** — the Sage reader matched the
  literal `contam_`, missing `sp|Cont_P00722|BGAL_ECOLI`-style entries entirely.
- **Decoys of contaminants lost their marker** (`rev_contam_…` → `rev_P02769`), so targets and their
  decoys could not be removed together — an asymmetric removal biases target-decoy competition.
- **FASTA annotation returned blank on MaxQuant and FragPipe data** — `protein_info` is keyed by
  accession, so unparsed identifiers missed every lookup and Gene / Description / Organism came back
  empty.
- **Filename extension stripping handled only one extension**, leaving `x.mzML.gz` / `x.wiff.scan`
  with a dangling suffix that failed to match SDRF or sample metadata; `add_quant` hard-coded
  `.mzML` and no-op'd on `.raw` / `.d` / `.wiff`. One shared extension list now drives all stripping.
- **`add_quant` destroyed an existing peptide modality** — running `to_peptide` first left it
  discarding `var` and `uns`, so downstream `to_protein` / DE had no identifications. It now fills
  quantification onto the existing axes (and casts to float32, so either ordering converges).
- **Reader correctness** — decoy columns, required `score` / `PEP` / `purity` columns, file-type and
  path handling, Sage `scannr` parsing (a non-`scan=` token now raises instead of yielding a wrong
  scan number), and FragPipe null `Spectrum` values.
- **`.h5mu` writing of reader output** — `varm` names containing `/` (forbidden in an HDF5 key) are
  sanitised and nullable / Arrow-backed string columns are now writable, so saving a freshly read
  container no longer fails.
- **`add_filter` accepted duplicate filter names**, letting one filter silently shadow another.
- **`split_tmt` operated on the `feature` modality instead of `psm`.**

[Unreleased]: https://github.com/bertis-informatics/msmu/compare/v0.4.5...dev
[0.4.5]: https://github.com/bertis-informatics/msmu/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/bertis-informatics/msmu/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/bertis-informatics/msmu/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/bertis-informatics/msmu/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/bertis-informatics/msmu/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/bertis-informatics/msmu/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/bertis-informatics/msmu/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/bertis-informatics/msmu/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/bertis-informatics/msmu/compare/0.2.10...v0.3.0
