# Summarization

The term summarization refers to aggregating identification features and quantitative values as data move from one hierarchical level to the next (i.e., PSM/precursor -> peptide -> protein).

Summarization functions are provided as `to_*` methods, such as [`to_peptide()`](../reference/pp/to_peptide.md), [`to_protein()`](../reference/pp/to_protein.md), and [`to_ptm()`](../reference/pp/to_ptm.md).

## What summarization does

The summarization process generally involves:

1. **Feature selection**  
   Selecting features to include in the aggregation based on criteria such as peptide type (unique/shared), precursor isolation purity, or abundance.
2. **Intensity aggregation**  
   Aggregation of quantification values with either a column-wise reduction (`median`, `mean`, `sum`) or a matrix rollup that models per-feature response factors (`median_polish`, `directlfq`, `robust`). See [Aggregation methods](#aggregation_methods) below.
3. **Computing identification confidence scores (PEP, q-value) at the new level when possible.**  
   Calculating PEP and q-values for the aggregated features using appropriate methods.

## Aggregation methods

The `agg_method` argument selects how quantification values are combined. Two families are available.

### The default

Left out, `agg_method` is chosen from the data, the same way in [`to_peptide`](../reference/pp/to_peptide.md), [`to_protein`](../reference/pp/to_protein.md) and [`to_ptm`](../reference/pp/to_ptm.md), and the choice is logged:

| Data | Rollup used |
|---|---|
| Label-free, log2 values, two or more samples | `robust` |
| Values that look like linear intensities (above 64) | `median`; apply [`log2_transform`](../reference/pp/log2_transform.md) first to get `robust` |
| A single sample | `median` |
| TMT | `median` (`median_polish` in `to_ptm`), as before |

A matrix rollup is the default because a column-wise reduction moves with the set of features observed in each sample: where the brighter charge state of a peptide, or the brighter peptides of a protein, are missing in one sample, a median drops there although nothing changed. `robust` is the matrix rollup used because it keeps a difference carried by few linking peptides (see [Peptides seen in one condition](#peptides_seen_in_one_condition)). A matrix rollup models differences between samples on an additive scale, so it does not apply to linear intensities or to one sample. TMT keeps its earlier defaults until the matrix rollups have been checked on TMT data. An `agg_method` given by name is always used as given.

The price of the default is that a sample which no feature links to the others is `NaN` where a median reports a number: that number is on the scale of whichever feature happened to be observed, so it could not be compared with the other samples.

**Column-wise reductions** — `median`, `mean`, and `sum` collapse each sample's features independently. They make no assumption about the relationship between features and are available at every level ([`to_peptide`](../reference/pp/to_peptide.md), [`to_protein`](../reference/pp/to_protein.md), [`to_ptm`](../reference/pp/to_ptm.md)).
A group with no observed value in a sample is `NaN` under every method, `sum` included: a sum over no observation is a missing value, not an intensity of 0.

**Without quantification** — a modality whose `.X` is `None` (a PSM table of identifications only) is summarized on its identifications alone: PEP, q-value and counts are aggregated as usual and the new level's `.X` is `None` too. `top_n` needs intensities to rank by and is refused there.

**Matrix rollups** — `median_polish`, `directlfq` and `robust` treat the feature-by-sample block of a protein group as a whole matrix and estimate a per-sample protein profile while accounting for the fact that different peptides ionize with different efficiencies (per-peptide "response factors"):

- `median_polish` fits Tukey's additive model `value = overall + peptide_effect + sample_effect + residual` by iteratively sweeping out row and column medians; the per-sample estimate is `overall + sample_effect`. This follows R's `stats::medpolish`, the protein summarization used by MSstats ([Choi et al. (2014)](#ref-choi-2014)), except in how peptides missing from some samples are treated; see [Missing values in median polish](#missing_values_in_median_polish) below.
- `directlfq` applies the DirectLFQ rollup ([Ammar et al. (2023)](#ref-ammar-2023)): it aligns each peptide's intensity trace onto a common within-group scale and takes the per-sample median of the aligned traces. DirectLFQ is MaxLFQ-inspired but a *distinct* algorithm from the classical MaxLFQ pairwise-ratio least-squares, so the two are correlated, not identical.
- `robust` fits the same additive model by Huber M-estimation (iteratively reweighted least squares, tuning constant 1.345, MAD scale, as R's `MASS::rlm`), the robust summarization of [Sticker et al. (2020)](#ref-sticker-2020) and `MsCoreUtils::robustSummary`. Every peptide carries its own effect in one joint fit, so peptides seen in one condition only (a bait, a protein switched on in one group) inform the differences among the samples they are seen in and cannot outvote the peptides that link the conditions; see [Peptides seen in one condition](#peptides_seen_in_one_condition). It follows `robustSummary` (the level is the mean peptide effect, not the median one of `median_polish`, so the two differ by a constant per protein) with two exceptions. The scale leaves out the values the model fits exactly whatever they are (the only value of a peptide or of a sample, or the one value joining two blocks of samples): their residuals are zero by construction, and counted in they shrink the scale until the weights rest on rounding error. And samples are kept or set to `NaN` by the same comparability rules as `median_polish`, where `robustSummary` reports inestimable samples without a check. On proteins without such values and with every sample linked, the result equals `robustSummary` to rounding error; `MsCoreUtils::robustSummary` on the log2 peptide-by-sample matrix of one protein reproduces it.

At the peptide-to-protein step ([`to_protein`](../reference/pp/to_protein.md) and [`to_ptm`](../reference/pp/to_ptm.md)) the features are the peptides. [`to_peptide`](../reference/pp/to_peptide.md) accepts the matrix rollups too; see [Matrix rollups at the peptide level](#matrix_rollups_at_the_peptide_level).

**Important:** `median_polish`, `directlfq` and `robust` are additive / log-space methods and must be applied to log2-transformed data. Call [`mm.pp.log2_transform()`](../reference/pp/log2_transform.md) before summarizing with them.

### Missing values in median polish

In each column sweep, every peptide casts a vote on how far a sample sits from its own level. A peptide quantified in a single sample has nothing to compare against: its residual is exactly zero, which R's `medpolish` counts as a vote for "no difference". Where such peptides are the majority -- half of all peptides in a 1 vs 1 label-free run without match-between-runs -- both samples collapse onto the overall level and the protein reports a log2 fold change of exactly 0. `msmu` therefore applies three rules:

1. **A peptide quantified in one sample sets the protein level but does not vote on between-sample differences.**
2. **A sample that shares no peptide with the others is `NaN`.** No difference can be estimated, and a value there would read as "unchanged".
3. **When the samples split into groups that share no peptide, only the largest group is kept.** Differences inside a group are real; differences between groups are undefined. Groups tied for largest are all `NaN` -- the case of a 1 vs 1 run whose samples share no peptide.

| | WT | KO |
|---|---|---|
| pep1 | 22 | 20 |
| pep2 | 23 | -- |
| pep3 | 24 | -- |
| pep4 | -- | 19 |
| pep5 | -- | 21 |

`medpolish` gives WT = KO = 21: pep2-pep5 outvote pep1. `msmu` gives WT 23, KO 21: the difference is pep1's, and pep2-pep5 inform only the level. Without pep1 both samples would be `NaN`.

Any two non-`NaN` values of a protein are therefore on one scale, and their differences are those of `medpolish` on the peptides quantified in more than one sample -- in a 1 vs 1 run, the median log2 ratio of the shared peptides, as in MaxLFQ. A block in which every peptide is quantified in at least two samples gives exactly the `medpolish` result. The level of a protein follows Tukey's convention (the median peptide effect is zero), so it is the level of the protein's typical peptide: it compares a protein across samples, not proteins within a sample -- that needs a level corrected for protein size, which this rollup does not provide. As in MaxLFQ and DirectLFQ, a difference carried by a single shared peptide is kept (noisy, but estimable), and a peptide's absence from a sample is not used as information.

### Peptides seen in one condition

Median polish sets a sample's effect from the median residual of the peptides observed in it. A peptide seen in one condition only is centred on that condition, so it votes "no difference" there; when such peptides outnumber the peptides that link the conditions, the difference those carry is left in their residuals:

| | SEN1 | SEN2 | SEN3 | TET1 | TET2 |
|---|---|---|---|---|---|
| pep1 | 15 | 15 | 15 | 24 | 24 |
| pep2 | -- | -- | -- | 24 | 24 |
| pep3 | -- | -- | -- | 22 | 22 |

`median_polish` gives 22 in every sample, a fold change of 0; `robust` and `directlfq` give TET − SEN = 9, the difference pep1 shows. This is the pattern of a bait or of a protein enriched in one condition of an interactome. With some noise `median_polish` recovers part of the difference (about 2 here), never all of it.

## Evidence counts

Next to PEP and q-value, the rollups count the evidence behind each feature. Identification counts
use every row left after [`filter`](../reference/pp/filter.md); the purity threshold and `top_n` mask
only the quantification, so they change the quantification counts and not the identification
counts.

| Level | `.var` column | Counts |
| --- | --- | --- |
| peptide | `count_psm` | PSMs; only from a DDA or TMT `psm` modality |
| peptide | `count_precursor` | precursors: distinct charges |
| peptide | `count_run` | runs (raw files) identifying the peptide |
| peptide | `count_psm_quantified` | PSMs with a value used for the quantification (DDA, TMT) |
| peptide | `count_precursor_quantified` | precursors with a value used for the quantification (DIA, wide `precursor`) |
| protein | `count_psm` | sum of the peptides' `count_psm` |
| protein | `count_stripped_peptide` | distinct peptide sequences |
| protein | `count_peptide_quantified` | peptides with a value used for the quantification (after `top_n` and `shared_peptide`) |
| protein | `count_run` | runs identifying any of the protein's peptides, read from the `psm` (or `precursor`) modality |
| protein | `residual` | how far the protein's peptides disagree on the change between samples (see below) |

A row of a DIA `psm` modality is one run's precursor, not a spectrum, so DIA has no `count_psm`.

`residual` says whether the peptides behind a protein value tell the same story. Each
peptide's values minus the protein's values leave the peptide's own level (taken as its median
difference) and a residual; the column is the median absolute residual, in the units of `.X`
(log2 for the usual input). It is computed the same way for every `agg_method`, so it can be
compared across methods. Two peptides that rise by 2 and by 4 between two samples around a protein
value that rises by 3 give 0.5. Peptides with a single value say nothing about a change and are
left out, and a protein with nothing to measure (one peptide) gets 0, so read the column together
with `count_peptide_quantified`. It is not added for `agg_method="sum"` or without quantification.

The quantification counts are also written per sample, as a layer of the same shape as `.X`:
`count_psm` (DDA, TMT) or `count_precursor` (DIA) at the peptide level and `count_peptide` at the
protein level hold how many inputs had a value in that sample. A protein value resting on one
peptide in a sample is `protein.layers["count_peptide"] == 1` there. Without quantification
(`.X is None`) there are no quantification counts and no layers.

## Identification q-values and tied PEPs

With `calculate_q=True` and decoys in `.var`, [`to_peptide()`](../reference/pp/to_peptide.md) and
[`to_protein()`](../reference/pp/to_protein.md) use the same target–decoy calculation. Exactly equal PEP values
form one group; distinct PEP values are never rounded together. Groups are
ordered by increasing PEP, and cumulative target (`T`) and decoy (`D`) counts
are evaluated only after including an entire group:

`FDR = min(1, (D + 1) / T)`

The q-value is the reverse cumulative minimum of these group FDRs. Every target
and decoy in a group receives the same q-value, regardless of input row order.
For example, five targets and one decoy with the same PEP all receive
`q = (1 + 1) / 5 = 0.4`, wherever the decoy appears in the input. Boundaries
with no cumulative targets retain undefined (`NaN`) q-values. Missing PEPs
form a final group, preserving the previous `NaN`-last ordering.

This replaces the previous row-wise treatment of ties. For the same inputs at
one calculation step, q-values can stay the same or increase, so fewer features
may pass a given cutoff. Untied inputs keep their previous q-values. Changes to
earlier filtering can also change the inputs and results of later steps.

Existing provenance histories retain their original expected hashes and may
fail strict replay with this policy. Rerun the original workflow from its source
files with hashing enabled to record a new baseline; keep the old history for
comparison. Do not overwrite its expected hashes to make verification pass.

## Summarize PSMs to peptides

[`to_peptide()`](../reference/pp/to_peptide.md) function takes:

- `MuData` containing `psm` level modality, or a [wide `precursor` modality](data.md#wide_precursor_input) when there is no `psm`

and returns

- `MuData` with `peptide` level modality

This step aggregates PSMs and their quantification values by `peptide` (non-redundant modified peptide).
Peptide-level PEP is calculated with `best_pep` method by default and peptide-level q-values are computed using a conservative approach when decoy features are present.
For a `precursor` modality the scores are read from its `pep` layer: the best value over the peptide's precursors and runs.

For quantification aggregation, the method follows [the default](#the_default) (`robust` for label-free log2 data) unless `agg_method` names one, and an optional `top_n` argument can be used to restrict aggregation using top N (e.g., top 3) features within each peptide. Feature ranking is based on `median_intensity` unless specified otherwise. The features a matrix rollup works on at this level are described below.

### Matrix rollups at the peptide level

A peptide is often measured as several features that respond differently: charge states 2+ and 3+ of one peptide, or several PSMs of one TMT peptide. With a column-wise reduction the peptide's value jumps between samples where a different set of those features is observed. `median_polish`, `directlfq` and `robust` fit a response factor per feature instead. The features are built inside the call and are not stored:

- **Label-free PSMs** (one run each, as `mm.read` gives DIA-NN or DDA identifications): the PSMs of one peptide and charge state are combined into one precursor feature, the median of its PSMs in each run, and the precursors of the peptide are rolled up across the runs.
- **TMT PSMs**: each PSM spans the channels of its plex, so each PSM is a feature. Samples that share no PSM (the plexes) cannot be put on one scale by the model, so the rollup runs within each plex and its values in different plexes stay on different scales. Align them afterwards, e.g. with [`mm.pp.correct_batch_effect()`](../reference/pp/correct_batch_effect.md).
- **A wide `precursor` modality**: each precursor is a feature.

For DDA label-free data, the quantity usually comes per peptide from a separate quantifier (Sage `lfq.tsv`, FlashLFQ, IonQuant) and PSMs carry no intensities, so there is nothing to roll up at this step. Both rollups keep their own behaviour here; for example, `directlfq` returns `NaN` for a single precursor observed in one sample only, as DirectLFQ does. The matrix rollups need log2 values, and `n_jobs` spreads them over worker processes without changing the result.

In TMT studies, PSMs with low precursor isolation purity may be excluded prior to quantification aggregation to remove spectra with low quantitative accuracy. Precursor isolation purity should be computed with [`mm.tl.compute_precursor_isolation_purity()`](../reference/tl/compute_precursor_isolation_purity.md) before calling [`to_peptide()`](../reference/pp/to_peptide.md). A `purity_threshold` (commonly `0.7`) can be applied during aggregation.

Note that filtering by `top_n` or `purity_threshold` affects quantification aggregation only and does not modify identification feature aggregation.

`top_n` ranks the features that pass `purity_threshold`, so a masked PSM never takes a place. Features tied in score are ordered by `pep` (lower first) and then by their order in the table, so each group keeps exactly `n` features when it has that many observed; a feature with no observed value is not ranked.

```python
mdata = mm.pp.to_peptide(
    mdata,
    agg_method=None,                # default: chosen from the data, see "The default"
    purity_threshold=0.7,           # for tmt data
    top_n=None,                     # default
    rank_method="median_intensity",  # default
    layer=None,                     # default; read from .X, or name a layer to summarize instead
    calculate_q=True,               # default; set False to skip peptide-level PEP/q-value
    )
```

## Summarize peptides to proteins

[`to_protein()`](../reference/pp/to_protein.md) function takes:

- `MuData` containing `peptide` modality with inferred `protein_group` and `peptide_type`

  and returns:

- `MuData` with `protein` level modality

Protein-level summarization requires the `protein_group` and `peptide_type` columns, which are generated by [`mm.pp.infer_protein()`](../reference/pp/infer_protein.md) from peptide-level data.
Details are provided in the [Protein inference](inference.md) section. Briefly:

- `protein_group` contains the inferred proteins for each peptide.
- `peptide_type` indicates whether a peptide is "unique" or "shared".

By default (`shared_peptide="discard"`) only "unique" peptides are rolled up, so every protein row
is a group with evidence of its own. `shared_peptide="keep"` rolls up every `protein_group`, the
shared peptides as rows named by their group string (`A,B;C`; an engine's `P1;P2` with
`infer_protein(method="engine")`), which gives the engine's own protein table its shape. Either way
the protein `.var` carries `peptide_type`, so a kept result is reduced to the unique rows with
`mm.pp.filter(mdata, modality="protein", on="var", column="peptide_type", keep="eq", value="unique")`.
q-values are estimated over the rows returned. [`adjust_ptm_by_protein`](../reference/pp/adjust_ptm_by_protein.md)
and `select_repr_protein` expect rows of unique peptides, so filter a kept result before them.

As in peptide-level aggregation, protein group level `pep` and `q_value` are computed when possible.

By default every unique peptide of a protein group contributes to quantification. Set `top_n` (e.g., `top_n=3`, ranked by `median_intensity`) to restrict the rollup to the top-ranked peptides; note that the ranking skips missing values, so it favors peptides observed in few samples.

Beyond the column-wise reductions, [`to_protein`](../reference/pp/to_protein.md) also accepts the matrix rollups `median_polish`, `directlfq` and `robust`, which estimate a per-sample protein profile from the whole peptide-by-sample block while accounting for per-peptide response factors (see [Aggregation methods](#aggregation_methods)). They require log2-transformed input, so run [`mm.pp.log2_transform()`](../reference/pp/log2_transform.md) first. Leave `top_n=None` with them so that all peptides inform the estimate.
Each protein group is rolled up on its own, so `n_jobs` (e.g., `n_jobs=4`) spreads the groups over worker processes; the result does not depend on it. Worker processes are started by re-importing the calling script on macOS and Windows, so a `.py` script that sets `n_jobs` needs its code under `if __name__ == "__main__":` (a notebook does not).

```python
# Infer protein group from mdata (containing peptide modality)
mdata = mm.pp.infer_protein(mdata)

# Summarize peptides to protein group
mdata = mm.pp.to_protein(
    mdata,
    agg_method=None,                # default: chosen from the data; or "median", "mean", "sum", "median_polish", "directlfq", "robust"
    top_n=None,                     # default; e.g., 3 to keep the top three peptides
    rank_method="median_intensity",  # default
    layer=None,                     # default; read from .X, or name a layer to summarize instead
    calculate_q=True,               # default; set False to skip protein-level PEP/q-value
    n_jobs=1,                       # default; worker processes for median_polish / directlfq / robust
    )
```

## Summarize modified peptides to PTM sites

To summarize modified peptide into post-translational modification (PTM) sites, [`to_ptm()`](../reference/pp/to_ptm.md) uses the subset of peptides that contain the specified modification and then performs several steps to assign PTM positions at the protein level.

Internally, the function performs:

1. Parsing each modified peptide into residues and their modification tags, and keeping the peptidoforms that carry a target modification
2. Assigning peptide-level site labels from the positions of the residues that carry it
3. Exploding peptides to their own accessions for per-protein site labeling
4. Mapping the site to the corresponding position in each protein
5. Grouping by modified peptide and peptide-site combination
6. Merging site metadata with peptide-level quantification

A site's position counts residues only: everything inside a modification tag's brackets is tag
text, however many letters it holds, so `AC(UniMod:4)M(UniMod:35)PSGS(UniMod:21)YTK` and
`AC[+57.0215]M[+15.9949]PSGS[+79.9663]YTK` both put the phosphate on residue 7. A tag written before
the first residue (an N-terminal modification) belongs to residue 1. Every parse is checked against
the peptide's `stripped_peptide`, and a notation `msmu` cannot read raises rather than yield misplaced
sites.

Sites are localized from the accessions in the peptide's `proteins` column, not from an inferred
`protein_group`, so a site id depends only on the peptide and the FASTA — the same PTM data yields
the same sites whether or not it was processed alongside a global dataset.

[`to_ptm()`](../reference/pp/to_ptm.md) function takes:

- `MuData` containing `peptide` modality and attached FASTA file

and returns:

- `MuData` with `ptm_site` level modality

A FASTA file is required because PTM sites must be mapped to protein-sequence coordinates. FASTA can be attached using [`mm.utils.attach_fasta()`](../reference/utils/attach_fasta.md).

Attach **the FASTA the search used**. The search engine found each peptide in the sequence it
reports, so an accession the attached FASTA does not hold — or a sequence of it that does not
contain the peptide, as after a database release change — is a match [`to_ptm`](../reference/pp/to_ptm.md) cannot reproduce. Such
accessions are dropped: sites are lost, and a site that should have been reported as spanning two
protein groups can be adjusted as if it were unambiguous. [`to_ptm`](../reference/pp/to_ptm.md) counts these and warns, naming
examples. Contaminant accessions (`Cont_`) are reported at `INFO` instead, since search engines add
contaminant entries a user FASTA routinely lacks. Site positions are always coordinates in the
attached FASTA.

The argument `modi_name` determines the modality name (e.g., "phospho" -> "phospho_site"). The
`modification` argument is the modification tag exactly as it appears in the `peptide` column,
brackets and case included, or a list of tags to summarize into one modality. A tag may be qualified
by its residue (`"S[167]"`) to match that residue only. Tags are matched exactly, not as substrings;
if nothing matches, the error lists the tags the data contains.

| Search engine | Phospho `modification` |
|---|---|
| Sage | `"[+79.9663]"` (decimals follow the search settings) |
| DIA-NN | `"(UniMod:21)"` |
| MaxQuant | `"(Phospho (STY))"` |
| FragPipe | `["S[167]", "T[181]", "Y[243]"]` (the modified residue's total mass) |

### Peptides carrying the modification on several residues

A peptidoform with the target modification on two residues is one measurement of a species that
carries both. Its change between conditions cannot be attributed to either residue — it is the same
problem a shared peptide poses in protein inference, and [`to_ptm`](../reference/pp/to_ptm.md) gives it the same answer: the
peptidoform is reported as the group it belongs to. With `multisite="combination"` (the default) it
becomes one feature named for its site set, and peptidoforms that differ only in other
modifications or missed cleavages still share a feature:

| Peptidoform | Feature |
|---|---|
| `SPGS[ph]PVLR`, `SPGS[ph]PVLRK` (missed cleavage) | `P1\|S8` |
| `S[ph]PGS[ph]PVLR` | `P1\|S5_S8` |
| `S[ph]PGS[ph]PVLR` matching two proteins | `P1\|S5_S8;P2\|S3_S6` |

Every peptidoform then feeds exactly one feature, so no measurement is tested twice, and no value is
mixed with the change of a neighboring site. `.var["count_site"]` records how many sites a feature
names; the features with `count_site == 1` are the site table built from singly modified
peptidoforms alone, which is what site-centric tools (kinase-activity inference, PhosphoSitePlus
lookups) read:

```python
site = mdata["phospho_site"]
single_site_table = site[:, site.var["count_site"] == 1]
```

A site seen only on multiply modified peptidoforms has no single-site row; it is in the combination
rows. `multisite="pool"` instead copies a multiply modified peptidoform's whole value into each of
its sites, so a site pools singly and multiply modified forms — the interpretation MaxQuant's and
Spectronaut's site tables make, and the previous default. The combination convention is that of
Spectrum Mill's phosphosite tables, TMT-Integrator's multi-site report, and MSstatsPTM.

`agg_method` can be selected among the methods described in [Aggregation methods](#aggregation_methods); the matrix rollups `median_polish`, `directlfq` and `robust` are available here as well (on log2-transformed data). With the default (`robust`; `median_polish` for TMT), a site's change between two samples comes from the peptidoforms quantified in both; a sample whose peptidoforms for that site were all quantified in that sample alone is left `NaN` rather than reported as unchanged.

```python
mdata = mm.utils.attach_fasta(mdata, fasta_file="fasta/file/path.fasta")

mdata = mm.pp.to_ptm(
    mdata,
    modi_name="phospho",
    modification="[+79.9663]",
    agg_method=None,            # default: robust (median_polish for TMT)
    multisite="combination",    # default; "pool" gives a multiply modified peptide to each site
    top_n=None                  # default
    )
```

## References

<a id="ref-choi-2014"></a>

> Choi, M., Chang, C.-Y., Clough, T., Broudy, D., Killeen, T., MacLean, B., and Vitek, O. MSstats: an R package for statistical analysis of quantitative mass spectrometry-based proteomic experiments. *Bioinformatics* 30(17), 2524–2526 (2014). [https://doi.org/10.1093/bioinformatics/btu305](https://doi.org/10.1093/bioinformatics/btu305).

<a id="ref-ammar-2023"></a>

> Ammar, C., Schessner, J. P., Willems, S., Michaelis, A. C., and Mann, M. Accurate label-free quantification by directLFQ to compare unlimited numbers of proteomes. *Molecular & Cellular Proteomics* 22(7), 100581 (2023). [https://doi.org/10.1016/j.mcpro.2023.100581](https://doi.org/10.1016/j.mcpro.2023.100581).

<a id="ref-sticker-2020"></a>

> Sticker, A., Goeminne, L., Martens, L., and Clement, L. Robust summarization and inference in proteome-wide label-free quantification. *Molecular & Cellular Proteomics* 19(7), 1209–1219 (2020). [https://doi.org/10.1074/mcp.RA119.001624](https://doi.org/10.1074/mcp.RA119.001624).
