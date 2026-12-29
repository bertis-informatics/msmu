# Summarization

The term summarization refers to aggregating identification features and quantitative values as data move from one hierarchical level to the next (i.e., PSM/precursor -> peptide -> protein).

Summarization functions are provided as `to_*` methods, such as [`to_peptide()`](../reference/pp/to_peptide.md), [`to_protein()`](../reference/pp/to_protein.md), and [`to_ptm()`](../reference/pp/to_ptm.md).

## What summarization does

The summarization process generally involves:

1. **Feature selection**  
   Selecting features to include in the aggregation based on criteria such as peptide type (unique/shared), precursor isolation purity, or abundance.
2. **Intensity aggregation**  
   Aggregation of quantification values; see [Aggregation methods](#aggregation_methods).
3. **Computing identification confidence scores (PEP, q-value) at the new level when possible.**  
   Calculating PEP and q-values for the aggregated features using appropriate methods.

## Aggregation methods

`agg_method` selects how quantification values are combined.

**Column-wise reductions** — `median`, `mean` and `sum` combine each sample's features independently. A group with no observed value in a sample is `NaN`, `sum` included.

**Matrix rollups** — `median_polish`, `directlfq` and `robust` fit the feature-by-sample block of a group as a whole, with a response factor per feature, so a value does not jump when a different set of features is observed in a sample. They need log2 values ([`log2_transform`](../reference/pp/log2_transform.md) first).

- `median_polish`: Tukey's median polish, as R's `stats::medpolish` used by MSstats ([Choi et al. (2014)](#ref-choi-2014)).
- `directlfq`: the DirectLFQ rollup ([Ammar et al. (2023)](#ref-ammar-2023)).
- `robust`: the robust summarization of [Sticker et al. (2020)](#ref-sticker-2020), a Huber M-estimation of the same additive model, the same method as `MsCoreUtils::robustSummary`. A protein's level is the mean of its peptides' levels, so one weak peptide lowers it: read the values of different proteins against each other as a rough rank only.

### The default

Left out, `agg_method` is chosen from the data, and the choice is logged:

| Data | Rollup used |
|---|---|
| Log2 values of two or more samples, label-free or TMT | `robust` |
| Values that look like linear intensities, or a single sample | `median` |

`robust` is the default because peptides seen in one condition only (a bait, a protein switched on in one group) cannot outvote the peptides that link the conditions:

| | SEN1 | SEN2 | SEN3 | TET1 | TET2 |
|---|---|---|---|---|---|
| pep1 | 15 | 15 | 15 | 24 | 24 |
| pep2 | -- | -- | -- | 24 | 24 |
| pep3 | -- | -- | -- | 22 | 22 |

`median_polish` gives a fold change of 0; `robust` and `directlfq` give TET − SEN = 9, the difference pep1 shows.

### When a value is `NaN`

`median_polish` and `robust` compare samples through the peptides they share. A sample no peptide links to the others is `NaN`, and when the samples split into groups that share no peptide only the largest group is kept, so any two values of a protein can be compared. In `median_polish` a peptide quantified in one sample sets the level but not the differences, where R's `medpolish` counts it as "no change". `directlfq` reports every sample, as DirectLFQ does.

## Evidence counts

The rollups count the evidence behind each feature in `.var`:

| Level | Column | Counts |
| --- | --- | --- |
| peptide | `count_psm` | PSMs (DDA, TMT) |
| peptide | `count_precursor` | precursors (charge states) |
| peptide | `count_run` | runs identifying the peptide |
| peptide | `count_psm_quantified`, `count_precursor_quantified` | PSMs (DDA, TMT) or precursors (DIA) used for the quantification |
| protein | `count_psm` | sum of the peptides' `count_psm` |
| protein | `count_stripped_peptide` | distinct peptide sequences |
| protein | `count_peptide_quantified` | peptides used for the quantification |
| protein | `count_run` | runs identifying any of the protein's peptides |
| protein | `residual` | median absolute residual of the peptides around the protein profile (log2); 0 for a single peptide |

The quantification counts are also layers of the shape of `.X` (`count_psm` or `count_precursor`, and `count_peptide`): `protein.layers["count_peptide"] == 1` marks a value resting on one peptide.

## Identification q-values

With `calculate_q=True` and decoys in `.var`, [`to_peptide()`](../reference/pp/to_peptide.md) and [`to_protein()`](../reference/pp/to_protein.md) take each feature's best PEP and calculate target–decoy q-values: `FDR = min(1, (D + 1) / T)`, cumulated over increasing PEP, then the reverse cumulative minimum. Features with exactly equal PEP get the same q-value.

## Summarize PSMs to peptides

[`to_peptide()`](../reference/pp/to_peptide.md) aggregates the `psm` modality by `peptide` (modified peptide) into a `peptide` modality.

A matrix rollup works on features built inside the call: label-free PSMs are combined per peptide and charge into precursors; TMT PSMs are each a feature, rolled up within their plex, so align the plexes afterwards (e.g. with [`correct_batch_effect()`](../reference/pp/correct_batch_effect.md)). For DDA label-free data the quantity usually comes per peptide from a separate quantifier, so there is nothing to roll up here.

In TMT studies, `purity_threshold` (commonly `0.7`) leaves PSMs of low precursor isolation purity out of the quantification; compute it first with [`compute_precursor_isolation_purity()`](../reference/tl/compute_precursor_isolation_purity.md). `top_n` keeps the top-ranked features per peptide. Both affect the quantification only, not the identification columns.

```python
mdata = mm.pp.to_peptide(
    mdata,
    agg_method=None,                 # default: chosen from the data
    purity_threshold=0.7,            # for TMT data
    top_n=None,                      # default
    rank_method="median_intensity",  # default
    calculate_q=True,                # default
    )
```

## Summarize peptides to proteins

[`to_protein()`](../reference/pp/to_protein.md) needs `protein_group` and `peptide_type` from [`infer_protein()`](../reference/pp/infer_protein.md) (see [Protein inference](inference.md)).

By default (`shared_peptide="discard"`) only unique peptides are rolled up. `shared_peptide="keep"` also rolls up the shared peptides, as rows named by their group string (`A,B;C`); the protein `.var` carries `peptide_type`, so filter on it to return to the unique rows before [`adjust_ptm_by_protein`](../reference/pp/adjust_ptm_by_protein.md).

Every peptide of a group is used by default; leave `top_n` unset with a matrix rollup so that all peptides inform the estimate. `n_jobs` spreads the groups over worker processes without changing the result; a `.py` script that sets it needs its code under `if __name__ == "__main__":` on macOS and Windows.

```python
mdata = mm.pp.infer_protein(mdata)
mdata = mm.pp.to_protein(
    mdata,
    agg_method=None,                 # default: chosen from the data
    top_n=None,                      # default
    calculate_q=True,                # default
    n_jobs=1,                        # default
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

`agg_method` follows [the default](#the_default); a sample whose peptidoforms for a site were all quantified in that sample alone is left `NaN`.

```python
mdata = mm.utils.attach_fasta(mdata, fasta_file="fasta/file/path.fasta")

mdata = mm.pp.to_ptm(
    mdata,
    modi_name="phospho",
    modification="[+79.9663]",
    agg_method=None,            # default: chosen from the data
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
