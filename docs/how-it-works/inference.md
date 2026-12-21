# Protein inference

This page explains how `msmu` infers proteins from peptide-level features through [`msmu.pp.infer_protein`](../reference/pp/infer_protein.md).

## How proteins are inferred

Protein inference in `msmu` is performed through a series of incremental refinement steps. By modifying the initial peptide-protein relationship, proteins are grouped based on shared peptide evidence, following principles outlined in [Nesvizhskii and Aebersold (2005)](#ref-nesvizhskii-2005). The main steps are as follows:

1. **Construct initial peptide-protein graph**  
   A initial graph explaining peptide-protein relationships is constructed.
2. **Merge indistinguishable proteins**<br>
   Proteins associated with identical sets of peptides are merged into a single protein group. The protein group is named as a comma-separated list of members (`A,B`).
3. **Collapse subsettable proteins**<br>
   If the peptide set of one protein group is a strict subset of another, protein with smaller peptide set is reassigned to the protein group that has larger peptide set.
4. **Resolve subsumable proteins**<br>
   Proteins lacking unique peptides are evaluated within connected components of shared peptides. Proteins that cannot be distinguished are merged, while components without unique peptide evidence are dropped.
5. **Finalize protein group assignment**  
   After above steps, all remaining protein groups are distinguishable (i.e., having at least one unique peptide). Mappings explaining peptide-protein relationship and annotations describing how each protein was handled are stored in `mdata.uns`.

## Prepare peptide-level input

A `MuData` that has:

- A `peptide` modality containing `.var["stripped_peptide"]` and `.var["proteins"]` (semicolon-separated accessions per peptide), as [`to_peptide`](../reference/pp/to_peptide.md) writes it. Decoy peptides (`.var["decoy"] == 1`) are inferred separately.

## Run protein inference

Only the `MuData` is required.

```python
mdata = mm.pp.infer_protein(mdata)
```

## Use the engine's own protein groups

When the search engine reported protein groups and the reader carried them as
`.var["engine_protein_group"]` (DIA-NN `Protein.Group`, MaxQuant `Leading razor protein`, FragPipe
`Protein`; see [Data](data.md)), `method="engine"` takes them instead of inferring:

```python
mdata = mm.pp.infer_protein(mdata, method="engine")
```

No accession is removed and no groups are merged. The engine's group becomes `protein_group`,
written as parsimony writes a group: its members joined by `,` (DIA-NN's `P1;P2` becomes `P1,P2`).
This is the route for a DIA-NN report without decoys, where the identification q-values cannot be
estimated but the engine's groups can still be used. Sage and DelPi report no protein groups.

## Which peptides are unique

Both methods mark a peptide `unique` when no other protein group's members are a strict subset
of its group's members, and `shared` otherwise: a smaller group then explains its peptides as well.
The rule reads the group strings alone, so it gives the same answer whoever made the groups.

| Groups | `peptide_type` |
|---|---|
| parsimony `A,B`, `C` and the shared row `A,B;C` | unique, unique, shared |
| DIA-NN `P1` and `P1;P2` | unique, shared (`P1` alone explains the second row) |
| MaxQuant or FragPipe razor proteins | all unique: one protein per PSM, no row contains another |
| DIA-NN `P1;P2` and `P2;P3` with neither `P1`, `P2` nor `P3` | both unique: they overlap without one containing the other |

!!! note "PTM workflows infer proteins on the global dataset only"

    PTM data does not need [`infer_protein`](../reference/pp/infer_protein.md). [`to_ptm`](../reference/pp/to_ptm.md) localizes sites from each peptide's own
    accessions and the attached FASTA, and [`adjust_ptm_by_protein`](../reference/pp/adjust_ptm_by_protein.md) resolves a site's denominator by
    translating those accessions through the *global* dataset's `protein_map`, so the global dataset
    is the one to run [`infer_protein`](../reference/pp/infer_protein.md) and [`to_protein`](../reference/pp/to_protein.md) on. Protein groups are a judgment derived
    from one dataset's peptide evidence, so keeping them on the side that produced them means a PTM
    peptide the global run never observed — the normal case under enrichment — is still adjustable
    whenever its protein was quantified there. See [`adjust_ptm_by_protein`](../reference/pp/adjust_ptm_by_protein.md).

## Inspect inferred protein groups

A `MuData` with:

- `mdata["peptide"].var["protein_group"]`: the protein group. Under parsimony `,` joins the members
  of one group (`A,B`) and `;` separates the groups a shared peptide belongs to (`A,B;C`). Under
  `method="engine"` a protein group is written the same way; a group the engine wrote for shared
  peptides (`P1;P2` beside `P1`) keeps its `;`.
- `mdata["peptide"].var["peptide_type"]`: `unique` or `shared`, by the rule above.
  [`to_protein`](../reference/pp/to_protein.md) rolls up the unique peptides by default, every
  group with `shared_peptide="keep"`.
- Decoy peptides get both from their own inference.

Output `MuData` also contains the target mapping inside `.uns`

- `mdata.uns["peptide_map"]`: peptide → protein group mapping.
- `mdata.uns["protein_map"]`: accession → protein group; under parsimony with flags for the
  `indistinguishable/subset/subsumable` status, under `method="engine"` one row per accession and
  protein group it belongs to. A group the engine wrote for shared peptides (`P1;P2` beside `P1`)
  is in `peptide_map` only.

<a id="citation"></a>

## References

<a id="ref-nesvizhskii-2005"></a>

> Nesvizhskii, A. I. and Aebersold, R. Interpretation of shotgun proteomic data. *Molecular & Cellular Proteomics* 4(10), 1419–1440 (2005). [https://doi.org/10.1074/mcp.R500012-MCP200](https://doi.org/10.1074/mcp.R500012-MCP200).
