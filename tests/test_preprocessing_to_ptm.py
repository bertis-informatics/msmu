"""PTM site construction: what a site is named after, and what it does not depend on.

Sites are localised from the peptide's own accessions and the attached FASTA. That keeps the site id
a function of (peptide, FASTA) alone, so the same PTM data yields the same sites whether or not it
was processed alongside a global dataset -- and whichever global dataset that was.
"""

import inspect
import logging

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from mudata import MuData

import msmu as mm

SAMPLES = ["s1", "s2"]

# "SPGSPVLR" sits at offset 4 in P1 and offset 2 in P2, so the same peptide localises to a different
# residue number in each -- which is the whole reason a site id has to name its protein.
PROTEIN_SEQUENCES = {
    "P1": "MAAASPGSPVLRKKQ",
    "P2": "MMSPGSPVLRQQ",
    "P3": "MAAASPGSPVLRKKQ",
    # "ACMPSGSYTK" sits at offset 2: its Cys and Met carry modifications ahead of the phosphosite.
    "P4": "MKACMPSGSYTKRR",
    # GENCODE-style accessions contain "|" themselves.
    "ENSP00000000001.1|ENST00000000001.1|GENE1": "MAAASPGSPVLRKKQ",
}
PHOSPHO = "[+79.97]"
CYS_MET_PEPTIDE = "ACMPSGSYTK"


def _make_peptide_mdata(peptide_rows: list[dict]) -> MuData:
    """Peptide modality with only what localisation needs -- no inferred protein_group."""
    var = pd.DataFrame(peptide_rows).set_index("peptide", drop=False)
    var.index.name = None
    values = np.arange(len(SAMPLES) * len(var), dtype=float).reshape(len(SAMPLES), len(var)) + 10.0
    adata = AnnData(X=values, obs=pd.DataFrame(index=SAMPLES), var=var)
    mdata = MuData({"peptide": adata})
    mdata.uns["protein_info"] = pd.DataFrame(
        {"Sequence": list(PROTEIN_SEQUENCES.values())}, index=list(PROTEIN_SEQUENCES)
    )
    return mdata


def _site_var(mdata: MuData) -> pd.DataFrame:
    return mdata["phospho_site"].var


def test_sites_are_localised_without_any_inferred_protein_group():
    """The headline: localisation needs an accession, a sequence and the FASTA -- nothing else.

    Protein grouping is a judgement made from one dataset's peptide evidence, so requiring it here
    would make site construction depend on a global dataset that may not exist yet.
    """
    mdata = _make_peptide_mdata(
        [{"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1", "count_psm": 5}]
    )
    assert "protein_group" not in mdata["peptide"].var.columns

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    assert list(result["phospho_site"].var_names) == ["P1|S8"]


def test_site_id_lists_accessions_flat_and_in_canonical_order():
    """Accessions are sorted, so the id does not depend on the order the engine listed them in.

    Two peptidoforms covering one site would otherwise disagree on its name and split into two
    features.
    """
    mdata = _make_peptide_mdata(
        [
            {"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P2;P1", "count_psm": 5},
        ]
    )

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    # Flat ";" throughout -- no "," tier, because that tier only ever encoded a global grouping.
    assert list(result["phospho_site"].var_names) == ["P1|S8;P2|S6"]
    assert _site_var(result)["modified_protein"].tolist() == ["P1;P2"]


def test_accession_order_in_the_input_does_not_change_the_site_id():
    forward = mm.pp.to_ptm(
        _make_peptide_mdata(
            [{"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1;P2", "count_psm": 5}]
        ),
        modi_name="phospho",
        modification=PHOSPHO,
    )
    reversed_order = mm.pp.to_ptm(
        _make_peptide_mdata(
            [{"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P2;P1", "count_psm": 5}]
        ),
        modi_name="phospho",
        modification=PHOSPHO,
    )

    assert list(forward["phospho_site"].var_names) == list(reversed_order["phospho_site"].var_names)


def test_psm_count_is_not_multiplied_by_the_number_of_accessions():
    """Exploding over accessions duplicates the peptidoform's row; summing there would inflate it."""
    mdata = _make_peptide_mdata(
        [{"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1;P2;P3", "count_psm": 5}]
    )

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    assert _site_var(result)["count_psm"].tolist() == [5]


def test_pooling_reports_a_doubly_modified_peptidoform_under_both_of_its_sites():
    """Under multisite="pool" a species phosphorylated at two residues is part of the abundance of each."""
    mdata = _make_peptide_mdata(
        [
            {
                "peptide": f"S{PHOSPHO}PGS{PHOSPHO}PVLR",
                "stripped_peptide": "SPGSPVLR",
                "proteins": "P1",
                "count_psm": 5,
            }
        ]
    )

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO, multisite="pool")

    assert sorted(result["phospho_site"].var_names) == ["P1|S5", "P1|S8"]


def test_median_polish_is_the_default_rollup():
    """It models a per-peptidoform effect, so a site's value does not move when the set of
    peptidoforms supporting it changes between samples. For a single-peptidoform site it is
    identical to median, which is the majority case -- so the default costs nothing there."""
    assert inspect.signature(mm.pp.to_ptm).parameters["agg_method"].default == "median_polish"


# Two peptidoforms of the same site P1|S5: the tryptic form and its missed-cleavage form.
SITE_PEPTIDOFORMS = [
    {"peptide": f"S{PHOSPHO}PGSPVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1", "count_psm": 5},
    {"peptide": f"S{PHOSPHO}PGSPVLRK", "stripped_peptide": "SPGSPVLRK", "proteins": "P1", "count_psm": 2},
]


def test_site_value_follows_the_peptidoform_seen_in_both_samples():
    """A peptidoform seen in one sample only sets no between-sample difference: the site's change
    is the change of the peptidoform observed in both, as the default rollup promises."""
    mdata = _make_peptide_mdata(SITE_PEPTIDOFORMS)
    mdata["peptide"].X = np.array([[22.0, np.nan], [20.0, 19.0]])  # rows: s1, s2; cols: tryptic, missed

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    site_values = result["phospho_site"][:, "P1|S5"].X.ravel()
    assert not np.any(np.isnan(site_values))
    np.testing.assert_allclose(site_values[1] - site_values[0], -2.0, atol=1e-8)


def test_site_supported_by_different_peptidoforms_in_each_sample_is_not_compared():
    """One peptidoform in s1 only, the other in s2 only: no peptidoform links the samples, so the
    site cannot say whether it changed, and both values are NaN rather than a fabricated equality."""
    mdata = _make_peptide_mdata(SITE_PEPTIDOFORMS)
    mdata["peptide"].X = np.array([[20.0, np.nan], [np.nan, 19.0]])

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    assert np.all(np.isnan(result["phospho_site"][:, "P1|S5"].X))


def _captured_msmu_warnings() -> tuple[logging.Handler, list[logging.LogRecord]]:
    """msmu's package logger sets propagate=False, so pytest's caplog (a root handler) sees nothing.

    Attach directly to the logger the module actually writes to instead.
    """
    records: list[logging.LogRecord] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    return _Collector(level=logging.WARNING), records


def test_linear_intensities_are_flagged_before_an_additive_rollup():
    mdata = _make_peptide_mdata(
        [{"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1", "count_psm": 5}]
    )
    mdata["peptide"].X = mdata["peptide"].X * 1e6

    handler, records = _captured_msmu_warnings()
    summarisation_logger = logging.getLogger("msmu._preprocessing._summarisation")
    summarisation_logger.addHandler(handler)
    try:
        mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO, agg_method="median_polish")
    finally:
        summarisation_logger.removeHandler(handler)

    assert any("log2" in record.getMessage() for record in records)


def test_missing_accession_column_names_what_is_required():
    mdata = _make_peptide_mdata(
        [{"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1", "count_psm": 5}]
    )
    del mdata["peptide"].var["proteins"]

    with pytest.raises(ValueError, match="proteins"):
        mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)


def _single_peptide_mdata(peptide: str, stripped_peptide: str, proteins: str = "P4") -> MuData:
    return _make_peptide_mdata(
        [{"peptide": peptide, "stripped_peptide": stripped_peptide, "proteins": proteins, "count_psm": 5}]
    )


@pytest.mark.parametrize(
    ("peptide", "modification"),
    [
        ("AC[+57.0215]M[+15.9949]PSGS[+79.9663]YTK", "[+79.9663]"),  # Sage
        ("AC(UniMod:4)M(UniMod:35)PSGS(UniMod:21)YTK", "(UniMod:21)"),  # DIA-NN
        ("_ACM(Oxidation (M))PSGS(Phospho (STY))YTK_", "(Phospho (STY))"),  # MaxQuant
        ("AC[160]M[147]PSGS[167]YTK", "S[167]"),  # FragPipe
    ],
)
def test_the_site_does_not_depend_on_the_modification_notation(peptide, modification):
    """The letters inside a tag such as '(UniMod:35)' are not residues and must not shift the site."""
    result = mm.pp.to_ptm(
        _single_peptide_mdata(peptide, CYS_MET_PEPTIDE), modi_name="phospho", modification=modification
    )

    assert list(result["phospho_site"].var_names) == ["P4|S9"]


def test_peptidoforms_differing_only_in_other_modifications_share_one_site():
    """With DIA-NN tags counted as residues, the oxidised form landed on a different, wrong site."""
    mdata = _make_peptide_mdata(
        [
            {"peptide": "ACMPSGS(UniMod:21)YTK", "stripped_peptide": CYS_MET_PEPTIDE, "proteins": "P4", "count_psm": 5},
            {
                "peptide": "AC(UniMod:4)M(UniMod:35)PSGS(UniMod:21)YTK",
                "stripped_peptide": CYS_MET_PEPTIDE,
                "proteins": "P4",
                "count_psm": 3,
            },
        ]
    )

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification="(UniMod:21)")

    assert list(result["phospho_site"].var_names) == ["P4|S9"]
    assert _site_var(result)["count_peptide"].tolist() == [2]


def test_a_target_modification_on_the_n_terminus_is_placed_on_residue_one():
    result = mm.pp.to_ptm(
        _single_peptide_mdata("[+42.0106]-SPGSPVLR", "SPGSPVLR", proteins="P1"),
        modi_name="acetyl",
        modification="[+42.0106]",
    )

    assert list(result["acetyl_site"].var_names) == ["P1|S5"]


def test_several_modifications_are_summarised_into_one_modality():
    """FragPipe writes pS, pT and pY as three different residue masses; one call must cover all three."""
    mdata = _make_peptide_mdata(
        [
            {"peptide": "ACMPS[167]GSYTK", "stripped_peptide": CYS_MET_PEPTIDE, "proteins": "P4", "count_psm": 5},
            {"peptide": "ACMPSGSY[243]T[181]K", "stripped_peptide": CYS_MET_PEPTIDE, "proteins": "P4", "count_psm": 5},
        ]
    )

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=["S[167]", "T[181]", "Y[243]"])

    # Y10 and T11 sit on one peptidoform, so by default they are reported together.
    assert sorted(result["phospho_site"].var_names) == ["P4|S7", "P4|Y10_T11"]


def test_a_modification_that_matches_nothing_lists_the_tags_present():
    mdata = _single_peptide_mdata("ACMPSGS(UniMod:21)YTK", CYS_MET_PEPTIDE)

    with pytest.raises(ValueError, match=r"\(UniMod:21\)"):
        mm.pp.to_ptm(mdata, modi_name="phospho", modification="(unimod:21)")


def test_a_modification_that_is_not_a_tag_is_rejected():
    mdata = _single_peptide_mdata(f"SPGS{PHOSPHO}PVLR", "SPGSPVLR", proteins="P1")

    with pytest.raises(ValueError, match="Invalid modification"):
        mm.pp.to_ptm(mdata, modi_name="phospho", modification="79.97")


def test_a_peptide_whose_parse_disagrees_with_stripped_peptide_raises_instead_of_misplacing_sites():
    mdata = _single_peptide_mdata(f"SPGS{PHOSPHO}PVLR", "SPGSPVLK", proteins="P1")

    with pytest.raises(ValueError, match="stripped_peptide"):
        mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)


def test_modified_protein_keeps_accessions_that_contain_a_pipe():
    """adjust_ptm_by_protein resolves denominators from this column; a truncated accession finds none."""
    gencode_accession = "ENSP00000000001.1|ENST00000000001.1|GENE1"
    mdata = _single_peptide_mdata(f"SPGS{PHOSPHO}PVLR", "SPGSPVLR", proteins=gencode_accession)

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    assert _site_var(result)["modified_protein"].tolist() == [gencode_accession]


def _warning_messages(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]


def test_an_accession_the_attached_fasta_lacks_is_reported(caplog):
    """The engine found the peptide in that accession, so the attached FASTA is not the search one."""
    caplog.set_level("INFO", logger="msmu")
    mdata = _single_peptide_mdata(f"SPGS{PHOSPHO}PVLR", "SPGSPVLR", proteins="P1;Q99999")

    mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    assert any("Q99999" in message for message in _warning_messages(caplog))


def test_a_sequence_that_does_not_contain_the_peptide_is_reported(caplog):
    """A different FASTA release or isoform keeps the accession but loses the peptide."""
    caplog.set_level("INFO", logger="msmu")
    # P4's sequence holds CYS_MET_PEPTIDE, not "SPGSPVLR".
    mdata = _single_peptide_mdata(f"SPGS{PHOSPHO}PVLR", "SPGSPVLR", proteins="P1;P4")

    mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    assert any("SPGSPVLR in P4" in message for message in _warning_messages(caplog))


def test_missing_contaminants_alone_do_not_warn(caplog):
    """Search engines add their own contaminant entries, so a user FASTA routinely lacks them."""
    caplog.set_level("INFO", logger="msmu")
    mdata = _single_peptide_mdata(f"SPGS{PHOSPHO}PVLR", "SPGSPVLR", proteins="Cont_P02768;P1")

    mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    assert not _warning_messages(caplog)
    assert any("Cont_P02768" in record.getMessage() for record in caplog.records)


# ---------------------------------------------------------------- multiply modified peptides
# multisite="combination": a peptide's value goes to the SET of sites it carries, the way
# a shared peptide goes to a protein group rather than to each protein. A multiply phosphorylated
# peptide's change cannot be attributed to one of its sites, so it is not copied into each of them.


def _single_and_double_phospho_mdata() -> MuData:
    return _make_peptide_mdata(
        [
            {"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1", "count_psm": 5},
            {
                "peptide": f"S{PHOSPHO}PGS{PHOSPHO}PVLR",
                "stripped_peptide": "SPGSPVLR",
                "proteins": "P1",
                "count_psm": 3,
            },
        ]
    )


def test_a_doubly_modified_peptidoform_becomes_one_site_combination_feature():
    mdata = _single_and_double_phospho_mdata()

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO, multisite="combination")

    assert sorted(result["phospho_site"].var_names) == ["P1|S5_S8", "P1|S8"]
    assert _site_var(result)["count_site"].to_dict() == {"P1|S8": 1, "P1|S5_S8": 2}


def test_a_site_combination_keeps_the_doubly_modified_value_out_of_the_single_site():
    """Pooled, site S8 would be a rollup of both peptidoforms; combined, it is the singly modified one alone."""
    mdata = _single_and_double_phospho_mdata()
    peptide_values = mdata["peptide"].to_df()

    result = mm.pp.to_ptm(
        mdata, modi_name="phospho", modification=PHOSPHO, agg_method="median", multisite="combination"
    )
    site_values = result["phospho_site"].to_df()

    assert site_values["P1|S8"].tolist() == peptide_values[f"SPGS{PHOSPHO}PVLR"].tolist()
    assert site_values["P1|S5_S8"].tolist() == peptide_values[f"S{PHOSPHO}PGS{PHOSPHO}PVLR"].tolist()


def test_each_peptidoform_feeds_exactly_one_site_combination_feature():
    """No measurement is tested twice: pooled, the doubly modified peptidoform is counted under S5 and S8."""
    pooled = mm.pp.to_ptm(
        _single_and_double_phospho_mdata(), modi_name="phospho", modification=PHOSPHO, multisite="pool"
    )
    combined = mm.pp.to_ptm(
        _single_and_double_phospho_mdata(),
        modi_name="phospho",
        modification=PHOSPHO,
        multisite="combination",
    )

    assert _site_var(pooled)["count_peptide"].sum() == 3
    assert _site_var(combined)["count_peptide"].sum() == 2


def test_peptidoforms_with_the_same_site_set_share_one_site_combination_feature():
    mdata = _make_peptide_mdata(
        [
            {
                "peptide": "ACMPS(UniMod:21)GS(UniMod:21)YTK",
                "stripped_peptide": CYS_MET_PEPTIDE,
                "proteins": "P4",
                "count_psm": 5,
            },
            {
                "peptide": "AC(UniMod:4)M(UniMod:35)PS(UniMod:21)GS(UniMod:21)YTK",
                "stripped_peptide": CYS_MET_PEPTIDE,
                "proteins": "P4",
                "count_psm": 3,
            },
        ]
    )

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification="(UniMod:21)", multisite="combination")

    assert list(result["phospho_site"].var_names) == ["P4|S7_S9"]
    assert _site_var(result)["count_peptide"].tolist() == [2]


def test_a_site_combination_is_labelled_on_every_accession_of_the_peptide():
    mdata = _make_peptide_mdata(
        [
            {
                "peptide": f"S{PHOSPHO}PGS{PHOSPHO}PVLR",
                "stripped_peptide": "SPGSPVLR",
                "proteins": "P2;P1",
                "count_psm": 3,
            }
        ]
    )

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO, multisite="combination")

    assert list(result["phospho_site"].var_names) == ["P1|S5_S8;P2|S3_S6"]
    # The denominator is resolved from the accessions, which are those of the peptide either way.
    assert _site_var(result)["modified_protein"].tolist() == ["P1;P2"]


def test_combination_is_the_default():
    """The default reports what was measured; pooling is the interpretation, and it is opt-in."""
    result = mm.pp.to_ptm(_single_and_double_phospho_mdata(), modi_name="phospho", modification=PHOSPHO)

    assert inspect.signature(mm.pp.to_ptm).parameters["multisite"].default == "combination"
    assert sorted(result["phospho_site"].var_names) == ["P1|S5_S8", "P1|S8"]


def test_pooling_reports_one_site_per_feature():
    result = mm.pp.to_ptm(
        _single_and_double_phospho_mdata(), modi_name="phospho", modification=PHOSPHO, multisite="pool"
    )

    assert sorted(result["phospho_site"].var_names) == ["P1|S5", "P1|S8"]
    assert set(_site_var(result)["count_site"]) == {1}


def test_an_unknown_multisite_is_rejected():
    with pytest.raises(ValueError, match="multisite"):
        mm.pp.to_ptm(_single_and_double_phospho_mdata(), modi_name="phospho", modification=PHOSPHO, multisite="split")


def test_sites_are_built_from_peptides_without_a_psm_count():
    """A peptide modality without a `count_psm` column still gives sites."""
    mdata = _make_peptide_mdata([{"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1"}])

    result = mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO)

    assert list(result["phospho_site"].var_names) == ["P1|S8"]
    assert "count_psm" not in _site_var(result).columns
    assert _site_var(result)["count_peptide"].tolist() == [1]


def test_a_site_is_a_contaminant_when_it_names_a_contaminant_accession():
    mdata = _make_peptide_mdata(
        [
            {"peptide": f"SPGS{PHOSPHO}PVLR", "stripped_peptide": "SPGSPVLR", "proteins": "P1;Cont_P3", "contaminant": 1},
            {"peptide": f"ACMPSGS{PHOSPHO}YTK", "stripped_peptide": "ACMPSGSYTK", "proteins": "P4", "contaminant": 0},
        ]
    )
    mdata.uns["protein_info"].loc["Cont_P3"] = mdata.uns["protein_info"].loc["P3"]

    sites = _site_var(mm.pp.to_ptm(mdata, modi_name="phospho", modification=PHOSPHO))

    assert sites["contaminant"].to_dict() == {"Cont_P3|S8;P1|S8": 1, "P4|S9": 0}
