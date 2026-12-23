"""The curation model: how a decoy marking and a missing-value declaration are interpreted.

Nothing here needs the APB packages; the model is what every curation provider fills in.
"""

from __future__ import annotations

import polars as pl
import pytest

from msmu._read_write._curation import Combine, Marking, parse_missing_values, software_slug


def _marked(frame: pl.DataFrame, marking: Marking) -> list[bool]:
    return frame.select(marking.boolean_expression(frame.schema[marking.column])).to_series().to_list()


def test_software_slug_drops_case_and_punctuation():
    assert software_slug("DIA-NN") == "diann"
    assert software_slug("WOMBAT-P") == "wombatp"
    assert software_slug("MaxQuant") == "maxquant"


def test_marking_equals_on_boolean_numeric_and_string_columns():
    frame = pl.DataFrame(
        {
            "flag": [True, False, None],
            "number": [1.0, 0.0, None],
            "label": [-1, 1, None],
            "text": ["true", "false", None],
        }
    )
    assert _marked(frame, Marking("flag", equals="true")) == [True, False, False]
    assert _marked(frame, Marking("number", equals="true")) == [True, False, False]
    assert _marked(frame, Marking("label", equals="-1")) == [True, False, False]
    assert _marked(frame, Marking("text", equals="true")) == [True, False, False]


def test_marking_names_a_boolean_column_values_as_numbers_too():
    """A true/false column read from true/false text, marked by a rule that writes 1 and 0 (DelPi)."""
    frame = pl.DataFrame({"flag": [True, False, None], "number": [1, 0, None]})
    assert _marked(frame, Marking("flag", equals="1")) == [True, False, False]
    assert _marked(frame, Marking("flag", equals="0")) == [False, True, False]
    assert _marked(frame, Marking("flag", equals="false")) == [False, True, False]
    assert _marked(frame, Marking("number", equals="false")) == [False, True, False]
    with pytest.raises(ValueError, match="true/false column with '\\+'"):
        _marked(frame, Marking("flag", equals="+"))


def test_marking_prefix_marks_any_separated_member():
    frame = pl.DataFrame({"proteins": ["rev_P1", "P2;rev_P3", "P4; rev_P5", "P6", None]})
    assert _marked(frame, Marking("proteins", prefix="rev_")) == [True, False, False, False, False]
    assert _marked(frame, Marking("proteins", prefix="rev_", separator=";")) == [True, True, True, False, False]


def test_marking_prefix_over_a_combined_column_marks_a_member_of_any_input():
    """FragPipe tags a decoy in ``Protein`` or ``Mapped Proteins``; its rule marks the joined list."""
    frame = pl.DataFrame(
        {
            "Protein": ["rev_P1", "P2", "P4", "P6", None],
            "Mapped Proteins": [None, "rev_P3", "P5, rev_P7", "P8", "rev_P9"],
        }
    )
    joined = Combine("join", ("Protein", "Mapped Proteins"))
    assert _marked(frame, Marking("Protein", prefix="rev_", separator=";", combine=joined)) == [
        True,
        True,
        True,
        False,
        True,
    ]
    assert _marked(frame, Marking("Protein", prefix="rev_", separator=";")) == [True, False, False, False, False]


def test_marking_without_equals_or_prefix_is_refused():
    with pytest.raises(ValueError, match="neither equals nor prefix"):
        Marking("flag").boolean_expression(pl.Boolean)


def test_parse_missing_values_splits_threshold_and_sentinels():
    assert parse_missing_values(["<=0"]) == (0.0, ())
    assert parse_missing_values([0]) == (None, (0.0,))
    assert parse_missing_values(["<= 0", -1, "999"]) == (0.0, (-1.0, 999.0))
    assert parse_missing_values(None) == (None, ())
