import polars as pl
import pytest

from wordlevel.tokenization.core.fragments import string_to_fragment
from wordlevel.tokenization.core.guard import guard_named_pattern


def evaluate_text_fragments(func, text):
    """Evaluates a function of fragments on a text, returning `(text, guarded_by)` pairs"""
    fragments = pl.select(func(string_to_fragment(pl.lit(text)))).item().to_list()

    return [(fragment["text"], fragment["guarded_by"]) for fragment in fragments]


class TestGuardNamedPattern:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("a1b", [("a", None), ("1", "digit"), ("b", None)], id="inside text"),
            pytest.param("1a2", [("1", "digit"), ("a", None), ("2", "digit")], id="at the edges"),
            pytest.param("12", [("1", "digit"), ("2", "digit")], id="adjacent matches"),
            pytest.param("1 2", [("1", "digit"), (" ", None), ("2", "digit")], id="whitespace"),
            pytest.param("ab", [("ab", None)], id="no matches"),
        ],
    )
    def test_splits_text_around_matches(self, text, expected):
        guarded = evaluate_text_fragments(
            lambda fragments: guard_named_pattern(fragments, "digit", search_pattern=r"\d"), text
        )

        assert guarded == expected

    def test_match_that_depends_on_the_text_around_it(self):
        """
        The dash only matches because a letter comes after it, which is not part of the match.
        """
        guarded = evaluate_text_fragments(
            lambda fragments: guard_named_pattern(fragments, "dash", search_pattern=r"-\b"), "-a -"
        )

        assert guarded == [("-", "dash"), ("a -", None)]

    def test_match_with_no_visible_characters_is_dropped(self):
        guarded = evaluate_text_fragments(
            lambda fragments: guard_named_pattern(fragments, "space", search_pattern=" "), "a b"
        )

        assert guarded == [("a", None), ("b", None)]

    def test_guarded_text_and_gaps_are_unchanged(self):
        fragments = [
            {"text": "a1", "guarded_by": "x"},
            {"text": None, "guarded_by": None},
        ]
        df = pl.DataFrame({"fragments": [fragments]})

        guarded = df.select(guard_named_pattern(pl.col("fragments"), "digit", search_pattern=r"\d"))

        assert guarded.item().to_list() == fragments
