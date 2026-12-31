import polars as pl
import pytest

from wordlevel.tokenization.core.fragments import string_to_fragment
from wordlevel.tokenization.core.regex import PUNCTUATION
from wordlevel.tokenization.core.text import (
    escape_replacement,
    exclude_pattern,
    guard_named_pattern,
    replace_named_pattern,
    replace_pattern,
    replace_symbols,
    strip_symbols,
)


def evaluate_text_fragments(func, text):
    """Evaluates a function of fragments on a text, returning `(text, guarded_by)` pairs"""
    fragments = pl.select(func(string_to_fragment(pl.lit(text)))).item().to_list()

    return [(fragment["text"], fragment["guarded_by"]) for fragment in fragments]


class TestReplacePattern:
    @pytest.mark.parametrize(
        ("pattern", "literal", "expected"),
        [
            pytest.param("lol", False, "[lol]", id="pattern without punctuation"),
            pytest.param("(?x)lol # laugh", False, "[lol]", id="pattern ending in a comment"),
            pytest.param("lol", True, "[$0]", id="literal"),
        ],
    )
    def test_reference_to_match(self, pattern, literal, expected):
        text = replace_pattern(pl.lit("lol"), pattern=pattern, replacement="[$0]", literal=literal)

        assert pl.select(text).item() == expected


def test_escaped_replacement_is_inserted_as_written():
    text = pl.lit("a.b").str.replace_all(PUNCTUATION, escape_replacement("$0"))

    assert pl.select(text).item() == "a$0b"


class TestReplaceSymbols:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("$5 + €6", "$05 $0 $06", id="symbols"),
            pytest.param("\u2122 \u2764 \u2714", "$0 $0 $0", id="displayed as text by default"),
            pytest.param("\u231a\ufe0e", "$0", id="emoji displayed as text by U+FE0E"),
            pytest.param("\U0001f602+\U0001f602", "\U0001f602$0\U0001f602", id="between emojis"),
        ],
    )
    def test_replaced(self, text, expected):
        """
        The replacement is inserted as written, so `$0` does not refer to the symbol.
        """
        assert pl.select(replace_symbols(pl.lit(text), replacement="$0")).item() == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("\U0001f602", id="emoji by default"),
            pytest.param("\u2764\ufe0f", id="displayed as an emoji by U+FE0F"),
            pytest.param("\U0001f44d\U0001f3fd", id="skin tone"),
            pytest.param("\U0001f469\u200d\u2695\ufe0f", id="joined emojis"),
            pytest.param("\U0001f469\u200d\u2695", id="joined emojis without U+FE0F"),
            pytest.param("\U0001f1fa\U0001f1f8", id="flag"),
            pytest.param("1\ufe0f\u20e3", id="keycap"),
            pytest.param("a-b, #1", id="punctuation"),
        ],
    )
    def test_kept(self, text):
        assert pl.select(replace_symbols(pl.lit(text), replacement="$0")).item() == text


class TestStripSymbols:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("$+a+b=\u20ac", "a+b", id="symbols"),
            pytest.param("$+", "", id="only symbols"),
            pytest.param("\u2764a\u2122", "a", id="displayed as text by default"),
            pytest.param("\u231a\ufe0ea\u231a\ufe0e", "a", id="emojis displayed as text by U+FE0E"),
            pytest.param("$\U0001f602$", "\U0001f602", id="around emoji by default"),
            pytest.param("$\u2764\ufe0f$", "\u2764\ufe0f", id="around emoji with U+FE0F"),
            pytest.param(
                "$\u261d\U0001f3fd$", "\u261d\U0001f3fd", id="around emoji with skin tone"
            ),
            pytest.param(
                "$\U0001f469\u200d\u2695$",
                "\U0001f469\u200d\u2695",
                id="around joined emojis ending in a symbol",
            ),
            pytest.param(
                "$\u2764\u200d\U0001f525$",
                "\u2764\u200d\U0001f525",
                id="around joined emojis starting with a symbol",
            ),
        ],
    )
    def test_strips_all_but_emojis(self, text, expected):
        assert pl.select(strip_symbols(pl.lit(text))).item() == expected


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
            lambda fragments: guard_named_pattern(
                fragments, "digit", search_pattern=r"\d", full_match_pattern=None
            ),
            text,
        )

        assert guarded == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("x 1a y", [("x 1a y", None)], id="rejected inside text"),
            pytest.param("x1a2", [("x1a", None), ("2", "digit")], id="rejected before accepted"),
            pytest.param("21ax", [("2", "digit"), ("1ax", None)], id="rejected after accepted"),
            pytest.param("12", [("1", "digit"), ("2", "digit")], id="adjacent accepted"),
            # A health worker emoji, which is made of four characters
            pytest.param(
                "\U0001f469\u200d\u2695\ufe0f1a\U0001f469\u200d\u2695\ufe0f2\u00e9",
                [
                    ("\U0001f469\u200d\u2695\ufe0f1a\U0001f469\u200d\u2695\ufe0f", None),
                    ("2", "digit"),
                    ("\u00e9", None),
                ],
                id="multi-character emoji",
            ),
        ],
    )
    def test_match_that_fails_the_full_match_joins_the_text_around_it(self, text, expected):
        r"""
        The search finds a digit and any letter after it. The full match rejects those with a
        letter, even though `\d` matches a part of them.
        """
        guarded = evaluate_text_fragments(
            lambda fragments: guard_named_pattern(
                fragments, "digit", search_pattern=r"\d[a-z]?", full_match_pattern=r"\d"
            ),
            text,
        )

        assert guarded == expected

    def test_match_that_depends_on_the_text_around_it(self):
        """
        The dash only matches because a letter comes after it, which is not part of the match.
        """
        guarded = evaluate_text_fragments(
            lambda fragments: guard_named_pattern(
                fragments, "dash", search_pattern=r"-\b", full_match_pattern=None
            ),
            "-a -",
        )

        assert guarded == [("-", "dash"), ("a -", None)]

    def test_match_with_no_visible_characters_is_dropped(self):
        guarded = evaluate_text_fragments(
            lambda fragments: guard_named_pattern(
                fragments, "space", search_pattern=" ", full_match_pattern=None
            ),
            "a b",
        )

        assert guarded == [("a", None), ("b", None)]

    def test_guarded_text_and_gaps_are_unchanged(self):
        fragments = [
            {"text": "a1", "guarded_by": "x"},
            {"text": None, "guarded_by": None},
        ]
        df = pl.DataFrame({"fragments": [fragments]})

        guarded = df.select(
            guard_named_pattern(
                pl.col("fragments"), "digit", search_pattern=r"\d", full_match_pattern=None
            )
        )

        assert guarded.item().to_list() == fragments


class TestReplaceNamedPattern:
    @pytest.mark.parametrize(
        ("apply_to_guarded", "expected_url"),
        [
            pytest.param(False, "x.com/1", id="no other guarded text"),
            pytest.param(frozenset({"url"}), "x.com/$0", id="text guarded by a listed pattern"),
            pytest.param(True, "x.com/$0", id="all guarded text"),
        ],
    )
    def test_replaces_ordinary_text_and_selected_guarded_text(self, apply_to_guarded, expected_url):
        """
        The pattern matches a digit with no letter after it, so `2b` is never replaced. The text
        `one` does not match the pattern, but it is replaced because the pattern guards it. The
        replacement is inserted as written, so `$0` does not refer to the match.
        """
        fragments = [
            {"text": "1 2b", "guarded_by": None},
            {"text": "one", "guarded_by": "digit"},
            {"text": "x.com/1", "guarded_by": "url"},
        ]
        df = pl.DataFrame({"fragments": [fragments]})

        replaced = df.select(
            replace_named_pattern(
                pl.col("fragments"),
                name="digit",
                search_pattern=r"\d[a-z]?",
                full_match_pattern=r"\d",
                replacement="$0",
                apply_to_guarded=apply_to_guarded,
            )
        )

        assert replaced.item().to_list() == [
            {"text": "$0 2b", "guarded_by": None},
            {"text": "$0", "guarded_by": "digit"},
            {"text": expected_url, "guarded_by": "url"},
        ]

    def test_guarded_text_replaced_with_whitespace_leaves_a_gap(self):
        df = pl.DataFrame({"fragments": [[{"text": "1", "guarded_by": "digit"}]]})

        replaced = df.select(
            replace_named_pattern(
                pl.col("fragments"),
                name="digit",
                search_pattern=r"\d",
                full_match_pattern=None,
                replacement=" ",
                apply_to_guarded=False,
            )
        )

        assert replaced.item().to_list() == [{"text": None, "guarded_by": None}]


class TestExcludePattern:
    @pytest.mark.parametrize(
        ("apply_to_guarded", "expected_url_fragments"),
        [
            pytest.param(
                False, [{"text": "x.com/1/a", "guarded_by": "url"}], id="no other guarded text"
            ),
            pytest.param(
                frozenset({"url"}),
                [
                    {"text": "x.com/", "guarded_by": "url"},
                    {"text": None, "guarded_by": None},
                    {"text": "/a", "guarded_by": "url"},
                ],
                id="text guarded by a listed pattern",
            ),
        ],
    )
    def test_matches_in_ordinary_text_and_selected_guarded_text_become_gaps(
        self, apply_to_guarded, expected_url_fragments
    ):
        """
        The pattern matches a digit with no letter after it, so `2b` is never removed. The text
        `one` does not match the pattern, but it is removed because the pattern guards it.
        """
        fragments = [
            {"text": "a1 2b", "guarded_by": None},
            {"text": "one", "guarded_by": "digit"},
            {"text": "x.com/1/a", "guarded_by": "url"},
        ]
        df = pl.DataFrame({"fragments": [fragments]})

        excluded = df.select(
            exclude_pattern(
                pl.col("fragments"),
                name="digit",
                search_pattern=r"\d[a-z]?",
                full_match_pattern=r"\d",
                apply_to_guarded=apply_to_guarded,
            )
        )

        assert excluded.item().to_list() == [
            {"text": "a", "guarded_by": None},
            {"text": None, "guarded_by": None},
            {"text": " 2b", "guarded_by": None},
            {"text": None, "guarded_by": None},
            *expected_url_fragments,
        ]
