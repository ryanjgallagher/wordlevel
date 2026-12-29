import polars as pl
import pytest

from wordlevel.tokenization.core.regex import PUNCTUATION
from wordlevel.tokenization.core.text import (
    escape_replacement,
    replace_pattern,
    replace_symbols,
    strip_symbols,
)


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
