import polars as pl
import pytest
from polars.exceptions import ComputeError

from wordlevel.tokenization.core.regex import DOUBLE_QUOTE, INVISIBLE, SINGLE_QUOTE, VISIBLE


def contains(text, pattern):
    return pl.select(pl.lit(text).str.contains(pattern)).item()


def replace_all(text, pattern, replacement):
    return pl.select(pl.lit(text).str.replace_all(pattern, replacement)).item()


def test_unicode_version():
    """
    Polars' regexes use Unicode 16. If this fails, then Polars has updated its Unicode version, so
    characters may match differently in the regexes of both `tokenization` and `patterns`.
    """
    assert contains("a", r"\p{Age=16.0}")

    with pytest.raises(ComputeError):
        contains("a", r"\p{Age=17.0}")


class TestVisible:
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("\u00a0", id="no-break space"),
            pytest.param("\u200b", id="zero-width space"),
            pytest.param("\u200d", id="zero-width joiner"),
            pytest.param("\u00ad", id="soft hyphen"),
            pytest.param("\ufeff", id="byte order mark"),
            pytest.param("\U000e0041", id="tag character"),
            pytest.param("\u3164", id="Hangul filler"),
            pytest.param("\x00", id="null character"),
            pytest.param("\u0301", id="combining accent"),
            pytest.param("\ufe0f\u20e3", id="keycap emoji without its digit"),
        ],
    )
    def test_invisible(self, text):
        assert not contains(text, VISIBLE)

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("\U0001f3fb", id="emoji skin tone"),
            pytest.param("\U0001f1fa", id="regional indicator"),
            pytest.param("\u0600", id="Arabic number sign"),
            pytest.param("\ue000", id="private use character"),
        ],
    )
    def test_visible(self, text):
        assert contains(text, VISIBLE)


class TestInvisible:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("a\u00adb", "ab", id="soft hyphen"),
            pytest.param("a\u2060b", "ab", id="word joiner"),
            pytest.param("\ufeffa", "a", id="byte order mark"),
            pytest.param("a\ufe0f", "a", id="variation selector without an emoji"),
        ],
    )
    def test_removed(self, text, expected):
        assert replace_all(text, INVISIBLE, "$1") == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("\u2764\ufe0f", id="heart emoji"),
            pytest.param("1\ufe0f\u20e3", id="keycap emoji"),
            pytest.param("\u0645\u06cc\u200c\u062e", id="zero-width non-joiner in Persian"),
            pytest.param("a\u200bb", id="zero-width space"),
            pytest.param("a-b \u2013 \u2014", id="visible text with dashes"),
        ],
    )
    def test_kept(self, text):
        assert replace_all(text, INVISIBLE, "$1") == text


class TestQuotes:
    @pytest.mark.parametrize("text", ["\u2018", "\u2019", "\u201a", "\u201b", "\u02bc"])
    def test_single_quote(self, text):
        assert contains(text, SINGLE_QUOTE)

    @pytest.mark.parametrize("text", ["'", "`", "\u2032", ","])
    def test_not_single_quote(self, text):
        assert not contains(text, SINGLE_QUOTE)

    @pytest.mark.parametrize("text", ["\u201c", "\u201d", "\u201e", "\u201f"])
    def test_double_quote(self, text):
        assert contains(text, DOUBLE_QUOTE)

    @pytest.mark.parametrize("text", ['"', "\u2033", "\u00ab"])
    def test_not_double_quote(self, text):
        assert not contains(text, DOUBLE_QUOTE)
