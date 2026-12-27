import polars as pl
import pytest
from polars.exceptions import ComputeError

from wordlevel.tokenization.core.regex import VISIBLE


def contains(text, pattern):
    return pl.select(pl.lit(text).str.contains(pattern)).item()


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
