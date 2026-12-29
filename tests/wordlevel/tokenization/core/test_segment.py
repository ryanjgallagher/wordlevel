import polars as pl
import pytest

from wordlevel.tokenization.core.segment import (
    segment_by_token_pattern,
    segment_by_whitespace,
    segment_by_words,
    segment_fragments,
)


class TestSegmentFragments:
    def test_only_splits_non_guarded_text(self):
        """
        Guarded text is kept whole even though it has whitespace, and the existing gap is kept.
        """
        fragments = [
            {"text": "a b", "guarded_by": None},
            {"text": "c d", "guarded_by": "x"},
            {"text": None, "guarded_by": None},
        ]
        df = pl.DataFrame({"fragments": [fragments]})

        segmented = df.select(
            segment_fragments(pl.col("fragments"), segmenter=segment_by_whitespace)
        )

        assert segmented.item().to_list() == [
            {"text": "a", "guarded_by": None},
            {"text": "b", "guarded_by": None},
            {"text": "c d", "guarded_by": "x"},
            {"text": None, "guarded_by": None},
        ]

    def test_text_with_no_tokens_is_dropped(self):
        df = pl.DataFrame({"fragments": [[{"text": " ", "guarded_by": None}]]})
        df = df.cast(
            {"fragments": pl.List(pl.Struct({"text": pl.String, "guarded_by": pl.String}))}
        )

        segmented = df.select(
            segment_fragments(pl.col("fragments"), segmenter=segment_by_whitespace)
        )

        assert segmented.item().to_list() == []


class TestSegmentByWhitespace:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("a  b\tc\nd", ["a", "b", "c", "d"], id="any run of whitespace"),
            pytest.param("a\u00a0b", ["a", "b"], id="no-break space"),
            pytest.param("a\u200bb", ["a\u200bb"], id="zero-width space is not whitespace"),
            pytest.param("a, b.", ["a,", "b."], id="punctuation is kept"),
        ],
    )
    def test_segment_by_whitespace(self, text, expected):
        assert pl.select(segment_by_whitespace(pl.lit(text))).item().to_list() == expected


class TestSegmentByWords:
    @pytest.mark.parametrize(
        ("letter_medials", "digit_medials", "mixed_medials", "text", "expected"),
        [
            pytest.param(
                ["'", "-", "·", "_"],
                [],
                [],
                "rock'n'roll mother-in-law's col·lecció snake_case-o'clock",
                ["rock'n'roll", "mother-in-law's", "col·lecció", "snake_case-o'clock"],
                id="letter medials",
            ),
            pytest.param(
                [],
                [",", ".", ":", "/", "-"],
                [],
                "1,234,567.89 10:30 9/11 2022-01-01",
                ["1,234,567.89", "10:30", "9/11", "2022-01-01"],
                id="digit medials",
            ),
            pytest.param(
                [],
                [],
                ["-", "_", "."],
                "covid-19_variant x.1-y_2",
                ["covid-19_variant", "x.1-y_2"],
                id="mixed medials",
            ),
            pytest.param(
                ["'", "-"],
                [",", "."],
                ["-", "_"],
                "mother-in-law's 1,234.56 covid-19_variant",
                ["mother-in-law's", "1,234.56", "covid-19_variant"],
                id="all kinds of medials",
            ),
            pytest.param(
                [],
                [],
                ["-"],
                "well-known covid-19",
                ["well", None, "known", "covid-19"],
                id="mixed medials do not join letters",
            ),
            pytest.param(
                ["-"],
                ["."],
                [],
                "end.Then",
                ["end", None, "Then"],
                id="digit medials do not join letters",
            ),
            pytest.param(
                ["-"],
                ["-"],
                ["-"],
                "a--b",
                ["a", None, "b"],
                id="same medial twice in a row",
            ),
            pytest.param(
                ["'", "-"],
                [],
                [],
                "jack-o'-lantern",
                ["jack-o", None, "lantern"],
                id="different medials in a row",
            ),
            pytest.param(
                ["-", ".", "/"],
                [],
                [],
                "//my-site.com/about-us/",
                [None, "my-site.com/about-us", None],
                id="medials at the edges",
            ),
        ],
    )
    def test_medials(self, letter_medials, digit_medials, mixed_medials, text, expected):
        segmented = segment_by_words(
            pl.lit(text),
            letter_medials=letter_medials,
            digit_medials=digit_medials,
            mixed_medials=mixed_medials,
        )

        assert pl.select(segmented).item().to_list() == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("won't 1,2", ["won", None, "t", "1", None, "2"], id="punctuation"),
            pytest.param("mp3 1990s", ["mp3", "1990s"], id="letters next to digits"),
            pytest.param("co\u00adoperate", ["co\u00adoperate"], id="soft hyphen"),
            pytest.param(
                "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645",
                ["\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"],
                id="Persian word with a zero-width non-joiner",
            ),
            pytest.param("a\u200bb", ["a", "b"], id="zero-width space"),
            pytest.param("cafe\u0301s", ["cafe\u0301s"], id="combining accent"),
            pytest.param("नमस्ते", ["नमस्ते"], id="Hindi vowel signs"),
            pytest.param("I \u2764\ufe0f it", ["I", None, "it"], id="emoji"),
            pytest.param("我爱你，北京", ["我爱你", None, "北京"], id="script without spaces"),
        ],
    )
    def test_no_medials(self, text, expected):
        segmented = segment_by_words(
            pl.lit(text), letter_medials=[], digit_medials=[], mixed_medials=[]
        )

        assert pl.select(segmented).item().to_list() == expected

    @pytest.mark.parametrize("medial", ["^", "-", "]", "\\"])
    def test_medial_with_a_meaning_in_regexes(self, medial):
        """
        Characters that are part of regex syntax are matched as themselves.
        """
        segmented = segment_by_words(
            pl.lit(f"a{medial}b a!b"), letter_medials=[medial], digit_medials=[], mixed_medials=[]
        )

        assert pl.select(segmented).item().to_list() == [f"a{medial}b", "a", None, "b"]


class TestSegmentByTokenPattern:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("a, b", ["a", None, "b"], id="visible text between tokens"),
            pytest.param(",a,", [None, "a", None], id="visible text at the edges"),
            pytest.param("a b\u200bc", ["a", "b", "c"], id="invisible text leaves no gap"),
            pytest.param("", [], id="empty text"),
        ],
    )
    def test_gaps(self, text, expected):
        """
        Text that is skipped between tokens leaves a gap only if it has visible characters.
        """
        segmented = segment_by_token_pattern(pl.lit(text), pattern=r"\w+")

        assert pl.select(segmented).item().to_list() == expected

    def test_token_with_no_visible_characters_is_dropped(self):
        segmented = segment_by_token_pattern(pl.lit("a \ufe0f b"), pattern=r"\S+")

        assert pl.select(segmented).item().to_list() == ["a", "b"]
