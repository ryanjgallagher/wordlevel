import polars as pl
import pytest

from wordlevel.tokenization.core.segment import (
    segment_by_token_pattern,
    segment_by_whitespace,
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
