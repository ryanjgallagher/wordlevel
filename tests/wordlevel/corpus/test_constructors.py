from collections.abc import Callable

import duckdb
import polars as pl
import pytest
from narwhals.typing import IntoFrame
from polars.testing import assert_frame_equal

from wordlevel.constants import DOC_ID_COL, FREQ_COL, TOKEN_COL
from wordlevel.corpus.constructors import (
    from_corpus,
    from_dataframe,
    from_freqs,
    from_polars,
)
from wordlevel.corpus.corpus import Corpus


class TestFromCorpus:
    def test_shares_data_and_collected_frames(self):
        corpus = Corpus.from_freqs({"a": 1}).alias("named")
        _ = corpus.df_corpus_freqs

        data = from_corpus(corpus)

        assert data.lf is corpus._lf
        assert data.name == "named"
        assert data.df_corpus_freqs is corpus._df_corpus_freqs


class TestFromPolars:
    def test_with_doc_col_produces_canonical_frame(self):
        """The doc, token, and frequency columns are renamed, and frequencies cast to Int64."""
        df = pl.DataFrame(
            {"doc": ["d1", "d1", "d2"], "word": ["a", "b", "a"], "count": [1, 2, 3]},
            schema_overrides={"count": pl.UInt32},
        )

        data = from_polars(df=df, token_col="word", freq_col="count", doc_col="doc")

        expected = pl.DataFrame(
            {DOC_ID_COL: ["d1", "d1", "d2"], TOKEN_COL: ["a", "b", "a"], FREQ_COL: [1, 2, 3]},
            schema_overrides={FREQ_COL: pl.Int64},
        )
        assert_frame_equal(data.lf.collect(), expected)
        assert data.name is None

    def test_without_doc_col_is_a_single_document(self):
        """Without a doc column, every row belongs to document 0."""
        df = pl.DataFrame({"word": ["a", "b"], "count": [1, 2]})

        data = from_polars(df=df, token_col="word", freq_col="count", doc_col=None)

        assert data.lf.collect()[DOC_ID_COL].to_list() == [0, 0]

    @pytest.mark.parametrize(
        ("token_col", "freq_col", "doc_col"),
        [
            ("missing", "count", None),
            ("word", "missing", None),
            ("word", "count", "missing"),
        ],
        ids=["token", "freq", "doc"],
    )
    def test_missing_column_raises(self, token_col, freq_col, doc_col):
        df = pl.DataFrame({"word": ["a"], "count": [1]})

        with pytest.raises(KeyError, match="missing"):
            from_polars(df=df, token_col=token_col, freq_col=freq_col, doc_col=doc_col)

    def test_float_freq_col_raises(self):
        df = pl.DataFrame({"word": ["a"], "count": [1.0]})

        with pytest.raises(TypeError, match="integer dtype"):
            from_polars(df=df, token_col="word", freq_col="count")

    def test_null_freqs_are_dropped(self):
        df = pl.DataFrame({"word": ["a", "b"], "count": [1, None]})

        data = from_polars(df=df, token_col="word", freq_col="count")

        assert data.lf.collect()[TOKEN_COL].to_list() == ["a"]

    @pytest.mark.parametrize(
        ("doc", "word", "count", "match"),
        [
            ([0, 0], ["a", "a"], [1, 2], "more than one row"),
            ([0, 0], ["a", "b"], [1, -2], "negative"),
            ([0, 0], ["a", None], [1, 2], "Tokens cannot be null"),
            ([0, None], ["a", "b"], [1, 2], "Document IDs cannot be null"),
        ],
        ids=["duplicate", "negative", "null_token", "null_doc_id"],
    )
    def test_validate_raises_on_invalid_data(self, doc, word, count, match):
        df = pl.DataFrame({"doc": doc, "word": word, "count": count})

        with pytest.raises(ValueError, match=match):
            from_polars(df=df, token_col="word", freq_col="count", doc_col="doc", validate=True)

    def test_without_validate_duplicates_are_kept_and_summed_per_corpus(self):
        df = pl.DataFrame({"word": ["a", "a"], "count": [1, 2]})

        corpus = Corpus.from_polars(df, token_col="word", freq_col="count", validate=False)

        assert corpus.df_doc_freqs.height == 2
        assert corpus.df_corpus_freqs[FREQ_COL].to_list() == [3]


class TestFromDataframe:
    @pytest.mark.parametrize(
        "to_native",
        [
            pl.DataFrame.to_pandas,
            lambda df: duckdb.from_arrow(df.to_arrow()),
        ],
        ids=["pandas", "duckdb"],
    )
    def test_non_polars_frame(self, to_native: Callable[[pl.DataFrame], IntoFrame]):
        df = pl.DataFrame({"word": ["a", "b"], "count": [1, 2]})

        data = from_dataframe(df=to_native(df), token_col="word", freq_col="count")

        assert data.lf.collect()[TOKEN_COL].to_list() == ["a", "b"]


class TestFromFreqs:
    def test_produces_canonical_frame(self):
        data = from_freqs({"a": 1, "b": 2})

        expected = pl.DataFrame({DOC_ID_COL: [0, 0], TOKEN_COL: ["a", "b"], FREQ_COL: [1, 2]})
        assert_frame_equal(data.lf.collect(), expected)

    def test_float_values_raise(self):
        with pytest.raises(TypeError, match="integer dtype"):
            from_freqs({"a": 1.5})  # type: ignore[dict-item]  # testing invalid input

    def test_mixed_int_and_float_values_raise(self):
        # Polars rejects the mixed values while building the frame, before the dtype check
        with pytest.raises(TypeError):
            from_freqs({"a": 1, "b": 2.5})  # type: ignore[dict-item]  # testing invalid input

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="no token frequencies"):
            from_freqs({})
