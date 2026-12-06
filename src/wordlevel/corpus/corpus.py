from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import polars as pl
from narwhals.typing import IntoFrame
from polars import col

from wordlevel.constants import FREQ_COL, TOKEN_COL
from wordlevel.corpus.constructors import (
    CorpusData,
    from_corpus,
    from_dataframe,
    from_freqs,
    from_polars,
)
from wordlevel.frames import is_dataframe


class Corpus:
    """
    A collection of documents and the frequencies of the tokens in them.

    Args:
        data:
            The token frequency data. Accepts a Polars DataFrame or LazyFrame, a dataframe from
            any other backend supported by Narwhals, or a `{token: frequency}` mapping. The class
            will attempt to infer the structure of the data and use the appropriate constructor.
        token_col:
            If the `data` is a dataframe, the column that contains the tokens (words, subwords,
            n-grams, etc.), which must be provided. Ignored otherwise
        freq_col:
            If the `data` is a dataframe, the column that contains the frequency of each token in
            its document, which must be provided and have an integer dtype. Ignored otherwise
        doc_col:
            If the `data` is a dataframe, the column that identifies the document each row belongs
            to. If not provided, the whole dataframe is treated as a single document. Ignored
            otherwise
        validate:
            Whether to collect the data and check it for duplicate `(document, token)` rows,
            negative frequencies, and null tokens or document IDs. This forces eager evaluation
            and can be slow for large data

    Raises:
        ValueError: If `data` is a dataframe and `token_col` or `freq_col` is not provided.
        TypeError: If `data` is not one of the supported types.
        ValueError: If `validate` is `True` and the data fails one of its checks.
    """

    def __init__(
        self,
        data: pl.DataFrame | pl.LazyFrame | IntoFrame | CorpusData | Mapping[str, int],
        token_col: str | None = None,
        freq_col: str | None = None,
        doc_col: str | None = None,
        validate: bool = False,
    ) -> None:
        if isinstance(data, CorpusData):
            init_data = data
        elif isinstance(data, (pl.DataFrame, pl.LazyFrame)):
            if token_col is None:
                raise ValueError("`token_col` must be specified if providing a DataFrame")
            if freq_col is None:
                raise ValueError("`freq_col` must be specified if providing a DataFrame")
            init_data = from_polars(
                df=data,
                token_col=token_col,
                freq_col=freq_col,
                doc_col=doc_col,
                validate=validate,
            )
        elif is_dataframe(data):
            if token_col is None:
                raise ValueError("`token_col` must be specified if providing a DataFrame")
            if freq_col is None:
                raise ValueError("`freq_col` must be specified if providing a DataFrame")
            init_data = from_dataframe(
                df=data,
                token_col=token_col,
                freq_col=freq_col,
                doc_col=doc_col,
                validate=validate,
            )
        elif isinstance(data, Mapping):
            init_data = from_freqs(freqs=data, validate=validate)
        else:
            raise TypeError(f"Input type not supported: {type(data)}")

        self._init_from_corpus_data(init_data)

    def _init_from_corpus_data(self, data: CorpusData) -> None:
        """
        Initializes the corpus given the core `CorpusData`.
        """
        self._lf = data.lf
        self._name = data.name
        self._df_corpus_freqs = data.df_corpus_freqs

    @property
    def name(self) -> str | None:
        """The name of the corpus, or `None` if it is unnamed."""
        return self._name

    @property
    def df_doc_freqs(self) -> pl.DataFrame:
        """
        The dataframe of token frequencies in each document, with one row per token per document.
        """
        df = self._lf.collect()
        self._lf = df.lazy()

        return df

    @property
    def df(self) -> pl.DataFrame:
        """An alias for [`df_doc_freqs`][wordlevel.corpus.corpus.Corpus.df_doc_freqs]."""
        return self.df_doc_freqs

    @property
    def df_corpus_freqs(self) -> pl.DataFrame:
        """
        The dataframe of token frequencies across the whole corpus, with one row per token, where
        its frequency is summed over all documents.
        """
        if self._df_corpus_freqs is None:
            self._df_corpus_freqs = self._lf_corpus_freqs.collect()

        return self._df_corpus_freqs

    @property
    def _lf_corpus_freqs(self) -> pl.LazyFrame:
        """
        The corpus-level token frequencies as a LazyFrame.

        Uses the collected corpus-level frame if there is one. Otherwise it is derived from the
        current document-token frame, so it reuses that frame if it has been collected.
        """
        if self._df_corpus_freqs is not None:
            return self._df_corpus_freqs.lazy()

        return self._lf.group_by(TOKEN_COL).agg(col(FREQ_COL).sum())

    def alias(self, name: str) -> Corpus:
        """
        Names the corpus.

        The original corpus is left unchanged. The new corpus shares its data, including any
        frames that have already been collected.

        Args:
            name: The name of the corpus

        Returns:
            A new `Corpus` with the same data and the provided name

        Raises:
            ValueError: If `name` is an empty string.
        """
        if not name:
            raise ValueError("The corpus name cannot be an empty string")

        init_data = replace(from_corpus(self), name=name)

        return Corpus(data=init_data)

    @classmethod
    def from_freqs(cls, freqs: Mapping[str, int], validate: bool = False) -> Corpus:
        """
        Creates a `Corpus` from a token-to-frequency mapping.

        The corpus has a single document. Tokens with a null frequency are dropped.

        Args:
            freqs:
                A mapping of `{token: frequency}`. Frequencies must be integers
            validate:
                Whether to collect the data and check it for negative frequencies and null tokens.
                This forces eager evaluation and can be slow for large data

        Returns:
            A `Corpus` with a single document containing the provided tokens and frequencies

        Raises:
            ValueError: If `freqs` has no token frequencies.
            TypeError: If any frequency in `freqs` is not an integer.
            ValueError: If `validate` is `True` and the data fails one of its checks.
        """
        init_data = from_freqs(freqs=freqs, validate=validate)

        return cls(data=init_data)

    @classmethod
    def from_polars(
        cls,
        df: pl.DataFrame | pl.LazyFrame,
        token_col: str,
        freq_col: str,
        doc_col: str | None = None,
        validate: bool = False,
    ) -> Corpus:
        """
        Creates a `Corpus` from a Polars dataframe of document-token frequencies.

        Rows with a null frequency are dropped.

        Args:
            df:
                A Polars DataFrame or LazyFrame with one row per token per document
            token_col:
                The column that contains the tokens (words, subwords, n-grams, etc.)
            freq_col:
                The column that contains the frequency of each token in its document. Must have
                an integer dtype
            doc_col:
                The column that identifies the document each row belongs to. If not provided, the
                whole dataframe is treated as a single document
            validate:
                Whether to collect the data and check it for duplicate `(document, token)` rows,
                negative frequencies, and null tokens or document IDs. This forces eager
                evaluation and can be slow for large data

        Returns:
            A `Corpus` representing the provided documents, tokens, and frequencies

        Raises:
            KeyError: If `token_col` is not a column in `df`.
            KeyError: If `freq_col` is not a column in `df`.
            KeyError: If `doc_col` is provided and is not a column in `df`.
            TypeError: If `freq_col` does not have an integer dtype.
            ValueError: If `validate` is `True` and the data fails one of its checks.
        """
        init_data = from_polars(
            df=df,
            token_col=token_col,
            freq_col=freq_col,
            doc_col=doc_col,
            validate=validate,
        )

        return cls(data=init_data)

    @classmethod
    def from_dataframe(
        cls,
        df: IntoFrame,
        token_col: str,
        freq_col: str,
        doc_col: str | None = None,
        validate: bool = False,
    ) -> Corpus:
        """
        Creates a `Corpus` from any document-token dataframe supported by Narwhals.

        The dataframe is converted to Polars before the corpus is constructed. Rows with a null
        frequency are dropped.

        Warning:
            The corpus is backed by Polars. Any dataframe it returns is a Polars dataframe,
            regardless of the backend that the data came from.

            Polars dataframes are used as given, so a LazyFrame stays lazy. Dataframes from other
            lazy backends, like DuckDB and PySpark, are materialized in memory.

        Args:
            df:
                A dataframe with one row per token per document, from any backend supported by
                Narwhals
            token_col:
                The column that contains the tokens (words, subwords, n-grams, etc.)
            freq_col:
                The column that contains the frequency of each token in its document. Must have
                an integer dtype
            doc_col:
                The column that identifies the document each row belongs to. If not provided, the
                whole dataframe is treated as a single document
            validate:
                Whether to collect the data and check it for duplicate `(document, token)` rows,
                negative frequencies, and null tokens or document IDs. This forces eager
                evaluation and can be slow for large data

        Returns:
            A `Corpus` representing the provided documents, tokens, and frequencies

        Raises:
            TypeError: If `df` is not a dataframe that can be converted to Polars.
            KeyError: If `token_col` is not a column in `df`.
            KeyError: If `freq_col` is not a column in `df`.
            KeyError: If `doc_col` is provided and is not a column in `df`.
            TypeError: If `freq_col` does not have an integer dtype.
            ValueError: If `validate` is `True` and the data fails one of its checks.
        """
        init_data = from_dataframe(
            df=df,
            token_col=token_col,
            freq_col=freq_col,
            doc_col=doc_col,
            validate=validate,
        )

        return cls(data=init_data)
