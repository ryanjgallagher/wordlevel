from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
from narwhals.typing import IntoFrame
from polars import col

from wordlevel.constants import DOC_ID_COL, FREQ_COL, TOKEN_COL
from wordlevel.frames import to_polars


if TYPE_CHECKING:
    from wordlevel.corpus.corpus import Corpus


@dataclass
class CorpusData:
    """
    The core data that is required to initialize a `Corpus`

    Args:
        lf:
            LazyFrame of the corpus's token frequencies, with one row per token per document
        name:
            The name of the corpus
        df_corpus_freqs:
            The collected corpus-level token frequencies, or `None` if they have not been collected
    """

    lf: pl.LazyFrame
    name: str | None
    df_corpus_freqs: pl.DataFrame | None = None


def from_corpus(corpus: Corpus) -> CorpusData:
    """
    Creates the data for a new corpus from an existing one.

    The new corpus shares the data of the original, including any frames that have already been
    collected, without mutating it.

    Args:
        corpus: An existing `Corpus`

    Returns:
        The `CorpusData` needed to initialize a new corpus
    """
    return CorpusData(
        lf=corpus._lf,
        name=corpus._name,
        df_corpus_freqs=corpus._df_corpus_freqs,
    )


def from_polars(
    df: pl.DataFrame | pl.LazyFrame,
    token_col: str,
    freq_col: str,
    doc_col: str | None = None,
    validate: bool = False,
) -> CorpusData:
    """
    Creates the data for a new corpus from a Polars dataframe of document-token frequencies

    Rows with a null frequency are dropped.

    Args:
        df:
            A Polars DataFrame or LazyFrame with one row per token per document
        token_col:
            The column that contains the tokens (words, subwords, n-grams, etc.)
        freq_col:
            The column that contains the frequency of each token in its document. Must have an
            integer dtype
        doc_col:
            The column that identifies the document each row belongs to. If not provided, the
            whole dataframe is treated as a single document
        validate:
            Whether to collect the data and check it for duplicate `(document, token)` rows,
            negative frequencies, and null tokens or document IDs. This forces eager evaluation
            and can be slow for large data

    Returns:
        The `CorpusData` needed to initialize a new corpus

    Raises:
        KeyError: If `token_col` is not a column in `df`.
        KeyError: If `freq_col` is not a column in `df`.
        KeyError: If `doc_col` is provided and is not a column in `df`.
        TypeError: If `freq_col` does not have an integer dtype.
        ValueError: If `validate` is `True` and the data fails one of its checks.
    """
    schema = df.collect_schema()

    if token_col not in schema:
        raise KeyError(f"Token column not in provided dataframe: {token_col}")

    if freq_col not in schema:
        raise KeyError(f"Frequency column not in provided dataframe: {freq_col}")

    if doc_col is not None and doc_col not in schema:
        raise KeyError(f"Document column not in provided dataframe: {doc_col}")

    freq_dtype = schema[freq_col]
    if not freq_dtype.is_integer():
        raise TypeError(
            f"Frequency column must have an integer dtype, but `{freq_col}` has dtype {freq_dtype}"
        )

    doc_id = pl.lit(0, dtype=pl.Int64) if doc_col is None else col(doc_col)

    lf = (
        df.lazy()
        .select(
            doc_id.alias(DOC_ID_COL),
            col(token_col).alias(TOKEN_COL),
            col(freq_col).cast(pl.Int64).alias(FREQ_COL),
        )
        .filter(col(FREQ_COL).is_not_null())
    )

    if validate:
        df_doc_freqs = lf.collect()
        _validate_doc_freqs(df_doc_freqs)
        lf = df_doc_freqs.lazy()

    return CorpusData(lf=lf, name=None)


def from_dataframe(
    df: IntoFrame,
    token_col: str,
    freq_col: str,
    doc_col: str | None = None,
    validate: bool = False,
) -> CorpusData:
    """
    Creates the data for a new corpus from any document-token dataframe supported by Narwhals.

    The dataframe is converted to Polars before the corpus is constructed. Polars dataframes are
    used as given, so a LazyFrame stays lazy. Dataframes from other lazy backends, like DuckDB and
    PySpark, are materialized in memory. Rows with a null frequency are dropped.

    Args:
        df:
            A dataframe with one row per token per document, from any backend supported by
            Narwhals
        token_col:
            The column that contains the tokens (words, subwords, n-grams, etc.)
        freq_col:
            The column that contains the frequency of each token in its document. Must have an
            integer dtype
        doc_col:
            The column that identifies the document each row belongs to. If not provided, the
            whole dataframe is treated as a single document
        validate:
            Whether to collect the data and check it for duplicate `(document, token)` rows,
            negative frequencies, and null tokens or document IDs. This forces eager evaluation
            and can be slow for large data

    Returns:
        The `CorpusData` needed to initialize a new corpus

    Raises:
        TypeError: If `df` is not a dataframe that can be converted to Polars.
        KeyError: If `token_col` is not a column in `df`.
        KeyError: If `freq_col` is not a column in `df`.
        KeyError: If `doc_col` is provided and is not a column in `df`.
        TypeError: If `freq_col` does not have an integer dtype.
        ValueError: If `validate` is `True` and the data fails one of its checks.
    """
    return from_polars(
        df=to_polars(df),
        token_col=token_col,
        freq_col=freq_col,
        doc_col=doc_col,
        validate=validate,
    )


def from_freqs(freqs: Mapping[str, int], validate: bool = False) -> CorpusData:
    """
    Creates the data for a new corpus from a token-to-frequency mapping.

    The corpus has a single document. Tokens with a null frequency are dropped.

    Args:
        freqs:
            A mapping of `{token: frequency}`. Frequencies must be integers
        validate:
            Whether to collect the data and check it for negative frequencies and null tokens.
            This forces eager evaluation and can be slow for large data

    Returns:
        The `CorpusData` needed to initialize a new corpus

    Raises:
        ValueError: If `freqs` has no token frequencies.
        TypeError: If any frequency in `freqs` is not an integer.
        ValueError: If `validate` is `True` and the data fails one of its checks.
    """
    if not freqs:
        raise ValueError("There are no token frequencies")

    tokens, token_freqs = zip(*freqs.items())
    lf = pl.LazyFrame(
        {TOKEN_COL: list(tokens), FREQ_COL: list(token_freqs)},
        schema_overrides={TOKEN_COL: pl.String},
    )

    return from_polars(df=lf, token_col=TOKEN_COL, freq_col=FREQ_COL, validate=validate)


def _validate_doc_freqs(df: pl.DataFrame) -> None:
    """
    Checks a corpus's document-token frequencies for duplicate `(document, token)` rows, negative
    frequencies, and null tokens or document IDs.
    """
    df_checks = (
        df.group_by(DOC_ID_COL, TOKEN_COL)
        .agg(pl.len().alias("n_rows"), col(FREQ_COL).min().alias("min_freq"))
        .select(
            (col("n_rows") > 1).any().alias("token_is_duplicated"),
            (col("min_freq") < 0).any().alias("freq_is_negative"),
            col(TOKEN_COL).is_null().any().alias("token_is_null"),
            col(DOC_ID_COL).is_null().any().alias("doc_id_is_null"),
        )
    )
    checks = df_checks.row(0, named=True)

    if checks["token_is_duplicated"]:
        raise ValueError("A token appears in more than one row for the same document")
    if checks["freq_is_negative"]:
        raise ValueError("Frequencies cannot be negative")
    if checks["token_is_null"]:
        raise ValueError("Tokens cannot be null")
    if checks["doc_id_is_null"]:
        raise ValueError("Document IDs cannot be null")
