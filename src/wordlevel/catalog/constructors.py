from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import polars as pl
from narwhals.typing import IntoFrame
from polars import col

from wordlevel.constants import FREQ_COL, TOKEN_COL
from wordlevel.corpus.corpus import Corpus
from wordlevel.datasets.dataset import Dataset
from wordlevel.frames import to_polars


if TYPE_CHECKING:
    from wordlevel.catalog.catalog import Catalog
    from wordlevel.comparison.comparison import Comparison


@dataclass
class CatalogData:
    """
    The core data that is required to initialize and copy a `Catalog`

    Args:
        df: Polars
            DataFrame representing the frequencies of tokens in the corpora in the catalog.
        freq_cols:
            The columns in `df` that include the token frequencies for each corpus
        corpora:
            The corpora in the catalog, keyed by name
        comparisons:
            Comparisons made between corpora in the catalog, keyed by each comparison's alias
    """

    df: pl.LazyFrame
    freq_cols: Collection[str]
    corpora: dict[str, Corpus]
    comparisons: dict[str, Comparison]


ListOfFreqs: TypeAlias = Sequence[Mapping[str, int]]
"""
A sequence of token-to-frequency mappings, one per corpus. Each mapping is `{word: frequency}` for 
a single corpus

Example:
    ```python
    list_of_freqs = [
        {"hi": 1, "hey": 2, "hello": 3},
        {"hi": 2, "hey": 4, "bye": 6}
    ]
    ```
"""


DictOfFreqs: TypeAlias = Mapping[str, Mapping[str, int]]
"""
A mapping of corpus names to word-to-frequency mappings. The mapping is 
`{corpus: {word: frequency}}`

Example:
    ```python
    dict_of_freqs = {
        "corpus1": {"hi": 1, "hey": 2, "hello": 3},
        "corpus2": {"hi": 2, "hey": 4, "bye": 6}
    }
    ```
"""


def from_catalog(catalog: Catalog) -> CatalogData:
    """
    Creates the data for a new catalog from an existing one.

    Copies the data of the original catalog without mutating it.

    Args:
        catalog: An existing `Catalog`

    Returns:
        The `CatalogData` needed to initialize a new catalog
    """
    return CatalogData(
        df=catalog._df.clone().lazy(),
        freq_cols=catalog._freq_cols,
        corpora=catalog._corpora.copy(),
        comparisons=catalog._comparisons.copy(),
    )


def from_polars(
    df: pl.DataFrame | pl.LazyFrame,
    token_col: str,
    freq_cols: Collection[str],
) -> CatalogData:
    """
    Creates the data for a new catalog from a Polars dataframe.

    Args:
        df:
            A Polars DataFrame or LazyFrame containing corpus information. Rows are tokens and
            columns are their frequencies in different corpora
        token_col:
            The column that contains the tokens (words, subwords, n-grams, etc.)
        freq_cols:
            The columns that include the token frequencies for each corpus

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        KeyError: If `token_col` is not a column in `df`.
        KeyError: If any column in `freq_cols` is not a column in `df`.
        ValueError: If fewer than two columns are provided in `freq_cols`.
        TypeError: If any column in `freq_cols` does not have an integer dtype.
    """
    # Check all columns exist. Dedupe via `dict.fromkeys` rather than a set: dicts keep insertion
    # order, so the corpora stay in the order the caller gave them
    deduped_freq_cols = list(dict.fromkeys(freq_cols))

    if isinstance(df, pl.DataFrame):
        cols = set(df.columns)
    else:
        cols = set(df.collect_schema().names())

    if token_col not in cols:
        raise KeyError(f"Token column not in provided dataframe: {token_col}")

    for freq_col in deduped_freq_cols:
        if freq_col not in cols:
            raise KeyError(f"Frequency column not in provided dataframe: {freq_col}")

    if len(deduped_freq_cols) < 2:
        raise ValueError("At least two frequency columns must be provided via `freq_cols`")

    corpora = [
        Corpus.from_polars(df, token_col=token_col, freq_col=freq_col).alias(freq_col)
        for freq_col in deduped_freq_cols
    ]

    return from_corpora(corpora=corpora)


def from_dataframe(
    df: IntoFrame,
    token_col: str,
    freq_cols: Collection[str],
) -> CatalogData:
    """
    Creates the data for a new catalog from any dataframe supported by Narwhals.

    The dataframe is converted to Polars before the catalog is constructed. Polars dataframes are
    used as given, so a LazyFrame stays lazy. Dataframes from other lazy backends, like DuckDB and
    PySpark, are materialized in memory.

    Args:
        df:
            A dataframe containing corpus information, from any backend supported by Narwhals.
            Rows are tokens and columns are their frequencies in different corpora
        token_col:
            The column that contains the tokens (words, subwords, n-grams, etc.)
        freq_cols:
            The columns that include the token frequencies for each corpus

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        TypeError: If `df` is not a dataframe that can be converted to Polars.
        KeyError: If `token_col` is not a column in `df`.
        KeyError: If any column in `freq_cols` is not a column in `df`.
        ValueError: If fewer than two columns are provided in `freq_cols`.
        TypeError: If any column in `freq_cols` does not have an integer dtype.
    """
    return from_polars(
        df=to_polars(df),
        token_col=token_col,
        freq_cols=freq_cols,
    )


def from_wl_dataset(data: Dataset) -> CatalogData:
    """
    Creates the data for a new catalog from a wl.Dataset

    Args:
        data:
            A WordLevel dataset. To include only some of its corpora, select them when loading
            it: `Dataset(name, corpora=[...])`

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        ValueError: If the dataset has fewer than two corpora.
    """
    df = data.as_df()
    freq_cols = df.select(pl.all().exclude(data._token_col)).columns

    return from_polars(df=df, token_col=data._token_col, freq_cols=freq_cols)


def from_list_of_freqs(
    freqs: ListOfFreqs,
    corpus_names: Sequence[str] | None = None,
) -> CatalogData:
    """
    Creates the data for a new catalog from a sequence of token-to-frequency mappings, each
    representing the frequencies of tokens in a particular corpus.

    Args:
        freqs:
            A sequence of token-to-frequency mappings, one per corpus. Each mapping is
            `{token: frequency}` for a single corpus
        corpus_names:
            The names of the corpora, listed in the same order as `freqs`. If not provided, will
            default to `corpus1`, `corpus2`, etc.

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        ValueError: If `freqs` and `corpus_names` have different lengths.
        ValueError: If fewer than two corpora are provided in `freqs`.
        ValueError: If any corpus in `freqs` has no token frequencies.
        TypeError: If any frequency in `freqs` is not an integer.
        ValueError: If a name in `corpus_names` is reserved or used more than once.
    """
    if corpus_names is not None:
        n_freqs = len(freqs)
        n_names = len(corpus_names)
        if n_freqs != n_names:
            raise ValueError(
                f"`freqs` and `corpus_names` must be the same length ({n_freqs} vs. {n_names})"
            )

    return from_corpora(
        corpora=[Corpus.from_freqs(token2freq) for token2freq in freqs],
        corpus_names=corpus_names,
    )


def from_dict_of_freqs(
    freqs: DictOfFreqs,
) -> CatalogData:
    """
    Creates the data for a new catalog from named token-to-frequency mappings.

    Args:
        freqs:
            A mapping of corpus names to token-to-frequency mappings, one per corpus. Each
            mapping is `{corpus: {token: frequency}}`, with one mapping per corpus

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        ValueError: If fewer than two corpora are provided in `freqs`.
        ValueError: If any corpus in `freqs` has no token frequencies.
        TypeError: If any frequency in `freqs` is not an integer.
    """
    if len(freqs) < 2:
        raise ValueError("At least two frequency sets (corpora) need to be provided")

    return from_corpora(
        corpora=[Corpus.from_freqs(token2freq).alias(name) for name, token2freq in freqs.items()]
    )


def from_corpora(
    corpora: Sequence[Corpus],
    corpus_names: Sequence[str] | None = None,
) -> CatalogData:
    """
    Creates the data for a new catalog from a sequence of corpora.

    Each corpus's corpus-level token frequencies become one frequency column of the catalog, and a
    token that is missing from a corpus has a frequency of 0 in it.

    Args:
        corpora:
            The corpora to include in the catalog. A corpus without a name is named by its position
            in `corpora`: `corpus1`, `corpus2`, etc.
        corpus_names:
            The names of the corpora, listed in the same order as `corpora`. If provided, they
            replace the corpora's own names

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        ValueError: If fewer than two corpora are provided in `corpora`.
        ValueError: If `corpora` and `corpus_names` have different lengths.
        ValueError: If a corpus name is reserved: `token`, or any name containing `__wl_`.
        ValueError: If two corpora have the same name.
    """
    if len(corpora) < 2:
        raise ValueError("At least two frequency sets (corpora) need to be provided")

    if corpus_names is not None:
        n_corpora = len(corpora)
        n_names = len(corpus_names)
        if n_corpora != n_names:
            raise ValueError(
                f"`corpora` and `corpus_names` must be the same length ({n_corpora} vs. {n_names})"
            )
        corpora = [corpus.alias(name) for corpus, name in zip(corpora, corpus_names)]

    named_corpora: dict[str, Corpus] = {}
    for n, corpus in enumerate(corpora, start=1):
        if corpus.name is None:
            name = _default_corpus_name(n)
            corpus = corpus.alias(name)
        else:
            name = corpus.name

        if name == TOKEN_COL or "__wl_" in name:
            raise ValueError(f"`{name}` is a reserved name and cannot be used to name a corpus")
        if name in named_corpora:
            raise ValueError(f"Corpus names must be unique, but `{name}` is used more than once")

        named_corpora[name] = corpus

    lf = pl.LazyFrame(schema={TOKEN_COL: pl.String})
    for name, corpus in named_corpora.items():
        lf_corpus = corpus._lf_corpus_freqs.rename({FREQ_COL: name})
        lf = lf.join(lf_corpus, on=TOKEN_COL, how="full", coalesce=True)

    freq_cols = list(named_corpora)
    lf = lf.with_columns(col(freq_cols).fill_null(0))

    return CatalogData(
        df=lf,
        freq_cols=freq_cols,
        corpora=named_corpora,
        comparisons={},
    )


def _default_corpus_name(n: int) -> str:
    """The name of the `n`th corpus (1-indexed) when the user does not provide one"""
    return f"corpus{n}"
