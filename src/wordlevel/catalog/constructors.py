from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import polars as pl
import polars.selectors as cs
from narwhals.typing import IntoFrame
from polars import col

from wordlevel.constants import FREQ_COL, NORMALIZATION_SUFFIX, TOKEN
from wordlevel.datasets.dataset import Dataset
from wordlevel.frames import to_polars
from wordlevel.utils import normalize_freqs


if TYPE_CHECKING:
    from wordlevel.catalog.catalog import Catalog
    from wordlevel.comparison.comparison import Comparison
    from wordlevel.corpus.corpus import Corpus


@dataclass
class CatalogData:
    """
    The core data that is required to initialize and copy a `Catalog`

    Args:
        df: Polars
            DataFrame representing the frequencies of tokens in the corpora in the catalog.
        token_col:
            The column in `df` that contains the tokens (words, subwords, n-grams, etc.)
        freq_cols:
            The columns in `df` that include the token frequencies for each corpus
        normalization_suffix:
            The suffix used on the `freq_cols` to indicate their normalized forms where all
            frequencies are in the range $[0, 1]$ and sum to 1
        comparisons:
            Comparisons made between corpora in the catalog, keyed by each comparison's alias
    """

    df: pl.LazyFrame
    token_col: str
    freq_cols: Collection[str]
    normalization_suffix: str
    comparisons: dict[str, Comparison]


ListOfFreqs: TypeAlias = Sequence[Mapping[str, float]]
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


DictOfFreqs: TypeAlias = Mapping[str, Mapping[str, float]]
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
        token_col=catalog._token_col,
        freq_cols=catalog._freq_cols,
        normalization_suffix=catalog._normalization_suffix,
        comparisons=catalog._comparisons.copy(),
    )


def from_polars(
    df: pl.DataFrame | pl.LazyFrame,
    token_col: str,
    freq_cols: Collection[str],
    normalize: bool = True,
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
        normalize:
            Whether to normalize the corpus frequencies for each corpus so that they are in the
            range $[0, 1]$ and sum to 1. The original corpus frequencies will be preserved

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        KeyError: If `token_col` is not a column in `df`.
        KeyError: If any column in `freq_cols` is not a column in `df`.
        ValueError: If fewer than two columns are provided in `freq_cols`.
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

    # Do necessary transformations
    lf = (
        df.clone()
        .lazy()
        .select(token_col, *[col(freq_col).fill_null(0) for freq_col in deduped_freq_cols])
        .with_columns((cs.by_name(deduped_freq_cols) & cs.integer()).cast(pl.Int64))
    )

    if normalize:
        lf = _normalize_frequency_columns(
            lf,
            freq_cols=deduped_freq_cols,
            normalization_suffix=NORMALIZATION_SUFFIX,
        )
        normalization_suffix = NORMALIZATION_SUFFIX
    else:
        normalization_suffix = ""

    return CatalogData(
        df=lf,
        token_col=token_col,
        freq_cols=deduped_freq_cols,
        normalization_suffix=normalization_suffix,
        comparisons={},
    )


def from_dataframe(
    df: IntoFrame,
    token_col: str,
    freq_cols: Collection[str],
    normalize: bool = True,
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
        normalize:
            Whether to normalize the corpus frequencies for each corpus so that they are in the
            range $[0, 1]$ and sum to 1. The original corpus frequencies will be preserved

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        TypeError: If `df` is not a dataframe that can be converted to Polars.
        KeyError: If `token_col` is not a column in `df`.
        KeyError: If any column in `freq_cols` is not a column in `df`.
        ValueError: If fewer than two columns are provided in `freq_cols`.
    """
    return from_polars(
        df=to_polars(df),
        token_col=token_col,
        freq_cols=freq_cols,
        normalize=normalize,
    )


def from_wl_dataset(data: Dataset, corpora: Collection[str] | None = None) -> CatalogData:
    """
    Creates the data for a new catalog from a wl.Dataset

    Args:
        data:
            A WordLevel dataset
        corpora:
            The names of the corpora to include

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        KeyError: If any corpus in `corpora` is not a valid specifier
        ValueError: If fewer than two `corpora` are provided
    """
    df = data.as_df()

    if corpora is None:
        freq_cols = df.select(pl.all().exclude(data._token_col)).columns
    else:
        freq_cols = corpora

    return from_polars(df=df, token_col=data._token_col, freq_cols=freq_cols)


def from_list_of_freqs(
    freqs: ListOfFreqs,
    corpora: Sequence[str] | None = None,
) -> CatalogData:
    """
    Creates the data for a new catalog from a sequence of token-to-frequency mappings, each
    representing the frequencies of tokens in a particular corpus.

    Args:
        freqs:
            A sequence of token-to-frequency mappings, one per corpus. Each mapping is
            `{token: frequency}` for a single corpus
        corpora:
            The names of the corpora, listed in the same order as `freqs`. If not provided, will
            default to `corpus1`, `corpus2`, etc.

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        ValueError: If `freqs` and `corpora` have different lengths.
        ValueError: If fewer than two corpora are provided in `freqs`.
        ValueError: If any corpus in `freqs` has no token frequencies.
    """
    if corpora is None:
        corpora = [_default_corpus_name(n) for n in range(1, len(freqs) + 1)]
    else:
        n_freqs = len(freqs)
        n_corpora = len(corpora)
        if n_freqs != n_corpora:
            raise ValueError(
                f"`freqs` and `corpora` must be the same length ({n_freqs} vs. {n_corpora})"
            )

    if len(freqs) < 2:
        raise ValueError("At least two frequency sets (corpora) need to be provided")

    return _from_freqs(
        freqs=zip(corpora, freqs),
        token=TOKEN,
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
    """
    if len(freqs) < 2:
        raise ValueError("At least two frequency sets (corpora) need to be provided")

    return _from_freqs(
        freqs=freqs.items(),
        token=TOKEN,
    )


def from_corpora(corpora: Sequence[Corpus]) -> CatalogData:
    """
    Creates the data for a new catalog from a sequence of corpora.

    Each corpus's corpus-level token frequencies become one frequency column of the catalog, and a
    token that is missing from a corpus has a frequency of 0 in it.

    Args:
        corpora:
            The corpora to include in the catalog. A corpus without a name is named by its position
            in `corpora`: `corpus1`, `corpus2`, etc.

    Returns:
        The `CatalogData` needed to initialize a new catalog

    Raises:
        ValueError: If fewer than two corpora are provided in `corpora`.
        ValueError: If a corpus name is reserved: `token`, or any name containing `__wl_`.
        ValueError: If two corpora have the same name.
    """
    if len(corpora) < 2:
        raise ValueError("At least two frequency sets (corpora) need to be provided")

    names = [
        _default_corpus_name(n) if corpus.name is None else corpus.name
        for n, corpus in enumerate(corpora, start=1)
    ]

    seen_names: set[str] = set()
    for name in names:
        if name == TOKEN or "__wl_" in name:
            raise ValueError(f"`{name}` is a reserved name and cannot be used to name a corpus")
        if name in seen_names:
            raise ValueError(f"Corpus names must be unique, but `{name}` is used more than once")

        seen_names.add(name)

    lf = pl.LazyFrame(schema={TOKEN: pl.String})
    for name, corpus in zip(names, corpora):
        lf_corpus = corpus._lf_corpus_freqs.rename({FREQ_COL: name})
        lf = lf.join(lf_corpus, on=TOKEN, how="full", coalesce=True)

    return from_polars(df=lf, token_col=TOKEN, freq_cols=names)


def _default_corpus_name(n: int) -> str:
    """The name of the `n`th corpus (1-indexed) when the user does not provide one"""
    return f"corpus{n}"


def _from_freqs(
    freqs: Iterable[tuple[str, Mapping[str, float]]],
    token: str = TOKEN,
) -> CatalogData:
    """
    Creates the data for a new catalog from token-frequency data structures

    Args:
        freqs:
            A sequence of tuples, one per corpus. Each tuple is `(corpus, {token: frequency})`
        token:
            The name to use for the column representing tokens in the produced catalog dataframe

    Returns:
        The `CatalogData` needed to initialize a new catalog
    """
    freq_cols: list[str] = []
    lf = pl.LazyFrame(schema={token: pl.String})

    for corpus, token2freq in freqs:
        if not token2freq:
            raise ValueError(f"There are no token frequencies for `{corpus}`")

        freq_cols.append(corpus)

        tokens, token_freqs = zip(*token2freq.items())
        lf_corpus = pl.LazyFrame([tokens, token_freqs], schema=[token, corpus])
        lf = lf.join(lf_corpus, on=token, how="full", coalesce=True)

    return from_polars(
        lf,
        token_col=token,
        freq_cols=freq_cols,
    )


def _normalize_frequency_columns(
    df: pl.LazyFrame,
    freq_cols: Collection[str],
    normalization_suffix: str = NORMALIZATION_SUFFIX,
) -> pl.LazyFrame:
    """
    Normalizes columns in a dataframe so all values are in the range $[0, 1]$ and sum to 1. The
    normalized columns are named using a `normalization_suffix`, appended to the original column
    names.
    """
    normed_cols = [
        normalize_freqs(col(freq_col)).alias(f"{freq_col}{normalization_suffix}")
        for freq_col in freq_cols
    ]

    return df.with_columns(*normed_cols)
