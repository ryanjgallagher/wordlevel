from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from functools import cached_property
from types import MappingProxyType

import polars as pl
from narwhals.typing import IntoFrame
from typing_extensions import TypeIs

from wordlevel.catalog.constructors import (
    CatalogData,
    DictOfFreqs,
    ListOfFreqs,
    from_catalog,
    from_corpora,
    from_dataframe,
    from_dict_of_freqs,
    from_list_of_freqs,
    from_polars,
    from_wl_dataset,
)
from wordlevel.comparison.comparison import Comparison, ComparisonExpr
from wordlevel.corpus.corpus import Corpus
from wordlevel.datasets.dataset import Dataset
from wordlevel.frames import is_dataframe
from wordlevel.plots.plotter import Plotter


class Catalog:
    """
    The workspace for corpora and making comparisons between them.

    For specific construction functions, see the [construction](construct/index.md) documentation.

    Args:
        data:
            The corpora token-frequency data. Accepts a Polars DataFrame or LazyFrame, a dataframe
            from any other backend supported by Narwhals,
            [`ListOfFreqs`][wordlevel.catalog.constructors.ListOfFreqs],
            [`DictOfFreqs`][wordlevel.catalog.constructors.DictOfFreqs], a sequence of `Corpus`
            objects, or an existing `Catalog`. The class will attempt to infer the structure of the
            data and use the appropriate constructor.
        token_col:
            If the `data` is a dataframe, the column that contains the tokens (words, subwords,
            n-grams, etc.). Ignored otherwise
        freq_cols:
            If the `data` is a dataframe, the columns that contain the token frequencies of each
            corpus, which must be provided. Ignored otherwise
        corpus_names:
            If the `data` is a [`ListOfFreqs`][wordlevel.catalog.constructors.ListOfFreqs] or a
            sequence of `Corpus` objects, the names of the corpora, listed in the same order as
            `data`. For corpora, they replace the corpora's own names. If not provided, a
            corpus keeps its own name, or defaults to `corpus1`, `corpus2`, etc. Ignored otherwise

    Raises:
        TypeError: If `data` is not one of the supported types.
        TypeError: If `data` is a sequence that mixes `Corpus` objects with other types.
    """

    def __init__(
        self,
        data: pl.DataFrame
        | pl.LazyFrame
        | IntoFrame
        | Catalog
        | CatalogData
        | DictOfFreqs
        | ListOfFreqs
        | Sequence[Corpus]
        | Dataset,
        token_col: str | None = None,
        freq_cols: Sequence[str] | None = None,
        corpus_names: Sequence[str] | None = None,
    ) -> None:
        if isinstance(data, CatalogData):
            init_data = data
        elif isinstance(data, Catalog):
            init_data = from_catalog(data)
        elif isinstance(data, Dataset):
            init_data = from_wl_dataset(data=data)
        elif isinstance(data, (pl.DataFrame, pl.LazyFrame)):
            if token_col is None:
                raise ValueError("`token_col` must be specified if providing a DataFrame")
            if freq_cols is None:
                raise ValueError("`freq_cols` must be specified if providing a DataFrame")
            init_data = from_polars(
                df=data,
                token_col=token_col,
                freq_cols=freq_cols,
            )
        elif is_dataframe(data):
            if token_col is None:
                raise ValueError("`token_col` must be specified if providing a DataFrame")
            if freq_cols is None:
                raise ValueError("`freq_cols` must be specified if providing a DataFrame")
            init_data = from_dataframe(
                df=data,
                token_col=token_col,
                freq_cols=freq_cols,
            )
        elif isinstance(data, Mapping):
            init_data = from_dict_of_freqs(freqs=data)
        elif _is_corpora(data):
            init_data = from_corpora(corpora=data, corpus_names=corpus_names)
        elif isinstance(data, Sequence):
            if any(isinstance(item, Corpus) for item in data):
                raise TypeError("A sequence that contains a `Corpus` must contain only corpora")
            init_data = from_list_of_freqs(freqs=data, corpus_names=corpus_names)
        else:
            raise TypeError(f"Input type not supported: {type(data)}")

        self._init_from_catalog_data(init_data)

    def _init_from_catalog_data(self, data: CatalogData) -> None:
        """
        Initializes the catalog given the core `CatalogData`.
        """
        self._df = data.df
        self._freq_cols = set(data.freq_cols)
        self._corpora = data.corpora
        self._comparisons = data.comparisons

    @classmethod
    def from_catalog(cls, catalog: Catalog) -> Catalog:
        """
        Creates a new catalog from an existing one.

        The new catalog copies the data of the original one without mutating it.

        Example:
            ```python
            --8<-- "snippets/catalog/catalog.py:from_catalog"
            ```

        Args:
            catalog: An existing `Catalog`

        Returns:
            A new `Catalog` with the same internal data as the provided catalog
        """
        init_data = from_catalog(catalog)

        return cls(data=init_data)

    @classmethod
    def from_polars(
        cls,
        df: pl.DataFrame | pl.LazyFrame,
        token_col: str,
        freq_cols: Collection[str],
    ) -> Catalog:
        """
        Creates a `Catalog` of corpora from a Polars dataframe.

        Example:
            ```python
            --8<-- "snippets/catalog/catalog.py:from_polars"
            ```

        Args:
            df:
                A Polars DataFrame or LazyFrame containing corpus information. Rows are tokens and
                columns are their frequencies in different corpora
            token_col:
                The column that contains the tokens (words, subwords, n-grams, etc.)
            freq_cols:
                The columns that contain the token frequencies of each corpus. Each column becomes
                a corpus named after it

        Returns:
            A `Catalog` of corpora representing the provided tokens and frequencies

        Raises:
            KeyError: If `token_col` is not a column in `df`.
            KeyError: If any column in `freq_cols` is not a column in `df`.
            ValueError: If fewer than two columns are provided in `freq_cols`.
            TypeError: If any column in `freq_cols` does not have an integer dtype.
        """
        init_data = from_polars(
            df=df,
            token_col=token_col,
            freq_cols=freq_cols,
        )

        return cls(data=init_data)

    @classmethod
    def from_dataframe(
        cls,
        df: IntoFrame,
        token_col: str,
        freq_cols: Collection[str],
    ) -> Catalog:
        """
        Creates a `Catalog` of corpora from any dataframe supported by Narwhals.

        The dataframe is converted to Polars before the catalog is constructed.

        Warning:
            The catalog's engine is backed by Polars. Any dataframe it returns is a Polars
            dataframe, regardless of the backend that the data came from.

            Polars dataframes are used as given, so a LazyFrame stays lazy. Dataframes from other
            lazy backends, like DuckDB and PySpark, are materialized in memory.

        Example:
            ```python
            --8<-- "snippets/catalog/catalog.py:from_dataframe"
            ```

        Args:
            df:
                A dataframe containing corpus information, from any backend supported by Narwhals.
                Rows are tokens and columns are their frequencies in different corpora
            token_col:
                The column that contains the tokens (words, subwords, n-grams, etc.)
            freq_cols:
                The columns that contain the token frequencies of each corpus. Each column becomes
                a corpus named after it

        Returns:
            A `Catalog` of corpora representing the provided tokens and frequencies

        Raises:
            TypeError: If `df` is not a dataframe that can be converted to Polars.
            KeyError: If `token_col` is not a column in `df`.
            KeyError: If any column in `freq_cols` is not a column in `df`.
            ValueError: If fewer than two columns are provided in `freq_cols`.
            TypeError: If any column in `freq_cols` does not have an integer dtype.
        """
        init_data = from_dataframe(
            df=df,
            token_col=token_col,
            freq_cols=freq_cols,
        )

        return cls(data=init_data)

    @classmethod
    def from_list_of_freqs(
        cls,
        freqs: ListOfFreqs,
        corpus_names: Sequence[str] | None = None,
    ) -> Catalog:
        """
        Creates a `Catalog` of corpora from a sequence of token-to-frequency mappings, each
        representing the frequencies of tokens in a particular corpus.

        Example:
            ```python
            --8<-- "snippets/catalog/catalog.py:from_list_of_freqs"
            ```

        Args:
            freqs:
                A sequence of token-to-frequency mappings, one per corpus. Each mapping is
                `{token: frequency}` for a single corpus
            corpus_names:
                The names of the corpora, listed in the same order as `freqs`. If not provided, will
                default to `corpus1`, `corpus2`, etc.

        Returns:
            A `Catalog` of corpora representing the provided tokens and frequencies

        Raises:
            ValueError: If `freqs` and `corpus_names` have different lengths.
            ValueError: If fewer than two corpora are provided in `freqs`.
            ValueError: If any corpus in `freqs` has no token frequencies.
            TypeError: If any frequency in `freqs` is not an integer.
            ValueError: If a name in `corpus_names` is reserved or used more than once.
        """
        init_data = from_list_of_freqs(freqs=freqs, corpus_names=corpus_names)

        return cls(data=init_data)

    @classmethod
    def from_dict_of_freqs(cls, freqs: DictOfFreqs) -> Catalog:
        """
        Creates a `Catalog` of corpora from named token-to-frequency mappings.

        Example:
            ```python
            --8<-- "snippets/catalog/catalog.py:from_dict_of_freqs"
            ```

        Args:
            freqs:
                A mapping of corpus names to token-to-frequency mappings, one per corpus. Each
                mapping is `{corpus: {token: frequency}}`, with one mapping per corpus

        Returns:
            A `Catalog` of corpora representing the provided tokens and frequencies

        Raises:
            ValueError: If fewer than two corpora are provided in `freqs`.
            ValueError: If any corpus in `freqs` has no token frequencies.
            TypeError: If any frequency in `freqs` is not an integer.
        """
        init_data = from_dict_of_freqs(freqs=freqs)

        return cls(data=init_data)

    @classmethod
    def from_corpora(
        cls,
        corpora: Sequence[Corpus],
        corpus_names: Sequence[str] | None = None,
    ) -> Catalog:
        """
        Creates a `Catalog` from a sequence of corpora.

        Each corpus is named by `corpus_names` if provided, or otherwise by its own name. A corpus
        without a name is named by its position in `corpora`: `corpus1`, `corpus2`, etc. A token
        that is missing from a corpus has a frequency of 0 in it.

        Args:
            corpora:
                The `Corpus` objects to include in the catalog
            corpus_names:
                The names of the corpora, listed in the same order as `corpora`. If provided, they
                replace the corpora's own names

        Returns:
            A `Catalog` of the provided corpora

        Raises:
            ValueError: If fewer than two corpora are provided in `corpora`.
            ValueError: If `corpora` and `corpus_names` have different lengths.
            ValueError: If a corpus name is reserved: `token`, or any name containing `__wl_`.
            ValueError: If two corpora have the same name.
        """
        init_data = from_corpora(corpora=corpora, corpus_names=corpus_names)

        return cls(data=init_data)

    @classmethod
    def from_dataset(cls, data: Dataset) -> Catalog:
        """
        Creates a `Catalog` from a WordLevel pre-made dataset, including every corpus in it.

        Args:
            data:
                A WordLevel dataset. To include only some of its corpora, select them when loading
                it: `Dataset(name, corpora=[...])`

        Returns:
            A `Catalog` of corpora representing the provided WordLevel dataset

        Raises:
            ValueError: If the dataset has fewer than two corpora.
        """
        init_data = from_wl_dataset(data=data)

        return cls(data=init_data)

    @property
    def corpora(self) -> Mapping[str, Corpus]:
        """
        Corpora in the catalog, keyed by name.
        """
        return MappingProxyType(self._corpora)

    @property
    def comparisons(self) -> Mapping[str, Comparison]:
        """
        Comparisons made between corpora in the catalog, keyed by each comparison's alias.
        """
        return MappingProxyType(self._comparisons)

    @property
    def df(self) -> pl.DataFrame:
        """
        Dataframe representing the frequencies of tokens in the corpora in the catalog.
        """
        return self._df.collect()

    @cached_property
    def plot(self) -> Plotter:
        """
        Namespace for plotting methods. See [available plots](plot/index.md).
        """
        return Plotter(self.comparisons)

    def with_comparisons(self, *exprs: ComparisonExpr) -> Catalog:
        """
        Returns a new catalog with comparisons added to it.

        New comparisons will overwrite existing comparisons with the same name.

        Example:
            ```python
            --8<-- "snippets/catalog/catalog.py:setup"

            --8<-- "snippets/catalog/catalog.py:with_comparisons"
            ```

        Args:
            exprs: The comparisons to add to the catalog

        Returns:
            The catalog with the comparisons added to it

        Raises:
            KeyError: If a comparison's reference or comparison corpus is not in the catalog.
        """
        catalog = self.__class__(self)

        for expr in exprs:
            reference = expr._state.reference
            comparison = expr._state.comparison

            for name in (reference, comparison):
                if name not in self._corpora:
                    raise KeyError(f"Corpus not in catalog: {name!r}")

            result = Comparison.from_expr(
                expr=expr,
                df_ref=self._corpora[reference]._lf_corpus_freqs,
                df_cmp=self._corpora[comparison]._lf_corpus_freqs,
            )
            catalog._comparisons[result.alias] = result

        return catalog


def _is_corpora(data: object) -> TypeIs[Sequence[Corpus]]:
    """Whether `data` is a sequence of only `Corpus` objects"""
    return isinstance(data, Sequence) and all(isinstance(item, Corpus) for item in data)
