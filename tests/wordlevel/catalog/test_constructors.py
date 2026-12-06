from random import randint, sample

import duckdb
import polars as pl
import pyarrow as pa
import pytest
from polars.testing import assert_frame_equal

from wordlevel.catalog.catalog import Catalog
from wordlevel.catalog.constructors import CatalogData, from_corpora
from wordlevel.comparison.comparison import Comparison
from wordlevel.constants import FREQ_COL, TOKEN_COL
from wordlevel.corpus.corpus import Corpus
from wordlevel.datasets.dataset import Dataset


@pytest.fixture
def token_col() -> str:
    return "word"


@pytest.fixture
def freq_cols() -> list[str]:
    return [f"freq{k}" for k in range(1, 5)]


@pytest.fixture
def words(freq_cols) -> list[str]:
    # Build a-z via chr so elements type as `str`; a string-literal `.split()` types as
    # `list[LiteralString]`, which is not assignable to `list[str]` (list is invariant).
    return [chr(code) for code in range(ord("a"), ord("z") + 1)]


@pytest.fixture
def df_mock(token_col, words, freq_cols) -> pl.LazyFrame:
    """ """
    freqs = [[randint(1, 50) for _ in range(len(words))] for _ in freq_cols]

    return pl.DataFrame({token_col: words, **dict(zip(freq_cols, freqs))}).lazy()


@pytest.fixture
def get_mock_freqs(words):
    def mock_freqs() -> dict[str, int]:
        """ """
        n_words = randint(1, len(words))
        word_indices = sample(range(len(words)), n_words)

        corpus_words = [words[index] for index in word_indices]
        corpus_freqs = [randint(1, 50) for _ in range(n_words)]

        return dict(zip(corpus_words, corpus_freqs))

    return mock_freqs


@pytest.fixture
def mock_comparison_result(df_mock, freq_cols) -> Comparison:
    return Comparison(
        _lf=df_mock,
        reference=freq_cols[0],
        comparison=freq_cols[1],
        alias="test_comparison",
        method="test_method",
        is_weighted_avg=False,
        is_nonnegative=False,
        attributed_by="frequency",
        parameters={},
    )


@pytest.fixture
def mock_catalog_data(mock_comparison_result) -> CatalogData:
    return CatalogData(
        corpora={"a": Corpus({"hi": 1}).alias("a"), "b": Corpus({"hi": 2}).alias("b")},
        comparisons={"comparison": mock_comparison_result},
    )


def assert_corpora_match_freq_cols(
    catalog: Catalog, df: pl.LazyFrame, token_col: str, freq_cols: list[str]
) -> None:
    """Each frequency column of `df` became a corpus, named after it, with that column's freqs."""
    assert list(catalog.corpora) == freq_cols

    for freq_col in freq_cols:
        assert_frame_equal(
            catalog.corpora[freq_col].df_corpus_freqs,
            df.select(
                pl.col(token_col).alias(TOKEN_COL), pl.col(freq_col).alias(FREQ_COL)
            ).collect(),
            check_row_order=False,
        )


class TestConstructors:
    def test_init_from_catalog_data(self, mock_comparison_result, mock_catalog_data):
        """
        Checks a catalog is initialized correctly from catalog data. Does not check that the
        corpora and comparisons are different objects because we assume ownership of copying is
        done by constructors
        """
        catalog = Catalog(mock_catalog_data)

        assert catalog._corpora == mock_catalog_data.corpora
        assert catalog._comparisons == {"comparison": mock_comparison_result}

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_catalog])
    def test_from_catalog(self, mock_catalog_data, constructor):
        """Test initialization from an existing Catalog"""
        cl_original = Catalog(data=mock_catalog_data)
        cl_new = constructor(cl_original)

        # Check that they are distinct class instances
        assert isinstance(cl_new, Catalog)
        assert cl_original is not cl_new

        # Check the classes hold the same data
        assert cl_original._corpora == cl_new._corpora
        assert cl_original._corpora is not cl_new._corpora

        assert cl_original._comparisons == cl_new._comparisons
        assert cl_original._comparisons is not cl_new._comparisons

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_polars])
    def test_from_polars(self, df_mock, token_col, freq_cols, constructor):
        """Test initialization from a dataframe via the from_polars classmethod."""
        catalog = constructor(df_mock, token_col=token_col, freq_cols=freq_cols)

        assert isinstance(catalog, Catalog)

        assert isinstance(catalog._comparisons, dict)
        assert len(catalog._comparisons) == 0

        assert_corpora_match_freq_cols(catalog, df_mock, token_col, freq_cols)

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_polars])
    def test_from_polars_narrows_to_freq_cols(self, df_mock, token_col, freq_cols, constructor):
        """Only the specified frequency columns become corpora."""
        subset_freq_cols = freq_cols[:2]

        catalog = constructor(df_mock, token_col=token_col, freq_cols=subset_freq_cols)

        assert list(catalog.corpora) == subset_freq_cols

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_dataframe])
    def test_from_dataframe_pandas(self, df_mock, token_col, freq_cols, constructor):
        """Test initialization from a pandas dataframe."""
        catalog = constructor(
            df_mock.collect().to_pandas(), token_col=token_col, freq_cols=freq_cols
        )

        assert_corpora_match_freq_cols(catalog, df_mock, token_col, freq_cols)

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_dataframe])
    def test_from_dataframe_pyarrow(self, df_mock, token_col, freq_cols, constructor):
        """Test initialization from a PyArrow table."""
        catalog = constructor(
            df_mock.collect().to_arrow(), token_col=token_col, freq_cols=freq_cols
        )

        assert_corpora_match_freq_cols(catalog, df_mock, token_col, freq_cols)

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_dataframe])
    def test_from_dataframe_duckdb(self, df_mock, token_col, freq_cols, constructor):
        """Test initialization from a DuckDB relation, a lazy backend that must be materialized."""
        # DuckDB resolves the table name against the local scope of the calling frame
        df_native = df_mock.collect()  # ruff: ignore[F841]
        catalog = constructor(
            duckdb.sql("SELECT * FROM df_native"), token_col=token_col, freq_cols=freq_cols
        )

        assert_corpora_match_freq_cols(catalog, df_mock, token_col, freq_cols)

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_dataframe])
    def test_from_dataframe_arrow_c_stream(self, df_mock, token_col, freq_cols, constructor):
        """
        Test initialization from an object that only produces an Arrow C stream. Narwhals has no
        dedicated backend for a RecordBatchReader, so this exercises the `from_arrow` fallback.
        """
        table = df_mock.collect().to_arrow()
        reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches())

        catalog = constructor(reader, token_col=token_col, freq_cols=freq_cols)

        assert_corpora_match_freq_cols(catalog, df_mock, token_col, freq_cols)

    def test_from_dataframe_preserves_polars_lazy(self, df_mock, token_col, freq_cols, monkeypatch):
        """A Polars LazyFrame is used as given, so it is never materialized during construction."""
        monkeypatch.setattr(
            pl.LazyFrame, "collect", lambda *args, **kwargs: pytest.fail("LazyFrame was collected")
        )

        Catalog.from_dataframe(df_mock, token_col=token_col, freq_cols=freq_cols)

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_list_of_freqs])
    @pytest.mark.parametrize("corpus_names", [None, ["ref", "comp1", "comp2"]])
    def test_from_list_of_freqs(self, get_mock_freqs, corpus_names, constructor):
        """Test initialization from a list of frequency dicts"""
        n_corpora = 3
        freqs = [get_mock_freqs() for _ in range(n_corpora)]
        expected_corpora = (
            corpus_names
            if corpus_names is not None
            else [f"corpus{n}" for n in range(1, n_corpora + 1)]
        )

        catalog = constructor(freqs, corpus_names=corpus_names)

        assert isinstance(catalog, Catalog)
        assert isinstance(catalog._comparisons, dict)
        assert len(catalog._comparisons) == 0

        assert list(catalog.corpora) == expected_corpora
        for name, token2freq in zip(expected_corpora, freqs):
            assert dict(catalog.corpora[name].df_corpus_freqs.iter_rows()) == token2freq

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_dict_of_freqs])
    def test_from_dict_of_freqs(self, get_mock_freqs, constructor):
        """Test initialization from a dict of frequency dicts"""
        corpora_names = ["ref", "comp1", "comp2"]
        freqs = {name: get_mock_freqs() for name in corpora_names}

        catalog = constructor(freqs)

        assert isinstance(catalog, Catalog)
        assert isinstance(catalog._comparisons, dict)
        assert len(catalog._comparisons) == 0

        assert list(catalog.corpora) == corpora_names
        for name, token2freq in freqs.items():
            assert dict(catalog.corpora[name].df_corpus_freqs.iter_rows()) == token2freq

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_dataset])
    @pytest.mark.parametrize("corpora", [None, ["Lyndon B. Johnson", "George W. Bush"]])
    def test_from_wl_dataset(self, constructor, corpora):
        """Test initialization from a WordLevel Dataset"""
        dataset = Dataset("presidential_speeches", corpora=corpora)
        token_col = dataset._token_col
        all_corpora = [c for c in dataset.as_df().columns if c != token_col]
        expected_corpora = corpora if corpora is not None else all_corpora

        catalog = constructor(dataset)

        assert isinstance(catalog, Catalog)
        assert isinstance(catalog._comparisons, dict)
        assert len(catalog._comparisons) == 0

        # The corpora are the selected ones (or all of them when None), each with its column's freqs
        assert set(catalog.corpora) == set(expected_corpora)
        df_dataset = dataset.as_df()
        for name in expected_corpora:
            assert_frame_equal(
                catalog.corpora[name].df_corpus_freqs,
                df_dataset.select(
                    pl.col(token_col).alias(TOKEN_COL), pl.col(name).cast(pl.Int64).alias(FREQ_COL)
                ),
                check_row_order=False,
            )


class TestConstructorValidation:
    def test_from_polars_duplicate_freq_cols(self, df_mock, freq_cols, token_col):
        catalog = Catalog(data=df_mock, token_col=token_col, freq_cols=freq_cols + freq_cols)

        assert list(catalog.corpora) == freq_cols

    def test_from_polars_invalid_freq_cols(self, df_mock, freq_cols, token_col):
        """Test that from_polars throws an error if not all the columns are specified"""
        with pytest.raises(
            ValueError, match="`freq_cols` must be specified if providing a DataFrame"
        ):
            Catalog(data=df_mock, token_col=token_col, freq_cols=None)

        with pytest.raises(KeyError, match="Frequency column not in provided dataframe"):
            Catalog(data=df_mock, token_col=token_col, freq_cols=freq_cols + ["1000freq"])

        for not_enough_cols in [[], [freq_cols[0]]]:
            with pytest.raises(ValueError, match="At least two frequency columns"):
                Catalog(data=df_mock, token_col=token_col, freq_cols=not_enough_cols)

    def test_from_polars_invalid_token_col(self, df_mock, freq_cols, token_col):
        """Test that from_polars throws an error if not all the columns are specified"""
        with pytest.raises(
            ValueError, match="`token_col` must be specified if providing a DataFrame"
        ):
            Catalog(data=df_mock, token_col=None, freq_cols=freq_cols)

        with pytest.raises(KeyError, match="Token column not in provided dataframe"):
            Catalog(data=df_mock, token_col="wordcol", freq_cols=freq_cols)

    def test_from_dataframe_unsupported_type(self, freq_cols, token_col):
        """Objects that are not dataframes are rejected by `from_dataframe`."""
        with pytest.raises(TypeError, match="Input type not supported"):
            Catalog.from_dataframe(
                "not a dataframe",  # type: ignore[arg-type]
                token_col=token_col,
                freq_cols=freq_cols,
            )

    def test_from_dataframe_invalid_token_col(self, df_mock, freq_cols, token_col):
        """Column validation is applied after the dataframe is converted to Polars."""
        with pytest.raises(KeyError, match="Token column not in provided dataframe"):
            Catalog(data=df_mock.collect().to_pandas(), token_col="wordcol", freq_cols=freq_cols)

    def test_from_list_of_freqs_invalid(self, get_mock_freqs):
        """Test that from_list_of_freqs raises errors for invalid inputs"""
        mock = get_mock_freqs()

        with pytest.raises(ValueError, match="At least two frequency sets"):
            Catalog([mock])

        with pytest.raises(ValueError, match="`freqs` and `corpus_names` must be the same length"):
            Catalog([mock, mock], corpus_names=["only_one"])

        with pytest.raises(ValueError, match="There are no token frequencies"):
            Catalog([mock, {}])

    def test_from_dict_of_freqs_invalid(self, get_mock_freqs):
        """Test that from_dict_of_freqs raises errors for invalid inputs"""
        mock = get_mock_freqs()

        with pytest.raises(ValueError, match="At least two frequency sets"):
            Catalog({"corpus1": mock})

        with pytest.raises(ValueError, match="There are no token frequencies"):
            Catalog({"corpus1": mock, "corpus2": {}})


class TestConstructorMutation:
    def test_from_catalog_comparisons_mutation_independence(self, mock_catalog_data, df_mock):
        """Test that mutating the original catalog's comparisons dict doesn't affect the copy."""
        cl_original = Catalog(data=mock_catalog_data)
        cl_new = Catalog(data=cl_original)

        # Get original comparisons
        original_comparisons = cl_new._comparisons.copy()

        # Mutate the original's comparisons dict
        new_result = Comparison(
            _lf=df_mock,
            reference="a",
            comparison="b",
            alias="new_comparison",
            method="test",
            is_weighted_avg=False,
            is_nonnegative=False,
            attributed_by="frequency",
            parameters={},
        )
        cl_original._comparisons["new_comparison"] = new_result

        # Verify the new catalog's comparisons dict is unchanged
        assert cl_new._comparisons == original_comparisons
        assert "new_comparison" not in cl_new._comparisons
        assert "new_comparison" in cl_original._comparisons


class TestFromCorpora:
    def test_builds_without_collecting(self):
        runs: list[int] = []

        def count_run(df: pl.DataFrame) -> pl.DataFrame:
            runs.append(1)
            return df

        lf = pl.LazyFrame({"word": ["hi"], "count": [1]}).map_batches(count_run)
        corpora = [
            Corpus.from_polars(lf, token_col="word", freq_col="count"),
            Corpus({"hi": 2}),
        ]

        from_corpora(corpora=corpora)

        assert len(runs) == 0

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_corpora])
    def test_catalog_from_corpora(self, constructor):
        corpora = [Corpus({"hi": 1}).alias("a"), Corpus({"hi": 2}).alias("b")]

        catalog = constructor(corpora)

        assert list(catalog.corpora) == ["a", "b"]

    def test_corpus_names_replace_own_names_and_name_unnamed(self):
        corpora = [Corpus({"hi": 1}).alias("a"), Corpus({"hi": 2})]

        data = from_corpora(corpora=corpora, corpus_names=["x", "y"])

        assert list(data.corpora) == ["x", "y"]

    @pytest.mark.parametrize("constructor", [Catalog, Catalog.from_corpora])
    def test_catalog_names_corpora_by_corpus_names(self, constructor):
        corpora = [Corpus({"hi": 1}).alias("a"), Corpus({"hi": 2}).alias("b")]

        catalog = constructor(corpora, corpus_names=["x", "y"])

        assert list(catalog.corpora) == ["x", "y"]


class TestCatalogCorpora:
    def test_corpora_keyed_by_name_with_unnamed_named_by_position(self):
        corpus_a = Corpus({"hi": 1}).alias("a")

        catalog = Catalog([corpus_a, Corpus({"hi": 2})])

        assert list(catalog.corpora) == ["a", "corpus2"]
        assert catalog.corpora["a"] is corpus_a

    def test_list_of_freqs_corpora_named_by_position(self):
        catalog = Catalog([{"hi": 1}, {"hi": 2}])

        assert list(catalog.corpora) == ["corpus1", "corpus2"]

    def test_copies_share_corpora(self):
        catalog = Catalog({"a": {"hi": 1}, "b": {"hi": 2}})

        catalog_copy = Catalog(catalog)

        assert catalog_copy.corpora["a"] is catalog.corpora["a"]

    def test_wide_frame_split_keeps_zero_freqs(self):
        df = pl.DataFrame({"word": ["hi", "bye"], "a": [0, 1], "b": [1, 1]})

        catalog = Catalog(df, token_col="word", freq_cols=["a", "b"])

        df_corpus = catalog.corpora["a"].df_corpus_freqs
        assert df_corpus.filter(pl.col(TOKEN_COL) == "hi")[FREQ_COL].to_list() == [0]
