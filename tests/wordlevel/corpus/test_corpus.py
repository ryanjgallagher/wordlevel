import polars as pl
import pytest

from wordlevel.constants import DOC_ID_COL, TOKEN
from wordlevel.corpus.constructors import CorpusData
from wordlevel.corpus.corpus import Corpus


class TestConstructors:
    def test_from_corpus_data(self):
        """`CorpusData` is used as given."""
        lf = pl.LazyFrame({DOC_ID_COL: [0], TOKEN: ["a"]})

        corpus = Corpus(CorpusData(lf=lf, name="named"))

        assert corpus._lf is lf
        assert corpus._name == "named"

    @pytest.mark.parametrize("constructor", [Corpus, Corpus.from_polars])
    @pytest.mark.parametrize("to_frame", [pl.DataFrame, pl.LazyFrame], ids=["eager", "lazy"])
    def test_from_polars(self, constructor, to_frame):
        df = to_frame({"doc": ["d1", "d2"], "word": ["a", "b"], "count": [1, 2]})

        corpus = constructor(df, token_col="word", freq_col="count", doc_col="doc")

        assert corpus._lf.collect()[DOC_ID_COL].to_list() == ["d1", "d2"]

    @pytest.mark.parametrize("constructor", [Corpus, Corpus.from_dataframe])
    def test_from_dataframe(self, constructor):
        df = pl.DataFrame({"doc": ["d1", "d2"], "word": ["a", "b"], "count": [1, 2]})

        corpus = constructor(df.to_pandas(), token_col="word", freq_col="count", doc_col="doc")

        assert corpus._lf.collect()[DOC_ID_COL].to_list() == ["d1", "d2"]

    @pytest.mark.parametrize("constructor", [Corpus, Corpus.from_freqs])
    def test_from_freqs(self, constructor):
        corpus = constructor({"a": 1, "b": 2})

        assert corpus._lf.collect()[TOKEN].to_list() == ["a", "b"]


class TestConstructorValidation:
    @pytest.mark.parametrize(
        "to_frame",
        [pl.DataFrame, pl.LazyFrame, lambda data: pl.DataFrame(data).to_pandas()],
        ids=["polars-eager", "polars-lazy", "pandas"],
    )
    @pytest.mark.parametrize(
        ("token_col", "freq_col", "missing"),
        [(None, "count", "token_col"), ("word", None, "freq_col")],
        ids=["token_col", "freq_col"],
    )
    def test_frame_without_required_col_raises(self, to_frame, token_col, freq_col, missing):
        df = to_frame({"word": ["a"], "count": [1]})

        with pytest.raises(ValueError, match=f"`{missing}` must be specified"):
            Corpus(df, token_col=token_col, freq_col=freq_col)

    def test_unsupported_type_raises(self):
        with pytest.raises(TypeError, match="Input type not supported"):
            Corpus(["a", "b"])  # type: ignore[arg-type]  # testing invalid input
