from types import MappingProxyType

import altair as alt
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from wordlevel.catalog.catalog import Catalog
from wordlevel.comparison.comparison import Comparison, comp
from wordlevel.constants import RANK_COL, SCORE_COL, TOKEN_COL
from wordlevel.corpus.corpus import Corpus
from wordlevel.plots.plotter import Plotter


@pytest.fixture
def df_mock() -> pl.DataFrame:
    """Simple test DataFrame with multiple frequency columns."""
    return pl.DataFrame(
        {
            TOKEN_COL: ["the", "cat", "dog", "ran", "fast"],
            "freq1": [100, 50, 30, 20, 10],
            "freq2": [90, 60, 25, 18, 15],
            "freq3": [85, 70, 20, 15, 20],
        }
    )


@pytest.fixture
def catalog(df_mock) -> Catalog:
    """Pre-initialized Catalog for testing."""
    return Catalog(df_mock, token_col=TOKEN_COL, freq_cols=["freq1", "freq2", "freq3"])


# ============================================================================
# Test adding comparisons to catalog
# ============================================================================


class TestWithComparisons:
    """Test the with_comparisons() method."""

    def test_with_comparisons_adds_single_comparison(self, catalog) -> None:
        """Test adding a single comparison returns new catalog with result."""
        comparison = comp("freq1", "freq2").score.proportion().alias("test_comp")
        catalog_new = catalog.with_comparisons(comparison)

        assert catalog_new is not catalog

        assert "test_comp" in catalog_new.comparisons
        assert "test_comp" not in catalog.comparisons

    def test_with_comparisons_adds_multiple_comparisons_immutably(self, catalog) -> None:
        """Test adding multiple comparisons in one call."""
        comp1 = comp("freq1", "freq2").score.proportion().alias("comp1")
        comp2 = comp("freq2", "freq3").score.proportion().alias("comp2")

        catalog_new = catalog.with_comparisons(comp1, comp2)

        assert "comp1" in catalog_new.comparisons
        assert "comp2" in catalog_new.comparisons
        assert len(catalog_new.comparisons) == 2
        assert len(catalog.comparisons) == 0

    def test_with_comparisons_chaining(self, catalog) -> None:
        """Test that comparisons can be chained."""
        comp1 = comp("freq1", "freq2").score.proportion().alias("comp1")
        comp2 = comp("freq2", "freq3").score.proportion().alias("comp2")
        comp3 = comp("freq1", "freq3").score.proportion().alias("comp3")

        catalog_new = (
            catalog.with_comparisons(comp1).with_comparisons(comp2).with_comparisons(comp3)
        )

        # All three comparisons present
        assert "comp1" in catalog_new.comparisons
        assert "comp2" in catalog_new.comparisons
        assert "comp3" in catalog_new.comparisons
        assert len(catalog_new.comparisons) == 3

    def test_with_comparisons_scores_the_corpora_it_names(self, catalog) -> None:
        """
        The comparison is scored on the catalog's corpora that it names, the reference as the
        reference and the comparison as the comparison.
        """
        expr = comp("freq3", "freq1").score.frequency().alias("test_comp")

        result = catalog.with_comparisons(expr).comparisons["test_comp"]
        expected = Comparison.from_expr(
            expr,
            df_ref=catalog.corpora["freq3"].df_corpus_freqs,
            df_cmp=catalog.corpora["freq1"].df_corpus_freqs,
        )

        assert_frame_equal(result.df, expected.df, check_row_order=False)

    def test_null_frequency_compares_like_a_zero(self) -> None:
        """
        A null frequency drops the token from its corpus, and a comparison fills a token missing
        from a corpus with 0, so a null scores exactly as an explicit 0 would.
        """
        df_null = pl.DataFrame({TOKEN_COL: ["the", "cat"], "a": [5, None], "b": [3, 2]})
        df_zero = pl.DataFrame({TOKEN_COL: ["the", "cat"], "a": [5, 0], "b": [3, 2]})
        expr = comp("a", "b").score.proportion().alias("x")

        from_null = Catalog(df_null, token_col=TOKEN_COL, freq_cols=["a", "b"]).with_comparisons(
            expr
        )
        from_zero = Catalog(df_zero, token_col=TOKEN_COL, freq_cols=["a", "b"]).with_comparisons(
            expr
        )

        assert_frame_equal(
            from_null.comparisons["x"].df, from_zero.comparisons["x"].df, check_row_order=False
        )

    @pytest.mark.parametrize("reference, comparison", [("missing", "freq2"), ("freq1", "missing")])
    def test_with_comparisons_raises_for_a_corpus_not_in_the_catalog(
        self, catalog, reference, comparison
    ) -> None:
        """A comparison names its corpora, so both have to be in the catalog."""
        expr = comp(reference, comparison).score.proportion()

        with pytest.raises(KeyError, match="missing"):
            catalog.with_comparisons(expr)


# ============================================================================
# Test accessing properties of the catalog
# ============================================================================


class TestCatalogProperties:
    """Test the comparisons property."""

    def test_comparisons_readonly(self, catalog) -> None:
        """Test that comparisons property returns read-only MappingProxyType."""
        comparison = comp("freq1", "freq2").score.proportion().alias("test")
        catalog_new = catalog.with_comparisons(comparison)

        assert isinstance(catalog_new.comparisons, MappingProxyType)

        # Check it cannot be modified
        with pytest.raises(TypeError):
            catalog_new.comparisons["new_key"] = "value"

    def test_comparison_result_has_token_and_normalized_columns(self, df_mock) -> None:
        """A comparison result names its token column `token` and has normalized frequencies."""
        catalog = Catalog(
            df_mock,
            token_col=TOKEN_COL,
            freq_cols=["freq1", "freq2"],
        )

        catalog_new = catalog.with_comparisons(
            comp("freq1", "freq2").score.proportion().alias("test_injection")
        )

        result_df = catalog_new.comparisons["test_injection"].df
        assert "token" in result_df.columns
        assert "freq1__wl_normed" in result_df.columns
        assert "freq2__wl_normed" in result_df.columns


# ============================================================================
# TestIntegration - Test end-to-end workflows
# ============================================================================


class TestIntegration:
    """Test complete end-to-end workflows."""

    def test_full_workflow(self, df_mock) -> None:
        """Test complete workflow: create catalog -> add comparisons -> access results."""
        # 1. Create catalog
        catalog = Catalog(df_mock, token_col=TOKEN_COL, freq_cols=["freq1", "freq2", "freq3"])

        # 2. Add comparisons
        catalog_new = catalog.with_comparisons(
            comp("freq1", "freq2").score.proportion().alias("1vs2"),
            comp("freq2", "freq3").score.proportion().alias("2vs3"),
        )

        # 3. Access comparison results
        assert "1vs2" in catalog_new.comparisons
        assert "2vs3" in catalog_new.comparisons

        # 4. Get scored DataFrames
        df1 = catalog_new.comparisons["1vs2"].df
        df2 = catalog_new.comparisons["2vs3"].df

        # 5. Verify scores exist and are valid
        assert SCORE_COL in df1.columns
        assert SCORE_COL in df2.columns
        assert RANK_COL in df1.columns
        assert RANK_COL in df2.columns

        # 6. Verify plotting works end-to-end
        chart = catalog_new.plot.bar("1vs2")
        assert isinstance(chart, alt.LayerChart)

    def test_workflow_with_jsd(self, df_mock) -> None:
        """Test workflow with Jensen-Shannon divergence scoring."""
        catalog = Catalog(df_mock, token_col=TOKEN_COL, freq_cols=["freq1", "freq2"])

        catalog_new = catalog.with_comparisons(
            comp("freq1", "freq2").score.jensen_shannon_divergence().alias("jsd")
        )

        # Access result
        result = catalog_new.comparisons["jsd"]
        df_result = result.df

        # Verify JSD-specific columns exist
        assert SCORE_COL in df_result.columns
        assert RANK_COL in df_result.columns

        # Verify metadata
        assert result.method == "jensen_shannon_divergence"
        assert result.is_weighted_avg is True

    def test_workflow_chained(self, df_mock) -> None:
        """Test workflow with chained comparison additions."""
        cl = Catalog(df_mock, token_col=TOKEN_COL, freq_cols=["freq1", "freq2", "freq3"])

        catalog_new = (
            cl.with_comparisons(comp("freq1", "freq2").score.proportion().alias("1vs2"))
            .with_comparisons(comp("freq2", "freq3").score.proportion().alias("2vs3"))
            .with_comparisons(comp("freq1", "freq3").score.proportion().alias("1vs3"))
        )

        # All three comparisons present
        assert len(catalog_new.comparisons) == 3
        assert "1vs2" in catalog_new.comparisons
        assert "2vs3" in catalog_new.comparisons
        assert "1vs3" in catalog_new.comparisons

    def test_workflow_from_corpora(self) -> None:
        cl = Catalog(
            [Corpus({"hi": 1, "hey": 2}).alias("a"), Corpus({"hi": 3, "bye": 4}).alias("b")]
        )

        catalog_new = cl.with_comparisons(comp("a", "b").score.proportion().alias("a_vs_b"))

        assert catalog_new.comparisons["a_vs_b"].df.height > 0


# ============================================================================
# TestPlotWiring - Test that the plot property is correctly wired
# ============================================================================


class TestPlotWiring:
    """Test that the catalog.plot cached property is correctly wired to Plotter."""

    def test_plot_property_returns_plotter(self, catalog) -> None:
        """catalog.plot returns a Plotter instance."""
        assert isinstance(catalog.plot, Plotter)

    def test_plot_property_is_cached(self, catalog) -> None:
        """catalog.plot returns the same object on repeated access."""
        assert catalog.plot is catalog.plot
