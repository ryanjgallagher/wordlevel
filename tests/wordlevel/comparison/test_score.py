import duckdb
import polars as pl
import pyarrow as pa
import pytest
from polars import col
from polars.testing import assert_frame_equal, assert_frame_not_equal

from wordlevel.comparison.comparison import Comparison, ComparisonExpr
from wordlevel.comparison.score import ComparisonScorer
from wordlevel.constants import (
    COMPARISON_ATTRIBUTION,
    FREQ_CMP_COL,
    FREQ_COL,
    FREQ_REF_COL,
    IS_BORROWED_COL,
    LEXICON_SCORE_REF_COL,
    NORMED_FREQ_REF_COL,
    REFERENCE_ATTRIBUTION,
    REINFORCE_ATTRIBUTION,
    SCORE_COL,
    TOKEN_COL,
)
from wordlevel.lexicons.core.load import Lexicon


@pytest.fixture
def df_ref() -> pl.DataFrame:
    """Token frequencies of the reference corpus."""
    return pl.DataFrame({TOKEN_COL: ["the", "cat", "dog"], FREQ_COL: [100, 50, 25]})


@pytest.fixture
def df_cmp() -> pl.DataFrame:
    """Token frequencies of the comparison corpus."""
    return pl.DataFrame({TOKEN_COL: ["the", "cat", "dog"], FREQ_COL: [20, 30, 80]})


def test_accessing_scorer_via_comparison() -> None:
    """Verify comparison.score returns ComparisonScorer with correct reference."""
    comparison = ComparisonExpr("ref", "cmp")

    assert isinstance(comparison.score, ComparisonScorer)
    assert comparison.score._expr is comparison


class TestScoreFunctionWiring:
    @pytest.mark.parametrize(
        "score_func,expected_method,expected_params,expected_weighted_avg,expected_attributed_by",
        [
            (lambda s: s.rank_divergence(), "rank_divergence", ["alpha"], False, "rank"),
            (lambda s: s.frequency(), "frequency", [], False, "frequency"),
            (lambda s: s.proportion(), "proportion", ["reference_score"], True, "frequency"),
            (
                lambda s: s.tsallis_entropy(),
                "tsallis_entropy",
                ["alpha", "base", "reference_score"],
                True,
                "score_sign",
            ),
            (
                lambda s: s.kullback_leibler_divergence(),
                "kullback_leibler_divergence",
                ["base"],
                True,
                "score_sign",
            ),
            (
                lambda s: s.jensen_shannon_divergence(),
                "jensen_shannon_divergence",
                ["alpha", "base", "weight_ref", "weight_cmp", "reference_score"],
                True,
                "frequency",
            ),
            (
                lambda s: s.lexicon(lexicon={"the": 1.0}),
                "lexicon",
                ["reference_score", "scored_in_one_lexicon"],
                True,
                "score_sign",
            ),
        ],
    )
    def test_score_function_metadata(
        self,
        score_func,
        expected_method,
        expected_params,
        expected_weighted_avg,
        expected_attributed_by,
    ) -> None:
        """All scoring methods return properly structured ComparisonExpr objects with correct metadata."""
        corpus1 = "freq_1990"
        corpus2 = "freq_2000"

        comparison = ComparisonExpr(corpus1, corpus2)
        result = score_func(comparison.score)

        # Returns new ComparisonExpr instance
        assert isinstance(result, ComparisonExpr)
        assert result is not comparison

        # Preserves original fields
        assert result._state.reference == corpus1
        assert result._state.comparison == corpus2

        # Sets correct metadata fields
        assert result._state.method == expected_method
        assert result._state.is_weighted_avg == expected_weighted_avg
        assert result._state.attributed_by == expected_attributed_by
        for param in expected_params:
            assert param in result._state.parameters

        # Sets a default alias
        expected_alias = f"reference:{corpus1}_comparison:{corpus2}_method:{expected_method}"
        assert result._state.alias == expected_alias

        # Creates callable plan
        assert result._state.score_plan is not None
        assert callable(result._state.score_plan)

    def test_frequency_scorer_wiring(self, df_ref, df_cmp):
        """Frequency scorer produces scores whose sign matches the raw frequency comparison direction."""
        comparison = ComparisonExpr("ref", "cmp")
        df_result = Comparison.from_expr(comparison.score.frequency(), df_ref, df_cmp).df

        check_expr = (col("cmp") >= col("ref")) == (col("comparison_score") >= 0)
        assert df_result.select(check_expr.all()).item()

    @pytest.mark.parametrize(
        "score_func",
        [
            lambda s: s.proportion(),
            lambda s: s.tsallis_entropy(),
            lambda s: s.kullback_leibler_divergence(),
            lambda s: s.jensen_shannon_divergence(),
        ],
    )
    def test_weighted_avg_scorer_wiring(self, df_ref, df_cmp, score_func):
        """Weighted average scorers wire frequency columns to produce correctly-directed shift components."""
        comparison = ComparisonExpr("ref", "cmp")
        result = score_func(comparison.score)
        df_result = Comparison.from_expr(result, df_ref, df_cmp).df

        # Where the (normalized) freqs are larger in the comparison, we should see the same in
        # the `freq_diff` column (KLD is an exception: it uses only comparison freqs, so diff is 0)
        check_exprs = []
        if result._state.method != "kullback_leibler_divergence":
            check_exprs.append(
                (col("cmp__wl_normed") >= col("ref__wl_normed")) == (col("freq_diff") >= 0)
            )
        else:
            check_exprs.append(col("freq_diff") == 0)
        # When the normalized freqs are larger in the comparison, we should also see certain
        # patterns in the `weighted_score_diff` depending on the measure. KLD weights by the
        # comparison and gives positive scores for comparison-overrepresented tokens; Tsallis
        # entropy weights by each corpus independently and gives the opposite sign.
        if result._state.method == "tsallis_entropy":
            check_exprs.append(
                (col("cmp__wl_normed") >= col("ref__wl_normed"))
                == (col("weighted_score_diff") <= 0)
            )
        elif result._state.method == "kullback_leibler_divergence":
            check_exprs.append(
                (col("cmp__wl_normed") >= col("ref__wl_normed"))
                == (col("weighted_score_diff") >= 0)
            )
        elif result._state.method == "proportion":
            check_exprs.append(col("weighted_score_diff") == 0)

        for check_expr in check_exprs:
            assert df_result.select(check_expr.all()).item()

    @pytest.mark.parametrize(
        "score_func, expected_attribution",
        [
            (lambda s: s.rank_divergence(), COMPARISON_ATTRIBUTION),
            (lambda s: s.jensen_shannon_divergence(), REFERENCE_ATTRIBUTION),
            (lambda s: s.frequency(), REFERENCE_ATTRIBUTION),
            (lambda s: s.proportion(), REFERENCE_ATTRIBUTION),
        ],
    )
    def test_frequency_and_rank_attribution_wiring(
        self, df_ref, df_cmp, score_func, expected_attribution
    ):
        """Confirm frequency and rank attributors are wired to the correct methods.

        'cat' is the discriminating word: equal rank in both corpora but higher normalized frequency
        in the reference. Rank attribution gives 'comparison' (cmp_rank <= ref_rank); frequency
        attribution gives 'reference' (ref > cmp).
        """
        comparison = ComparisonExpr("ref", "cmp")
        df_result = Comparison.from_expr(score_func(comparison.score), df_ref, df_cmp).df

        cat_attribution = df_result.filter(col(TOKEN_COL) == "cat")["attribution"].item()
        assert cat_attribution == expected_attribution

    @pytest.mark.parametrize(
        "score_func",
        [
            lambda s: s.tsallis_entropy(),
            lambda s: s.kullback_leibler_divergence(),
            lambda s: s.lexicon(lexicon={"the": 1.0, "cat": 5.0, "dog": -3.0}),
        ],
    )
    def test_score_sign_attribution_wiring(self, df_ref, df_cmp, score_func):
        """Confirm score_sign attribution is wired to the correct methods.

        Checks the invariant: attribution follows the direction of the total shift. A contribution
        with the same sign as the total shift reinforces it; otherwise it offsets it.
        """
        comparison = ComparisonExpr("ref", "cmp")
        df_result = Comparison.from_expr(score_func(comparison.score), df_ref, df_cmp).df

        total_shift_pos = df_result.select(col("comparison_score").sum() >= 0).item()
        if total_shift_pos:
            check = (col("comparison_score") >= 0) == (col("attribution") == REINFORCE_ATTRIBUTION)
        else:
            check = (col("comparison_score") <= 0) == (col("attribution") == REINFORCE_ATTRIBUTION)

        assert df_result.select(check.all()).item()

    def test_kld_raises_when_comparison_has_token_absent_from_reference(self) -> None:
        """KLD is infinite when the comparison has a token the reference lacks; surface that
        up front rather than letting the framework produce silent NaN/inf results."""
        df_ref = pl.DataFrame({TOKEN_COL: ["the", "cat"], FREQ_COL: [5, 3]})
        df_cmp = pl.DataFrame({TOKEN_COL: ["the", "cat", "dog"], FREQ_COL: [1, 2, 4]})
        comparison = ComparisonExpr("ref", "cmp").score.kullback_leibler_divergence()

        with pytest.raises(ValueError, match="Kullback-Leibler divergence is infinite"):
            Comparison.from_expr(comparison, df_ref, df_cmp)

    @pytest.mark.parametrize(
        "score_func,parameter,value1,value2",
        [
            (lambda s, params: s.rank_divergence(**params), "alpha", 1, 2),
            (lambda s, params: s.tsallis_entropy(**params), "alpha", 1, 2),
            (lambda s, params: s.tsallis_entropy(**params), "base", 2, 3),
            (lambda s, params: s.kullback_leibler_divergence(**params), "base", 2, 3),
            (lambda s, params: s.jensen_shannon_divergence(**params), "alpha", 1, 2),
            (lambda s, params: s.jensen_shannon_divergence(**params), "base", 2, 3),
            (lambda s, params: s.jensen_shannon_divergence(**params), "weight_ref", 0.5, 0.09),
            (lambda s, params: s.jensen_shannon_divergence(**params), "weight_cmp", 0.5, 0.09),
        ],
    )
    def test_score_function_parameter_sensitivity(
        self, df_ref, df_cmp, score_func, parameter, value1, value2
    ) -> None:
        """ """
        comparison = ComparisonExpr("ref", "cmp")
        result1 = score_func(comparison.score, {parameter: value1})
        result2 = score_func(comparison.score, {parameter: value2})

        df_result1 = Comparison.from_expr(result1, df_ref, df_cmp).df
        df_result2 = Comparison.from_expr(result2, df_ref, df_cmp).df

        assert_frame_not_equal(
            df_result1, df_result2, check_row_order=False, check_column_order=False
        )

    @pytest.mark.parametrize(
        "score_func",
        [
            lambda s, ref_score: s.tsallis_entropy(reference_score=ref_score),
            lambda s, ref_score: s.jensen_shannon_divergence(reference_score=ref_score),
            lambda s, ref_score: s.lexicon(
                lexicon={"the": 1.0, "cat": 5.0, "dog": -3.0}, reference_score=ref_score
            ),
        ],
    )
    def test_reference_score_wiring(self, df_ref, df_cmp, score_func):
        """ """
        comparison = ComparisonExpr("ref", "cmp")
        result_ref1 = score_func(comparison.score, 0)
        result_ref2 = score_func(comparison.score, "mean")
        result_ref3 = score_func(comparison.score, col(NORMED_FREQ_REF_COL).pow(2).sum())

        df_ref1 = Comparison.from_expr(result_ref1, df_ref, df_cmp).df
        df_ref2 = Comparison.from_expr(result_ref2, df_ref, df_cmp).df
        df_ref3 = Comparison.from_expr(result_ref3, df_ref, df_cmp).df

        # If wiring is correct, these dataframes must differ
        assert_frame_not_equal(df_ref1, df_ref2, check_row_order=False)
        assert_frame_not_equal(df_ref1, df_ref3, check_row_order=False)
        assert_frame_not_equal(df_ref2, df_ref3, check_row_order=False)


class TestAliasing:
    @pytest.mark.parametrize(
        "alias,method_name",
        [
            ("my_custom_alias", "test_method"),
            ("my_custom_alias", "jensen_shannon_divergence"),
            (None, "jensen_shannon_divergence"),
            (None, "rank_divergence"),
        ],
    )
    def test_default_comparison_aliases(self, alias, method_name):
        """Test _return_expr uses provided alias or generates default."""
        comparison = ComparisonExpr("freq_1990", "freq_2000")._update_state(alias=alias)

        result = comparison.score._return_expr(
            score_plan=lambda x: x,
            method=method_name,
            parameters={"param1": "value1"},
            is_weighted_avg=False,
            is_nonnegative=False,
            attributed_by="frequency",
        )

        if alias is None:
            expected_alias = f"reference:freq_1990_comparison:freq_2000_method:{method_name}"
            assert result._state.alias == expected_alias
        else:
            assert result._state.alias == alias

    @pytest.mark.parametrize(
        "method,method_alias",
        [
            (
                lambda s: s.kullback_leibler_divergence(base=10),
                lambda s: s.kld(base=10),
            ),
            (
                lambda s: s.jensen_shannon_divergence(alpha=2, base=10),
                lambda s: s.jsd(alpha=2, base=10),
            ),
            (
                lambda s: s.tsallis_entropy(alpha=1, base=10, reference_score=3.0),
                lambda s: s.shannon_entropy(base=10, reference_score=3.0),
            ),
        ],
    )
    def test_method_aliases_are_equivalent(self, df_ref, df_cmp, method_alias, method) -> None:
        """"""
        comparison = ComparisonExpr("ref", "cmp")

        method_result = method(comparison.score)
        alias_result = method_alias(comparison.score)

        # Check metadata matches
        assert alias_result._state.method == method_result._state.method
        assert alias_result._state.parameters == method_result._state.parameters
        assert alias_result._state.is_weighted_avg == method_result._state.is_weighted_avg

        # Check plans produce identical dataframes
        df_method = Comparison.from_expr(method_result, df_ref, df_cmp).df
        df_alias = Comparison.from_expr(alias_result, df_ref, df_cmp).df

        assert_frame_equal(df_method, df_alias, check_row_order=False, check_column_order=False)


class TestEdgeCases:
    @pytest.mark.parametrize(
        "score_func",
        [
            lambda s: s.rank_divergence(),
            lambda s: s.frequency(),
            lambda s: s.proportion(),
            lambda s: s.tsallis_entropy(),
            lambda s: s.kullback_leibler_divergence(),
            lambda s: s.jensen_shannon_divergence(),
            lambda s: s.lexicon(lexicon={"the": 1.0, "cat": 5.0, "dog": -3.0}),
        ],
    )
    def test_scoring_only_needs_the_raw_freq_columns(self, df_ref, df_cmp, score_func):
        """Every plan normalizes the frequencies it needs, so raw corpus frequencies are enough."""
        comparison = ComparisonExpr("my_ref", "my_cmp")
        result = score_func(comparison.score)

        assert Comparison.from_expr(result, df_ref, df_cmp).df.height > 0

    def test_rank_divergence_with_negative_alpha(self, df_ref, df_cmp):
        """Test that rank_divergence raises ValueError for negative alpha."""
        comparison = ComparisonExpr("ref", "cmp")
        result = comparison.score.rank_divergence(alpha=-1.0)

        # Error should be raised during plan execution
        with pytest.raises(ValueError, match="alpha must be non-negative"):
            Comparison.from_expr(result, df_ref, df_cmp)

    def test_calling_score_twice_overrides_previous(self, df_ref, df_cmp):
        """Calling a second scoring method on a scored ComparisonExpr overrides the first."""
        comparison = ComparisonExpr("ref", "cmp")

        scored_once = comparison.score.rank_divergence()
        scored_twice = scored_once.score.jensen_shannon_divergence()

        assert scored_twice._state.method == "jensen_shannon_divergence"
        assert scored_twice._state.is_weighted_avg is True
        assert scored_twice._state.parameters != scored_once._state.parameters

        # The second plan should produce weighted-avg columns, not simple score columns
        df_result = Comparison.from_expr(scored_twice, df_ref, df_cmp).df
        assert "freq_diff" in df_result.columns
        assert "weighted_score_diff" in df_result.columns


class TestLexiconScorer:
    def test_lexicon_join_is_its_own_plan(self) -> None:
        """
        The join runs as a plan of its own rather than nested inside the score plan, so that
        operations can be slotted between joining a lexicon and scoring with it.
        """
        comparison = ComparisonExpr("ref", "cmp").score.lexicon(lexicon={"the": 1.0, "cat": 5.0})
        join_plan = comparison._state.lexicon_join_plan

        assert join_plan is not None

        df_joined = join_plan(
            pl.DataFrame(
                {
                    TOKEN_COL: ["the", "cat", "dog"],
                    FREQ_REF_COL: [100, 50, 25],
                    FREQ_CMP_COL: [20, 30, 80],
                }
            )
        )

        assert LEXICON_SCORE_REF_COL in df_joined.columns
        assert SCORE_COL not in df_joined.columns

    def test_rescoring_without_a_lexicon_clears_the_join_plan(self) -> None:
        """A lexicon join belongs to the lexicon method, so scoring another way discards it."""
        comparison = ComparisonExpr("ref", "cmp").score.lexicon(lexicon={"the": 1.0, "cat": 5.0})

        assert comparison.score.shannon_entropy()._state.lexicon_join_plan is None

    def test_lexicon_object_execution(self, df_ref, df_cmp) -> None:
        """A Lexicon object flows through ComparisonScorer.lexicon() to plan execution without error."""
        lexicon = Lexicon(
            lf=pl.LazyFrame({"token": ["the", "cat", "dog"], "score": [1.0, 5.0, -3.0]}),
            center=5.0,
        )
        comparison = ComparisonExpr("ref", "cmp")
        df_result = Comparison.from_expr(
            comparison.score.lexicon(lexicon=lexicon), df_ref, df_cmp
        ).df

        assert SCORE_COL in df_result.columns
        assert df_result.height == df_ref.height

    def test_default_reference_score_for_lexicons_is_zero(self) -> None:
        """When no reference_score is given, it defaults to lexicon.center."""
        lexicon = Lexicon(
            lf=pl.LazyFrame({"token": ["the", "cat", "dog"], "score": [1.0, 5.0, -3.0]}),
            center=5.0,
        )
        comparison = ComparisonExpr("ref", "cmp")
        result = comparison.score.lexicon(lexicon=lexicon)

        assert result._state.parameters["reference_score"] == 0

    def test_explicit_center_resolves_to_lexicon_center(self) -> None:
        """reference_score='center' resolves to lexicon.center."""
        lexicon = Lexicon(
            lf=pl.LazyFrame({"token": ["the", "cat", "dog"], "score": [1.0, 5.0, -3.0]}),
            center=5.0,
        )
        comparison = ComparisonExpr("ref", "cmp")
        result = comparison.score.lexicon(lexicon=lexicon, reference_score="center")

        assert result._state.parameters["reference_score"] == lexicon.center

    def test_center_without_lexicon_raises(self) -> None:
        """reference_score='center' raises ValueError when no Lexicon object is provided."""
        comparison = ComparisonExpr("ref", "cmp")

        with pytest.raises(ValueError, match="center"):
            comparison.score.lexicon(lexicon={"the": 1.0}, reference_score="center")

    def test_weighted_avg_output_columns(self, df_ref, df_cmp) -> None:
        """Plan is wired to weighted_average_score_plan, producing all weighted-avg columns."""
        comparison = ComparisonExpr("ref", "cmp")
        df_result = Comparison.from_expr(
            comparison.score.lexicon(lexicon={"the": 1.0, "cat": 5.0, "dog": -3.0}),
            df_ref,
            df_cmp,
        ).df

        assert "freq_diff" in df_result.columns
        assert "weighted_score_diff" in df_result.columns
        assert "ref_score_diff" in df_result.columns
        assert SCORE_COL in df_result.columns

    def test_lexicon_scores_affect_comparison_score(self, df_ref, df_cmp) -> None:
        """Different lexicons produce different comparison scores, proving lexicon scores flow through."""
        comparison = ComparisonExpr("ref", "cmp")
        df_flat = Comparison.from_expr(
            comparison.score.lexicon(lexicon={"the": 1.0, "cat": 1.0, "dog": 1.0}),
            df_ref,
            df_cmp,
        ).df
        df_varied = Comparison.from_expr(
            comparison.score.lexicon(lexicon={"the": 1.0, "cat": 5.0, "dog": -3.0}),
            df_ref,
            df_cmp,
        ).df

        assert_frame_not_equal(
            df_flat.select(TOKEN_COL, SCORE_COL),
            df_varied.select(TOKEN_COL, SCORE_COL),
            check_row_order=False,
        )

    def test_lexicon_reference_comparison_routing(self, df_ref, df_cmp) -> None:
        """lexicon_reference and lexicon_comparison are wired to their respective sides."""
        lex_a = {"the": 1.0, "cat": 5.0, "dog": -3.0}
        lex_b = {"the": -1.0, "cat": 2.0, "dog": 8.0}

        comparison = ComparisonExpr("ref", "cmp")
        df_single = Comparison.from_expr(comparison.score.lexicon(lexicon=lex_a), df_ref, df_cmp).df
        df_split = Comparison.from_expr(
            comparison.score.lexicon(lexicon_reference=lex_a, lexicon_comparison=lex_b),
            df_ref,
            df_cmp,
        ).df

        assert_frame_not_equal(
            df_single.select(TOKEN_COL, SCORE_COL),
            df_split.select(TOKEN_COL, SCORE_COL),
            check_row_order=False,
        )

    def test_scored_in_one_lexicon_parameter_wiring(self, df_ref, df_cmp) -> None:
        """Borrowing and imputing score a token that only one lexicon scores differently."""
        df_borrow, df_zero = [
            Comparison.from_expr(
                ComparisonExpr("ref", "cmp").score.lexicon(
                    lexicon_reference={"the": 1.0, "cat": 5.0},  # missing "dog"
                    lexicon_comparison={"the": 2.0, "cat": 5.0, "dog": -3.0},
                    scored_in_one_lexicon=scored_in_one_lexicon,
                ),
                df_ref,
                df_cmp,
            ).df
            for scored_in_one_lexicon in ("borrow", 0.0)
        ]

        assert_frame_not_equal(
            df_borrow.select(TOKEN_COL, SCORE_COL),
            df_zero.select(TOKEN_COL, SCORE_COL),
            check_row_order=False,
        )

    def test_invalid_scored_in_one_lexicon_raises(self) -> None:
        """An unrecognized string is rejected when the comparison is built, not when resolved."""
        with pytest.raises(ValueError, match="scored_in_one_lexicon"):
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon={"the": 1.0},
                scored_in_one_lexicon="median",  # type: ignore[arg-type]
            )

    def test_borrowed_flag_survives_scoring(self, df_ref, df_cmp) -> None:
        """`is_borrowed` is passed through the weighted-average plan into the scored dataframe."""
        comparison = ComparisonExpr("ref", "cmp")
        df_result = Comparison.from_expr(
            comparison.score.lexicon(
                lexicon_reference={"the": 1.0, "cat": 5.0},  # missing "dog"
                lexicon_comparison={"the": 2.0, "dog": -3.0},  # missing "cat"
                scored_in_one_lexicon="borrow",
            ),
            df_ref,
            df_cmp,
        ).df

        borrowed = df_result.filter(col(IS_BORROWED_COL))[TOKEN_COL].to_list()
        assert set(borrowed) == {"cat", "dog"}

    def test_no_borrowed_flag_unless_borrowing(self, df_ref, df_cmp) -> None:
        """The `is_borrowed` column is only added when borrowing."""
        comparison = ComparisonExpr("ref", "cmp")
        df_result = Comparison.from_expr(
            comparison.score.lexicon(lexicon={"the": 1.0, "cat": 5.0}, scored_in_one_lexicon=0.0),
            df_ref,
            df_cmp,
        ).df

        assert IS_BORROWED_COL not in df_result.columns

    def test_tokens_without_lexicon_scores_are_dropped(self, df_ref, df_cmp) -> None:
        """
        A token the lexicon does not score has no score to weight, so it cannot contribute to the
        weighted average and is dropped from the comparison.
        """
        comparison = ComparisonExpr("ref", "cmp")
        df_result = Comparison.from_expr(
            comparison.score.lexicon(lexicon={"the": 1.0, "cat": 5.0}), df_ref, df_cmp
        ).df

        assert set(df_result[TOKEN_COL]) == {"the", "cat"}

    def test_imputing_drops_tokens_no_lexicon_scores(self, df_ref, df_cmp) -> None:
        """
        Imputation only fills a token that one of two lexicons scores. A token the lexicon does not
        score at all is still dropped, rather than given the imputed value.
        """
        df_result = Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon={"the": 1.0, "cat": 5.0}, scored_in_one_lexicon=0.0
            ),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"the", "cat"}

    def test_imputing_changes_the_normalized_freqs(self, df_ref, df_cmp) -> None:
        """
        Imputing keeps a token that only one lexicon scores, so that token holds onto its share of
        the frequency mass instead of the mass being spread over the tokens both lexicons score.
        """
        dropped, imputed = [
            Comparison.from_expr(
                ComparisonExpr("ref", "cmp").score.lexicon(
                    lexicon_reference={"the": 1.0, "cat": 5.0},  # missing "dog"
                    lexicon_comparison={"the": 2.0, "cat": 5.0, "dog": -3.0},
                    scored_in_one_lexicon=scored_in_one_lexicon,
                ),
                df_ref,
                df_cmp,
            )
            .df.filter(col(TOKEN_COL) == "the")["ref__wl_normed"]
            .item()
            for scored_in_one_lexicon in ("drop", 0.0)
        ]

        assert dropped > imputed

    def test_mean_reference_score_is_taken_over_the_scored_vocabulary(self, df_ref, df_cmp) -> None:
        """
        A `"mean"` reference score is the reference corpus's own weighted average, and it is taken
        over the tokens the lexicon scores rather than being shrunk by the unscored mass.
        """
        lexicon = {"the": 1.0, "cat": 5.0}  # "dog" is in the corpora but not the lexicon
        df_result = Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(lexicon=lexicon, reference_score="mean"),
            df_ref,
            df_cmp,
        ).df

        # One lexicon scores both corpora alike, so a token's `ref_score_diff` is its own lexicon
        # score minus the reference score
        the = df_result.filter(col(TOKEN_COL) == "the")
        reference_score = lexicon["the"] - the["ref_score_diff"].item()

        # The reference corpus is 100 "the" and 50 "cat" once "dog" is dropped
        assert reference_score == pytest.approx((100 * 1.0 + 50 * 5.0) / 150)

    def test_contributions_sum_to_the_difference_in_weighted_averages(self, df_ref, df_cmp) -> None:
        """
        The frequencies are renormalized after the lexicon drops the tokens it cannot score, so
        each corpus's weighted average is taken over the vocabulary that is actually scored.
        """
        lexicon = {"the": 1.0, "cat": 5.0}  # "dog" is in the corpora but not the lexicon
        df_result = Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(lexicon=lexicon, reference_score=0),
            df_ref,
            df_cmp,
        ).df

        # The reference corpus is 100 "the" and 50 "cat"; the comparison is 20 and 30
        expected = (20 * 1.0 + 30 * 5.0) / 50 - (100 * 1.0 + 50 * 5.0) / 150

        assert df_result[SCORE_COL].sum() == pytest.approx(expected)

    def test_reference_score_does_not_change_the_total(self, df_ref, df_cmp) -> None:
        """
        A reference score shifts every token's contribution by its frequency difference, and those
        differences cancel once each corpus's frequencies sum to one over the scored vocabulary.
        """
        totals = [
            Comparison.from_expr(
                ComparisonExpr("ref", "cmp").score.lexicon(
                    lexicon={"the": 1.0, "cat": 5.0}, reference_score=reference_score
                ),
                df_ref,
                df_cmp,
            )
            .df[SCORE_COL]
            .sum()
            for reference_score in (0, "mean")
        ]

        assert totals[0] == pytest.approx(totals[1])


class TestLexiconDataframeBackends:
    """
    A lexicon can be supplied as a dataframe from any backend Narwhals supports, matching what the
    equivalent Polars lexicon produces.
    """

    @pytest.fixture
    def df_lexicon(self) -> pl.DataFrame:
        return pl.DataFrame({"token": ["the", "cat", "dog"], "sentiment": [1.0, 5.0, -3.0]})

    @pytest.fixture
    def df_scores(self, df_ref, df_cmp, df_lexicon) -> pl.DataFrame:
        """The scores the lexicon produces when it is supplied as a Polars dataframe."""
        return Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon=df_lexicon,
                lexicon_token_col="token",
                lexicon_score_col="sentiment",
            ),
            df_ref,
            df_cmp,
        ).df

    def test_pandas_lexicon(self, df_ref, df_cmp, df_lexicon, df_scores) -> None:
        df_result = Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon=df_lexicon.to_pandas(),
                lexicon_token_col="token",
                lexicon_score_col="sentiment",
            ),
            df_ref,
            df_cmp,
        ).df

        assert_frame_equal(df_result, df_scores, check_row_order=False)

    def test_pyarrow_lexicon(self, df_ref, df_cmp, df_lexicon, df_scores) -> None:
        df_result = Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon=df_lexicon.to_arrow(),
                lexicon_token_col="token",
                lexicon_score_col="sentiment",
            ),
            df_ref,
            df_cmp,
        ).df

        assert_frame_equal(df_result, df_scores, check_row_order=False)

    def test_duckdb_lexicon(self, df_ref, df_cmp, df_lexicon, df_scores) -> None:
        # DuckDB resolves the table name against the local scope of the calling frame
        df_native = df_lexicon  # ruff: ignore[F841]
        df_result = Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon=duckdb.sql("SELECT * FROM df_native"),
                lexicon_token_col="token",
                lexicon_score_col="sentiment",
            ),
            df_ref,
            df_cmp,
        ).df

        assert_frame_equal(df_result, df_scores, check_row_order=False)

    def test_arrow_c_stream_lexicon(self, df_ref, df_cmp, df_lexicon, df_scores) -> None:
        """A producer of an Arrow C stream that Narwhals has no dedicated backend for."""
        table = df_lexicon.to_arrow()
        reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches())

        df_result = Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon=reader,
                lexicon_token_col="token",
                lexicon_score_col="sentiment",
            ),
            df_ref,
            df_cmp,
        ).df

        assert_frame_equal(df_result, df_scores, check_row_order=False)

    def test_reference_and_comparison_lexicons(self, df_ref, df_cmp, df_lexicon, df_scores) -> None:
        """
        Each lexicon parameter is converted on its own, so supplying the same scores to both
        corpora through two different backends reproduces the single-lexicon result.
        """
        df_result = Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon_reference=df_lexicon.to_pandas(),
                lexicon_comparison=df_lexicon.to_arrow(),
                lexicon_token_col="token",
                lexicon_score_col="sentiment",
            ),
            df_ref,
            df_cmp,
        ).df

        assert_frame_equal(df_result, df_scores, check_row_order=False)

    def test_polars_lazyframe_lexicon_is_not_collected(
        self, df_ref, df_cmp, df_lexicon, monkeypatch
    ) -> None:
        """A Polars lexicon is passed through as given, so a LazyFrame is never materialized."""
        monkeypatch.setattr(
            pl.LazyFrame,
            "collect",
            lambda *args, **kwargs: pytest.fail("LazyFrame was collected"),
        )

        Comparison.from_expr(
            ComparisonExpr("ref", "cmp").score.lexicon(
                lexicon=df_lexicon.lazy(),
                lexicon_token_col="token",
                lexicon_score_col="sentiment",
            ),
            df_ref,
            df_cmp,
        )
