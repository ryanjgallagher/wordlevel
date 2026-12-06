from collections.abc import Callable

import polars as pl
import pytest
from polars import col
from polars.testing import assert_frame_equal

from wordlevel.comparison.comparison import Comparison, ComparisonExpr, comp
from wordlevel.comparison.core.exclude import ExcludeCorpus, RankTies
from wordlevel.comparison.score import ComparisonScorer
from wordlevel.constants import FREQ_COL, TOKEN_COL


LEXICON = {"the": 1.0, "cat": 5.0, "dog": 2.0, "ran": 3.0}

BY_RANGE_METHODS = ["by_frequency", "by_proportion", "by_lexicon_score"]
"""The exclusions that take a range, and so share one validation of it."""


@pytest.fixture
def df_ref() -> pl.DataFrame:
    """Token frequencies of the reference corpus, which uses every token."""
    return pl.DataFrame({TOKEN_COL: ["the", "cat", "dog", "ran"], FREQ_COL: [100, 50, 25, 10]})


@pytest.fixture
def df_cmp() -> pl.DataFrame:
    """Token frequencies of the comparison corpus, which uses every token."""
    return pl.DataFrame({TOKEN_COL: ["the", "cat", "dog", "ran"], FREQ_COL: [80, 30, 60, 20]})


class TestExcludeTokens:
    @pytest.mark.parametrize(
        "score_func",
        [
            lambda s: s.frequency(),
            lambda s: s.proportion(),
            lambda s: s.shannon_entropy(),
            lambda s: s.tsallis_entropy(alpha=2),
            lambda s: s.lexicon(lexicon=LEXICON),
            lambda s: s.kullback_leibler_divergence(),
            lambda s: s.jensen_shannon_divergence(),
            lambda s: s.rank_divergence(),
        ],
        ids=[
            "frequency",
            "proportion",
            "shannon_entropy",
            "tsallis_entropy",
            "lexicon",
            "kullback_leibler_divergence",
            "jensen_shannon_divergence",
            "rank_divergence",
        ],
    )
    def test_matches_corpora_built_without_the_tokens(
        self,
        df_ref: pl.DataFrame,
        df_cmp: pl.DataFrame,
        score_func: Callable[[ComparisonScorer], ComparisonExpr],
    ) -> None:
        """
        Excluding a token is equivalent to never having it in the corpora, for every scoring
        method. Anything a measure derives from the vocabulary — normalized frequencies, ranks, the
        rank divergence's normalization constant — is derived from the vocabulary that remains.
        """
        excluded = ["the", "ran"]

        from_full = Comparison.from_expr(
            score_func(comp("ref", "cmp").exclude.tokens(excluded).score), df_ref, df_cmp
        )
        from_filtered = Comparison.from_expr(
            score_func(comp("ref", "cmp").score),
            df_ref.filter(~col(TOKEN_COL).is_in(excluded)),
            df_cmp.filter(~col(TOKEN_COL).is_in(excluded)),
        )

        assert_frame_equal(from_full.df, from_filtered.df, check_row_order=False)

    def test_excluding_a_token_outside_the_vocabulary_changes_nothing(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """Exclusion is a set operation on the vocabulary, so an absent token is not an error."""
        scored = comp("ref", "cmp").score.frequency()

        assert_frame_equal(
            Comparison.from_expr(scored.exclude.tokens(["absent"]), df_ref, df_cmp).df,
            Comparison.from_expr(scored, df_ref, df_cmp).df,
            check_row_order=False,
        )

    def test_excluding_more_than_once_removes_the_union(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """Each call composes onto the exclusions already in place rather than replacing them."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp").exclude.tokens(["the"]).exclude.tokens(["cat"]).score.frequency(),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"dog", "ran"}

    def test_excluding_before_scoring_matches_excluding_after(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """
        Exclusion occupies its own plan, so the order it is called in does not matter. Scoring in
        particular must not discard exclusions already in place, since they are the user's and not
        the scoring method's.
        """
        before = comp("ref", "cmp").exclude.tokens(["the"]).score.proportion()
        after = comp("ref", "cmp").score.proportion().exclude.tokens(["the"])

        df_before = Comparison.from_expr(before, df_ref, df_cmp).df

        assert "the" not in df_before[TOKEN_COL].to_list()
        assert_frame_equal(
            df_before, Comparison.from_expr(after, df_ref, df_cmp).df, check_row_order=False
        )


class TestExcludeUnsharedTokens:
    def test_matches_excluding_the_tokens_a_corpus_does_not_use(self) -> None:
        """`dog` is never used in the reference corpus and `ran` never in the comparison."""
        df_ref = pl.DataFrame({TOKEN_COL: ["the", "cat", "ran"], FREQ_COL: [100, 50, 10]})
        df_cmp = pl.DataFrame({TOKEN_COL: ["the", "cat", "dog"], FREQ_COL: [80, 30, 60]})

        unshared = comp("ref", "cmp").exclude.unshared_tokens().score.proportion()
        by_name = comp("ref", "cmp").exclude.tokens(["dog", "ran"]).score.proportion()

        assert_frame_equal(
            Comparison.from_expr(unshared, df_ref, df_cmp).df,
            Comparison.from_expr(by_name, df_ref, df_cmp).df,
            check_row_order=False,
        )

    def test_corpora_sharing_every_token_are_left_alone(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """The exclusion is about the vocabulary the corpora share, not about rare tokens."""
        scored = comp("ref", "cmp").score.proportion()

        assert_frame_equal(
            Comparison.from_expr(scored.exclude.unshared_tokens(), df_ref, df_cmp).df,
            Comparison.from_expr(scored, df_ref, df_cmp).df,
            check_row_order=False,
        )


class TestExcludeByFrequency:
    def test_matches_excluding_the_same_tokens_directly(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """
        A range of frequencies names a set of tokens, so excluding by frequency is equivalent to
        excluding those tokens by name. `the` is the only token above 70 in both corpora.
        """
        by_frequency = comp("ref", "cmp").exclude.by_frequency(greater_than=70)
        by_tokens = comp("ref", "cmp").exclude.tokens(["the"])

        assert_frame_equal(
            Comparison.from_expr(by_frequency.score.proportion(), df_ref, df_cmp).df,
            Comparison.from_expr(by_tokens.score.proportion(), df_ref, df_cmp).df,
            check_row_order=False,
        )

    def test_less_than_excludes_the_rare_end(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """The bound is one-sided, so nothing above it is touched."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp").exclude.by_frequency(less_than=25).score.frequency(),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"the", "cat", "dog"}

    def test_greater_than_excludes_the_common_end(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """The bound is one-sided, so nothing below it is touched."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp").exclude.by_frequency(greater_than=30).score.frequency(),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"dog", "ran"}

    @pytest.mark.parametrize(
        "inclusive, expected",
        [(True, {"the", "cat", "dog"}), (False, {"the", "cat", "dog", "ran"})],
    )
    def test_bounds_are_part_of_the_range_only_when_inclusive(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame, inclusive: bool, expected: set[str]
    ) -> None:
        """`ran` appears 20 times in the comparison corpus, so it sits exactly on the bound."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_frequency(less_than=20, inclusive=inclusive)
            .score.frequency(),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == expected

    def test_excluding_more_than_once_removes_the_union(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """Each call composes onto the exclusions already in place, so the ranges accumulate."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_frequency(less_than=20)
            .exclude.by_frequency(greater_than=70)
            .score.frequency(),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"cat", "dog"}

    @pytest.mark.parametrize(
        "corpus, expected",
        [
            ("reference", {"the", "cat"}),
            ("comparison", {"the", "dog"}),
            ("both", {"the", "cat", "dog"}),
            ("either", {"the"}),
        ],
    )
    def test_corpus_chooses_which_frequency_is_tested(
        self,
        df_ref: pl.DataFrame,
        df_cmp: pl.DataFrame,
        corpus: ExcludeCorpus,
        expected: set[str],
    ) -> None:
        """
        The two corpora give a token different frequencies, so which of them the range is tested
        against decides what is excluded. `dog` is rare only in the reference and `cat` only in the
        comparison, while `ran` is rare in both.
        """
        df_result = Comparison.from_expr(
            comp("ref", "cmp").exclude.by_frequency(less_than=30, corpus=corpus).score.frequency(),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == expected


class TestExcludeByProportion:
    def test_matches_excluding_the_same_tokens_directly(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """
        A range of proportions names a set of tokens, so excluding by proportion is equivalent to
        excluding those tokens by name. `ran` is the only token under 15% of both corpora.
        """
        by_proportion = comp("ref", "cmp").exclude.by_proportion(less_than=0.15)
        by_tokens = comp("ref", "cmp").exclude.tokens(["ran"])

        assert_frame_equal(
            Comparison.from_expr(by_proportion.score.proportion(), df_ref, df_cmp).df,
            Comparison.from_expr(by_tokens.score.proportion(), df_ref, df_cmp).df,
            check_row_order=False,
        )

    def test_proportions_are_taken_over_the_corpus_as_given(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """
        Proportions are normalized before anything narrows the vocabulary, so a token excluded by
        name does not change the shares the range is tested against. Were they taken over what
        survives, dropping `the` would lift `ran` to 18% of the comparison corpus and keep it.
        """
        excluded_first = (
            comp("ref", "cmp").exclude.tokens(["the"]).exclude.by_proportion(less_than=0.15)
        )
        excluded_last = (
            comp("ref", "cmp").exclude.by_proportion(less_than=0.15).exclude.tokens(["the"])
        )

        df_result = Comparison.from_expr(excluded_first.score.proportion(), df_ref, df_cmp).df

        assert set(df_result[TOKEN_COL]) == {"cat", "dog"}
        assert_frame_equal(
            df_result,
            Comparison.from_expr(excluded_last.score.proportion(), df_ref, df_cmp).df,
            check_row_order=False,
        )

    def test_proportions_do_not_depend_on_the_lexicons_coverage(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """
        The lexicon join drops the tokens it cannot score, so normalizing after it would make the
        range depend on how the comparison is scored. `the` is dropped for want of a score, and
        `ran` is still under 15% of the corpora as given.
        """
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_proportion(less_than=0.15)
            .score.lexicon(lexicon={"cat": 5.0, "dog": 2.0, "ran": 3.0}),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"cat", "dog"}


class TestExcludeByRank:
    def test_within_rank_excludes_the_most_frequently_used_end(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """The bound is one-sided, so the rarer tokens past it are not touched."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp").exclude.by_rank(within_rank=2).score.frequency(), df_ref, df_cmp
        ).df

        assert set(df_result[TOKEN_COL]) == {"cat", "dog", "ran"}

    def test_beyond_rank_excludes_the_least_frequently_used_end(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """The bound is one-sided, so the more frequent tokens before it are not touched."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp").exclude.by_rank(beyond_rank=4).score.frequency(), df_ref, df_cmp
        ).df

        assert set(df_result[TOKEN_COL]) == {"the", "cat", "dog"}

    def test_ranks_are_taken_over_the_corpus_as_given(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """
        Tokens are ranked before anything narrows the vocabulary, so a token excluded by name does
        not change the ranks the range is tested against. Were they taken over what survives,
        dropping `the` would lift `ran` to rank 3 in both corpora and keep it.
        """
        excluded_first = comp("ref", "cmp").exclude.tokens(["the"]).exclude.by_rank(beyond_rank=4)
        excluded_last = comp("ref", "cmp").exclude.by_rank(beyond_rank=4).exclude.tokens(["the"])

        df_excluded_first = Comparison.from_expr(
            excluded_first.score.proportion(), df_ref, df_cmp
        ).df
        df_excluded_last = Comparison.from_expr(excluded_last.score.proportion(), df_ref, df_cmp).df

        assert set(df_excluded_first[TOKEN_COL]) == {"cat", "dog"}
        assert_frame_equal(df_excluded_first, df_excluded_last, check_row_order=False)

    @pytest.mark.parametrize(
        "corpus, expected",
        [
            ("reference", {"dog", "ran"}),
            ("comparison", {"cat", "ran"}),
            ("both", {"cat", "dog", "ran"}),
            ("either", {"ran"}),
        ],
    )
    def test_corpus_chooses_which_rank_is_tested(
        self,
        df_ref: pl.DataFrame,
        df_cmp: pl.DataFrame,
        corpus: ExcludeCorpus,
        expected: set[str],
    ) -> None:
        """
        The two corpora rank a token differently, so which of them the range is tested against
        decides what is excluded. `cat` is second only in the reference corpus and `dog` only in
        the comparison, while `the` is first in both.
        """
        df_result = Comparison.from_expr(
            comp("ref", "cmp").exclude.by_rank(within_rank=2, corpus=corpus).score.frequency(),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == expected

    @pytest.mark.parametrize(
        "inclusive, expected", [(True, {"dog", "ran"}), (False, {"cat", "dog", "ran"})]
    )
    def test_bounds_are_part_of_the_range_only_when_inclusive(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame, inclusive: bool, expected: set[str]
    ) -> None:
        """`cat` is the second most frequently used token of the reference corpus, so it sits
        exactly on the bound."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_rank(within_rank=2, corpus="reference", inclusive=inclusive)
            .score.frequency(),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == expected

    @pytest.mark.parametrize(
        "tie_method, expected",
        [
            ("average", {"e"}),
            ("min", {"a", "b", "e"}),
            ("max", {"c", "d", "e"}),
            ("dense", {"a", "b"}),
        ],
    )
    def test_a_tie_block_is_excluded_whole_at_its_shared_rank(
        self, tie_method: RankTies, expected: set[str]
    ) -> None:
        """
        A tie block is excluded whole or not at all, and the four tie methods place the blocks
        differently against the bounds. `a` and `b` are used three times and `c` and `d` twice, so
        they form two tie blocks, ranked (1.5, 3.5) under `average`, (1, 3) under `min`, (2, 4)
        under `max`, and (1, 2) under `dense`. Each method therefore leaves a different vocabulary,
        and only a fractional bound can split a block off from an `average` rank.
        """
        df_tied = pl.DataFrame({TOKEN_COL: ["a", "b", "c", "d", "e"], FREQ_COL: [3, 3, 2, 2, 1]})

        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_rank(between=(1.5, 3.5), tie_method=tie_method)
            .score.frequency(),
            df_tied,
            df_tied,
        ).df

        assert set(df_result[TOKEN_COL]) == expected


class TestExcludeByRangeValidation:
    @pytest.mark.parametrize("method", BY_RANGE_METHODS)
    def test_no_range_raises(self, method: str) -> None:
        """
        Without a bound there is no range to exclude. Plans only run once a catalog resolves the
        comparison, so validating in the api layer is what makes this an error at the call that
        made it rather than much later.
        """
        exclude_by_range = getattr(comp("ref", "cmp").exclude, method)

        with pytest.raises(ValueError, match="Must specify one of"):
            exclude_by_range()

    @pytest.mark.parametrize("method", BY_RANGE_METHODS)
    def test_more_than_one_range_raises(self, method: str) -> None:
        """Two bounds in one call are ambiguous between excluding their union and intersection."""
        exclude_by_range = getattr(comp("ref", "cmp").exclude, method)

        with pytest.raises(ValueError, match="mutually exclusive"):
            exclude_by_range(less_than=0.2, greater_than=0.4)

    @pytest.mark.parametrize("method", BY_RANGE_METHODS)
    def test_reversed_between_raises(self, method: str) -> None:
        """A range whose bounds are the wrong way around excludes nothing, silently."""
        exclude_by_range = getattr(comp("ref", "cmp").exclude, method)

        with pytest.raises(ValueError, match="lower bound"):
            exclude_by_range(between=(0.4, 0.2))

    @pytest.mark.parametrize("method", BY_RANGE_METHODS)
    def test_unrecognized_corpus_raises(self, method: str) -> None:
        """The range has to be tested against one of the corpora being compared."""
        exclude_by_range = getattr(comp("ref", "cmp").exclude, method)

        with pytest.raises(ValueError, match="`corpus` must be one of"):
            exclude_by_range(less_than=0.2, corpus="neither")

    @pytest.mark.parametrize(
        "bounds",
        [{"less_than": 5}, {"greater_than": 1.5}, {"between": (0.5, 2.0)}],
        ids=["less_than", "greater_than", "between"],
    )
    def test_proportions_outside_zero_to_one_raise(
        self, bounds: dict[str, float | tuple[float, float]]
    ) -> None:
        """A bound above 1 is a count, which would quietly exclude all or none of the vocabulary."""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            comp("ref", "cmp").exclude.by_proportion(**bounds)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bounds",
        [{"within_rank": 0}, {"beyond_rank": 0.5}, {"between": (0, 10)}],
        ids=["within_rank", "beyond_rank", "between"],
    )
    def test_ranks_below_one_raise(self, bounds: dict[str, float | tuple[float, float]]) -> None:
        """Rank 1 is the most frequently used token of a corpus, so nothing ranks below it."""
        with pytest.raises(ValueError, match="Ranks must be at least 1"):
            comp("ref", "cmp").exclude.by_rank(**bounds)  # type: ignore[arg-type]

    def test_unrecognized_tie_method_raises(self) -> None:
        """
        `ordinal` and `random` are polars rank methods that this one narrows away, because they
        split a tie block by row order rather than keeping it together.
        """
        with pytest.raises(ValueError, match="`tie_method` must be one of"):
            comp("ref", "cmp").exclude.by_rank(within_rank=10, tie_method="ordinal")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bounds, expected",
        [
            ({}, r"`within_rank`, `beyond_rank`, or `between`"),
            (
                {"within_rank": 10, "beyond_rank": 100},
                r"`within_rank`, `beyond_rank`, and `between`",
            ),
        ],
        ids=["no_range", "more_than_one_range"],
    )
    def test_rank_range_errors_name_the_rank_parameters(
        self, bounds: dict[str, float], expected: str
    ) -> None:
        """
        The shared validation names the bounds, so it has to name the ones belonging to the method
        the user called rather than the `less_than` and `greater_than` it maps them onto.
        """
        with pytest.raises(ValueError, match=expected):
            comp("ref", "cmp").exclude.by_rank(**bounds)


class TestExcludeByLexiconScore:
    def test_matches_excluding_the_same_tokens_directly(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """
        A range of lexicon scores names a set of tokens, so excluding by score is equivalent to
        excluding those tokens by name. `dog` scores 2.0 and `ran` scores 3.0.
        """
        by_score = comp("ref", "cmp").exclude.by_lexicon_score(between=(2.0, 3.0))
        by_tokens = comp("ref", "cmp").exclude.tokens(["dog", "ran"])

        assert_frame_equal(
            Comparison.from_expr(by_score.score.lexicon(lexicon=LEXICON), df_ref, df_cmp).df,
            Comparison.from_expr(by_tokens.score.lexicon(lexicon=LEXICON), df_ref, df_cmp).df,
            check_row_order=False,
        )

    def test_less_than_excludes_the_low_end(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """The bound is one-sided, so nothing above it is touched."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_lexicon_score(less_than=2.0)
            .score.lexicon(lexicon=LEXICON),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"cat", "ran"}

    def test_greater_than_excludes_the_high_end(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """The bound is one-sided, so nothing below it is touched."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_lexicon_score(greater_than=3.0)
            .score.lexicon(lexicon=LEXICON),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"the", "dog"}

    @pytest.mark.parametrize(
        "inclusive, expected", [(True, {"cat"}), (False, {"the", "cat", "ran"})]
    )
    def test_bounds_are_part_of_the_range_only_when_inclusive(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame, inclusive: bool, expected: set[str]
    ) -> None:
        """`the` scores exactly 1.0 and `ran` exactly 3.0, so both sit on a bound of the range."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_lexicon_score(between=(1.0, 3.0), inclusive=inclusive)
            .score.lexicon(lexicon=LEXICON),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == expected

    def test_excluding_more_than_once_removes_the_union(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """Each call composes onto the exclusions already in place, so the ranges accumulate."""
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_lexicon_score(less_than=1.0)
            .exclude.by_lexicon_score(greater_than=5.0)
            .score.lexicon(lexicon=LEXICON),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"dog", "ran"}

    @pytest.mark.parametrize(
        "corpus, expected",
        [
            ("reference", {"cat", "ran"}),
            ("comparison", {"cat", "dog"}),
            ("both", {"cat", "dog", "ran"}),
            ("either", {"cat"}),
        ],
    )
    def test_corpus_chooses_which_lexicons_score_is_tested(
        self,
        df_ref: pl.DataFrame,
        df_cmp: pl.DataFrame,
        corpus: ExcludeCorpus,
        expected: set[str],
    ) -> None:
        """
        With a lexicon per corpus the two scores differ, so which of them the range is tested
        against decides what is excluded. `dog` is low-scoring only in the reference and `ran` only
        in the comparison, while `the` is low-scoring in both.
        """
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_lexicon_score(less_than=2.5, corpus=corpus)
            .score.lexicon(
                lexicon_reference={"the": 1.0, "cat": 5.0, "dog": 2.0, "ran": 3.0},
                lexicon_comparison={"the": 1.0, "cat": 5.0, "dog": 5.0, "ran": 1.0},
            ),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == expected

    def test_excluding_before_scoring_matches_excluding_after(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """
        The exclusion shares a plan with `exclude.tokens` but is only expressible once the lexicon
        is joined, so it must run after the join no matter which order the two are called in.
        """
        before = comp("ref", "cmp").exclude.by_lexicon_score(less_than=2.0)
        after = (
            comp("ref", "cmp")
            .score.lexicon(lexicon=LEXICON)
            .exclude.by_lexicon_score(less_than=2.0)
        )

        assert_frame_equal(
            Comparison.from_expr(before.score.lexicon(lexicon=LEXICON), df_ref, df_cmp).df,
            Comparison.from_expr(after, df_ref, df_cmp).df,
            check_row_order=False,
        )


class TestExcludeByLexiconScoreValidation:
    def test_excluding_an_already_unlexiconed_comparison_raises(self) -> None:
        """A comparison scored another way has no lexicon scores to test a range against."""
        with pytest.raises(ValueError, match="scored by a lexicon"):
            comp("ref", "cmp").score.shannon_entropy().exclude.by_lexicon_score(less_than=2.0)

    def test_scoring_without_a_lexicon_after_excluding_raises(self) -> None:
        """The scoring method is only known to be incompatible once every plan is in place."""
        excluded = comp("ref", "cmp").exclude.by_lexicon_score(less_than=2.0)

        with pytest.raises(ValueError, match="scored by a lexicon"):
            excluded.score.shannon_entropy()._state.resolve()

    @pytest.mark.parametrize("scored_in_one_lexicon", ["mean", 5.0])
    def test_imputed_scores_raise(self, scored_in_one_lexicon: float | str) -> None:
        """
        An imputed score is a modeling choice rather than what the lexicon says about a token, so
        excluding by it would remove tokens on the strength of a value the lexicon never gave.
        """
        with pytest.raises(ValueError, match="modeling choice"):
            comp("ref", "cmp").score.lexicon(
                lexicon=LEXICON,
                scored_in_one_lexicon=scored_in_one_lexicon,  # type: ignore[arg-type]
            ).exclude.by_lexicon_score(less_than=2.0)

    @pytest.mark.parametrize("scored_in_one_lexicon", ["borrow", "drop"])
    def test_borrowed_or_dropped_scores_are_allowed(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame, scored_in_one_lexicon: str
    ) -> None:
        """
        A borrowed score is a genuine one, just taken from the lexicon of the other corpus, and a
        dropped token has no score at all.
        """
        df_result = Comparison.from_expr(
            comp("ref", "cmp")
            .exclude.by_lexicon_score(less_than=2.0)
            .score.lexicon(
                lexicon=LEXICON,
                scored_in_one_lexicon=scored_in_one_lexicon,  # type: ignore[arg-type]
            ),
            df_ref,
            df_cmp,
        ).df

        assert set(df_result[TOKEN_COL]) == {"cat", "ran"}


class TestExclusionsRecord:
    def test_default_exclusions_are_empty(self) -> None:
        """A comparison that excludes nothing has nothing to record."""
        assert comp("ref", "cmp")._state.exclusions == {}

    def test_tokens_are_recorded_as_their_union(self) -> None:
        """The record is keyed by the kind of exclusion, and repeated calls accumulate into it."""
        excluded_once = comp("ref", "cmp").exclude.tokens(["the"])
        excluded_twice = excluded_once.exclude.tokens(["cat", "the"])

        assert excluded_twice._state.exclusions == {"tokens": {"the", "cat"}}
        assert excluded_once._state.exclusions == {"tokens": {"the"}}

    def test_lexicon_score_ranges_are_recorded_in_the_order_they_were_applied(self) -> None:
        """Repeated calls exclude the union of their ranges, so every one of them is recorded."""
        excluded = (
            comp("ref", "cmp")
            .exclude.by_lexicon_score(less_than=2.0)
            .exclude.by_lexicon_score(between=(4.0, 5.0), inclusive=False, corpus="either")
        )

        assert excluded._state.exclusions == {
            "lexicon_score": [
                {"less_than": 2.0, "inclusive": True, "corpus": "both"},
                {"between": (4.0, 5.0), "inclusive": False, "corpus": "either"},
            ]
        }

    def test_rank_ranges_record_the_tie_handling(self) -> None:
        """
        The tie method decides which ranks the range is tested against, so the comparison reads it
        back out of the record to know which ranks it has to compute.
        """
        excluded = comp("ref", "cmp").exclude.by_rank(within_rank=100, tie_method="min")

        assert excluded._state.exclusions == {
            "rank": [{"less_than": 100, "inclusive": True, "corpus": "both", "tie_method": "min"}]
        }

    def test_unshared_tokens_are_recorded_as_having_been_excluded(self) -> None:
        """The exclusion takes no parameters, so there is nothing to record but that it ran."""
        excluded = comp("ref", "cmp").exclude.unshared_tokens()

        assert excluded._state.exclusions == {"unshared_tokens": True}

    def test_each_kind_of_range_is_recorded_under_its_own_key(self) -> None:
        """A comparison can exclude by more than one kind of range, and they do not collide."""
        excluded = (
            comp("ref", "cmp")
            .exclude.by_frequency(less_than=5)
            .exclude.by_proportion(greater_than=0.5, inclusive=False, corpus="either")
        )

        assert excluded._state.exclusions == {
            "frequency": [{"less_than": 5, "inclusive": True, "corpus": "both"}],
            "proportion": [{"greater_than": 0.5, "inclusive": False, "corpus": "either"}],
        }

    def test_result_reports_the_exclusions(
        self, df_ref: pl.DataFrame, df_cmp: pl.DataFrame
    ) -> None:
        """A result carries the record, so a scored comparison shows what was left out of it."""
        result = Comparison.from_expr(
            comp("ref", "cmp").exclude.tokens(["the"]).score.frequency(), df_ref, df_cmp
        )

        assert result.exclusions == {"tokens": {"the"}}
