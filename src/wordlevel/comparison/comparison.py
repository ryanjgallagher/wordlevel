from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Self

import polars as pl

from wordlevel.comparison.core.normalization import NormalizeBy
from wordlevel.comparison.core.score.attribution import ATTRIBUTION_LABELS, ATTRIBUTION_TYPE
from wordlevel.comparison.core.state import join_corpora
from wordlevel.comparison.exclude import ComparisonExcluder
from wordlevel.comparison.normalization import make_normalized_plan
from wordlevel.comparison.score import ComparisonScorer
from wordlevel.comparison.state import ComparisonExprState
from wordlevel.constants import FREQ_COL, NORMALIZATION_CONSTANT_COL, TOKEN_COL


class ComparisonExpr:
    """
    A comparison between two corpora: a reference corpus and a comparison corpus.

    Args:
        reference:
            Name of the reference corpus
        comparison:
            Name of the comparison corpus
    """

    def __init__(self, reference: str, comparison: str):
        self._state = ComparisonExprState(reference=reference, comparison=comparison)

    def _update_state(self, **changes: Any) -> ComparisonExpr:
        """
        Returns a new `ComparisonExpr` with the given state fields replaced.

        Args:
            changes:
                The [`ComparisonExprState`][wordlevel.comparison.state.ComparisonExprState] fields
                to replace, and the values to replace them with
        """
        expr = self.__class__(self._state.reference, self._state.comparison)
        expr._state = replace(self._state, **changes)

        return expr

    @cached_property
    def score(self) -> ComparisonScorer:
        """
        Namespace for scoring comparisons between the reference and comparison corpora.

        See the [available scoring methods](score/index.md).
        """
        return ComparisonScorer(self)

    @cached_property
    def exclude(self) -> ComparisonExcluder:
        """
        Namespace for excluding tokens from the reference and comparison corpora.

        See the [available exclusion strategies](exclude/index.md).
        """
        return ComparisonExcluder(self)

    def alias(self, name: str) -> ComparisonExpr:
        """
        Returns a new `ComparisonExpr` with the given alias, an internal name for it.

        Example:
            ```python
            --8<-- "snippets/comparison/comparison.py:alias"
            ```

        Args:
            name: The name to give to the comparison

        Returns:
            A new `ComparisonExpr` with the given alias
        """
        return self._update_state(alias=name)

    def normalize(self, by: NormalizeBy, check_nonzero: bool = True) -> ComparisonExpr:
        r"""
        Returns a new `ComparisonExpr` whose token contributions are normalized onto a common scale.

        Example:
            ```python
            --8<-- "snippets/comparison/normalization.py:setup"

            --8<-- "snippets/comparison/normalization.py:normalize"
            ```

        Each scoring measure produces a per-token contribution $\delta_\tau$. Normalization divides
        every contribution by a single constant, either the total difference between the corpora
        $\sum_\tau |\delta_\tau|$ or their net difference $|\sum_\tau \delta_\tau|$, so that scores
        become interpretable and comparable across measures.

        For what each strategy means and how to read a normalized score, see
        [Normalization](https://wordlevel.dev/documentation/concepts/normalization/).

        Warning:
            By default, using this method forces the comparison to be evaluated eagerly rather than
            lazily, because validating it requires computing the scores over the full vocabulary.
            The eager validation can be skipped using the `check_nonzero` parameter.

        Args:
            by:
                The normalization strategy. `"total_diff"` divides every token's contribution by
                the total difference $\sum_\tau |\delta_\tau|$; `"net_diff"` divides by the net
                difference $|\sum_\tau \delta_\tau|$
            check_nonzero:
                Whether to check whether the normalization constant is zero and raise an error. If
                `False`, the operation remains lazy, but the scores can become NaN when normalizing
                by `"total_diff"` or inf and -inf when normalizing by `"net_diff"` if the
                normalization constant is zero

        Returns:
            A new `ComparisonExpr` with normalized token contributions

        Raises:
            ValueError:
                If `check_nonzero` is `True` and the normalization constant is zero. This is raised
                when the comparison is scored, not when `normalize` is called.
            ValueError:
                If the comparison is already normalized by a different strategy.
            ValueError: If `by` is not a recognized normalization strategy.
            ValueError:
                If `by` is `"net_diff"` for a `proportion` comparison, whose contributions sum to
                zero by construction, so the net difference is always zero.
        """
        if self._state.normalized_by is not None:
            if self._state.normalized_by == by:
                return self
            raise ValueError(
                f"Comparison is already normalized by {self._state.normalized_by!r}; cannot also "
                f"normalize by {by!r}."
            )

        self._state.validate_normalization(by)

        return self._update_state(
            score_normalization_plan=make_normalized_plan(by, check_nonzero=check_nonzero),
            normalized_by=by,
        )


def comp(reference: str, comparison: str) -> ComparisonExpr:
    """
    Convenience constructor for a
    [`ComparisonExpr`][wordlevel.comparison.comparison.ComparisonExpr].

    Equivalent to `ComparisonExpr(reference=reference, comparison=comparison)`.

    Example:
        ```python
        --8<-- "snippets/comparison/comparison.py:comp"
        ```

    Args:
        reference:
            Name of the reference corpus
        comparison:
            Name of the comparison corpus

    Returns:
        A new `ComparisonExpr` between the reference and comparison corpora
    """
    return ComparisonExpr(reference=reference, comparison=comparison)


@dataclass(frozen=True)
class Comparison:
    """
    The scored result of a [`ComparisonExpr`][wordlevel.comparison.comparison.ComparisonExpr] when
    its plan is applied to corpus data.

    Attributes:
        df:
            The dataframe containing all scoring information for the comparison. Contains one row
            per token, with columns for the score, rank, attribution, and per-token contribution
            components.
        reference:
            Name of the reference corpus
        comparison:
            Name of the comparison corpus
        alias:
            The name of the comparison
        method:
            The name of a scoring method
        is_weighted_avg:
            Whether the scoring method can be interpreted as a weighted average or difference in
            weighted averages
        is_nonnegative:
            Whether the scoring method is inherently non-negative, i.e. all token-level
            contributions are non-negative
        attributed_by:
            The attribution type used to split token contributions between the two bars of a bar
            plot. `"frequency"` and `"rank"` attribute each token to a corpus; `"score_sign"`
            attributes each token by whether it reinforces or offsets the overall difference
        attribution_labels:
            The pair of labels the attribution produces, determined by `attributed_by`
        parameters:
            Any parameters specific to the scoring method when making the comparison
        exclusions:
            The exclusions applied to the vocabulary, keyed by the kind of exclusion. Each value
            describes what that kind of exclusion removed, e.g. `{"tokens": {"the", "a"}}`
        normalized:
            Whether the token contributions have been normalized
        normalized_by:
            The normalization strategy applied to the token contributions, or `None` if they are not
            normalized
        normalization_constant:
            The constant by which the token contributions were divided to normalize them, or `None`
            if they are not normalized
    """

    _lf: pl.LazyFrame
    reference: str
    comparison: str
    alias: str
    method: str
    is_weighted_avg: bool
    is_nonnegative: bool
    attributed_by: ATTRIBUTION_TYPE
    parameters: dict
    exclusions: dict[str, Any] = field(default_factory=dict)
    normalized_by: str | None = None

    @property
    def normalized(self) -> bool:
        """Whether the token contributions have been normalized."""
        return self.normalized_by is not None

    @property
    def normalization_constant(self) -> float | None:
        """
        The constant by which the token contributions were divided to normalize them.

        `None` if the contributions are not normalized.
        """
        if not self.normalized:
            return None

        constant = self.df[NORMALIZATION_CONSTANT_COL].first()
        if constant is None:
            return None

        return float(constant)  # type: ignore[arg-type]

    @property
    def attribution_labels(self) -> tuple[str, str]:
        """The pair of labels the attribution produces, determined by `attributed_by`."""
        return ATTRIBUTION_LABELS[self.attributed_by]

    @property
    def df(self) -> pl.DataFrame:
        """
        The dataframe containing all scoring information for the comparison.

        Contains one row per token, with columns for the score, rank, attribution, and per-token
        contribution components.
        """
        df = self._lf.collect()
        object.__setattr__(self, "_lf", df.lazy())

        return df

    @classmethod
    def from_expr(
        cls,
        expr: ComparisonExpr,
        df_ref: pl.DataFrame | pl.LazyFrame,
        df_cmp: pl.DataFrame | pl.LazyFrame,
    ) -> Self:
        """
        Creates a `Comparison` from a `ComparisonExpr` by joining the token frequencies of its
        reference and comparison corpora and applying the expression's plan to them.

        Args:
            expr:
                The comparison expression to score
            df_ref:
                The token frequencies of the reference corpus, with one row per token. Its tokens
                are in the `"token"` column and their frequencies are in the `"frequency"` column
            df_cmp:
                The token frequencies of the comparison corpus, with one row per token. Its tokens
                are in the `"token"` column and their frequencies are in the `"frequency"` column

        Returns:
            A new `Comparison` with the scored data

        Raises:
            ValueError: If the comparison has no scoring plan.
            ValueError: If the comparison has no alias.
            ValueError: If any of the comparison's scoring metadata is missing.
        """
        state = expr._state
        resolved_plan = state.resolve()

        if state.alias is None:
            raise ValueError("Cannot construct a comparison result without an alias")
        if (
            state.method is None
            or state.is_weighted_avg is None
            or state.is_nonnegative is None
            or state.attributed_by is None
        ):
            raise ValueError(
                "Missing comparison metadata: `method`, `is_weighted_avg`, `is_nonnegative`, or "
                "`attributed_by` is None"
            )

        lf_joined = join_corpora(
            df_ref=df_ref,
            df_cmp=df_cmp,
            token_col=TOKEN_COL,
            freq_col=FREQ_COL,
        )

        return cls(
            _lf=resolved_plan(lf_joined).lazy(),
            reference=state.reference,
            comparison=state.comparison,
            alias=state.alias,
            method=state.method,
            is_weighted_avg=state.is_weighted_avg,
            is_nonnegative=state.is_nonnegative,
            attributed_by=state.attributed_by,
            parameters=dict(state.parameters),
            exclusions=dict(state.exclusions),
            normalized_by=state.normalized_by,
        )
