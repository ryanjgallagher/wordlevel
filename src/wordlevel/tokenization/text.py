from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import polars as pl

from wordlevel.patterns.pattern import NamedPattern
from wordlevel.tokenization.core.fragments import apply_to_fragments
from wordlevel.tokenization.core.guard import guard_named_pattern
from wordlevel.tokenization.state import (
    ApplyToGuarded,
    TokenizationStep,
    get_guarded_names,
    parse_apply_to_guarded,
)


if TYPE_CHECKING:
    from wordlevel.tokenization.tokenizer import Tokenizer


class TokenizerText:
    """
    Namespace for transforming text before it is segmented into tokens.
    """

    def __init__(self, tokenizer: Tokenizer):
        """ """
        self._tokenizer = tokenizer

    def _add_step(
        self,
        name: str,
        transform: Callable[[pl.Expr], pl.Expr],
        apply_to_guarded: ApplyToGuarded,
        parameters: dict[str, Any] | None = None,
    ) -> Tokenizer:
        """
        Returns a new `Tokenizer` with a step added that applies the given transform to text.

        Args:
            name:
                The name of the method that declares the step
            transform:
                The function that transforms the text
            apply_to_guarded:
                Which guarded text the transform applies to
            parameters:
                The arguments the method was called with, other than `apply_to_guarded`
        """
        if parameters is None:
            parameters = {}

        parsed_apply_to_guarded = parse_apply_to_guarded(apply_to_guarded)
        guarded_names = get_guarded_names(parsed_apply_to_guarded)

        def transform_fragments(fragments: pl.Expr) -> pl.Expr:
            return apply_to_fragments(
                fragments,
                transform=transform,
                apply_to_guarded=guarded_names,
                non_guarded_leaves_gap=False,
            )

        step = TokenizationStep(
            name=name,
            parameters={**parameters, "apply_to_guarded": parsed_apply_to_guarded},
            expr=transform_fragments,
        )

        return self._tokenizer._update_state(text_steps=(*self._tokenizer._state.text_steps, step))

    def lowercase(self, apply_to_guarded: ApplyToGuarded = False) -> Tokenizer:
        """
        Lowercases text.

        Args:
            apply_to_guarded:
                Whether to also lowercase all guarded text (`True`), none of it (`False`), or only
                the text guarded by the given patterns. Lowercasing guarded text can change what
                it means, e.g. the path of a URL can be case-sensitive

        Returns:
            A new `Tokenizer` that lowercases text before segmenting it

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        return self._add_step(
            name="text.lowercase",
            transform=lambda text: text.str.to_lowercase(),
            apply_to_guarded=apply_to_guarded,
        )

    def guard(self, *patterns: NamedPattern) -> Tokenizer:
        r"""
        Identifies text that matches a given pattern, and "guards" it so that later steps leave it
        unchanged.

        Guarded text is never split by segmentation, and always becomes a token of its own. Other
        steps only change it if they are told to through their `apply_to_guarded` parameter. Steps
        declared before guarding still apply to all of the text.

        Patterns are applied one at a time. Text that is guarded by one pattern is not searched by
        the patterns after it, and those patterns treat the edges of guarded text as the start or
        end of the text, e.g. for `^`, `$`, and `\b`.

        Args:
            patterns:
                The patterns to guard. The order they are given in does not matter

        Returns:
            A new `Tokenizer` that guards text matching the patterns before segmenting it

        Raises:
            ValueError: If a pattern can match zero characters, e.g. `\d*`.
        """
        for pattern in patterns:
            if pl.select(pl.lit("").str.contains(pattern.search_pattern)).item():
                raise ValueError(
                    f"Cannot guard the pattern {pattern.name!r}: its `search_pattern` can match "
                    "zero characters, which would split text between every character"
                )

        # Sorting by name is temporary, until patterns are ordered from largest to smallest
        sorted_patterns = sorted(set(patterns), key=lambda pattern: pattern.name)

        def guard_patterns(fragments: pl.Expr) -> pl.Expr:
            for pattern in sorted_patterns:
                fragments = guard_named_pattern(
                    fragments, name=pattern.name, search_pattern=pattern.search_pattern
                )

            return fragments

        step = TokenizationStep(
            name="text.guard",
            parameters={"patterns": frozenset(patterns)},
            expr=guard_patterns,
        )

        return self._tokenizer._update_state(text_steps=(*self._tokenizer._state.text_steps, step))
