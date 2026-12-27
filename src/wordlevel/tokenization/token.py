from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import polars as pl

from wordlevel.tokenization.core.fragments import apply_to_fragments
from wordlevel.tokenization.core.regex import EDGE_PUNCTUATION
from wordlevel.tokenization.state import (
    ApplyToGuarded,
    TokenizationStep,
    get_guarded_names,
    parse_apply_to_guarded,
)


if TYPE_CHECKING:
    from wordlevel.tokenization.tokenizer import Tokenizer


class TokenizerToken:
    """
    Namespace for transforming tokens after text is segmented.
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
        Returns a new `Tokenizer` with a step added that applies the given transform to tokens.

        Args:
            name:
                The name of the method that declares the step
            transform:
                The function that transforms the tokens
            apply_to_guarded:
                Which guarded text the transform applies to
            parameters:
                The arguments the method was called with, other than `apply_to_guarded`
        """
        if parameters is None:
            parameters = {}

        parsed_apply_to_guarded = parse_apply_to_guarded(apply_to_guarded)
        guarded_names = get_guarded_names(parsed_apply_to_guarded)

        def transform_tokens(fragments: pl.Expr) -> pl.Expr:
            return apply_to_fragments(
                fragments,
                transform=transform,
                apply_to_guarded=guarded_names,
                non_guarded_leaves_gap=True,
            )

        step = TokenizationStep(
            name=name,
            parameters={**parameters, "apply_to_guarded": parsed_apply_to_guarded},
            expr=transform_tokens,
        )

        return self._tokenizer._update_state(
            token_steps=(*self._tokenizer._state.token_steps, step)
        )

    def strip_punctuation(self, apply_to_guarded: ApplyToGuarded = False) -> Tokenizer:
        """
        Removes punctuation from the start and end of each token.

        Punctuation inside of a token is kept, e.g. `"(don't)"` becomes `"don't"`. Tokens that are
        only punctuation are removed.

        Symbols such as `$` and `+` are not considered punctuation. To strip them, see
        [`strip_symbols`][wordlevel.tokenization.token.TokenizerToken.strip_symbols].

        Args:
            apply_to_guarded:
                Whether to also strip punctuation from all guarded text (`True`), none of it
                (`False`), or only the text guarded by the given patterns. Stripping guarded text
                can change what it means, e.g. `"#tag"` becomes `"tag"`

        Returns:
            A new `Tokenizer` that strips punctuation from tokens

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        return self._add_step(
            name="token.strip_punctuation",
            transform=lambda token: token.str.replace_all(EDGE_PUNCTUATION, ""),
            apply_to_guarded=apply_to_guarded,
        )
