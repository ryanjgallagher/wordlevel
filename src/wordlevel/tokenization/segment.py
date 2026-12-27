from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import polars as pl

from wordlevel.tokenization.core.fragments import segment_fragments
from wordlevel.tokenization.core.segment import segment_by_whitespace
from wordlevel.tokenization.state import TokenizationStep


if TYPE_CHECKING:
    from wordlevel.tokenization.tokenizer import Tokenizer


class TokenizerSegmenter:
    """
    Namespace for segmenting text into tokens.
    """

    def __init__(self, tokenizer: Tokenizer):
        """ """
        self._tokenizer = tokenizer

    def _add_step(
        self,
        name: str,
        segmenter: Callable[[pl.Expr], pl.Expr],
        parameters: dict[str, Any] | None = None,
    ) -> Tokenizer:
        """
        Returns a new `Tokenizer` with a step added that segments text with the given segmenter.

        The first segmentation step splits text into tokens. Any later one splits those tokens
        further, so it is added after the other token steps.

        Args:
            name:
                The name of the method that declares the step
            segmenter:
                The function that splits text into tokens
            parameters:
                The arguments the method was called with
        """
        if parameters is None:
            parameters = {}

        def segment(fragments: pl.Expr) -> pl.Expr:
            return segment_fragments(fragments, segmenter=segmenter)

        step = TokenizationStep(name=name, parameters=parameters, expr=segment)
        state = self._tokenizer._state

        if state.first_segment_step is None:
            return self._tokenizer._update_state(first_segment_step=step)

        return self._tokenizer._update_state(token_steps=(*state.token_steps, step))

    def by_whitespace(self) -> Tokenizer:
        """
        Splits text into tokens at whitespace.

        Punctuation is kept as part of the token it is next to, e.g. `"Hi, you!"` is split into
        `"Hi,"` and `"you!"`.

        Returns:
            A new `Tokenizer` that splits text at whitespace
        """
        return self._add_step(name="segment.by_whitespace", segmenter=segment_by_whitespace)
