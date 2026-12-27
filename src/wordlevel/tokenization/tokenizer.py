from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import cached_property

import polars as pl

from wordlevel.tokenization.segment import TokenizerSegmenter
from wordlevel.tokenization.state import TokenizationStep, TokenizerState
from wordlevel.tokenization.text import TokenizerText
from wordlevel.tokenization.token import TokenizerToken


class Tokenizer:
    """
    Transforms text into tokens through a sequence of declared steps.

    Steps run in three stages:
    
    1. The raw text is transformed in different ways, e.g. lowercasing, punctuation removal, etc.
       Steps in this stage are declared using methods from the `text` namespace.
    2. The raw text is segmented into tokens, e.g. split by whitespace. The first segmentation is
       declared using a method from the `segment` namespace.
    3. The tokens are transformed in different ways, e.g. removing stop words, etc. The transforms
       can include further segmentation within the already segmented tokens. Steps transforming the
       tokens in this stage are declared using methods from the `token` namespace; steps further
       segmenting the tokens are declared using the `segment` namespace.

    Within each stage, steps are executed in the order that they are declared. 
    """

    def __init__(self) -> None:
        self._state = TokenizerState()

    def _update_state(
        self, **steps_to_update: TokenizationStep | tuple[TokenizationStep, ...]
    ) -> Tokenizer:
        """
        Returns a new `Tokenizer` with the given steps updated.

        Args:
            steps_to_update:
                The `TokenizerState` fields to replace, and the steps to replace them with
        """
        tokenizer = self.__class__()
        tokenizer._state = replace(self._state, **steps_to_update)

        return tokenizer

    @cached_property
    def text(self) -> TokenizerText:
        """
        Namespace for transforming text before it is segmented into tokens.
        """
        return TokenizerText(self)

    @cached_property
    def segment(self) -> TokenizerSegmenter:
        """
        Namespace for segmenting text into tokens.
        """
        return TokenizerSegmenter(self)

    @cached_property
    def token(self) -> TokenizerToken:
        """
        Namespace for transforming tokens after text is segmented.
        """
        return TokenizerToken(self)

    def preview(self, texts: str | Sequence[str]) -> list[list[str]]:
        """
        Tokenizes example texts according to the declared tokenization and returns them for
        inspection.

        Args:
            texts:
                The texts to tokenize.

        Returns:
            The list of tokens in each text

        Raises:
            ValueError: If no segmentation step has been declared.
        """
        documents = [texts] if isinstance(texts, str) else texts
        tokenize = self._state.resolve()

        df_documents = pl.DataFrame({"text": documents}, schema={"text": pl.String})
        df_tokens = df_documents.select(tokenize(pl.col("text")).alias("tokens"))

        return df_tokens["tokens"].to_list()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Tokenizer):
            return NotImplemented

        return self._state == other._state
