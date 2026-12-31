from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import polars as pl

from wordlevel.tokenization.core.regex import (
    DEFAULT_DIGIT_MEDIALS,
    DEFAULT_LETTER_MEDIALS,
    DEFAULT_MIXED_MEDIALS,
)
from wordlevel.tokenization.core.segment import (
    segment_by_whitespace,
    segment_by_words,
    segment_fragments,
)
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

    def by_words(
        self,
        letter_medials: Iterable[str] = DEFAULT_LETTER_MEDIALS,
        digit_medials: Iterable[str] = DEFAULT_DIGIT_MEDIALS,
        mixed_medials: Iterable[str] = DEFAULT_MIXED_MEDIALS,
    ) -> Tokenizer:
        """
        Splits text into words made of letters, digits, or both.

        Letters and digits that are next to each other are part of the same word, e.g. `mp3`. A
        "medial" is a single character that joins the letters or digits on either side of it into
        one word, e.g. the apostrophe in `won't`. Medials at the start or end of a word are not part
        of it, and two medials in a row do not join anything, e.g. `"well--known"` is split into
        `"well"` and `"known"`. All other punctuation and symbols are removed.

        The default medials are based on
        [Unicode's word boundaries](https://www.unicode.org/reports/tr29/#Word_Boundaries), with
        these differences:

        - Hyphens join letters and digits, e.g. `well-known`, `2022-01-01`, and `covid-19`
        - Periods and colons do not join letters, e.g. `"end.Then"` is split into `"end"` and
          `"Then"`
        - Colons and slashes join digits, e.g. `10:30` and `9/11`, but semicolons do not
        - Underscores do not join anything, e.g. `"snake_case"` is split into `"snake"` and `"case"`

        Emojis are removed, just like other symbols, and URLs are split into several pieces. To keep
        them as tokens, first guard them with `text.guard`, using `wl.patterns.emoji` and
        `wl.patterns.urls`.

        Languages that are written without spaces between words, e.g. Chinese and Thai, are not
        currently fully supported. Their text is kept, but the words in it are not separated from
        each other.

        Args:
            letter_medials:
                The characters that can join two letters. If empty, none do. The defaults are:

                ```python exec="true" result="text"
                --8<-- "snippets/tokenization/segment.py:setup"
                --8<-- "snippets/tokenization/segment.py:letter_medials"
                ```
            digit_medials:
                The characters that can join two digits. If empty, none do. The defaults are:

                ```python exec="true" result="text"
                --8<-- "snippets/tokenization/segment.py:setup"
                --8<-- "snippets/tokenization/segment.py:digit_medials"
                ```
            mixed_medials:
                The characters that can join a letter and a digit, in either order. If empty, none
                do. The defaults are:

                ```python exec="true" result="text"
                --8<-- "snippets/tokenization/segment.py:setup"
                --8<-- "snippets/tokenization/segment.py:mixed_medials"
                ```

        Returns:
            A new `Tokenizer` that splits text into words

        Raises:
            ValueError: If a medial is not a single character.
        """
        parameters = {
            "letter_medials": frozenset(letter_medials),
            "digit_medials": frozenset(digit_medials),
            "mixed_medials": frozenset(mixed_medials),
        }

        for name, medials in parameters.items():
            invalid_medials = sorted(medial for medial in medials if len(medial) != 1)
            if invalid_medials:
                raise ValueError(
                    f"Every medial in `{name}` must be a single character, got {invalid_medials}"
                )

        def segmenter(text: pl.Expr) -> pl.Expr:
            return segment_by_words(text, **parameters)

        return self._add_step(name="segment.by_words", segmenter=segmenter, parameters=parameters)
