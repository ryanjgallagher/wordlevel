from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, get_args

import polars as pl

from wordlevel.patterns.pattern import NamedPattern
from wordlevel.tokenization.core.fragments import apply_to_fragments
from wordlevel.tokenization.core.guard import guard_named_pattern
from wordlevel.tokenization.core.regex import DOUBLE_QUOTE, HYPHENS, INVISIBLE, SINGLE_QUOTE
from wordlevel.tokenization.state import (
    ApplyToGuarded,
    TokenizationStep,
    get_guarded_names,
    parse_apply_to_guarded,
)


if TYPE_CHECKING:
    from wordlevel.tokenization.tokenizer import Tokenizer


NormalizationForm: TypeAlias = Literal["NFC", "NFD", "NFKC", "NFKD"]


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

    def normalize(
        self,
        normalization_form: NormalizationForm = "NFC",
        apply_to_guarded: ApplyToGuarded = False,
    ) -> Tokenizer:
        """
        Normalizes text so that characters that look the same are stored the same way.

        Unicode can store some characters in more than one way. For example, `é` can be a single
        character, or an `e` followed by a combining accent. Normalizing alters the text such that
        those characters are treated the same way.

        Args:
            normalization_form:
                The [Unicode normalization form](https://www.unicode.org/reports/tr15/) to use.
                `"NFC"` and `"NFD"` only change how characters are stored: `"NFC"` combines
                letters with their accents, and `"NFD"` separates them. `"NFKC"` and `"NFKD"` do
                the same, but also replace some characters with simpler ones, e.g. the ligature
                `ﬁ` becomes `fi`, and full-width letters become regular ones
            apply_to_guarded:
                Whether to also normalize all guarded text (`True`), none of it (`False`), or only
                the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that normalizes text before segmenting it

        Raises:
            ValueError: If `normalization_form` is not a valid form.
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        valid_forms = get_args(NormalizationForm)
        if normalization_form not in valid_forms:
            raise ValueError(
                f"`normalization_form` must be one of {valid_forms}, got {normalization_form!r}"
            )

        return self._add_step(
            name="text.normalize",
            transform=lambda text: text.str.normalize(normalization_form),
            apply_to_guarded=apply_to_guarded,
            parameters={"normalization_form": normalization_form},
        )

    def normalize_quotes(self, apply_to_guarded: ApplyToGuarded = False) -> Tokenizer:
        """
        Replaces quotes with straight quotes.

        Single quotes become `'` and double quotes become `"`. For example, `won’t` becomes
        `won't`, `“word”` becomes `"word"`, and `„Wort“` becomes `"Wort"`. Angle quotes, e.g. `«`
        and `»`, are unchanged.

        Full-width quotes are also unchanged. To replace them, along with other full-width
        characters, use the form `"NFKC"` with
        [`normalize`][wordlevel.tokenization.text.TokenizerText.normalize].

        Args:
            apply_to_guarded:
                Whether to also replace quotes in all guarded text (`True`), none of it (`False`),
                or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that replaces quotes before segmenting text

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """

        def replace_quotes(text: pl.Expr) -> pl.Expr:
            return text.str.replace_all(SINGLE_QUOTE, "'").str.replace_all(DOUBLE_QUOTE, '"')

        return self._add_step(
            name="text.normalize_quotes",
            transform=replace_quotes,
            apply_to_guarded=apply_to_guarded,
        )

    def normalize_hyphens(self, apply_to_guarded: ApplyToGuarded = False) -> Tokenizer:
        """
        Replaces hyphens with the standard hyphen `-`.

        The Unicode hyphen (U+2010) and the non-breaking hyphen (U+2011) are replaced. Dashes and
        minus signs are unchanged, since they do not join words, e.g. the dash in `yes—no`.

        Args:
            apply_to_guarded:
                Whether to also replace hyphens in all guarded text (`True`), none of it (`False`),
                or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that replaces hyphens before segmenting text

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        hyphen = f"[{''.join(map(re.escape, HYPHENS))}]"

        return self._add_step(
            name="text.normalize_hyphens",
            transform=lambda text: text.str.replace_all(hyphen, "-"),
            apply_to_guarded=apply_to_guarded,
        )

    def remove_invisible(self, apply_to_guarded: ApplyToGuarded = False) -> Tokenizer:
        """
        Removes invisible characters in words.

        This includes characters that control where lines can break, e.g. soft hyphens and word
        joiners, characters that control the direction of text, and byte order marks.

        Some invisible characters are kept because they have a purpose:

        - Zero-width joiners and non-joiners, which are part of spelling in some languages, e.g.
          Persian
        - Zero-width spaces, which separate words
        - The invisible characters that are part of emojis

        Args:
            apply_to_guarded:
                Whether to also remove invisible characters from all guarded text (`True`), none of
                it (`False`), or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that removes invisible characters before segmenting text

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        # In the INVISIBLE pattern, `$1` captures an emoji and its invisible character. That group
        # is empty for all other matches
        return self._add_step(
            name="text.remove_invisible",
            transform=lambda text: text.str.replace_all(INVISIBLE, "$1"),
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
