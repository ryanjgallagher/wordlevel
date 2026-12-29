from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from typing import TYPE_CHECKING, Any

import polars as pl

from wordlevel.tokenization.core.fragments import apply_to_fragments
from wordlevel.tokenization.core.regex import EDGE_PUNCTUATION, PUNCTUATION
from wordlevel.tokenization.core.text import (
    escape_replacement,
    replace_pattern,
    replace_symbols,
    strip_symbols,
)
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

    def lowercase(self, apply_to_guarded: ApplyToGuarded = False) -> Tokenizer:
        """
        Lowercases each token.

        This is useful when an earlier step depends on case, e.g. excluding the token `"US"` but
        not `"us"`. To lowercase text before it is segmented instead, see
        [`text.lowercase`][wordlevel.tokenization.text.TokenizerText.lowercase].

        Args:
            apply_to_guarded:
                Whether to also lowercase all guarded text (`True`), none of it (`False`), or only
                the text guarded by the given patterns.

        Returns:
            A new `Tokenizer` that lowercases tokens

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        return self._add_step(
            name="token.lowercase",
            transform=lambda token: token.str.to_lowercase(),
            apply_to_guarded=apply_to_guarded,
        )

    def strip(
        self, characters: Iterable[str], apply_to_guarded: ApplyToGuarded = False
    ) -> Tokenizer:
        """
        Removes the given characters from the start and end of each token.

        Characters are removed in any order and any number of times, e.g. stripping `["*", "_"]`
        from `"_**word*"` leaves `"word"`. The same characters inside of a token are kept. Tokens
        that are left empty are removed.

        To strip all punctuation or symbols, see
        [`strip_punctuation`][wordlevel.tokenization.token.TokenizerToken.strip_punctuation] and
        [`strip_symbols`][wordlevel.tokenization.token.TokenizerToken.strip_symbols].

        Args:
            characters:
                The characters to strip
            apply_to_guarded:
                Whether to also strip characters from all guarded text (`True`), none of it
                (`False`), or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that strips the characters from tokens

        Raises:
            ValueError: If an entry of `characters` is not a single character.
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        unique_characters = frozenset(characters)

        invalid_characters = sorted(
            character for character in unique_characters if len(character) != 1
        )
        if invalid_characters:
            raise ValueError(
                "Every entry of `characters` must be a single character, got "
                f"{invalid_characters}. To remove longer text, use `token.replace`"
            )

        return self._add_step(
            name="token.strip",
            transform=lambda token: token.str.strip_chars("".join(sorted(unique_characters))),
            apply_to_guarded=apply_to_guarded,
            parameters={"characters": unique_characters},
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

    def strip_symbols(self, apply_to_guarded: ApplyToGuarded = False) -> Tokenizer:
        """
        Removes symbols from the start and end of each token, e.g. `$` and `+`.

        Symbols inside of a token are kept, e.g. `"$a+b"` becomes `"a+b"`. Tokens that are only
        symbols are removed.

        Punctuation is not considered a symbol. To strip it, see
        [`strip_punctuation`][wordlevel.tokenization.token.TokenizerToken.strip_punctuation].

        Emojis are also not considered symbols. Some characters can be either, depending on how
        they are displayed, e.g. `❤` is a symbol and `❤️` is an emoji.

        Args:
            apply_to_guarded:
                Whether to also strip symbols from all guarded text (`True`), none of it (`False`),
                or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that strips symbols from tokens

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        return self._add_step(
            name="token.strip_symbols",
            transform=strip_symbols,
            apply_to_guarded=apply_to_guarded,
        )

    def replace(
        self,
        pattern: str,
        replacement: str,
        literal: bool = False,
        apply_to_guarded: ApplyToGuarded = False,
    ) -> Tokenizer:
        """
        Replaces every match of a pattern within each token.

        Tokens are not split by this method, even if the replacement contains a space. Tokens
        that are left empty are removed. To replace matches before text is segmented instead, see
        [`text.replace`][wordlevel.tokenization.text.TokenizerText.replace].

        Patterns use [Rust regex syntax](https://docs.rs/regex/latest/regex/#syntax), which has no
        lookahead, lookbehind or backreferences.

        Args:
            pattern:
                The regex to replace the matches of, or the exact text to replace if `literal=True`
            replacement:
                The text to replace each match with. If `literal=False`, `$1` refers to the first
                group of the pattern, `$0` refers to the whole match, and `$$` is a dollar sign. If
                text comes right after a group, use braces, e.g. `${1}x`. Otherwise, `$1x` refers
                to a group named `1x`, and nothing is inserted for it
            literal:
                Whether to treat the pattern and the replacement as exact text, rather than as a
                regex and a replacement that can refer to its groups
            apply_to_guarded:
                Whether to also replace matches in all guarded text (`True`), none of it (`False`),
                or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that replaces matches within tokens

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """

        def replace_matches(token: pl.Expr) -> pl.Expr:
            return replace_pattern(token, pattern=pattern, replacement=replacement, literal=literal)

        return self._add_step(
            name="token.replace",
            transform=replace_matches,
            apply_to_guarded=apply_to_guarded,
            parameters={"pattern": pattern, "replacement": replacement, "literal": literal},
        )

    def replace_punctuation(
        self, replacement: str, apply_to_guarded: ApplyToGuarded = False
    ) -> Tokenizer:
        """
        Replaces all punctuation within each token.

        For example, if the replacement is the empty string, `"won't"` becomes `"wont"` and
        `"3.14"` becomes `"314"`. To only remove punctuation from the start and end of tokens, see
        [`strip_punctuation`][wordlevel.tokenization.token.TokenizerToken.strip_punctuation].

        Tokens are not split by this method, even if the replacement contains a space. Tokens
        that are left empty are removed.

        Symbols such as `$` and `+` are not considered punctuation. To replace them, see
        [`replace_symbols`][wordlevel.tokenization.token.TokenizerToken.replace_symbols].

        Args:
            replacement:
                The text to replace each punctuation character with
            apply_to_guarded:
                Whether to also replace punctuation in all guarded text (`True`), none of it
                (`False`), or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that replaces punctuation within tokens

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        escaped_replacement = escape_replacement(replacement)

        return self._add_step(
            name="token.replace_punctuation",
            transform=lambda token: token.str.replace_all(PUNCTUATION, escaped_replacement),
            apply_to_guarded=apply_to_guarded,
            parameters={"replacement": replacement},
        )

    def replace_symbols(
        self, replacement: str, apply_to_guarded: ApplyToGuarded = False
    ) -> Tokenizer:
        """
        Replaces all symbols within each token, e.g. `$` and `+`.

        Tokens are not split by this method, even if the replacement contains a space. Tokens
        that are left empty are removed.

        Punctuation is not considered a symbol. To replace it, see
        [`replace_punctuation`][wordlevel.tokenization.token.TokenizerToken.replace_punctuation].

        Emojis are also not considered symbols. Some characters can be either, depending on how
        they are displayed, e.g. `❤` is a symbol and `❤️` is an emoji.

        Args:
            replacement:
                The text to replace each symbol with
            apply_to_guarded:
                Whether to also replace symbols in all guarded text (`True`), none of it (`False`),
                or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that replaces symbols within tokens

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        return self._add_step(
            name="token.replace_symbols",
            transform=lambda token: replace_symbols(token, replacement=replacement),
            apply_to_guarded=apply_to_guarded,
            parameters={"replacement": replacement},
        )

    def exclude(
        self, tokens: str | Collection[str], apply_to_guarded: ApplyToGuarded = False
    ) -> Tokenizer:
        """
        Removes the given tokens, e.g. stop words.

        Tokens have to match exactly, including their case, and are compared as they are when this
        step runs. For example, if text is lowercased first, excluding `"The"` does not remove
        anything. Similarly, excluding `"the"` does not remove `"the,"` unless its punctuation is
        stripped first.

        To remove tokens using a regex, see
        [`exclude_by_pattern`][wordlevel.tokenization.token.TokenizerToken.exclude_by_pattern].

        Args:
            tokens:
                The tokens to remove. A single string is treated as one token
            apply_to_guarded:
                Whether to also remove matching tokens from all guarded text (`True`), none of it
                (`False`), or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that removes the tokens

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        excluded_tokens = frozenset([tokens] if isinstance(tokens, str) else tokens)

        def remove_excluded(token: pl.Expr) -> pl.Expr:
            is_excluded = token.is_in(list(excluded_tokens))
            return pl.when(is_excluded).then(pl.lit("")).otherwise(token)

        return self._add_step(
            name="token.exclude",
            transform=remove_excluded,
            apply_to_guarded=apply_to_guarded,
            parameters={"tokens": excluded_tokens},
        )

    def exclude_by_pattern(
        self, pattern: str, apply_to_guarded: ApplyToGuarded = False
    ) -> Tokenizer:
        r"""
        Removes tokens that contain a match of a pattern.

        The match can be anywhere in the token. To only remove tokens that match as a whole, use
        `^` and `$`. For example, `\d` removes both `"42"` and `"mp3"`, while `^\d+$` only removes
        `"42"`.

        Patterns use [Rust regex syntax](https://docs.rs/regex/latest/regex/#syntax), which has no
        lookahead, lookbehind or backreferences.

        To remove specific tokens, see
        [`exclude`][wordlevel.tokenization.token.TokenizerToken.exclude].

        Args:
            pattern:
                The regex to search for in each token
            apply_to_guarded:
                Whether to also remove matching tokens from all guarded text (`True`), none of it
                (`False`), or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that removes tokens matching the pattern

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """

        def remove_excluded(token: pl.Expr) -> pl.Expr:
            is_excluded = token.str.contains(pattern)
            return pl.when(is_excluded).then(pl.lit("")).otherwise(token)

        return self._add_step(
            name="token.exclude_by_pattern",
            transform=remove_excluded,
            apply_to_guarded=apply_to_guarded,
            parameters={"pattern": pattern},
        )
