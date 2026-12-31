from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, get_args

import polars as pl

from wordlevel.tokenization.core.fragments import apply_to_fragments
from wordlevel.tokenization.core.regex import (
    DOUBLE_QUOTE,
    HYPHENS,
    INVISIBLE,
    PUNCTUATION,
    SINGLE_QUOTE,
)
from wordlevel.tokenization.core.text import (
    escape_replacement,
    exclude_pattern,
    guard_named_pattern,
    replace_named_pattern,
    replace_pattern,
    replace_symbols,
)
from wordlevel.tokenization.patterns import NamedPattern
from wordlevel.tokenization.state import (
    ApplyToGuarded,
    TokenizationStep,
    get_guarded_names,
    parse_apply_to_guarded,
)


if TYPE_CHECKING:
    from wordlevel.tokenization.tokenizer import Tokenizer


NormalizationForm: TypeAlias = Literal["NFC", "NFD", "NFKC", "NFKD"]
"""
The Unicode normalization form to normalize text with.

The [forms defined by Unicode](https://www.unicode.org/reports/tr15/) are:

- `"NFC"`: Combines letters with their accents, e.g. `é` is stored as one character
- `"NFD"`: Separates letters from their accents, e.g. `é` is stored as two characters
- `"NFKC"`: The same as `"NFC"`, but also replaces some characters with simpler ones, e.g. the
  ligature `ﬁ` becomes `fi`
- `"NFKD"`: The same as `"NFD"`, but also replaces some characters with simpler ones
"""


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

    def replace(
        self,
        pattern: str | NamedPattern,
        replacement: str,
        literal: bool = False,
        apply_to_guarded: ApplyToGuarded = False,
    ) -> Tokenizer:
        """
        Replaces every match of a pattern in the text.

        Text is replaced before it is segmented. To replace matches within each token instead, see
        [`token.replace`][wordlevel.tokenization.token.TokenizerToken.replace].

        Patterns use [Rust regex syntax](https://docs.rs/regex/latest/regex/#syntax), which has no
        lookahead, lookbehind or backreferences.

        If the pattern is a `NamedPattern`, any text that it already guards is also replaced, and
        the replacement is guarded in its place. That text is replaced as a whole, even if it has
        changed since it was guarded. Text guarded by other patterns is only searched if
        `apply_to_guarded` selects it. For example, if URLs and numbers are both guarded, then
        replacing numbers does not change the `42` in `https://example.com/42`, unless
        `apply_to_guarded` includes the pattern for URLs.

        To keep a replacement such as `<url>` as a single token, guard the pattern before replacing
        it. Otherwise, the replacement is ordinary text, and segmentation can split it or remove
        its punctuation.

        Args:
            pattern:
                The regex to replace the matches of, or the exact text to replace if
                `literal=True`. If it is a `NamedPattern`, the text that it matches is replaced
            replacement:
                The text to replace each match with. If `literal=False`, `$1` refers to the first
                group of the pattern, `$0` refers to the whole match, and `$$` is a dollar sign. If
                text comes right after a group, use braces, e.g. `${1}x`. Otherwise, `$1x` refers
                to a group named `1x`, and nothing is inserted for it. If the pattern is a
                `NamedPattern`, the replacement is always inserted exactly as written
            literal:
                Whether to treat the pattern and the replacement as exact text, rather than as a
                regex and a replacement that can refer to its groups. This has no effect if the
                pattern is a `NamedPattern`
            apply_to_guarded:
                Whether to also replace matches in all guarded text (`True`), none of it (`False`),
                or only the text guarded by the given patterns. If the pattern is a `NamedPattern`,
                the text that it guards is always replaced, so it does not need to be included

        Returns:
            A new `Tokenizer` that replaces matches before segmenting text

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        if isinstance(pattern, NamedPattern):
            if literal:
                warnings.warn(
                    "`literal=True` has no effect when replacing the named pattern "
                    f"{pattern.name!r}, since a `NamedPattern` is always a regex"
                )

            parsed_apply_to_guarded = parse_apply_to_guarded(apply_to_guarded)
            guarded_names = get_guarded_names(parsed_apply_to_guarded)

            def replace_named_matches(fragments: pl.Expr) -> pl.Expr:
                return replace_named_pattern(
                    fragments,
                    name=pattern.name,
                    search_pattern=pattern.search_pattern,
                    full_match_pattern=pattern.full_match_pattern,
                    replacement=replacement,
                    apply_to_guarded=guarded_names,
                )

            step = TokenizationStep(
                name="text.replace",
                parameters={
                    "pattern": pattern,
                    "replacement": replacement,
                    "literal": literal,
                    "apply_to_guarded": parsed_apply_to_guarded,
                },
                expr=replace_named_matches,
            )

            return self._tokenizer._update_state(
                text_steps=(*self._tokenizer._state.text_steps, step)
            )

        def replace_matches(text: pl.Expr) -> pl.Expr:
            return replace_pattern(text, pattern=pattern, replacement=replacement, literal=literal)

        return self._add_step(
            name="text.replace",
            transform=replace_matches,
            apply_to_guarded=apply_to_guarded,
            parameters={"pattern": pattern, "replacement": replacement, "literal": literal},
        )

    def replace_punctuation(
        self, replacement: str, apply_to_guarded: ApplyToGuarded = False
    ) -> Tokenizer:
        """
        Replaces all punctuation in the text.

        Punctuation inside of words is also replaced, e.g. `"won't"` becomes `"won t"` if the
        replacement is a space. To only remove punctuation around words, see
        [`token.strip_punctuation`][wordlevel.tokenization.token.TokenizerToken.strip_punctuation].

        Symbols such as `$` and `+` are not considered punctuation. To replace them, see
        [`replace_symbols`][wordlevel.tokenization.text.TokenizerText.replace_symbols].

        Args:
            replacement:
                The text to replace each punctuation character with
            apply_to_guarded:
                Whether to also replace punctuation in all guarded text (`True`), none of it
                (`False`), or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that replaces punctuation before segmenting text

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        escaped_replacement = escape_replacement(replacement)

        return self._add_step(
            name="text.replace_punctuation",
            transform=lambda text: text.str.replace_all(PUNCTUATION, escaped_replacement),
            apply_to_guarded=apply_to_guarded,
            parameters={"replacement": replacement},
        )

    def replace_symbols(
        self, replacement: str, apply_to_guarded: ApplyToGuarded = False
    ) -> Tokenizer:
        """
        Replaces all symbols in the text, e.g. `$` and `+`.

        Punctuation is not considered a symbol. To replace it, see
        [`replace_punctuation`][wordlevel.tokenization.text.TokenizerText.replace_punctuation].

        Emojis are also not considered symbols. Some characters can be either, depending on how
        they are displayed, e.g. `❤` is a symbol and `❤️` is an emoji.

        Args:
            replacement:
                The text to replace each symbol with
            apply_to_guarded:
                Whether to also replace symbols in all guarded text (`True`), none of it (`False`),
                or only the text guarded by the given patterns

        Returns:
            A new `Tokenizer` that replaces symbols before segmenting text

        Raises:
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        return self._add_step(
            name="text.replace_symbols",
            transform=lambda text: replace_symbols(text, replacement=replacement),
            apply_to_guarded=apply_to_guarded,
            parameters={"replacement": replacement},
        )

    def exclude(
        self,
        pattern: str | NamedPattern,
        literal: bool = False,
        apply_to_guarded: ApplyToGuarded = False,
    ) -> Tokenizer:
        r"""
        Removes every match of a pattern from the text.

        The text on either side of a match is kept apart. For example, removing HTML tags from
        `foo<b>bar` with the pattern `<[^>]+>` gives `foo` and `bar`, rather than `foobar`. To join
        the text instead, use [`replace`][wordlevel.tokenization.text.TokenizerText.replace] with
        an empty replacement.

        Text is removed before it is segmented, and a match can be any part of the text. To remove
        whole tokens instead, e.g. stopwords, see
        [`token.exclude`][wordlevel.tokenization.token.TokenizerToken.exclude].

        Patterns use [Rust regex syntax](https://docs.rs/regex/latest/regex/#syntax), which has no
        lookahead, lookbehind or backreferences.

        If the pattern is a `NamedPattern`, any text that it already guards is also removed. That
        text is removed as a whole, even if it has changed since it was guarded. Text guarded by
        other patterns is only searched if `apply_to_guarded` selects it. The pattern does not need
        to be guarded first.

        Args:
            pattern:
                The regex to remove the matches of, or the exact text to remove if `literal=True`.
                If it is a `NamedPattern`, the text that it matches is removed
            literal:
                Whether to treat the pattern as exact text, rather than as a regex. This has no
                effect if the pattern is a `NamedPattern`
            apply_to_guarded:
                Whether to also remove matches from all guarded text (`True`), none of it
                (`False`), or only the text guarded by the given patterns. If the pattern is a
                `NamedPattern`, the text that it guards is always removed, so it does not need to be
                included

        Returns:
            A new `Tokenizer` that removes matches before segmenting text

        Raises:
            ValueError: If the pattern can match zero characters, e.g. `\d*`.
            TypeError: If `apply_to_guarded` is not a boolean or a collection of named patterns.
        """
        if isinstance(pattern, NamedPattern):
            if literal:
                warnings.warn(
                    "`literal=True` has no effect when excluding the named pattern "
                    f"{pattern.name!r}, since a `NamedPattern` is always a regex"
                )

            name = pattern.name
            search_pattern = pattern.search_pattern
            full_match_pattern = pattern.full_match_pattern
        else:
            name = None
            search_pattern = pl.escape_regex(pattern) if literal else pattern
            full_match_pattern = None

        if pl.select(pl.lit("").str.contains(search_pattern)).item():
            raise ValueError(
                f"Cannot exclude the pattern {search_pattern!r}: it can match zero characters, "
                "which would split text between every character"
            )

        parsed_apply_to_guarded = parse_apply_to_guarded(apply_to_guarded)
        guarded_names = get_guarded_names(parsed_apply_to_guarded)

        def exclude_matches(fragments: pl.Expr) -> pl.Expr:
            return exclude_pattern(
                fragments,
                name=name,
                search_pattern=search_pattern,
                full_match_pattern=full_match_pattern,
                apply_to_guarded=guarded_names,
            )

        step = TokenizationStep(
            name="text.exclude",
            parameters={
                "pattern": pattern,
                "literal": literal,
                "apply_to_guarded": parsed_apply_to_guarded,
            },
            expr=exclude_matches,
        )

        return self._tokenizer._update_state(text_steps=(*self._tokenizer._state.text_steps, step))

    def guard(self, *patterns: NamedPattern) -> Tokenizer:
        r"""
        Identifies text that matches a given pattern, and "guards" it so that later steps leave it
        unchanged.

        Guarded text is never split by segmentation, and always becomes a token of its own. Other
        steps only change it if they are told to through their `apply_to_guarded` parameter. Steps
        declared before guarding still apply to all of the text.

        Patterns are applied one at a time, in the order they are given. Text that is guarded by one
        pattern is not searched by the patterns after it, and those patterns treat the edges of
        guarded text as the start or end of the text, e.g. for `^`, `$`, and `\b`.

        This means that earlier patterns win. If one pattern can appear inside another, the larger
        one should come first. For example, the URL `https://example.com#about` contains what looks
        like a hashtag, so URLs should be guarded before hashtags. Otherwise, `#about` is cut out of
        the URL.

        Args:
            patterns:
                The patterns to guard, in the order to apply them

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

        def guard_patterns(fragments: pl.Expr) -> pl.Expr:
            for pattern in patterns:
                fragments = guard_named_pattern(
                    fragments,
                    name=pattern.name,
                    search_pattern=pattern.search_pattern,
                    full_match_pattern=pattern.full_match_pattern,
                )

            return fragments

        step = TokenizationStep(
            name="text.guard",
            parameters={"patterns": patterns},
            expr=guard_patterns,
        )

        return self._tokenizer._update_state(text_steps=(*self._tokenizer._state.text_steps, step))
