from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

from wordlevel.tokenization.core.regex import (
    EMOJI,
    EMOJI_OR_EMOJI_CAPABLE_SYMBOL,
    NON_STRICT_URL_SEARCH,
    NUMBER_FULL_MATCH,
    STRICT_URL,
    build_non_strict_url_full_match,
    build_number_search_pattern,
)


URLS_NAME = "urls"
EMOJI_NAME = "emoji"
NUMBERS_NAME = "numbers"

# The names of the patterns whose matches can contain matches of other patterns
CONTAINED_PATTERNS = {
    URLS_NAME: frozenset({EMOJI_NAME, NUMBERS_NAME}),
}

# The original generic domains defined in RFC 1591
DEFAULT_NON_STRICT_DOMAIN_ENDINGS = ("com", "net", "org", "edu", "gov", "mil", "int")


@dataclass(frozen=True)
class NamedPattern:
    r"""
    A named regex for a unit of text with a recognizable shape, such as a URL or a number.

    A named pattern can be used to:

    - Protect the text that it matches from later steps, with
      [`text.guard`][wordlevel.tokenization.text.TokenizerText.guard]
    - Replace or remove the text that it matches, with
      [`text.replace`][wordlevel.tokenization.text.TokenizerText.replace] and
      [`text.exclude`][wordlevel.tokenization.text.TokenizerText.exclude]
    - Apply a step to the text that it guards, with the `apply_to_guarded` parameter of that step

    Many patterns only need a `search_pattern`. For example, `#\w+` is enough to find hashtags. Add
    a `full_match_pattern` if the search finds text that should not count as a match, and the regex
    can't be made stricter without matching only a part of that text.

    Patterns use [Rust regex syntax](https://docs.rs/regex/latest/regex/#syntax), which has no
    lookahead, lookbehind or backreferences.

    Patterns used in the same tokenizer must have different names. Two named patterns are equal
    when all of their attributes are equal.

    Attributes:
        name:
            The name of the pattern, which labels the text it matches
        search_pattern:
            The regex that finds matches in running text
        full_match_pattern:
            The regex that the whole of a match found by `search_pattern` must also satisfy. If
            `None`, everything that `search_pattern` finds is a match. This is needed when whether
            something is a match depends on the text around it, which a search can't check without
            lookahead or lookbehind. For example, searching for numbers alone finds `192.168` in
            the IP address `192.168.0.1`. Instead, `search_pattern` can find the whole of
            `192.168.0.1`, and `full_match_pattern` can then reject it because it is not a number
        parameters:
            The names and values of the options that the regexes were generated from. If `None`,
            they were not generated from any options
    """

    name: str
    search_pattern: str
    full_match_pattern: str | None = None
    parameters: tuple[tuple[str, Hashable], ...] | None = None


class NamedPatterns:
    """
    An interface for pre-defined named patterns.
    """

    def urls(
        self,
        strict: bool = True,
        non_strict_domain_endings: Iterable[str] = DEFAULT_NON_STRICT_DOMAIN_ENDINGS,
    ) -> NamedPattern:
        """
        Matches URLs, e.g. `https://example.com/page`.

        Punctuation after a URL is not part of it, e.g. the final period in
        `"See https://example.com."`. Brackets are only part of a URL if they are balanced, e.g.
        `https://example.com/a_(b)`.

        In languages that are written without spaces between words, e.g. Japanese, any text that
        directly follows a URL is matched as part of it.

        Args:
            strict:
                Whether a URL must start with `http://`, `https://`, `ftp://`, or `www.`. If
                `False`, domains without them are also matched if they have one of the endings in
                `non_strict_domain_endings`, e.g. `example.com`. The domains of email addresses are
                not matched
            non_strict_domain_endings:
                The endings that a domain can have if it does not start with `http://`, `https://`,
                `ftp://`, or `www.`, without a leading period. Ignored if `strict=True`. The
                defaults are the original generic domains defined in
                [RFC 1591](https://www.rfc-editor.org/rfc/rfc1591.txt):

                ```python exec="true" result="text"
                --8<-- "snippets/tokenization/patterns.py:setup"
                --8<-- "snippets/tokenization/patterns.py:domain_endings"
                ```

        Returns:
            A `NamedPattern` that matches URLs

        Raises:
            TypeError: If `non_strict_domain_endings` is a single string.
            ValueError: If a domain ending is empty or starts with a period.
            ValueError: If there are no domain endings and `strict=False`.
        """
        if isinstance(non_strict_domain_endings, str):
            raise TypeError(
                "`non_strict_domain_endings` must be a collection of strings, e.g. "
                f"`[{non_strict_domain_endings!r}]`, got {non_strict_domain_endings!r}"
            )

        domain_endings = frozenset(non_strict_domain_endings)

        invalid_endings = sorted(
            ending for ending in domain_endings if not ending or ending.startswith(".")
        )
        if invalid_endings:
            raise ValueError(
                "Every ending in `non_strict_domain_endings` must be non-empty and have no leading "
                f"period, e.g. 'com', got {invalid_endings}"
            )

        if not strict and not domain_endings:
            raise ValueError(
                "`non_strict_domain_endings` must have at least one ending if `strict=False`"
            )

        if strict and domain_endings != frozenset(DEFAULT_NON_STRICT_DOMAIN_ENDINGS):
            warnings.warn(
                "`non_strict_domain_endings` has no effect if `strict=True`. Use `strict=False` to "
                "match domains that do not start with `http://`, `https://`, `ftp://`, or `www.`"
            )

        if strict:
            search_pattern = STRICT_URL
            full_match_pattern = None
        else:
            search_pattern = NON_STRICT_URL_SEARCH
            full_match_pattern = build_non_strict_url_full_match(domain_endings)

        return NamedPattern(
            name=URLS_NAME,
            search_pattern=search_pattern,
            full_match_pattern=full_match_pattern,
            parameters=(
                ("strict", strict),
                ("non_strict_domain_endings", domain_endings),
            ),
        )

    def emoji(
        self,
        split_consecutive: bool = True,
        include_emoji_capable_symbols: bool = False,
    ) -> NamedPattern:
        """
        Matches emojis, e.g. `😂`.

        An emoji that is made of several characters is matched as a whole, e.g. a flag, an emoji
        with a skin tone, or a family.

        Args:
            split_consecutive:
                Whether emojis that directly follow one another are separate matches. If `False`,
                they are matched together, e.g. `😂😂🔥` is a single match
            include_emoji_capable_symbols:
                Whether to also match symbols that can be displayed as emojis, but are displayed as
                text by default, e.g. `❤`, `✔`, and `©`. When these are followed by the invisible
                character U+FE0F, they are displayed as emojis, e.g. `❤️`, and are always matched.
                Unicode has a
                [fixed list](https://www.unicode.org/reports/tr51/#Emoji_Properties) of the
                characters that can be displayed as emojis. Similar symbols may not be on it, e.g.
                `♡`, `✓`, and `★`, and are never matched. Digits, `#`, and `*` are on it, but are
                only matched as part of a keycap, e.g. `1️⃣`

        Returns:
            A `NamedPattern` that matches emojis
        """
        if include_emoji_capable_symbols:
            search_pattern = EMOJI_OR_EMOJI_CAPABLE_SYMBOL
        else:
            search_pattern = EMOJI

        if not split_consecutive:
            search_pattern = f"(?:{search_pattern})+"

        return NamedPattern(
            name=EMOJI_NAME,
            search_pattern=search_pattern,
            parameters=(
                ("split_consecutive", split_consecutive),
                ("include_emoji_capable_symbols", include_emoji_capable_symbols),
            ),
        )

    def numbers(self) -> NamedPattern:
        """
        Matches numbers that are written with digits.

        The following are matched, using the digits of any script:

        - Integers and decimals, e.g. `42`, `3.14`, and `.5`
        - Numbers with grouped digits, e.g. `9,342`, `1.234,56`, `1'000`, and `1,00,000`
        - Percentages, e.g. `5%`
        - Scientific notation, e.g. `1e6`, `1.5×10⁻³`, and `10^6`
        - Fractions written with a single character or a fraction slash (U+2044), e.g. `½` and `2½`

        Signs and currency symbols are not part of a number, e.g. only `5` is matched in `-5` and
        `$5`. Years and numeric IDs are matched, since they look the same as other numbers.

        A number is not matched if it is part of something larger, e.g. `covid-19`, `1990s`, `5k`,
        `10-20`, `1/2`, `10:30`, `2022-01-01`, or `192.168.0.1`. This includes numbers that are
        directly next to letters in languages written without spaces between words, e.g. Chinese.

        If `segment.by_words` is given additional `mixed_medials`, numbers inside the words that
        they join are still matched. For example, if `.` is a mixed medial, `19` is matched in
        `covid.19`.

        If text is normalized with `NFKC` or `NFKD`, numbers should be guarded first, since
        normalizing changes some of them, e.g. `2½` becomes `21⁄2`.

        Returns:
            A `NamedPattern` that matches numbers
        """
        return NamedPattern(
            name=NUMBERS_NAME,
            search_pattern=build_number_search_pattern(),
            full_match_pattern=NUMBER_FULL_MATCH,
        )


patterns = NamedPatterns()
