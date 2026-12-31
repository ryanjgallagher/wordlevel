from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass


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
