from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass


@dataclass(frozen=True)
class NamedPattern:
    """
    A named regex for a unit of text with a recognizable shape, such as a URL or a number.

    Patterns use [Rust regex syntax](https://docs.rs/regex/latest/regex/#syntax), which has no
    lookahead, lookbehind or backreferences.

    Two named patterns are equal when all of their attributes are equal.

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
