"""
Functions for transforming a string of text, whether it is a document or a token.
"""

from __future__ import annotations

import polars as pl

from wordlevel.tokenization.core.fragments import merge_in_text_order
from wordlevel.tokenization.core.regex import END_SYMBOLS, START_SYMBOLS, SYMBOL


def replace_pattern(text: pl.Expr, pattern: str, replacement: str, literal: bool) -> pl.Expr:
    """
    Replaces every match of a pattern.

    Patterns use [Rust regex syntax](https://docs.rs/regex/latest/regex/#syntax), which has no
    lookahead, lookbehind or backreferences.

    Args:
        text:
            The text to replace matches in
        pattern:
            The regex to replace the matches of, or the exact text to replace if `literal=True`
        replacement:
            The text to replace each match with. If `literal=False`, `$1` refers to the first group
            of the pattern, `$0` refers to the whole match, and `$$` is a dollar sign
        literal:
            Whether to treat the pattern and the replacement as exact text, rather than as a regex
            and a replacement that can refer to its groups

    Returns:
        An expression for the text with its matches replaced
    """
    if literal:
        return text.str.replace_all(pattern, replacement, literal=True)

    # Older versions of Polars ignore references such as `$0` if a pattern has no punctuation, so
    # an empty group is added, which does not change what the pattern matches
    return text.str.replace_all(f"(?:){pattern}", replacement)


def replace_symbols(text: pl.Expr, replacement: str) -> pl.Expr:
    """
    Replaces each symbol, other than those that are displayed as emojis.

    Args:
        text:
            The text to replace symbols in
        replacement:
            The text to replace each symbol with

    Returns:
        An expression for the text with its symbols replaced
    """
    match = pl.element()

    # Replacing a match with `$1` keeps it if it is an emoji, and leaves it empty if it is a symbol
    is_symbol = match.str.replace(SYMBOL, "${1}") == ""

    between = text.str.split(SYMBOL, literal=False)
    matches = text.str.extract_all(SYMBOL).list.eval(
        pl.when(is_symbol).then(pl.lit(replacement)).otherwise(match)
    )

    return merge_in_text_order(between, matches).list.join("")


def strip_symbols(text: pl.Expr) -> pl.Expr:
    """
    Removes symbols from the start and end of text, other than those that are displayed as emojis.

    Args:
        text:
            The text to strip symbols from

    Returns:
        An expression for the text without symbols at its start and end
    """
    # `$1` is the character next to the symbols, which is not one of them
    return text.str.replace(START_SYMBOLS, "${1}").str.replace(END_SYMBOLS, "${1}")


def escape_replacement(replacement: str) -> str:
    """
    Escapes a replacement so that it is inserted exactly as written when replacing matches of a
    regex.

    Args:
        replacement:
            The text to replace matches with

    Returns:
        The replacement with its dollar signs escaped, so that they do not refer to groups
    """
    return replacement.replace("$", "$$")
