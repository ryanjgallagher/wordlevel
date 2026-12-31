"""
Functions for transforming a string of text, whether it is a document or a token, and for finding
the matches of patterns in a document's fragments.
"""

from __future__ import annotations

import polars as pl

from wordlevel.tokenization.core.fragments import (
    GUARDED_BY_FIELD,
    TEXT_FIELD,
    merge_in_text_order,
    new_fragment,
)
from wordlevel.tokenization.core.regex import END_SYMBOLS, START_SYMBOLS, SYMBOL, VISIBLE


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


def guard_named_pattern(fragments: pl.Expr, name: str, search_pattern: str) -> pl.Expr:
    """
    Splits the text of non-guarded fragments around the matches of a pattern, and guards the
    matches. Text that is already guarded and gaps are unchanged.

    Matches with no visible characters are dropped.

    Args:
        fragments:
            The fragments of each document
        name:
            The name of the pattern, which labels the text that it guards
        search_pattern:
            The regex that finds the text to guard

    Returns:
        An expression for each document's fragments, where each match is its own guarded fragment
    """
    fragment = pl.element()
    text = fragment.struct.field(TEXT_FIELD)
    guarded_by = fragment.struct.field(GUARDED_BY_FIELD)

    between = text.str.split(search_pattern, literal=False).list.eval(
        new_fragment(pl.element(), guarded_by_name=None)
    )
    matches = text.str.extract_all(search_pattern).list.eval(
        new_fragment(pl.element(), guarded_by_name=name)
    )

    # Whitespace between matches is kept, since it is still part of the text
    is_non_empty_between = guarded_by.is_null() & (text != "")
    is_visible = text.str.contains(VISIBLE)
    split_text = merge_in_text_order(between, matches).list.eval(
        fragment.filter(is_non_empty_between | is_visible)
    )

    is_non_guarded = guarded_by.is_null() & text.is_not_null()

    # Every fragment becomes a list of fragments, which are then flattened into a single list
    return fragments.list.eval(
        pl.when(is_non_guarded)
        .then(split_text)
        .otherwise(pl.concat_list(fragment))
        .explode(empty_as_null=False)
    )
