from __future__ import annotations

import polars as pl

from wordlevel.tokenization.core.fragments import (
    GUARDED_BY_FIELD,
    TEXT_FIELD,
    merge_in_text_order,
    new_fragment,
)
from wordlevel.tokenization.core.regex import VISIBLE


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
