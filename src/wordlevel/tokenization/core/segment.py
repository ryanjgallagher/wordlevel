from __future__ import annotations

from collections.abc import Callable, Collection

import polars as pl

from wordlevel.tokenization.core.fragments import (
    GUARDED_BY_FIELD,
    TEXT_FIELD,
    merge_in_text_order,
    new_fragment,
)
from wordlevel.tokenization.core.regex import NON_WHITESPACE, VISIBLE, build_word_pattern


def segment_fragments(fragments: pl.Expr, segmenter: Callable[[pl.Expr], pl.Expr]) -> pl.Expr:
    """
    Splits the text of non-guarded fragments into tokens. Guarded text and gaps are unchanged.

    Args:
        fragments:
            The fragments of each document
        segmenter:
            The function that splits text into a list of tokens, with null for each gap

    Returns:
        An expression for each document's fragments, where each token is its own fragment
    """
    fragment = pl.element()
    text = fragment.struct.field(TEXT_FIELD)
    guarded_by = fragment.struct.field(GUARDED_BY_FIELD)

    is_non_guarded = guarded_by.is_null() & text.is_not_null()
    tokens = segmenter(text).list.eval(new_fragment(pl.element(), guarded_by_name=None))

    # Every fragment becomes a list of fragments, which are then flattened into a single list
    return fragments.list.eval(
        pl.when(is_non_guarded)
        .then(tokens)
        .otherwise(pl.concat_list(fragment))
        .explode(empty_as_null=False)
    )


def segment_by_whitespace(text: pl.Expr) -> pl.Expr:
    """
    Splits text into tokens at whitespace.

    Args:
        text:
            The text to split into tokens

    Returns:
        An expression for the list of tokens
    """
    return segment_by_token_pattern(text, pattern=NON_WHITESPACE)


def segment_by_words(
    text: pl.Expr,
    letter_medials: Collection[str],
    digit_medials: Collection[str],
    mixed_medials: Collection[str],
) -> pl.Expr:
    """
    Splits text into words made of letters, digits, or both.

    Letters and digits that are next to each other are part of the same word. A medial is a single
    character that joins the letters or digits on either side of it into one word, e.g. the
    apostrophe in `won't`. All other visible text between words leaves a gap.

    Args:
        text:
            The text to split into tokens
        letter_medials:
            The characters that can join two letters
        digit_medials:
            The characters that can join two digits
        mixed_medials:
            The characters that can join a letter and a digit, in either order

    Returns:
        An expression for the list of tokens, with null for each gap
    """
    pattern = build_word_pattern(
        letter_medials=letter_medials,
        digit_medials=digit_medials,
        mixed_medials=mixed_medials,
    )

    return segment_by_token_pattern(text, pattern=pattern)


def segment_by_token_pattern(text: pl.Expr, pattern: str) -> pl.Expr:
    """
    Splits text into tokens, where each match of a pattern is a token.

    Text between matches leaves a gap if it has any visible characters. Matches with no visible
    characters are dropped.

    Args:
        text:
            The text to split into tokens
        pattern:
            The regex that matches tokens

    Returns:
        An expression for the list of tokens, with null for each gap
    """
    piece = pl.element()
    is_visible = piece.str.contains(VISIBLE)

    matches = text.str.extract_all(pattern)
    between = text.str.split(pattern, literal=False).list.eval(
        pl.when(~is_visible).then(pl.lit(""))
    )

    return merge_in_text_order(between, matches).list.eval(
        piece.filter(piece.is_null() | is_visible)
    )
