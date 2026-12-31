"""
Functions for representing a document as fragments, and for transforming those fragments.

A document is a list of fragments, each with the fields `text` and `guarded_by`. There are three
kinds of fragments:

- Non-guarded text, where only `guarded_by` is null
- Guarded text, where `guarded_by` is the name of the pattern that guards it
- A gap, where both `text` and `guarded_by` are null. It marks where text was removed
"""

from __future__ import annotations

from collections.abc import Callable

import polars as pl

from wordlevel.tokenization.core.regex import VISIBLE


TEXT_FIELD = "text"
GUARDED_BY_FIELD = "guarded_by"


def new_fragment(text: pl.Expr, guarded_by_name: str | None) -> pl.Expr:
    """
    Constructs a fragment of a document.

    Args:
        text:
            The text of the fragment
        guarded_by_name:
            The name of the pattern that guards the text, or `None` if it is not guarded

    Returns:
        An expression for the fragment
    """
    return pl.struct(
        text.alias(TEXT_FIELD),
        pl.lit(guarded_by_name, dtype=pl.String).alias(GUARDED_BY_FIELD),
    )


def string_to_fragment(text: pl.Expr) -> pl.Expr:
    """
    Converts each document to a list with a single fragment of non-guarded text. A null document
    becomes a single gap.

    Args:
        text:
            The text of each document

    Returns:
        An expression for each document's fragments
    """
    return pl.concat_list(new_fragment(text, guarded_by_name=None))


def fragments_to_tokens(fragments: pl.Expr) -> pl.Expr:
    """
    Converts each document's fragments to its tokens, dropping any gaps.

    Args:
        fragments:
            The fragments of each document

    Returns:
        An expression for each document's list of tokens
    """
    return fragments.list.eval(pl.element().struct.field(TEXT_FIELD).drop_nulls())


def apply_to_fragments(
    fragments: pl.Expr,
    transform: Callable[[pl.Expr], pl.Expr],
    apply_to_guarded: bool | frozenset[str],
    non_guarded_leaves_gap: bool,
) -> pl.Expr:
    """
    Transforms the text of non-guarded fragments and of the selected guarded fragments.

    Args:
        fragments:
            The fragments of each document
        transform:
            The function that transforms the text
        apply_to_guarded:
            Whether to also transform all guarded text (`True`), none of it (`False`), or only the
            text guarded by the patterns with the given names
        non_guarded_leaves_gap:
            Whether non-guarded text leaves a gap if it is transformed to have no visible
            characters. Guarded text always does

    Returns:
        An expression for each document's transformed fragments
    """
    fragment = pl.element()
    text = fragment.struct.field(TEXT_FIELD)
    guarded_by = fragment.struct.field(GUARDED_BY_FIELD)

    transformed_text = transform(text)
    is_transformed = fragment_is_transformed(text, guarded_by, apply_to_guarded)
    is_gap = _fragment_is_gap(transformed_text, guarded_by, non_guarded_leaves_gap)

    transformed_fragment = fragment.struct.with_fields(
        pl.when(~is_gap).then(transformed_text).alias(TEXT_FIELD),
        pl.when(~is_gap).then(guarded_by).alias(GUARDED_BY_FIELD),
    )

    return fragments.list.eval(
        pl.when(is_transformed).then(transformed_fragment).otherwise(fragment)
    )


def merge_in_text_order(between: pl.Expr, matches: pl.Expr) -> pl.Expr:
    r"""
    Merges the matches of a pattern with the pieces of text between them, in the order that they
    appear in the text.

    The two lists come from splitting text on a pattern and extracting the pattern's matches. In
    the text, the pieces between matches and the matches themselves take turns, and a piece always
    comes both first and last. So `between` always has one more element than `matches`. A piece is
    empty if there is no text there. For example, for the pattern `\d+`:

    | Text    | `between`    | `matches` | Merged              |
    |---------|--------------|-----------|---------------------|
    | `a1b23` | `[a, b, ""]` | `[1, 23]` | `[a, 1, b, 23, ""]` |
    | `1a23b` | `["", a, b]` | `[1, 23]` | `["", 1, a, 23, b]` |

    The lists are merged by concatenating them, and then gathering the elements in text order. With
    $n$ matches, piece $k$ is at position $k$ of the concatenated list, and match $k$ is at
    position $n + 1 + k$, after all of the pieces. In the merged list, piece $k$ belongs at $2k$
    and match $k$ belongs at $2k + 1$. So the element for index $i$ of the merged list is at
    position `i // 2` if $i$ is even, and at position `i // 2 + n + 1` if $i$ is odd.

    For `a1b23`, where $n = 2$, the concatenated list is `[a, b, "", 1, 23]`:

    | Merged index | Position  | Element |
    |--------------|-----------|---------|
    | 0            | 0         | `a`     |
    | 1            | 0 + 3 = 3 | `1`     |
    | 2            | 1         | `b`     |
    | 3            | 1 + 3 = 4 | `23`    |
    | 4            | 2         | `""`    |

    Args:
        between:
            The pieces of text between the matches
        matches:
            The matches of the pattern

    Returns:
        An expression for the merged list
    """
    # Cast from an unsigned integer so that the positions can be used in arithmetic
    n_matches = matches.list.len().cast(pl.Int64)
    merged_index = pl.int_ranges(0, 2 * n_matches + 1)

    is_match = merged_index.list.eval(pl.element() % 2)
    position = merged_index.list.eval(pl.element() // 2) + is_match * (n_matches + 1)

    return pl.concat_list(between, matches).list.gather(position)


def fragment_is_transformed(
    text: pl.Expr, guarded_by: pl.Expr, apply_to_guarded: bool | frozenset[str]
) -> pl.Expr:
    """
    Determines whether a transform applies to a fragment. It always applies to non-guarded text,
    and never applies to gaps.

    Args:
        text:
            The text of the fragment
        guarded_by:
            The name of the pattern that guards the fragment, or null if it is not guarded
        apply_to_guarded:
            Whether the transform also applies to all guarded text (`True`), none of it (`False`),
            or only the text guarded by the patterns with the given names

    Returns:
        A boolean expression for whether the transform applies
    """
    is_non_guarded = guarded_by.is_null() & text.is_not_null()

    if apply_to_guarded is True:
        return text.is_not_null()
    if apply_to_guarded is False:
        return is_non_guarded

    return is_non_guarded | guarded_by.is_in(list(apply_to_guarded))


def _fragment_is_gap(
    transformed_text: pl.Expr, guarded_by: pl.Expr, non_guarded_leaves_gap: bool
) -> pl.Expr:
    """
    Determines whether transforming a fragment leaves a gap, because its text no longer has any
    visible characters.

    Non-guarded text should not leave a gap before text is segmented, since the whitespace between
    two pieces of guarded text is non-guarded text.
    """
    leaves_gap = guarded_by.is_not_null() | non_guarded_leaves_gap
    is_invisible = ~transformed_text.str.contains(VISIBLE)

    return leaves_gap & is_invisible
