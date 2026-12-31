"""
Functions for transforming a string of text, whether it is a document or a token, and for finding
the matches of patterns in a document's fragments.
"""

from __future__ import annotations

import polars as pl

from wordlevel.tokenization.core.fragments import (
    GUARDED_BY_FIELD,
    TEXT_FIELD,
    apply_to_fragments,
    fragment_is_transformed,
    merge_in_text_order,
    new_fragment,
)
from wordlevel.tokenization.core.regex import END_SYMBOLS, START_SYMBOLS, SYMBOL, VISIBLE


IS_MATCH_FIELD = "is_match"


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


def split_by_pattern(text: pl.Expr, search_pattern: str, full_match_pattern: str | None) -> pl.Expr:
    r"""
    Splits text into the matches of a pattern and the text around them, in text order.

    Text that `search_pattern` finds is only a match if the whole of it also matches
    `full_match_pattern`. If it doesn't, it is joined to the text around it. This second check is
    necessary because Polars uses Rust regexes, which have no lookahead or lookbehind, so a search
    can't check the text around a match. For example, searching for decimals alone would find
    `192.168` in the IP address `192.168.0.1`.

    The text is first split into pieces: the text found by the search, and the text between. The two
    take turns, and there is always a piece of text first, even if it is empty. So the pieces that
    were found by the search are always at odd indices. For example, for the search pattern
    `\d+(?:\.\d+)*` and the full match pattern `\d+\.\d+`:

    | Index                  | 0         | 1             | 2        | 3      | 4       |
    |------------------------|-----------|---------------|----------|--------|---------|
    | Piece                  | `"ping "` | `192.168.0.1` | `" in "` | `3.14` | `" ms"` |
    | Found by the search?   | no        | yes           | no       | yes    | no      |
    | Passes the full match? |           | no            |          | yes    |         |

    The text is then sliced again, using only the pieces that are matches. The pieces cover all of
    the text in order, so each one starts where the lengths of those before it add up to. A slice
    starts at each match and right after each match, and nowhere else. That is what joins
    `192.168.0.1` to the text around it:

    | Index           | 0          | 1  | 2  | 3            | 4                  |
    |-----------------|------------|----|----|--------------|--------------------|
    | Length          | 5          | 11 | 4  | 4            | 3                  |
    | Start           | 0          | 5  | 16 | 20           | 24                 |
    | Starts a slice? | yes, first | no | no | yes, a match | yes, after a match |

    So the slices are `"ping 192.168.0.1 in "`, `3.14`, and `" ms"`.

    Args:
        text:
            The text to split
        search_pattern:
            The regex that finds possible matches
        full_match_pattern:
            The regex that the whole of a possible match must also match. If `None`, everything
            that `search_pattern` finds is a match

    Returns:
        An expression for the list of slices, each with the fields `text` and `is_match`. A slice
        that is not a match is empty if there is no text there
    """
    piece = pl.element()

    pieces = merge_in_text_order(
        between=text.str.split(search_pattern, literal=False),
        matches=text.str.extract_all(search_pattern),
    )
    is_found = pl.int_range(pl.len()) % 2 == 1

    # Every piece is already its own slice
    if full_match_pattern is None:
        return pieces.list.eval(pl.struct(piece.alias(TEXT_FIELD), is_found.alias(IS_MATCH_FIELD)))

    is_match = is_found & piece.str.contains(f"^(?:{full_match_pattern})$")
    starts_slice = is_match | is_match.shift(1, fill_value=True)

    # Lengths and slices both count Unicode code points, so they line up even if a character that a
    # reader sees is made of several, e.g. an emoji
    length = piece.str.len_chars().cast(pl.Int64)
    start = (length.cum_sum() - length).filter(starts_slice)
    end = start.shift(-1, fill_value=length.sum())

    # Joining the pieces gives back the original text, which can't be referred to in `list.eval`
    slices = piece.str.join("").str.slice(start, end - start)

    return pieces.list.eval(
        pl.struct(
            slices.alias(TEXT_FIELD),
            is_match.filter(starts_slice).alias(IS_MATCH_FIELD),
        )
    )


def guard_named_pattern(
    fragments: pl.Expr, name: str, search_pattern: str, full_match_pattern: str | None
) -> pl.Expr:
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
        full_match_pattern:
            The regex that the whole of the text found by `search_pattern` must also match to be
            guarded. If `None`, everything that `search_pattern` finds is guarded

    Returns:
        An expression for each document's fragments, where each match is its own guarded fragment
    """
    fragment = pl.element()
    text = fragment.struct.field(TEXT_FIELD)
    guarded_by = fragment.struct.field(GUARDED_BY_FIELD)

    # Each slice also has a text field, so `text` refers to a slice's text inside `list.eval`
    is_match = pl.element().struct.field(IS_MATCH_FIELD)
    new_fragments = (
        pl.when(is_match)
        .then(new_fragment(text, guarded_by_name=name))
        .otherwise(new_fragment(text, guarded_by_name=None))
    )

    # Whitespace between matches is kept, since it is still part of the text
    is_non_empty_between = ~is_match & (text != "")
    is_visible = text.str.contains(VISIBLE)
    split_text = split_by_pattern(
        text, search_pattern=search_pattern, full_match_pattern=full_match_pattern
    ).list.eval(new_fragments.filter(is_non_empty_between | is_visible))

    is_non_guarded = guarded_by.is_null() & text.is_not_null()

    # Every fragment becomes a list of fragments, which are then flattened into a single list
    return fragments.list.eval(
        pl.when(is_non_guarded)
        .then(split_text)
        .otherwise(pl.concat_list(fragment))
        .explode(empty_as_null=False)
    )


def replace_named_pattern(
    fragments: pl.Expr,
    name: str,
    search_pattern: str,
    full_match_pattern: str | None,
    replacement: str,
    apply_to_guarded: bool | frozenset[str],
) -> pl.Expr:
    """
    Replaces the matches of a named pattern, including any text that the pattern already guards.

    Text that the pattern guards is replaced as a whole, without searching it again. It may have
    changed since it was guarded, so it might not match the pattern anymore.

    Guarded text is still guarded by the same pattern after its matches are replaced. If it is left
    with no visible characters, it becomes a gap.

    Args:
        fragments:
            The fragments of each document
        name:
            The name of the pattern, which labels the text that it guards
        search_pattern:
            The regex that finds the text to replace
        full_match_pattern:
            The regex that the whole of the text found by `search_pattern` must also match to be
            replaced. If `None`, everything that `search_pattern` finds is replaced
        replacement:
            The text to replace each match with, which is inserted exactly as written
        apply_to_guarded:
            Whether to also search all text guarded by other patterns (`True`), none of it
            (`False`), or only the text guarded by the patterns with the given names

    Returns:
        An expression for each document's fragments with the matches replaced
    """

    def replace_matches(text: pl.Expr) -> pl.Expr:
        slices = split_by_pattern(
            text, search_pattern=search_pattern, full_match_pattern=full_match_pattern
        )

        # Inside `slices.list.eval`, each element is a slice of the text, rather than a fragment
        slice_text = pl.element().struct.field(TEXT_FIELD)
        slice_is_match = pl.element().struct.field(IS_MATCH_FIELD)
        replaced_slices = slices.list.eval(
            pl.when(slice_is_match).then(pl.lit(replacement)).otherwise(slice_text)
        )

        # Here, each element is a fragment
        guarded_by = pl.element().struct.field(GUARDED_BY_FIELD)

        return (
            pl.when(guarded_by == name)
            .then(pl.lit(replacement))
            .otherwise(replaced_slices.list.join(""))
        )

    # The text that the pattern guards is always replaced, so it is always selected
    if not isinstance(apply_to_guarded, bool):
        selected_names = apply_to_guarded.union({name})
    elif apply_to_guarded:
        selected_names = True
    else:
        selected_names = frozenset({name})

    return apply_to_fragments(
        fragments,
        transform=replace_matches,
        apply_to_guarded=selected_names,
        non_guarded_leaves_gap=False,
    )


def exclude_pattern(
    fragments: pl.Expr,
    name: str | None,
    search_pattern: str,
    full_match_pattern: str | None,
    apply_to_guarded: bool | frozenset[str],
) -> pl.Expr:
    """
    Removes the matches of a pattern, leaving a gap in place of each one. The text on either side
    of a match is split into separate fragments, which are still guarded if the text was.

    If the pattern is named, any text that it already guards is removed as a whole, without
    searching it again. It may have changed since it was guarded, so it might not match the pattern
    anymore.

    Args:
        fragments:
            The fragments of each document
        name:
            The name of the pattern, which labels the text that it guards. If `None`, the pattern
            does not guard any text
        search_pattern:
            The regex that finds the text to remove
        full_match_pattern:
            The regex that the whole of the text found by `search_pattern` must also match to be
            removed. If `None`, everything that `search_pattern` finds is removed
        apply_to_guarded:
            Whether to also search all text guarded by other patterns (`True`), none of it
            (`False`), or only the text guarded by the patterns with the given names

    Returns:
        An expression for each document's fragments, with a gap in place of each match
    """
    # Each element is a fragment
    text = pl.element().struct.field(TEXT_FIELD)
    guarded_by = pl.element().struct.field(GUARDED_BY_FIELD)

    if name is None:
        is_guarded_by_pattern = pl.lit(False)
    else:
        is_guarded_by_pattern = guarded_by == name

    # Every fragment becomes a list of slices, with a single slice if it is not searched
    match_slice = pl.struct(text.alias(TEXT_FIELD), pl.lit(True).alias(IS_MATCH_FIELD))
    unsearched_slice = pl.struct(text.alias(TEXT_FIELD), pl.lit(False).alias(IS_MATCH_FIELD))
    searched_slices = split_by_pattern(
        text, search_pattern=search_pattern, full_match_pattern=full_match_pattern
    )
    slices = (
        pl.when(is_guarded_by_pattern)
        .then(pl.concat_list(match_slice))
        .when(fragment_is_transformed(text, guarded_by, apply_to_guarded))
        .then(searched_slices)
        .otherwise(pl.concat_list(unsearched_slice))
    )

    # The slices are flattened into a single list, and each one keeps the label of its fragment
    flat_slices = slices.explode(empty_as_null=False)
    slice_text = flat_slices.struct.field(TEXT_FIELD)
    slice_is_match = flat_slices.struct.field(IS_MATCH_FIELD)
    slice_guarded_by = guarded_by.repeat_by(slices.list.len()).explode(empty_as_null=False)

    # A match becomes a gap, where both fields are null
    new_fragments = pl.struct(
        pl.when(~slice_is_match).then(slice_text).alias(TEXT_FIELD),
        pl.when(~slice_is_match).then(slice_guarded_by).alias(GUARDED_BY_FIELD),
    )

    # Whitespace is kept if it is not guarded, since it is still part of the text
    is_gap = slice_is_match | slice_text.is_null()
    is_visible = slice_text.str.contains(VISIBLE)
    is_non_empty_text = slice_guarded_by.is_null() & (slice_text != "")

    return fragments.list.eval(new_fragments.filter(is_gap | is_visible | is_non_empty_text))
