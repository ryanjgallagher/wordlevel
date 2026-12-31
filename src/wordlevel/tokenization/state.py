from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, TypeAlias

import polars as pl

from wordlevel.tokenization.core.fragments import fragments_to_tokens, string_to_fragment
from wordlevel.tokenization.core.regex import VISIBLE
from wordlevel.tokenization.patterns import CONTAINED_PATTERNS, NamedPattern


ApplyToGuarded: TypeAlias = bool | Iterable[NamedPattern]
"""
Which guarded text a tokenization step applies to.

This is either all guarded text (`True`), none of it (`False`), or only the text guarded by the
given named patterns.
"""


def parse_apply_to_guarded(apply_to_guarded: ApplyToGuarded) -> bool | frozenset[NamedPattern]:
    """
    Checks an `apply_to_guarded` argument and converts it to a standard form, so that equivalent
    arguments are equal.

    Args:
        apply_to_guarded:
            Which guarded text a step applies to

    Returns:
        The argument as a boolean, or as a frozen set of patterns. An empty collection applies to
        no guarded text, so it is converted to `False`

    Raises:
        TypeError: If the argument is not a boolean or a collection of named patterns.
    """
    if isinstance(apply_to_guarded, bool):
        return apply_to_guarded

    patterns = frozenset(apply_to_guarded) if isinstance(apply_to_guarded, Iterable) else None

    if patterns is None or not all(isinstance(pattern, NamedPattern) for pattern in patterns):
        raise TypeError(
            "`apply_to_guarded` must be `True`, `False`, or a collection of `NamedPattern` "
            f"objects, e.g. a list, got {apply_to_guarded!r}"
        )

    return patterns or False


def get_guarded_names(
    apply_to_guarded: bool | frozenset[NamedPattern],
) -> bool | frozenset[str]:
    """
    Replaces the named patterns in a parsed `apply_to_guarded` argument with their names.

    Args:
        apply_to_guarded:
            Which guarded text a step applies to, as returned by `parse_apply_to_guarded`

    Returns:
        The argument unchanged if it is a boolean, or the names of its patterns
    """
    if isinstance(apply_to_guarded, bool):
        return apply_to_guarded

    return frozenset(pattern.name for pattern in apply_to_guarded)


@dataclass(frozen=True)
class TokenizationStep:
    """
    A single declared step for tokenization.

    Two steps are equal when their names and parameters are equal.

    Attributes:
        name:
            The qualified name of the method that declares the step, e.g. `"text.lowercase"`
        parameters:
            The arguments the method was called with
        expr:
            The function that applies the step to an expression of fragments
    """

    name: str
    parameters: dict[str, Any]
    expr: Callable[[pl.Expr], pl.Expr] = field(compare=False)

    def __post_init__(self) -> None:
        # Copy the parameters so a caller mutating the mapping they passed does not affect the step
        object.__setattr__(self, "parameters", dict(self.parameters))


@dataclass(frozen=True)
class TokenizerState:
    """
    The state of a `Tokenizer`, indicating the declared steps that transform text, segment it into
    tokens, and transform those tokens.

    Attributes:
        text_steps:
            The declared steps for transforming text before it is segmented, in the order that they
            were declared
        first_segment_step:
            The first segmentation step that converts text into tokens, or `None` if one has not
            been declared yet
        token_steps:
            The declared steps for transforming tokens after text is segmented, including any
            further segmentation steps, in the order that they were declared
    """

    text_steps: tuple[TokenizationStep, ...] = ()
    first_segment_step: TokenizationStep | None = None
    token_steps: tuple[TokenizationStep, ...] = ()

    def resolve(self) -> Callable[[pl.Expr], pl.Expr]:
        """
        Composes the tokenizer's steps into a single function.

        Text steps always run first, then the first segmentation step, and then token steps,
        regardless of the order in which the different kinds of steps were declared.

        Returns:
            A function wrapping an expression that transforms a string, representing a document,
            into a list of tokens

        Raises:
            ValueError: If no segmentation step has been declared.
            ValueError: If two different patterns have the same name.
        """
        if self.first_segment_step is None:
            raise ValueError(
                "Cannot tokenize text without a segmentation step. Choose how to split text into "
                "tokens with one of the `segment` methods"
            )

        self.validate_patterns()

        steps = (*self.text_steps, self.first_segment_step, *self.token_steps)

        def tokenize(text: pl.Expr) -> pl.Expr:
            fragments = string_to_fragment(text)
            for step in steps:
                fragments = step.expr(fragments)

            return fragments_to_tokens(fragments)

        return tokenize

    def validate_patterns(self) -> None:
        """
        Checks that the named patterns used across the tokenizer's steps are consistent.

        Warns if a step's `apply_to_guarded` lists a pattern that is not guarded before the step
        runs, since listing it has no effect. Also warns if a named pattern is replaced with visible
        text without being guarded first, since segmentation can split the replacement. Finally,
        warns if a pattern is used before another one that can contain it, e.g. numbers before URLs,
        since it can cause the text that the larger pattern would match to become malformed.

        Raises:
            ValueError: If two different patterns have the same name.
        """
        # All of these build up across steps
        seen_patterns: dict[str, NamedPattern] = {}
        searched_names: frozenset[str] = frozenset()
        guarded_patterns: frozenset[NamedPattern] = frozenset()

        for step in (*self.text_steps, *self.token_steps):
            is_guard = step.name == "text.guard"

            # `apply_to_guarded` is a boolean if the step does not list any specific patterns
            listed_patterns = step.parameters.get("apply_to_guarded")
            if not isinstance(listed_patterns, frozenset):
                listed_patterns = frozenset()

            # The pattern is a string if it is not a named pattern
            target_pattern = step.parameters.get("pattern")

            # The patterns that the step searches the text for, in order
            if is_guard:
                searched_patterns = step.parameters["patterns"]
            elif isinstance(target_pattern, NamedPattern):
                searched_patterns = (target_pattern,)
            else:
                searched_patterns = ()

            step_patterns = listed_patterns.union(searched_patterns)

            # Guarded text is only labeled with a pattern's name, so names have to be unique
            for pattern in step_patterns:
                if pattern.name in seen_patterns and seen_patterns[pattern.name] != pattern:
                    raise ValueError(
                        f"Two different patterns are named {pattern.name!r}. Patterns used in the "
                        "same tokenizer must have different names"
                    )

                seen_patterns[pattern.name] = pattern

            for pattern in searched_patterns:
                # If the pattern was already searched for, then its matches were found back then
                if pattern.name in searched_names:
                    continue

                contained_names = CONTAINED_PATTERNS.get(pattern.name, frozenset())
                earlier_names = sorted(contained_names & searched_names)
                if earlier_names:
                    warnings.warn(
                        f"The pattern {pattern.name!r} is used after patterns that can match a "
                        f"part of it: {earlier_names}. They can cause the text that "
                        f"{pattern.name!r} would match to become malformed. Consider using "
                        f"{pattern.name!r} before them"
                    )

                searched_names = searched_names.union({pattern.name})

            if is_guard:
                guarded_patterns = guarded_patterns.union(step_patterns)
                continue

            unguarded_names = {pattern.name for pattern in listed_patterns - guarded_patterns}
            if unguarded_names:
                warnings.warn(
                    f"`{step.name}` lists patterns in `apply_to_guarded` that are not guarded "
                    f"before it runs, so listing them has no effect: {unguarded_names}. Guard "
                    "them first with `.text.guard`"
                )

            if (
                step.name == "text.replace"
                and isinstance(target_pattern, NamedPattern)
                and target_pattern not in guarded_patterns
            ):
                replacement = step.parameters["replacement"]

                # A replacement such as a space has nothing in it for segmentation to change
                if pl.select(pl.lit(replacement).str.contains(VISIBLE)).item():
                    warnings.warn(
                        f"`text.replace` replaces the pattern {target_pattern.name!r} with "
                        f"{replacement!r}, but the pattern is not guarded before it runs, so "
                        "segmentation can split the replacement or remove its punctuation. Guard "
                        "the pattern first with `.text.guard`"
                    )
