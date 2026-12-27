import polars as pl
import pytest

from wordlevel.tokenization.core.fragments import (
    apply_to_fragments,
    fragments_to_tokens,
    merge_in_text_order,
    string_to_fragment,
)


GAP = {"text": None, "guarded_by": None}


def non_guarded(text):
    return {"text": text, "guarded_by": None}


def guarded(text, name):
    return {"text": text, "guarded_by": name}


def evaluate_document_fragments(func, fragments):
    """Evaluates a function of fragments on a single document's fragments"""
    schema = {"fragments": pl.List(pl.Struct({"text": pl.String, "guarded_by": pl.String}))}
    df = pl.DataFrame({"fragments": [fragments]}, schema=schema)

    return df.select(func(pl.col("fragments"))).item().to_list()


class TestStringToFragment:
    def test_document_is_a_single_non_guarded_fragment(self):
        df = pl.DataFrame({"text": ["a b"]})

        fragments = df.select(string_to_fragment(pl.col("text"))).item().to_list()

        assert fragments == [non_guarded("a b")]

    def test_null_document_is_a_gap(self):
        df = pl.DataFrame({"text": [None]}, schema={"text": pl.String})

        fragments = df.select(string_to_fragment(pl.col("text"))).item().to_list()

        assert fragments == [GAP]


class TestFragmentsToTokens:
    def test_keeps_text_of_non_guarded_and_guarded_fragments(self):
        fragments = [non_guarded("a"), guarded("b", "x")]

        assert evaluate_document_fragments(fragments_to_tokens, fragments) == ["a", "b"]

    def test_drops_gaps(self):
        fragments = [non_guarded("a"), GAP, non_guarded("b")]

        assert evaluate_document_fragments(fragments_to_tokens, fragments) == ["a", "b"]


class TestMergeInTextOrder:
    def test_rows_with_different_numbers_of_matches(self):
        df = pl.DataFrame({"text": ["a1b23", "1a23b", "12", "ab", ""]})
        text = pl.col("text")

        df_merged = df.select(
            merged=merge_in_text_order(
                between=text.str.split(r"\d+", literal=False),
                matches=text.str.extract_all(r"\d+"),
            )
        )

        assert df_merged["merged"].to_list() == [
            ["a", "1", "b", "23", ""],
            ["", "1", "a", "23", "b"],
            ["", "12", ""],
            ["ab"],
            [""],
        ]


class TestApplyToFragments:
    @pytest.mark.parametrize(
        ("apply_to_guarded", "expected"),
        [
            (False, [non_guarded("A"), guarded("b", "x"), guarded("c", "y"), GAP]),
            (True, [non_guarded("A"), guarded("B", "x"), guarded("C", "y"), GAP]),
            (frozenset({"x"}), [non_guarded("A"), guarded("B", "x"), guarded("c", "y"), GAP]),
        ],
    )
    def test_apply_to_guarded(self, apply_to_guarded, expected):
        """
        Non-guarded text is always transformed and gaps never are. Guarded text is only
        transformed if `apply_to_guarded` selects the pattern that guards it.
        """
        fragments = [non_guarded("a"), guarded("b", "x"), guarded("c", "y"), GAP]

        transformed = evaluate_document_fragments(
            lambda fragments: apply_to_fragments(
                fragments,
                transform=lambda text: text.str.to_uppercase(),
                apply_to_guarded=apply_to_guarded,
                non_guarded_leaves_gap=False,
            ),
            fragments,
        )

        assert transformed == expected

    @pytest.mark.parametrize(
        ("non_guarded_leaves_gap", "expected"),
        [
            (False, [non_guarded(""), GAP]),
            (True, [GAP, GAP]),
        ],
    )
    def test_text_with_no_visible_characters(self, non_guarded_leaves_gap, expected):
        """
        The transform removes all of the text from both fragments. Guarded text always leaves a
        gap, and non-guarded text only does if `non_guarded_leaves_gap` is true.
        """
        fragments = [non_guarded("a"), guarded("a", "x")]

        transformed = evaluate_document_fragments(
            lambda fragments: apply_to_fragments(
                fragments,
                transform=lambda text: text.str.replace_all("a", ""),
                apply_to_guarded=True,
                non_guarded_leaves_gap=non_guarded_leaves_gap,
            ),
            fragments,
        )

        assert transformed == expected
