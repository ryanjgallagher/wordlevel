import warnings

import pytest

from wordlevel.tokenization.patterns import NamedPattern
from wordlevel.tokenization.state import parse_apply_to_guarded
from wordlevel.tokenization.tokenizer import Tokenizer


HASHTAG = NamedPattern(name="hashtag", search_pattern=r"#\w+")
MENTION = NamedPattern(name="mention", search_pattern=r"@\w+")


class TestParseApplyToGuarded:
    def test_order_and_duplicates_do_not_matter(self):
        parsed = parse_apply_to_guarded([HASHTAG, MENTION])
        parsed_reversed = parse_apply_to_guarded((MENTION, HASHTAG, MENTION))

        assert parsed == parsed_reversed

    def test_empty_collection_applies_to_no_guarded_text(self):
        assert parse_apply_to_guarded([]) is False


class TestValidatePatterns:
    def test_different_patterns_with_the_same_name_in_different_steps(self):
        other_hashtag = NamedPattern(name="hashtag", search_pattern=r"#[A-Z]+")
        tokenizer = Tokenizer().text.guard(HASHTAG).text.guard(other_hashtag)

        with pytest.raises(ValueError, match="'hashtag'"):
            tokenizer._state.validate_patterns()

    def test_warns_if_pattern_is_guarded_after_the_step(self):
        tokenizer = Tokenizer().text.lowercase(apply_to_guarded=[HASHTAG]).text.guard(HASHTAG)

        with pytest.warns(UserWarning, match="'hashtag'"):
            tokenizer._state.validate_patterns()

    def test_warns_if_replaced_pattern_is_not_guarded_first(self):
        tokenizer = Tokenizer().text.replace(HASHTAG, "<tag>").text.guard(HASHTAG)

        with pytest.warns(UserWarning, match="'<tag>'"):
            tokenizer._state.validate_patterns()

    @pytest.mark.parametrize(
        "tokenizer",
        [
            pytest.param(
                Tokenizer().text.guard(HASHTAG).text.replace(HASHTAG, "<tag>"), id="guarded first"
            ),
            pytest.param(Tokenizer().text.replace(HASHTAG, " "), id="replaced with a space"),
        ],
    )
    def test_does_not_warn_if_replacement_cannot_be_split(self, tokenizer):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tokenizer._state.validate_patterns()
