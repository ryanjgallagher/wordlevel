import pytest

from wordlevel.patterns.pattern import NamedPattern
from wordlevel.tokenization.tokenizer import Tokenizer


HASHTAG = NamedPattern(name="hashtag", search_pattern=r"#\w+")
MENTION = NamedPattern(name="mention", search_pattern=r"@\w+")


class TestApplyToGuarded:
    @pytest.mark.parametrize(
        ("method", "text", "expected"),
        [
            ("lowercase", "Hi @You #Tag", ["hi", "@you", "#Tag"]),
        ],
    )
    def test_applies_to_ordinary_and_selected_guarded_text(self, method, text, expected):
        """
        Hashtags and mentions are guarded, and all other text is not. The method is told to apply
        to guarded mentions, so it changes everything except for hashtags.
        """
        guarded = Tokenizer().text.guard(HASHTAG, MENTION)
        transformed = getattr(guarded.text, method)(apply_to_guarded=[MENTION])

        assert transformed.segment.by_whitespace().preview(text) == [expected]


class TestGuard:
    def test_guards_every_pattern(self):
        """
        The text has no whitespace, so it is only split where a hashtag or mention is guarded.
        """
        tokenizer = Tokenizer().text.guard(HASHTAG, MENTION).segment.by_whitespace()

        assert tokenizer.preview("hi@you#tag") == [["hi", "@you", "#tag"]]
