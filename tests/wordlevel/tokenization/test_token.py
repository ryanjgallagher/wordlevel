import pytest

from wordlevel.patterns.pattern import NamedPattern
from wordlevel.tokenization.tokenizer import Tokenizer


HASHTAG = NamedPattern(name="hashtag", search_pattern=r"#\w+")
MENTION = NamedPattern(name="mention", search_pattern=r"@\w+")


class TestApplyToGuarded:
    @pytest.mark.parametrize(
        ("method", "text", "expected"),
        [
            ("strip_punctuation", "(don't) -- @you #tag", ["don't", "you", "#tag"]),
        ],
    )
    def test_applies_to_ordinary_and_selected_guarded_text(self, method, text, expected):
        """
        Hashtags and mentions are guarded, and all other text is not. The method is told to apply
        to guarded mentions, so it changes everything except for hashtags.
        """
        segmented = Tokenizer().text.guard(HASHTAG, MENTION).segment.by_whitespace()
        transformed = getattr(segmented.token, method)(apply_to_guarded=[MENTION])

        assert transformed.preview(text) == [expected]
