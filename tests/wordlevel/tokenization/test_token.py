import pytest

from wordlevel.tokenization.patterns import NamedPattern
from wordlevel.tokenization.tokenizer import Tokenizer


# These also match punctuation and symbols, so that methods that change them can be tested
HASHTAG = NamedPattern(name="hashtag", search_pattern=r"#[^\s@]+")
MENTION = NamedPattern(name="mention", search_pattern=r"@[^\s#]+")


class TestApplyToGuarded:
    @pytest.mark.parametrize(
        ("method", "kwargs", "text", "expected"),
        # In every row, the text starting with `#` is guarded and not selected, so it never changes
        [
            ("lowercase", {}, "Hi @You #Tag", ["hi", "@you", "#Tag"]),
            (
                "strip",
                {"characters": ["*", "_"]},
                "_**a*b*_ ** @a_b* #a_b*",
                ["a*b", "@a_b", "#a_b*"],
            ),
            ("strip_punctuation", {}, "(don't) -- @you #tag", ["don't", "you", "#tag"]),
            (
                "strip_symbols",
                {},
                "$5 ~a+b=° €™ ❤️ @a|b→ #a|b→",
                ["5", "a+b", "❤️", "@a|b", "#a|b→"],
            ),
            ("replace", {"pattern": "a", "replacement": "b"}, "a @a #a", ["b", "@b", "#a"]),
            # `@` is punctuation, so it is also replaced
            (
                "replace_punctuation",
                {"replacement": "~"},
                "won't (well-known)! “a_b”… ¿c? @d.e/f #d.e/f",
                ["won~t", "~well~known~~", "~a~b~~", "~c~", "~d~e~f", "#d.e/f"],
            ),
            (
                "replace_symbols",
                {"replacement": "-"},
                "$5 €5 a+b=c x<y 20° →z ^ ™ 😂 ❤️ @a|b~c #a|b~c",
                ["-5", "-5", "a-b-c", "x-y", "20-", "-z", "-", "-", "😂", "❤️", "@a-b-c", "#a|b~c"],
            ),
            # Tokens that only contain an excluded token, or that have a different case, are kept
            (
                "exclude",
                {"tokens": ["the", "@the", "#the"]},
                "the The then cat @the #the",
                ["The", "then", "cat", "#the"],
            ),
            # The pattern can match anywhere in a token
            (
                "exclude_by_pattern",
                {"pattern": r"\d"},
                "42 mp3 4th cat @42 #42",
                ["cat", "#42"],
            ),
            # The pattern has to match the whole token
            (
                "exclude_by_pattern",
                {"pattern": r"^[@#]?\d+$"},
                "42 mp3 4th cat @42 #42",
                ["mp3", "4th", "cat", "#42"],
            ),
        ],
    )
    def test_applies_to_ordinary_and_selected_guarded_text(self, method, kwargs, text, expected):
        """
        Hashtags and mentions are guarded, and all other text is not. The method is told to apply
        to guarded mentions, so it changes everything except for hashtags.
        """
        segmented = Tokenizer().text.guard(HASHTAG, MENTION).segment.by_whitespace()
        transformed = getattr(segmented.token, method)(**kwargs, apply_to_guarded=[MENTION])

        assert transformed.preview(text) == [expected]


class TestExclude:
    def test_single_string_is_one_token(self):
        tokenizer = Tokenizer().segment.by_whitespace().token.exclude("the")

        assert tokenizer.preview("the t h e") == [["t", "h", "e"]]

    def test_order_of_tokens_does_not_affect_equality(self):
        segmented = Tokenizer().segment.by_whitespace()

        assert segmented.token.exclude(["a", "the"]) == segmented.token.exclude(["the", "a"])
