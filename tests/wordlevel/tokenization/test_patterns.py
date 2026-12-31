import pytest

from wordlevel.tokenization.patterns import patterns
from wordlevel.tokenization.tokenizer import Tokenizer


class TestUrls:
    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"strict": True}, ["https://A.com", "b.com", "c.de", "d@e.com"]),
            ({"strict": False}, ["https://A.com", "B.com", "c.de", "d@e.com"]),
            (
                {"strict": False, "non_strict_domain_endings": ["de"]},
                ["https://A.com", "b.com", "C.de", "d@e.com"],
            ),
        ],
    )
    def test_options(self, kwargs, expected):
        # Only URLs that are matched keep their uppercase letters
        tokenizer = (
            Tokenizer()
            .text.guard(patterns.urls(**kwargs))
            .text.lowercase(apply_to_guarded=False)
            .segment.by_whitespace()
        )

        assert tokenizer.preview("https://A.com B.com C.de D@E.com") == [expected]

    @pytest.mark.parametrize(
        ("domain_endings", "error"),
        [
            pytest.param("de", TypeError, id="single string"),
            pytest.param([".de"], ValueError, id="leading period"),
            pytest.param([""], ValueError, id="empty ending"),
            pytest.param([], ValueError, id="no endings"),
        ],
    )
    def test_invalid_domain_endings(self, domain_endings, error):
        with pytest.raises(error, match="non_strict_domain_endings"):
            patterns.urls(strict=False, non_strict_domain_endings=domain_endings)

    def test_domain_endings_without_effect(self):
        with pytest.warns(UserWarning, match="has no effect"):
            patterns.urls(strict=True, non_strict_domain_endings=["de"])


class TestEmoji:
    @pytest.mark.parametrize(
        ("split_consecutive", "include_emoji_capable_symbols", "expected"),
        [
            (True, False, ["a", "😂", "😂", "🔥", "🔥"]),
            (False, False, ["a", "😂😂", "🔥", "🔥"]),
            (True, True, ["a", "😂", "😂", "✔", "🔥", "🔥"]),
            (False, True, ["a", "😂😂✔🔥", "🔥"]),
        ],
    )
    def test_options(self, split_consecutive, include_emoji_capable_symbols, expected):
        emoji = patterns.emoji(
            split_consecutive=split_consecutive,
            include_emoji_capable_symbols=include_emoji_capable_symbols,
        )
        # Segmenting by words drops any emojis and symbols that are not guarded
        tokenizer = Tokenizer().text.guard(emoji).segment.by_words()

        assert tokenizer.preview("a😂😂✔🔥 🔥") == [expected]


class TestNumbers:
    def test_agrees_with_words(self):
        """
        A word is found whole when searching for numbers, so a number is never cut out of it.
        """
        text = "covid-19 covid\u201119 192.168.0.1 x86-64 1990s mp3 1/2 9,342"
        tokenizer = Tokenizer().text.guard(patterns.numbers()).segment.by_words()

        assert tokenizer.preview(text) == [text.split(" ")]

    def test_guarded(self):
        # Segmenting by words drops a percent sign and splits an exponent unless they are guarded
        tokenizer = Tokenizer().text.guard(patterns.numbers()).segment.by_words()

        assert tokenizer.preview("up 5% to 1.5e-6") == [["up", "5%", "to", "1.5e-6"]]
