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
            ("replace", {"pattern": "a", "replacement": "b"}, "a @a #a", ["b", "@b", "#a"]),
            ("exclude", {"pattern": "a"}, "xay @xay #xay", ["x", "y", "@x", "y", "#xay"]),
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
            # The text has an `é` stored as one character, an `é` stored as two, and ligatures
            (
                "normalize",
                {"normalization_form": "NFC"},
                "\u00e9 e\u0301 ﬁ @ﬁ #ﬁ",
                ["\u00e9", "\u00e9", "ﬁ", "@ﬁ", "#ﬁ"],
            ),
            (
                "normalize",
                {"normalization_form": "NFD"},
                "\u00e9 e\u0301 ﬁ @ﬁ #ﬁ",
                ["e\u0301", "e\u0301", "ﬁ", "@ﬁ", "#ﬁ"],
            ),
            (
                "normalize",
                {"normalization_form": "NFKC"},
                "\u00e9 e\u0301 ﬁ @ﬁ #ﬁ",
                ["\u00e9", "\u00e9", "fi", "@fi", "#ﬁ"],
            ),
            (
                "normalize",
                {"normalization_form": "NFKD"},
                "\u00e9 e\u0301 ﬁ @ﬁ #ﬁ",
                ["e\u0301", "e\u0301", "fi", "@fi", "#ﬁ"],
            ),
            ("normalize_quotes", {}, "a’ @a’ #a’", ["a'", "@a'", "#a’"]),
            # An en dash, em dash, minus sign and underscore are not hyphens, so they don't change
            (
                "normalize_hyphens",
                {},
                "a\u2010b a\u2011b \u2013 \u2014 \u2212 _ @a\u2010b #a\u2010b",
                ["a-b", "a-b", "\u2013", "\u2014", "\u2212", "_", "@a-b", "#a\u2010b"],
            ),
            ("remove_invisible", {}, "a\u00adb @a\u00adb #a\u00adb", ["ab", "@ab", "#a\u00adb"]),
        ],
    )
    def test_applies_to_ordinary_and_selected_guarded_text(self, method, kwargs, text, expected):
        """
        Hashtags and mentions are guarded, and all other text is not. The method is told to apply
        to guarded mentions, so it changes everything except for hashtags.
        """
        guarded = Tokenizer().text.guard(HASHTAG, MENTION)
        transformed = getattr(guarded.text, method)(**kwargs, apply_to_guarded=[MENTION])

        assert transformed.segment.by_whitespace().preview(text) == [expected]


class TestReplace:
    def test_replacement_for_guarded_pattern_is_guarded(self):
        """
        Splitting text into words removes punctuation, so `<tag>` is only kept if it is guarded.
        """
        tokenizer = (
            Tokenizer()
            .text.guard(HASHTAG, MENTION)
            .text.replace(HASHTAG, "<tag>")
            .segment.by_words()
        )

        assert tokenizer.preview("Hi, @you! #NLProc") == [["Hi", "@you!", "<tag>"]]


class TestExclude:
    def test_literal_pattern_is_not_a_regex(self):
        tokenizer = Tokenizer().text.exclude(".", literal=True).segment.by_whitespace()

        assert tokenizer.preview("a.b c") == [["a", "b", "c"]]

    @pytest.mark.parametrize(
        "tokenizer",
        [
            pytest.param(Tokenizer(), id="not guarded"),
            pytest.param(Tokenizer().text.guard(HASHTAG), id="guarded"),
        ],
    )
    def test_named_pattern(self, tokenizer):
        excluded = tokenizer.text.exclude(HASHTAG).segment.by_whitespace()

        assert excluded.preview("hi #tag you") == [["hi", "you"]]


class TestGuard:
    def test_guards_every_pattern(self):
        """
        The text has no whitespace, so it is only split where a hashtag or mention is guarded.
        """
        tokenizer = Tokenizer().text.guard(HASHTAG, MENTION).segment.by_whitespace()

        assert tokenizer.preview("hi@you#tag") == [["hi", "@you", "#tag"]]

    def test_earlier_patterns_win(self):
        url = NamedPattern(name="url", search_pattern=r"https://\S+")
        text = "https://example.com#about"

        url_first = Tokenizer().text.guard(url, HASHTAG).segment.by_whitespace()
        hashtag_first = Tokenizer().text.guard(HASHTAG, url).segment.by_whitespace()

        assert url_first.preview(text) == [["https://example.com#about"]]
        assert hashtag_first.preview(text) == [["https://example.com", "#about"]]

    @pytest.mark.parametrize(
        ("search_pattern", "full_match_pattern", "text", "expected"),
        [
            pytest.param(
                r"[A-Z]+-[A-Z0-9]+",
                r"^[A-Z]+-[0-9]+$",
                "ABC-123 ABC-NEW OTHER",
                ["ABC-123", "abc-new", "other"],
                id="full match with anchors",
            ),
            pytest.param(
                r"[A-Za-z]+",
                r"[A-Z]{2,}",
                "NASA McDONALD The",
                ["NASA", "mcdonald", "the"],
                id="full match without anchors",
            ),
        ],
    )
    def test_text_that_fails_the_full_match_is_not_guarded(
        self, search_pattern, full_match_pattern, text, expected
    ):
        """
        Guarded text keeps its case, and all other text is lowercased.
        """
        pattern = NamedPattern(
            name="pattern", search_pattern=search_pattern, full_match_pattern=full_match_pattern
        )
        tokenizer = Tokenizer().text.guard(pattern).text.lowercase().segment.by_whitespace()

        assert tokenizer.preview(text) == [expected]
