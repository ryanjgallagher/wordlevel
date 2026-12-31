import polars as pl
import pytest
from polars.exceptions import ComputeError

from wordlevel.tokenization.core.fragments import TEXT_FIELD
from wordlevel.tokenization.core.regex import (
    DOUBLE_QUOTE,
    EMOJI,
    EMOJI_OR_EMOJI_CAPABLE_SYMBOL,
    INVISIBLE,
    NON_STRICT_URL_SEARCH,
    NUMBER_FULL_MATCH,
    SINGLE_QUOTE,
    STRICT_URL,
    VISIBLE,
    build_non_strict_url_full_match,
    build_number_search_pattern,
)
from wordlevel.tokenization.core.text import IS_MATCH_FIELD, split_by_pattern


def contains(text, pattern):
    return pl.select(pl.lit(text).str.contains(pattern)).item()


def find_matches(text, search_pattern, full_match_pattern):
    slices = pl.select(
        split_by_pattern(
            pl.lit(text), search_pattern=search_pattern, full_match_pattern=full_match_pattern
        )
    ).item()

    return [piece[TEXT_FIELD] for piece in slices if piece[IS_MATCH_FIELD]]


def replace_all(text, pattern, replacement):
    return pl.select(pl.lit(text).str.replace_all(pattern, replacement)).item()


def test_unicode_version():
    """
    Polars' regexes use Unicode 16. If this fails, then Polars has updated its Unicode version, so
    characters may match differently in the tokenizer's regexes and in its named patterns.
    """
    assert contains("a", r"\p{Age=16.0}")

    with pytest.raises(ComputeError):
        contains("a", r"\p{Age=17.0}")


class TestVisible:
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("\u00a0", id="no-break space"),
            pytest.param("\u200b", id="zero-width space"),
            pytest.param("\u200d", id="zero-width joiner"),
            pytest.param("\u00ad", id="soft hyphen"),
            pytest.param("\ufeff", id="byte order mark"),
            pytest.param("\U000e0041", id="tag character"),
            pytest.param("\u3164", id="Hangul filler"),
            pytest.param("\x00", id="null character"),
            pytest.param("\u0301", id="combining accent"),
            pytest.param("\ufe0f\u20e3", id="keycap emoji without its digit"),
        ],
    )
    def test_invisible(self, text):
        assert not contains(text, VISIBLE)

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("\U0001f3fb", id="emoji skin tone"),
            pytest.param("\U0001f1fa", id="regional indicator"),
            pytest.param("\u0600", id="Arabic number sign"),
            pytest.param("\ue000", id="private use character"),
        ],
    )
    def test_visible(self, text):
        assert contains(text, VISIBLE)


@pytest.mark.parametrize("pattern", [EMOJI, EMOJI_OR_EMOJI_CAPABLE_SYMBOL])
class TestEmoji:
    """
    Emojis that should match, or text that should not match, whether or not symbols that can be
    displayed as emojis are included.
    """

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("a😂b😂🔥", ["😂", "😂", "🔥"], id="next to letters and emojis"),
            pytest.param("👍🏽👍🏿", ["👍🏽", "👍🏿"], id="skin tones"),
            pytest.param("\u261d\U0001f3fd", ["\u261d\U0001f3fd"], id="symbol with a skin tone"),
            pytest.param("🇺🇸🇬🇧", ["🇺🇸", "🇬🇧"], id="flags"),
            pytest.param("🇺🇸🇬", ["🇺🇸", "🇬"], id="half of a flag"),
            pytest.param("1\ufe0f\u20e3#\u20e3", ["1\ufe0f\u20e3", "#\u20e3"], id="keycaps"),
            pytest.param("\u2764\ufe0f", ["\u2764\ufe0f"], id="symbol displayed as an emoji"),
            pytest.param("\u231a\ufe0e", ["\u231a\ufe0e"], id="emoji displayed as text"),
            pytest.param(
                "\U0001f469\u200d\u2695\ufe0f\U0001f469\u200d\u2695",
                ["\U0001f469\u200d\u2695\ufe0f", "\U0001f469\u200d\u2695"],
                id="joined emojis",
            ),
            pytest.param("😂\u200d", ["😂"], id="joiner with nothing after it"),
        ],
    )
    def test_matches(self, text, expected, pattern):
        assert find_matches(text, pattern, full_match_pattern=None) == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("5 # * 1990 #tag", id="characters used in keycaps"),
            pytest.param("♡ ☻ ✓ ✗ ★ ☆ ♪ → ° ─ █", id="symbols that look like emojis"),
            pytest.param("$ € + = < > ^ | ~ `", id="currency and math symbols"),
            pytest.param(":) <3 xD ^_^", id="emoticons"),
            pytest.param("① ½ ²", id="number symbols"),
            pytest.param("é 漢字 नमस्ते", id="letters and marks"),
            pytest.param("a\u200db \ufe0f \ufe0e \u200d", id="invisible characters"),
        ],
    )
    def test_no_matches(self, text, pattern):
        assert find_matches(text, pattern, full_match_pattern=None) == []


class TestEmojiCapableSymbols:
    # The second heart is followed by the character that displays it as text
    TEXT = "\u2764 \u2764\ufe0e ✔ ☺ © ™ ▶"

    def test_not_emoji(self):
        assert find_matches(self.TEXT, EMOJI, full_match_pattern=None) == []

    def test_included(self):
        matches = find_matches(self.TEXT, EMOJI_OR_EMOJI_CAPABLE_SYMBOL, full_match_pattern=None)

        assert matches == self.TEXT.split(" ")


class TestNumbers:
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("0 007 42 3.14 0,5 .5", id="integers and decimals"),
            pytest.param("9,342 9,342.5 1.234,56 1,00,000", id="grouped with commas or periods"),
            pytest.param("1'000 1\u2019000.5", id="grouped with apostrophes"),
            pytest.param("٣\u066b١٤ ١\u066c٢٣٤\u066b٥ ५० １２３", id="other scripts"),
            pytest.param("5% 5.5% ٥٠٪ 5‰ 5％", id="percentages"),
            pytest.param("1e6 1.5E-3 1e+6 1e\u22126", id="exponents with e"),
            pytest.param("10^6 10^-6 10⁶ 10⁻³", id="powers of ten"),
            pytest.param("1.5×10⁻³ 3\u00b710⁸ 3\u22c510⁸ 2×10^5", id="times a power of ten"),
            pytest.param("½ 2½ 1\u20442", id="fractions"),
        ],
    )
    def test_matches_whole(self, text):
        matches = find_matches(text, build_number_search_pattern(), NUMBER_FULL_MATCH)

        assert matches == text.split(" ")

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("-5 +44 \u22125 ±5", ["5", "44", "5", "5"], id="signs"),
            pytest.param("$5.99 5€ US$5 #5", ["5.99", "5", "5", "5"], id="symbols"),
            pytest.param("(5) '5' 5, 5. 5?", ["5"] * 5, id="punctuation"),
            pytest.param("P<.001", [".001"], id="decimal point after a symbol"),
            pytest.param("No.5 p.12", ["5", "12"], id="period after a letter"),
            pytest.param("1990's", ["1990"], id="possessive"),
            pytest.param("49%-56%", ["49%", "56%"], id="percentages with a hyphen"),
            pytest.param("10\u201320 5+5", ["10", "20", "5", "5"], id="en dash and plus"),
            pytest.param("350 000", ["350", "000"], id="space"),
            pytest.param("350\u00a0000", ["350", "000"], id="no-break space"),
            pytest.param("350\u202f000", ["350", "000"], id="narrow no-break space"),
            pytest.param("5 % 5\u00a0%", ["5", "5"], id="space before a percent sign"),
            pytest.param("4.2 × 10^5", ["4.2", "10^5"], id="spaces around a multiplication sign"),
        ],
    )
    def test_excludes_text_around_number(self, text, expected):
        matches = find_matches(text, build_number_search_pattern(), NUMBER_FULL_MATCH)

        assert matches == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("covid-19 covid\u201119 x86-64 F-16s mp3 H2O", id="words with digits"),
            pytest.param("1st 5k 5kg 3D 1990s 0x1F 5pct", id="digits followed by letters"),
            pytest.param("9-to-5 65-foot 2.0-beta v2.0", id="hyphenated"),
            pytest.param("10-20 1/2 24/7 555-1234 1-2-3", id="ranges, fractions and scores"),
            pytest.param("2022-01-01 9/11/2001 10:30 10:30am", id="dates and times"),
            pytest.param("192.168.0.1 v1.2.3 1.234.5", id="more than one decimal point"),
            pytest.param("1,2,3 1,000,00 1.000,5,6 1,000.5.6", id="invalid grouping"),
            pytest.param("1_000_000 file_5", id="underscores"),
            pytest.param("1e 2e10e5 1e5.5 12e5a 1e-6abc", id="invalid exponents"),
            pytest.param("x² 5² 10⁶m ½½", id="superscripts and fractions"),
            pytest.param("我有5个苹果 5年", id="next to Chinese"),
            pytest.param("① Ⅳ 一二三", id="numbers without digits"),
            pytest.param("1\ufe0f\u20e3 5\u20e3", id="keycap emojis"),
            pytest.param("...5", id="dot leaders"),
            pytest.param(". , % ^ e E", id="no digits"),
        ],
    )
    def test_no_matches(self, text):
        assert find_matches(text, build_number_search_pattern(), NUMBER_FULL_MATCH) == []


class TestInvisible:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("a\u00adb", "ab", id="soft hyphen"),
            pytest.param("a\u2060b", "ab", id="word joiner"),
            pytest.param("\ufeffa", "a", id="byte order mark"),
            pytest.param("a\ufe0f", "a", id="variation selector without an emoji"),
        ],
    )
    def test_removed(self, text, expected):
        assert replace_all(text, INVISIBLE, "$1") == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("\u2764\ufe0f", id="heart emoji"),
            pytest.param("1\ufe0f\u20e3", id="keycap emoji"),
            pytest.param("\u0645\u06cc\u200c\u062e", id="zero-width non-joiner in Persian"),
            pytest.param("a\u200bb", id="zero-width space"),
            pytest.param("a-b \u2013 \u2014", id="visible text with dashes"),
        ],
    )
    def test_kept(self, text):
        assert replace_all(text, INVISIBLE, "$1") == text


class TestQuotes:
    @pytest.mark.parametrize("text", ["\u2018", "\u2019", "\u201a", "\u201b", "\u02bc"])
    def test_single_quote(self, text):
        assert contains(text, SINGLE_QUOTE)

    @pytest.mark.parametrize("text", ["'", "`", "\u2032", ","])
    def test_not_single_quote(self, text):
        assert not contains(text, SINGLE_QUOTE)

    @pytest.mark.parametrize("text", ["\u201c", "\u201d", "\u201e", "\u201f"])
    def test_double_quote(self, text):
        assert contains(text, DOUBLE_QUOTE)

    @pytest.mark.parametrize("text", ['"', "\u2033", "\u00ab"])
    def test_not_double_quote(self, text):
        assert not contains(text, DOUBLE_QUOTE)


@pytest.mark.parametrize(
    ("search_pattern", "full_match_pattern"),
    [
        pytest.param(STRICT_URL, None, id="strict"),
        pytest.param(
            NON_STRICT_URL_SEARCH, build_non_strict_url_full_match(["com"]), id="non-strict"
        ),
    ],
)
class TestUrls:
    """
    URLs that should match, or not match, whether or not a scheme or `www.` is required.
    """

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("ftp://a.de www.b.de", ["ftp://a.de", "www.b.de"], id="ftp and www"),
            pytest.param("HTTPS://A.de", ["HTTPS://A.de"], id="uppercase"),
            pytest.param("linkhttps://a.com", ["https://a.com"], id="scheme inside a word"),
            pytest.param("http://user@a.com", ["http://user@a.com"], id="login"),
            pytest.param("http://localhost:8000/a", ["http://localhost:8000/a"], id="port"),
            pytest.param("http://[::1]/a", ["http://[::1]/a"], id="IPv6"),
            pytest.param("http://a_b.c.com", ["http://a_b.c.com"], id="underscore in host"),
            pytest.param("http://例え.jp/日本", ["http://例え.jp/日本"], id="non-Latin"),
            pytest.param("http://a.com/I'm_b", ["http://a.com/I'm_b"], id="apostrophe in path"),
            pytest.param("http://a.com/b_[c]", ["http://a.com/b_[c]"], id="square brackets"),
            pytest.param("https://a.com/?b=1&c=2#d", ["https://a.com/?b=1&c=2#d"], id="query"),
        ],
    )
    def test_matches(self, text, expected, search_pattern, full_match_pattern):
        assert find_matches(text, search_pattern, full_match_pattern) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("https://a.com's", ["https://a.com"], id="possessive"),
            pytest.param("https://a.com?", ["https://a.com"], id="question mark after host"),
            pytest.param("https://a.com/b!?", ["https://a.com/b"], id="punctuation after path"),
            pytest.param("https://a.com/b...", ["https://a.com/b"], id="ellipsis"),
            pytest.param("(http://a.com/b_(c)).", ["http://a.com/b_(c)"], id="parentheses"),
            pytest.param("http://a.com/(b", ["http://a.com/"], id="unclosed parenthesis"),
            pytest.param("'http://a.com/b'", ["http://a.com/b"], id="straight quotes"),
            pytest.param("“http://a.com/b”", ["http://a.com/b"], id="curly quotes"),
            pytest.param("<b>http://a.com/b</b>", ["http://a.com/b"], id="HTML tags"),
            pytest.param("http://a.com。次", ["http://a.com"], id="ideographic period"),
            pytest.param("https://a.com/b😂", ["https://a.com/b"], id="emoji"),
            pytest.param("http://a.com,http://b.com", ["http://a.com", "http://b.com"], id="comma"),
        ],
    )
    def test_excludes_text_around_url(self, text, expected, search_pattern, full_match_pattern):
        assert find_matches(text, search_pattern, full_match_pattern) == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("http:// https://. ftp:///a http://?a=1", id="scheme without a host"),
            pytest.param("www www. www..com", id="www without a host"),
            pytest.param("awww.cute wwwww.de _www.a", id="www inside a word"),
            pytest.param("mailto:a@b.com javascript:alert(1) file:///a/b", id="other schemes"),
            pytest.param("john.doe@mail.com, a+b@sub.mail.com/a", id="emails"),
            pytest.param("o'brien@mail.com john!a@mail.com", id="emails with punctuation"),
            pytest.param("@user.com user@", id="mentions"),
            pytest.param("end.Then stop.com.Then", id="period without a space"),
            pytest.param("U.S. e.g. i.e. Ph.D.", id="abbreviations"),
            pytest.param("3.14 192.168.0.1 v1.2.3", id="numbers"),
            pytest.param("file.txt main.py a.com.txt obj.com.method", id="files and code"),
            pytest.param("a.community a.comb a.c0m", id="longer ending"),
            pytest.param(".com a..com -a.com a-.com a_b.com com", id="invalid domains"),
        ],
    )
    def test_no_matches(self, text, search_pattern, full_match_pattern):
        assert find_matches(text, search_pattern, full_match_pattern) == []


class TestStrictUrl:
    @pytest.mark.parametrize("text", ["a.com", "a.com/b", "wwwww.a.com", "http:/a.com", "//a.com"])
    def test_needs_scheme_or_www(self, text):
        assert find_matches(text, STRICT_URL, full_match_pattern=None) == []


class TestNonStrictUrl:
    @pytest.mark.parametrize(
        ("domain_endings", "expected"),
        [
            (["com"], ["example.com/a", "Example.COM"]),
            (["de"], ["spiegel.de"]),
            (["com", "de"], ["example.com/a", "Example.COM", "spiegel.de"]),
            # The period is not a wildcard, so `bbc.coxuk` doesn't match
            (["co.uk"], ["bbc.co.uk"]),
        ],
    )
    def test_domain_endings(self, domain_endings, expected):
        text = "example.com/a, Example.COM, (spiegel.de) bbc.co.uk bbc.coxuk"
        full_match_pattern = build_non_strict_url_full_match(domain_endings)

        assert find_matches(text, NON_STRICT_URL_SEARCH, full_match_pattern) == expected
