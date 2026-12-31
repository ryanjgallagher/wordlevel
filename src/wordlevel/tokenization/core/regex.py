from __future__ import annotations

import re
from collections.abc import Collection


# A character that can be seen on its own, i.e. it is not whitespace, a character that Unicode says
# to ignore when displaying text (e.g. a zero-width space), a control character, or a mark that
# combines with the character before it (e.g. an accent)
VISIBLE = r"[^\p{White_Space}\p{Default_Ignorable_Code_Point}\p{Cc}\p{M}]"

# A run of text with no whitespace
NON_WHITESPACE = r"[^\p{White_Space}]+"

PUNCTUATION = r"\p{P}"

# Punctuation at the start or end of text
EDGE_PUNCTUATION = rf"^{PUNCTUATION}+|{PUNCTUATION}+$"

# A character that can be displayed as either text or an emoji is only matched if it is displayed as
# an emoji, e.g. a heart followed by U+FE0F. On its own, it is displayed as text
_EXTENDERS = r"\p{gcb=Extend}*"
EMOJI = (
    # Emojis joined by zero-width joiners, e.g. a health worker
    rf"(?:\p{{ExtPict}}{_EXTENDERS}(?:\x{{200D}}\p{{ExtPict}}{_EXTENDERS})+"
    # Flags
    rf"|\p{{RI}}\p{{RI}}{_EXTENDERS}"
    # Keycaps, e.g. a digit in a box
    rf"|[0-9#*]\x{{FE0F}}?\x{{20E3}}{_EXTENDERS}"
    # Characters followed by U+FE0F, which displays them as emojis
    rf"|\p{{Emoji}}\x{{FE0F}}{_EXTENDERS}"
    # Emojis with a skin tone
    rf"|\p{{EBase}}\p{{EMod}}{_EXTENDERS}"
    # Characters that are displayed as emojis by default
    rf"|[\p{{EPres}}--\p{{RI}}]{_EXTENDERS}"
    # Half of a flag
    rf"|\p{{RI}}{_EXTENDERS})"
)

# Also matches characters that can be displayed as emojis, but are displayed as text by default, e.g.
# a heart on its own. Digits, `#` and `*` are left out, even though they can be part of a keycap.
# Emojis come first, so that one made of several characters is matched whole
EMOJI_OR_EMOJI_CAPABLE_SYMBOL = rf"(?:{EMOJI}|[\p{{Emoji}}--\p{{EPres}}--[0-9#*]]{_EXTENDERS})"

# Symbols are any that are not displayed as an emoji. Emojis are matched as group 1, so that they
# can be kept. A symbol followed by U+FE0E is displayed as text, so it is matched before emojis are
SYMBOL = rf"\p{{S}}\x{{FE0E}}|({EMOJI})|\p{{S}}"

# Symbols at the start or end of text. Whether a symbol is part of an emoji can depend on the
# character next to it, so that character is matched as group 1, and has to be kept. At the start,
# the next character can't be one that turns a symbol into an emoji. At the end, the previous
# character can't be one that joins a symbol to an emoji
_TEXT_SYMBOLS = r"(?:\p{S}\x{FE0E}|[\p{S}--\p{EPres}--\p{EMod}--\p{RI}])+"
START_SYMBOLS = rf"^{_TEXT_SYMBOLS}([^\x{{FE0F}}\x{{200D}}\p{{EMod}}]|$)"
END_SYMBOLS = rf"([^\x{{200D}}]){_TEXT_SYMBOLS}$"

# Characters that are invisible inside a word and don't split it, e.g. a soft hyphen
INVISIBLE_JOINER = r"[\p{wb=Format}\x{200C}\x{200D}]"

# Invisible characters that are not part of a word's spelling, e.g. a soft hyphen. Emoji can have an
# invisible character after them that they need. An emoji and that character are matched together as
# group 1, so replacing matches with `$1` keeps them, and removes everything else
INVISIBLE = (
    r"(\p{Emoji}[\x{FE0E}\x{FE0F}])"
    r"|[\x{00AD}\x{061C}\x{200E}\x{200F}\x{202A}-\x{202E}\x{2060}\x{2066}-\x{2069}\x{FEFF}"
    r"\x{FE00}-\x{FE0F}\x{E0100}-\x{E01EF}]"
)

# These include the low and reversed quotes, e.g. the opening quote in German
SINGLE_QUOTE = r"[\x{2018}-\x{201B}\x{02BC}]"
DOUBLE_QUOTE = r"[\x{201C}-\x{201F}]"

# Medials are characters that join the letters or digits on either side of them into one word.
# Non-ASCII characters are escaped because some of them look identical
HYPHENS = (
    "-",
    "\u2010",  # Hyphen
    "\u2011",  # Non-breaking hyphen
)
DEFAULT_LETTER_MEDIALS = (
    "'",
    "\u2019",  # Right single quotation mark, i.e. a curly apostrophe
    "\u2018",  # Left single quotation mark, often typed as an apostrophe by mistake
    *HYPHENS,
    "\u00b7",  # Middle dot, e.g. in Catalan
    "\u05f4",  # Hebrew gershayim, e.g. in acronyms
)
DEFAULT_DIGIT_MEDIALS = (
    ".",
    ",",
    ":",
    "/",
    *HYPHENS,
    "\u066b",  # Arabic decimal separator
    "\u066c",  # Arabic thousands separator
    "\u2044",  # Fraction slash
)
DEFAULT_MIXED_MEDIALS = HYPHENS

# A character inside the part of a URL after its host. An apostrophe only counts if a letter or digit
# follows it
_URL_CHARACTER = r"""(?:[^\s<>"'`(){}\[\]\p{Pi}\p{Pf}]|'[\p{L}\p{N}])"""
# Balanced brackets, e.g. in `/wiki/A_(b)`
_URL_BRACKETS = r"(?:\([^\s<>()]*\)|\[[^\s<>\[\]]*\])"
# The last character, which leaves out punctuation such as a final period or question mark
_URL_END = r"[\p{L}\p{M}\p{N}\-+=_#/&%$@]"
_URL_BODY = rf"(?:{_URL_CHARACTER}|{_URL_BRACKETS})*(?:{_URL_END}|{_URL_BRACKETS})"
# An optional port, and an optional path, query or fragment. A `?` or `#` with nothing after it is
# not part of the URL, but a `/` is
_URL_TAIL = rf"(?::\d{{1,5}})?(?:/(?:{_URL_BODY})?|[?#]{_URL_BODY})?"

_URL_HOST_LABEL = r"[\p{L}\p{N}_](?:[\p{L}\p{N}_\-]*[\p{L}\p{N}_])?"
_URL_HOST = rf"{_URL_HOST_LABEL}(?:\.{_URL_HOST_LABEL})*"
_URL_IPV6_HOST = r"\[[0-9A-Fa-f:.]+\]"
_URL_LOGIN = r"""[^\s/?#@<>"'()\[\]]+@"""

# URLs that start with a scheme, e.g. `https://`, or with `www.`
# TODO: Don't match the domain of an email if it starts with `www.`, e.g. `john@www.mail.com`. This
# needs a full match, since a search can't check for the `@` before it
# TODO: Split URLs that have nothing between them. Currently, `http://a.comhttp://b.com` matches as
# `http://a.comhttp`
STRICT_URL = (
    rf"(?i:(?:https?|ftp)://)(?:{_URL_LOGIN})?(?:{_URL_HOST}|{_URL_IPV6_HOST}){_URL_TAIL}"
    # `www.` can't start inside a word
    rf"|\b{{start-half}}(?i:www\d{{0,3}}\.){_URL_HOST}{_URL_TAIL}"
)

# Also finds anything that could be a URL without a scheme. It can include `@`, so that an email is
# found whole and then rejected by the full match
NON_STRICT_URL_SEARCH = (
    rf"{STRICT_URL}|[\p{{L}}\p{{N}}_.%+@\-]*[\p{{L}}\p{{N}}_]\.{_URL_HOST_LABEL}{_URL_TAIL}"
)


# A letter or digit, with any marks that combine with it, e.g. an accent
_LETTER = r"\p{L}\p{M}*"
_DIGIT = r"\p{N}\p{M}*"

# Characters inside a number. These are escaped if they look identical to other characters
_DECIMAL_POINT = r"[.\x{066B}]"  # A period or an Arabic decimal separator
_SIGN = r"[+\-\x{2212}]"  # The last is a minus sign
_PERCENT = r"[%％٪‰‱]"

_CARET_EXPONENT = rf"\^{_SIGN}?\d+"
_SUPERSCRIPT_DIGITS = "[⁰¹²³⁴⁵⁶⁷⁸⁹]+"
_SUPERSCRIPT_EXPONENT = f"[⁺⁻]?{_SUPERSCRIPT_DIGITS}"
# A multiplication sign, middle dot or dot operator, then a power of ten, e.g. in `1.5×10⁻³`
_TIMES_POWER_OF_TEN = (
    rf"[\x{{00D7}}\x{{00B7}}\x{{22C5}}]10(?:{_CARET_EXPONENT}|{_SUPERSCRIPT_EXPONENT})"
)

# Joins digits in a search for numbers, so that numbers such as `1'000` and `1_000` are found whole
_NUMBER_MEDIALS = (*DEFAULT_DIGIT_MEDIALS, "'", "\u2019", "_")

# Each decimal mark is tied to its grouping mark, so `1.234,56` is a number and `1.234.5` is not
_NUMERAL = "|".join(
    (
        r"\d{1,3}(?:,\d{3})+(?:\.\d+)?",  # 9,342.5
        r"\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?",  # 1,00,000
        r"\d{1,3}(?:\.\d{3})+(?:,\d+)?",  # 1.234,56
        r"\d{1,3}(?:['\x{2019}]\d{3})+(?:[.,]\d+)?",  # 1'000.5
        r"\d{1,3}(?:\x{066C}\d{3})+(?:\x{066B}\d+)?",  # Arabic separators
        r"\d+(?:[.,\x{066B}]\d+)?",  # 42 and 3.14
        rf"{_DECIMAL_POINT}\d+",  # .5
    )
)
NUMBER_FULL_MATCH = (
    rf"(?:(?:{_NUMERAL})(?:[eE]{_SIGN}?\d+|{_TIMES_POWER_OF_TEN})?"
    rf"|10(?:{_CARET_EXPONENT}|{_SUPERSCRIPT_EXPONENT})"  # 10^6 and 10⁶
    r"|\d*[¼½¾⅐-⅞↉]"  # ½ and 2½
    r"|\d+\x{2044}\d+"  # 1⁄2, with a fraction slash
    rf"){_PERCENT}?"
)


def build_non_strict_url_full_match(domain_endings: Collection[str]) -> str:
    """
    Builds a regex that matches the whole of a URL, which does not need to start with a scheme or
    `www.` if its domain has one of the given endings.

    Args:
        domain_endings:
            The domain endings that a URL without a scheme or `www.` can have, without a leading
            period, e.g. `com`

    Returns:
        The regex that matches the whole of a URL
    """
    label = r"[\p{L}\p{N}](?:[\p{L}\p{N}\-]*[\p{L}\p{N}])?"
    endings = "|".join(map(re.escape, sorted(domain_endings)))

    return rf"{STRICT_URL}|(?:{label}\.)+(?i:{endings}){_URL_TAIL}"


def _build_character_class(characters: Collection[str]) -> str:
    """
    Builds a regex that matches any one of the given characters.
    """
    return f"[{''.join(map(re.escape, sorted(characters)))}]"


def _build_joined_pattern(character_pattern: str, medials: Collection[str]) -> str:
    """
    Builds a regex that matches characters of one kind in a row, e.g. letters, including any single
    medials between them.
    """
    joined = f"{character_pattern}(?:{INVISIBLE_JOINER}*{character_pattern})*"
    if medials:
        joined = f"{joined}(?:{_build_character_class(medials)}{joined})*"

    return joined


def build_word_pattern(
    letter_medials: Collection[str],
    digit_medials: Collection[str],
    mixed_medials: Collection[str],
) -> str:
    """
    Builds a regex that matches a word made of letters, digits, or both.

    Letters and digits that are next to each other are part of the same word. A medial is a single
    character that joins the letters or digits on either side of it into one word, e.g. the
    apostrophe in `won't`.

    Args:
        letter_medials:
            The characters that can join two letters
        digit_medials:
            The characters that can join two digits
        mixed_medials:
            The characters that can join a letter and a digit, in either order

    Returns:
        The regex that matches a word
    """
    letters = _build_joined_pattern(_LETTER, medials=letter_medials)
    digits = _build_joined_pattern(_DIGIT, medials=digit_medials)

    mixed_medial = ""
    if mixed_medials:
        mixed_medial = f"{_build_character_class(mixed_medials)}?"

    # A word can have letters, digits, or both. If it has both, a mixed medial can only be where
    # letters meet digits, so the regex goes back and forth between the two
    letter_initial_word = (
        f"{letters}(?:{mixed_medial}{digits}{mixed_medial}{letters})*(?:{mixed_medial}{digits})?"
    )
    digit_initial_word = (
        f"{digits}(?:{mixed_medial}{letters}{mixed_medial}{digits})*(?:{mixed_medial}{letters})?"
    )

    return f"{letter_initial_word}|{digit_initial_word}"


def build_number_search_pattern() -> str:
    """
    Builds a regex that finds any text that could be a number.

    A word that contains a digit is found whole, even if it is not a number, e.g. `covid-19` and
    `192.168.0.1`. Matching it against `NUMBER_FULL_MATCH` then rejects it, so that a part of the
    word is not mistaken for a number.

    Returns:
        The regex that finds text that could be a number
    """
    letters = _build_joined_pattern(_LETTER, medials=DEFAULT_LETTER_MEDIALS)
    digits = _build_joined_pattern(_DIGIT, medials=_NUMBER_MEDIALS)
    mixed_medial = f"{_build_character_class(DEFAULT_MIXED_MEDIALS)}?"

    # A leading decimal point can't follow a letter or digit, e.g. in `No.5`
    start = rf"(?:\B{_DECIMAL_POINT}+|\b{{start-half}})"

    # The sign in an exponent is not a medial, so a word would stop before it, e.g. in `1e-6`
    signed_exponent = rf"\d(?:\d|{_DECIMAL_POINT}|,)*[eE]{_SIGN}\d+\b{{end-half}}"
    word_with_digit = (
        f"(?:{letters}{mixed_medial})?{digits}"
        f"(?:{mixed_medial}{letters}{mixed_medial}{digits})*(?:{mixed_medial}{letters})?"
    )

    # Superscript digits without a sign are already part of a word, e.g. in `10⁶`
    power = f"(?:{_TIMES_POWER_OF_TEN}|{_CARET_EXPONENT}|[⁺⁻]{_SUPERSCRIPT_DIGITS})?"

    return f"{start}(?:{signed_exponent}|{word_with_digit}){power}{_PERCENT}?"
