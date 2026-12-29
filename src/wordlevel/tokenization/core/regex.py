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

# Characters that are invisible inside a word and don't split it, e.g. a soft hyphen
INVISIBLE_JOINER = r"[\p{wb=Format}\x{200C}\x{200D}]"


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
    letter = r"\p{L}\p{M}*"
    letters = f"{letter}(?:{INVISIBLE_JOINER}*{letter})*"
    if letter_medials:
        letters = f"{letters}(?:[{''.join(map(re.escape, sorted(letter_medials)))}]{letters})*"

    digit = r"\p{N}\p{M}*"
    digits = f"{digit}(?:{INVISIBLE_JOINER}*{digit})*"
    if digit_medials:
        digits = f"{digits}(?:[{''.join(map(re.escape, sorted(digit_medials)))}]{digits})*"

    mixed_medial = ""
    if mixed_medials:
        mixed_medial = f"[{''.join(map(re.escape, sorted(mixed_medials)))}]?"

    # A word can have letters, digits, or both. If it has both, a mixed medial can only be where
    # letters meet digits, so the regex goes back and forth between the two
    letter_initial_word = (
        f"{letters}(?:{mixed_medial}{digits}{mixed_medial}{letters})*(?:{mixed_medial}{digits})?"
    )
    digit_initial_word = (
        f"{digits}(?:{mixed_medial}{letters}{mixed_medial}{digits})*(?:{mixed_medial}{letters})?"
    )

    return f"{letter_initial_word}|{digit_initial_word}"
