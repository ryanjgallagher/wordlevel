# --8<-- [start:setup]
import unicodedata

from wordlevel.tokenization.core.regex import (
    DEFAULT_DIGIT_MEDIALS,
    DEFAULT_LETTER_MEDIALS,
    DEFAULT_MIXED_MEDIALS,
)


def print_medials(medials: tuple[str, ...]) -> None:
    for medial in medials:
        print(f"{medial}  U+{ord(medial):04X}  {unicodedata.name(medial)}")


# --8<-- [end:setup]


# --8<-- [start:letter_medials]
print_medials(DEFAULT_LETTER_MEDIALS)
# --8<-- [end:letter_medials]


# --8<-- [start:digit_medials]
print_medials(DEFAULT_DIGIT_MEDIALS)
# --8<-- [end:digit_medials]


# --8<-- [start:mixed_medials]
print_medials(DEFAULT_MIXED_MEDIALS)
# --8<-- [end:mixed_medials]
