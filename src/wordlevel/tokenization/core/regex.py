# A character that can be seen on its own, i.e. it is not whitespace, a character that Unicode says
# to ignore when displaying text (e.g. a zero-width space), a control character, or a mark that
# combines with the character before it (e.g. an accent)
VISIBLE = r"[^\p{White_Space}\p{Default_Ignorable_Code_Point}\p{Cc}\p{M}]"

# A run of text with no whitespace
NON_WHITESPACE = r"[^\p{White_Space}]+"

PUNCTUATION = r"\p{P}"

# Punctuation at the start or end of text
EDGE_PUNCTUATION = rf"^{PUNCTUATION}+|{PUNCTUATION}+$"
