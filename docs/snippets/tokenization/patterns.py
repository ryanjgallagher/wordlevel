# --8<-- [start:setup]
from wordlevel.tokenization.patterns import DEFAULT_NON_STRICT_DOMAIN_ENDINGS


# --8<-- [end:setup]


# --8<-- [start:domain_endings]
for ending in DEFAULT_NON_STRICT_DOMAIN_ENDINGS:
    print(ending)
# --8<-- [end:domain_endings]
