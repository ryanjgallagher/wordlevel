from wordlevel.patterns.pattern import NamedPattern
from wordlevel.tokenization.state import parse_apply_to_guarded


HASHTAG = NamedPattern(name="hashtag", search_pattern=r"#\w+")
MENTION = NamedPattern(name="mention", search_pattern=r"@\w+")


class TestParseApplyToGuarded:
    def test_order_and_duplicates_do_not_matter(self):
        parsed = parse_apply_to_guarded([HASHTAG, MENTION])
        parsed_reversed = parse_apply_to_guarded((MENTION, HASHTAG, MENTION))

        assert parsed == parsed_reversed

    def test_empty_collection_applies_to_no_guarded_text(self):
        assert parse_apply_to_guarded([]) is False
