from wordlevel.patterns.pattern import NamedPattern
from wordlevel.tokenization.tokenizer import Tokenizer


class TestStepOrder:
    def test_text_step_can_be_declared_after_segmenting(self):
        lowercased_first = Tokenizer().text.lowercase().segment.by_whitespace()
        segmented_first = Tokenizer().segment.by_whitespace().text.lowercase()

        assert segmented_first == lowercased_first

    def test_token_step_can_be_declared_before_segmenting(self):
        segmented_first = Tokenizer().segment.by_whitespace().token.strip_punctuation()
        stripped_first = Tokenizer().token.strip_punctuation().segment.by_whitespace()

        assert stripped_first == segmented_first

    def test_text_steps_in_a_different_order_are_not_equal(self):
        hashtag = NamedPattern(name="hashtag", search_pattern=r"#\w+")

        lowercased_first = Tokenizer().text.lowercase().text.guard(hashtag)
        guarded_first = Tokenizer().text.guard(hashtag).text.lowercase()

        assert lowercased_first != guarded_first

    def test_second_segment_step_is_added_to_the_token_steps(self):
        tokenizer = (
            Tokenizer()
            .segment.by_whitespace()
            .token.strip_punctuation()
            .segment.by_whitespace()
        )

        state = tokenizer._state
        assert state.first_segment_step is not None
        assert state.first_segment_step.name == "segment.by_whitespace"
        assert [step.name for step in state.token_steps] == [
            "token.strip_punctuation",
            "segment.by_whitespace",
        ]
