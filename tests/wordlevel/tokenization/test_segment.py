from wordlevel.tokenization.tokenizer import Tokenizer


class TestByWords:
    def test_each_kind_of_medial_only_joins_its_own_characters(self):
        tokenizer = Tokenizer().segment.by_words(
            letter_medials=["_", "·"], digit_medials=["+", "="], mixed_medials=["~", "^"]
        )

        tokens = tokenizer.preview("a_b·c 1+2=3 d~4^e a+b")

        assert tokens == [["a_b·c", "1+2=3", "d~4^e", "a", "b"]]

    def test_order_and_type_of_medials_do_not_affect_equality(self):
        from_list = Tokenizer().segment.by_words(
            letter_medials=["'", "-"], digit_medials=[".", ","], mixed_medials=["-", "_"]
        )
        from_string = Tokenizer().segment.by_words(
            letter_medials="-'", digit_medials=",.", mixed_medials="_-"
        )

        assert from_list == from_string
