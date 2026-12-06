import polars as pl
from polars.testing import assert_frame_equal

from wordlevel.comparison.core.state import join_corpora
from wordlevel.constants import FREQ_CMP_COL, FREQ_COL, FREQ_REF_COL, TOKEN_COL


class TestJoinCorpora:
    def test_token_missing_from_a_corpus_has_zero_frequency_in_it(self) -> None:
        """The vocabulary is the union of the two corpora's, filled with zeros where missing."""
        df_ref = pl.DataFrame({TOKEN_COL: ["a", "b"], FREQ_COL: [1, 2]})
        df_cmp = pl.DataFrame({TOKEN_COL: ["b", "c"], FREQ_COL: [3, 4]})

        lf_joined = join_corpora(
            df_ref=df_ref, df_cmp=df_cmp, token_col=TOKEN_COL, freq_col=FREQ_COL
        )

        assert_frame_equal(
            lf_joined.collect(),
            pl.DataFrame(
                {TOKEN_COL: ["a", "b", "c"], FREQ_REF_COL: [1, 2, 0], FREQ_CMP_COL: [0, 3, 4]}
            ),
            check_row_order=False,
        )

    def test_drops_tokens_with_zero_frequency_in_both_corpora(self) -> None:
        """
        A token neither corpus uses is dropped rather than carried as a row of zeros, whether its
        zeros are explicit in both corpora (`b`) or one is filled in for a missing token (`c`).
        """
        df_ref = pl.DataFrame({TOKEN_COL: ["a", "b", "c"], FREQ_COL: [1, 0, 0]})
        df_cmp = pl.DataFrame({TOKEN_COL: ["a", "b"], FREQ_COL: [2, 0]})

        lf_joined = join_corpora(
            df_ref=df_ref, df_cmp=df_cmp, token_col=TOKEN_COL, freq_col=FREQ_COL
        )

        assert lf_joined.collect()[TOKEN_COL].to_list() == ["a"]
