import polars as pl
from polars import col

from wordlevel.constants import (
    FREQ_CMP_COL,
    FREQ_REF_COL,
    NORMALIZATION_SUFFIX,
    NORMED_FREQ_CMP_COL,
    NORMED_FREQ_REF_COL,
)
from wordlevel.utils import normalize_freqs


def join_corpora(
    df_ref: pl.DataFrame | pl.LazyFrame,
    df_cmp: pl.DataFrame | pl.LazyFrame,
    token_col: str,
    freq_col: str,
) -> pl.LazyFrame:
    """
    Joins the token frequencies of the two corpora being compared into one frame, naming their
    frequency columns with fixed internal names.

    Every operation that follows refers to the two corpora by those names rather than by the corpus
    names the user chose. A comparison's vocabulary is the union of its two corpora's, so a token
    missing from one corpus has a frequency of 0 in it. A token with a frequency of 0 in both
    corpora is dropped rather than carried as an empty row
    """
    lf_ref = df_ref.lazy().select(col(token_col), col(freq_col).alias(FREQ_REF_COL))
    lf_cmp = df_cmp.lazy().select(col(token_col), col(freq_col).alias(FREQ_CMP_COL))

    lf_joined = (
        lf_ref.join(lf_cmp, on=token_col, how="full", coalesce=True)
        .with_columns(col(FREQ_REF_COL, FREQ_CMP_COL).fill_null(0))
        .filter((col(FREQ_REF_COL) > 0) | (col(FREQ_CMP_COL) > 0))
    )

    return lf_joined


def renormalize_freqs(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """
    Adds columns representing the normalized frequencies of the two corpora being compared.
    """
    return df.with_columns(
        normalize_freqs(col(FREQ_REF_COL)).alias(NORMED_FREQ_REF_COL),
        normalize_freqs(col(FREQ_CMP_COL)).alias(NORMED_FREQ_CMP_COL),
    )


def restore_corpus_names(
    df: pl.DataFrame | pl.LazyFrame,
    reference: str,
    comparison: str,
) -> pl.DataFrame | pl.LazyFrame:
    """
    Renames the internal frequency columns back to names derived from the two corpora.

    `strict=False` allows the rename to only affect the columns that a scoring method uses, since
    most only use either the raw or normalized frequency columns
    """
    return df.rename(
        {
            FREQ_REF_COL: reference,
            FREQ_CMP_COL: comparison,
            NORMED_FREQ_REF_COL: f"{reference}{NORMALIZATION_SUFFIX}",
            NORMED_FREQ_CMP_COL: f"{comparison}{NORMALIZATION_SUFFIX}",
        },
        strict=False,
    )
