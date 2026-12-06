# --8<-- [start:setup]
import polars as pl
import wordlevel as wl

animals = {"the": 92, "and": 74, "duck": 20, "dog": 14, "cat": 11, "lion": 4}
cats = {"the": 90, "and": 78, "cat": 55, "lion": 38, "tabby": 20, "tuxedo": 19}
# --8<-- [end:setup]


# --8<-- [start:from_multiple_dicts]
cl = wl.Catalog([animals, cats], corpus_names=["animals", "cats"])
# --8<-- [end:from_multiple_dicts]


# --8<-- [start:from_single_dict]
cl = wl.Catalog({"animals": animals, "cats": cats})
# --8<-- [end:from_single_dict]


# --8<-- [start:build_dataframe]
# To create a dataframe, we need ordered columns, filling in 0s if a token doesn't appear in a corpus
tokens = sorted(list(set(animals) | set(cats)))
animal_freqs = [animals[token] if token in animals else 0 for token in tokens]
cat_freqs = [cats[token] if token in cats else 0 for token in tokens]

df_corpora = pl.DataFrame({"token": tokens, "animals": animal_freqs, "cats": cat_freqs})
# --8<-- [end:build_dataframe]


# --8<-- [start:from_dataframe]
cl = wl.Catalog(df_corpora, token_col="token", freq_cols=["animals", "cats"])
# --8<-- [end:from_dataframe]


# --8<-- [start:from_pandas]
import pandas as pd

df_pandas = pd.DataFrame({"token": tokens, "animals": animal_freqs, "cats": cat_freqs})

cl = wl.Catalog(df_pandas, token_col="token", freq_cols=["animals", "cats"])
# --8<-- [end:from_pandas]


# --8<-- [start:from_corpora]
df_animals = pl.DataFrame({"token": list(animals), "frequency": list(animals.values())})
df_cats = pl.DataFrame({"token": list(cats), "frequency": list(cats.values())})

cl = wl.Catalog(
    [
        wl.Corpus(df_animals, token_col="token", freq_col="frequency"),
        wl.Corpus(df_cats, token_col="token", freq_col="frequency"),
    ],
    corpus_names=["animals", "cats"],
)
# --8<-- [end:from_corpora]


# Hide printing the shape
# --8<-- [start:display_config]
pl.Config.set_tbl_hide_dataframe_shape(True)
# --8<-- [end:display_config]

# --8<-- [start:inspect_animals]
print(cl.corpora["animals"].df_corpus_freqs.sort("token"))
# --8<-- [end:inspect_animals]


# --8<-- [start:inspect_cats]
print(cl.corpora["cats"].df_corpus_freqs.sort("token"))
# --8<-- [end:inspect_cats]
