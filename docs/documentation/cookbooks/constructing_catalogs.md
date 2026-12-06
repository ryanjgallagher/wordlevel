# Constructing Catalogs


## Creating a corpus

A [corpus](../concepts/corpora_and_catalogs.md#what-is-a-corpus) is represented as a [bag of words](https://en.wikipedia.org/wiki/Bag-of-words_model). One way to encode this is as a dictionary mapping each token to its frequency:

```python
corpus = {
    "the": 100,  # The token "the" appears 100 times across all the documents in the corpus
    "and": 88,
    "sad": 24,
    "happy": 35,
    # And so on...
}
```

Similarly, we can represent a corpus as a set of rows and columns, where there is one row
per token, one column indicating the token itself, and one column indicating its frequency.

| token | frequency |
|-------|-----------|
| the   | 100       |
| and   | 88        |
| sad   | 24        |
| happy | 35        |

In Python, we can represent these rows and columns as a dataframe. For example, using the package
[Polars], our corpus can be encoded as a dataframe.

```python
import polars as pl

corpus = pl.DataFrame({
    "token": ["the", "and", "sad", "happy"],
    "frequency": [100, 88, 24, 35]
})
```

!!! tip
    Currently, WordLevel does not have any built-in functionality for tokenizing documents and
    counting token frequencies. For tools that handle tokenization, consider using other packages 
    like [NLTK], [spaCy], or [scikit-learn].

## Creating a `Catalog`

Say that we have two corpora, one about animals in general, and one about cats specifically. Their vocabularies will have some overlaps and some differences.

```python exec="true" source="above" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:setup"
```

If these are our corpora, we can create a `Catalog` in several ways, depending on which is the most
convenient. 

### From multiple dictionaries

We can create a `Catalog` by passing both corpora (represented as token-to-frequency dictionaries) 
and giving them names. Note, corpus names must be listed in the same order as the dictionaries. If not provided, they will default to the generic names `corpus1` and `corpus2`.

```python exec="true" source="above" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:from_multiple_dicts"
```

### From a single dictionary

We can also pass a single dictionary which maps each corpus name to its token-to-frequency dictionary explicitly:

```python exec="true" source="above" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:from_single_dict"
```

### From a Polars dataframe

If we already have our corpora formatted as a dataframe, we can create a `Catalog` directly
from it. First, let's create a dataframe for our example data.

```python exec="true" source="above" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:build_dataframe"
```

To create a `Catalog`, we need to provide the column indicating the names of the tokens, the 
`token_col`, and the names of the columns indicating frequencies of tokens, the `freq_cols`. Each
frequency column becomes a corpus named after that column.

```python exec="true" source="above" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:from_dataframe"
```

### From a Narwhals-supported dataframe

WordLevel can create a `Catalog` from any [Narwhals]-supported dataframe, including pandas, DuckDB,
PySpark, and others.

```python exec="true" source="above" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:from_pandas"
```

!!! note
    Polars is the internal engine for WordLevel. This means that even if you provide a non-Polars dataframe, any dataframe you receive back from WordLevel will be a Polars dataframe. See the [Polars] documentation to learn more about how to manipulate such dataframes.

    If you pass a lazy non-Polars dataframe, it will be eagerly collected and materialized in memory when the `Catalog` is constructed.

### From corpora

Our corpora do not need to share a single dataframe. If each corpus is its own dataframe, with one
row per token and a column of frequencies, we can create a `Corpus` from each one and pass the
corpora to the `Catalog`. As with dictionaries, the `corpus_names` are listed in the same order as
the corpora.

```python exec="true" source="above" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:from_corpora"
```


## Working with a `Catalog`

Regardless of which constructor we use, the `Catalog` holds each corpus by name in its `corpora`.
Each corpus is represented as a [Polars] dataframe under the hood, with one row per token and its
frequency in that corpus. We can inspect the animals corpus:

<!-- Runs in the session but renders nothing: omitting `source` hides the block itself. -->
```python exec="true" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:display_config"
```

```python exec="true" source="material-block" result="text" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:inspect_animals"
```

And the cats corpus:

```python exec="true" source="material-block" result="text" session="constructing_catalogs"
--8<-- "snippets/cookbooks/constructing_catalogs.py:inspect_cats"
```

Each corpus holds only the tokens it was given. For example, "duck" is in the animals corpus but not
the cats corpus.


  [Polars]: https://pola.rs/
  [NLTK]: https://www.nltk.org/
  [spaCy]: https://spacy.io/ 
  [scikit-learn]: https://scikit-learn.org/
  [Narwhals]: https://narwhals-dev.github.io/narwhals/