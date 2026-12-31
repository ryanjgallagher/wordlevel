from wordlevel.catalog.catalog import Catalog
from wordlevel.comparison.comparison import comp
from wordlevel.corpus.corpus import Corpus
from wordlevel.datasets.dataset import Dataset
from wordlevel.lexicons.lexicon import LexiconLoader, lex
from wordlevel.tokenization.patterns import NamedPattern, patterns
from wordlevel.tokenization.tokenizer import Tokenizer


try:
    from wordlevel._version import __version__
except ImportError:
    __version__ = "0.0.0"

__all__ = [
    "Catalog",
    "Corpus",
    "Dataset",
    "LexiconLoader",
    "NamedPattern",
    "Tokenizer",
    "__version__",
    "comp",
    "lex",
    "patterns",
]
