"""What the API reference contains, in the order the sidebar shows it.

This is the file to edit when the public API grows. Everything else in the package is machinery
for turning the tree below into markdown files and a navigation block.
"""

from __future__ import annotations

from .tree import (
    SUMMARY_TABLE,
    Overview,
    Section,
    class_page,
    classes,
    methods,
    page,
    sections_per,
)


CATALOG = "wordlevel.catalog.catalog.Catalog"
PLOTTER = "wordlevel.plots.plotter.Plotter"
COMPARISON_EXPR = "wordlevel.comparison.comparison.ComparisonExpr"
COMPARISON = "wordlevel.comparison.comparison.Comparison"
COMPARISON_MODULE = "wordlevel.comparison.comparison"
SCORER = "wordlevel.comparison.score.ComparisonScorer"
EXCLUDER = "wordlevel.comparison.exclude.ComparisonExcluder"
TOKENIZER = "wordlevel.tokenization.tokenizer.Tokenizer"
TOKENIZER_TEXT = "wordlevel.tokenization.text.TokenizerText"
TOKENIZER_SEGMENTER = "wordlevel.tokenization.segment.TokenizerSegmenter"
TOKENIZER_TOKEN = "wordlevel.tokenization.token.TokenizerToken"
NAMED_PATTERNS = "wordlevel.tokenization.patterns.NamedPatterns"
NAMED_PATTERN = "wordlevel.tokenization.patterns.NamedPattern"
LEXICONS = "wordlevel.lexicons.lexicon.LexiconLoader"
LEXICON = "wordlevel.lexicons.core.load.Lexicon"

# Where the generated tree lives, relative to the docs directory
API_DIR = "documentation/api"

# The loader's methods that load a lexicon, as opposed to managing the ones already cached. Each
# is one lexicon, so they are told apart by returning one.
LEXICON_RETURNS = "Lexicon"
LEXICON_METHODS = methods(LEXICONS, returns=LEXICON_RETURNS, title="lex.{name}", slug="verbatim")


API: tuple[Section, ...] = (
    Section(
        "Catalog",
        index=Overview(CATALOG),
        children=(
            Section(
                "Construct",
                index=SUMMARY_TABLE,
                children=(methods(CATALOG, prefix="from_", title="Catalog.{name}"),),
            ),
            Section(
                "Manipulate",
                index=SUMMARY_TABLE,
                children=(methods(CATALOG, prefix="with_", title="Catalog.{name}"),),
            ),
            Section(
                "Plot",
                index=SUMMARY_TABLE,
                children=(methods(PLOTTER, title="Catalog.plot.{name}"),),
            ),
        ),
    ),
    Section(
        "Comparison",
        index=Overview(COMPARISON_EXPR),
        children=(
            page(f"{COMPARISON_MODULE}.comp", title="wordlevel.comp", nav_label="Construct"),
            Section(
                "Manipulate",
                index=SUMMARY_TABLE,
                children=(methods(COMPARISON_EXPR, title="ComparisonExpr.{name}"),),
            ),
            Section(
                "Score",
                index=SUMMARY_TABLE,
                children=(methods(SCORER, title="ComparisonExpr.score.{name}"),),
            ),
            Section(
                "Exclude",
                index=SUMMARY_TABLE,
                children=(methods(EXCLUDER, title="ComparisonExpr.exclude.{name}"),),
            ),
            page(COMPARISON, nav_label="Result"),
        ),
    ),
    Section(
        "Tokenizer",
        index=Overview(TOKENIZER),
        children=(
            Section(
                "Text",
                index=SUMMARY_TABLE,
                children=(methods(TOKENIZER_TEXT, title="Tokenizer.text.{name}"),),
            ),
            Section(
                "Segment",
                index=SUMMARY_TABLE,
                children=(methods(TOKENIZER_SEGMENTER, title="Tokenizer.segment.{name}"),),
            ),
            Section(
                "Token",
                index=SUMMARY_TABLE,
                children=(methods(TOKENIZER_TOKEN, title="Tokenizer.token.{name}"),),
            ),
        ),
    ),
    Section(
        "Patterns",
        index=None,
        children=(
            Section(
                "Pre-defined",
                index=SUMMARY_TABLE,
                children=(methods(NAMED_PATTERNS, title="patterns.{name}"),),
            ),
            page(NAMED_PATTERN),
        ),
    ),
    Section(
        "Lexicons",
        index=None,
        children=(
            Section("Off-the-shelf", index=SUMMARY_TABLE, children=(LEXICON_METHODS,)),
            class_page(LEXICONS, exclude=LEXICON_METHODS),
            page(LEXICON),
        ),
    ),
    Section(
        "Configuration",
        index=None,
        children=(
            Section(
                "Plots",
                index=SUMMARY_TABLE,
                children=(classes("wordlevel.configs"),),
            ),
            # One sub-section per lexicon, holding that lexicon's parameter types. Both halves of
            # the naming are set by `lexicons/processor.py`, which writes each lexicon's types to
            # `types/{name.lower()}.py` as `{Name}{Parameter}` - so labMT gives types/labmt.py,
            # giving labMTLanguage, giving a page titled "Language".
            Section(
                "Lexicons",
                index=None,
                children=(
                    sections_per(
                        LEXICONS,
                        module="wordlevel.lexicons.types.{lower}",
                        returns=LEXICON_RETURNS,
                        strip_prefix=True,
                        slug="verbatim",
                    ),
                ),
            ),
        ),
    ),
    Section(
        "Types",
        index=SUMMARY_TABLE,
        children=(
            page("wordlevel.tokenization.state.ApplyToGuarded"),
            page("wordlevel.catalog.constructors.DictOfFreqs"),
            page("wordlevel.comparison.core.exclude.ExcludeCorpus"),
            page("wordlevel.catalog.constructors.ListOfFreqs"),
            page("wordlevel.tokenization.text.NormalizationForm"),
            page("wordlevel.comparison.core.normalization.NormalizeBy"),
            page("wordlevel.comparison.core.exclude.RankTies"),
            page("wordlevel.comparison.core.score.lexicon.ScoredInOneLexicon"),
        ),
    ),
)
