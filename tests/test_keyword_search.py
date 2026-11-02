"""Unit tests for the hand-written BM25 keyword search."""
from keyword_search import BM25, stem, tokenize


def test_stem_handles_plurals_and_suffixes():
    assert stem("fines") == "fine"
    assert stem("penalties") == "penalty"
    assert stem("prohibited") == stem("prohibition") == "prohibit"


def test_stem_leaves_short_words_and_numbers_alone():
    assert stem("act") == "act"
    assert stem("2024") == "2024"


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the fine for a deployer?") == ["fine", "deployer"]


def test_bm25_ranks_the_matching_document_first():
    docs = ["penalties and fines for operators", "definitions of a deployer", "transparency obligations"]
    scores = BM25(docs).scores("maximum fine")
    assert scores.index(max(scores)) == 0
    assert scores[2] == 0


def test_bm25_rare_terms_score_higher_than_common_ones():
    docs = ["fine fine article", "article one", "article two", "article three"]
    bm = BM25(docs)
    assert bm.idf[stem("fine")] > bm.idf[stem("article")]


def test_bm25_empty_query_scores_zero():
    assert BM25(["anything at all"]).scores("the of and") == [0.0]
