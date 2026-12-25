import pytest

from ragbot.chunking import build_chunks
from ragbot.config import DEFAULT_CORPUS_DIR
from ragbot.retriever import BM25Retriever, tokenize


@pytest.fixture(scope="module")
def retriever():
    return BM25Retriever(build_chunks(DEFAULT_CORPUS_DIR))


def docs(retriever, query, k=4):
    return [chunk.doc for chunk, _ in retriever.search(query, k)]


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("How do I request refunds?") == ["request", "refund"]


@pytest.mark.parametrize(
    "query, expected_doc, within",
    [
        # archive/api-v1.md legitimately outranks it: a built-in hazard
            ("How many times are failed webhooks retried?", "webhooks.md", 3),
        ("What is the API rate limit on the Business plan?", "api-reference.md", 2),
        ("How long are invoices kept?", "data-retention-and-export.md", 2),
        ("Does Orchard Ledger support SAML single sign-on?", "security-and-privacy.md", 2),
        ("How do I apply reverse charge to an EU customer?", "taxes-and-currencies.md", 1),
    ],
)
def test_expected_document_is_ranked_high(retriever, query, expected_doc, within):
    assert expected_doc in docs(retriever, query, within)


def test_refund_question_retrieves_current_and_archived_docs(retriever):
    found = docs(retriever, "What is the refund window for monthly plans?", 4)
    assert "billing-and-refunds.md" in found
    assert "archive/pricing-2025.md" in found


def test_query_with_no_matching_terms_returns_nothing(retriever):
    assert retriever.search("zzzz qqqq", 4) == []


def test_results_are_sorted_by_score(retriever):
    scores = [s for _, s in retriever.search("invoice email limit per day", 5)]
    assert scores == sorted(scores, reverse=True)
