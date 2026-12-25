import pytest

from ragbot.chunking import build_chunks, parse_front_matter, window_text
from ragbot.config import DEFAULT_CORPUS_DIR


def test_front_matter_is_parsed_and_removed():
    meta, body = parse_front_matter("---\nstatus: archived\nupdated: 2025-01-01\n---\n# Title\n\nText")
    assert meta == {"status": "archived", "updated": "2025-01-01"}
    assert body.startswith("# Title")


def test_window_respects_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(50))
    pieces = window_text(text, chunk_words=20, overlap=5)
    assert [len(p.split()) for p in pieces] == [20, 20, 20]
    assert pieces[0].split()[-5:] == pieces[1].split()[:5]


def test_window_keeps_line_breaks():
    pieces = window_text("- one\n- two\n- three", chunk_words=50, overlap=0)
    assert pieces == ["- one\n- two\n- three"]


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        build_chunks(DEFAULT_CORPUS_DIR, chunk_words=10, chunk_overlap=10)


def test_chunk_ids_are_unique_and_sized():
    chunks = build_chunks(DEFAULT_CORPUS_DIR, chunk_words=60, chunk_overlap=10)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(len(c.text.split()) <= 60 for c in chunks)


def test_archived_docs_can_be_excluded():
    with_archived = build_chunks(DEFAULT_CORPUS_DIR, include_archived=True)
    without = build_chunks(DEFAULT_CORPUS_DIR, include_archived=False)
    assert any(c.status == "archived" for c in with_archived)
    assert not any(c.status == "archived" for c in without)
    assert {c.doc for c in with_archived if c.status == "archived"} == {
        "archive/api-v1.md",
        "archive/pricing-2025.md",
    }


def test_section_is_attached_to_chunk():
    chunks = build_chunks(DEFAULT_CORPUS_DIR)
    refund = [c for c in chunks if c.doc == "billing-and-refunds.md" and "within 14 days" in c.text]
    assert refund and refund[0].section == "Refund policy"
