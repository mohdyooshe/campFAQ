"""Unit and integration tests for the KJSIT Campus FAQ RAG pipeline."""

from __future__ import annotations

from types import SimpleNamespace

import pymupdf
import pytest

from config import Config
from rag import (
    CampusRAG,
    RetrievedChunk,
    chunk_text,
    clean_extracted_text,
    extract_pdf_pages,
)


def _create_sample_pdf(path, pages_text: list[str]) -> None:
    """Create a real multi-page PDF file for testing using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()


class _FakeGroqClient:
    """Deterministic stub simulating Groq chat completions for offline tests."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_messages = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.last_messages = kwargs.get("messages")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


def test_clean_extracted_text_normalizes_whitespace() -> None:
    raw = "Line   one\x00with\ttabs\r\n\r\n\r\nLine two   "
    cleaned = clean_extracted_text(raw)
    assert cleaned == "Line one with tabs\n\nLine two"


def test_chunk_text_respects_size_and_overlap() -> None:
    sample = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(sample, chunk_size=300, chunk_overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    # Overlap means trailing words of chunk 0 appear at start of chunk 1
    tail_words = chunks[0].split()[-3:]
    assert any(w in chunks[1] for w in tail_words)


def test_extract_pdf_pages_reports_empty_and_corrupt(tmp_path) -> None:
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    pages, err = extract_pdf_pages(empty_pdf)
    assert pages == []
    assert err is not None and "empty" in err.lower()

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_text("not a real pdf", encoding="utf-8")
    pages, err = extract_pdf_pages(corrupt_pdf)
    assert pages == []
    assert err is not None


def test_extract_pdf_pages_reads_page_numbers(tmp_path) -> None:
    pdf_path = tmp_path / "policy.pdf"
    _create_sample_pdf(
        pdf_path,
        [
            "Minimum 75 percent attendance is mandatory for all theory and practical courses.",
            "Library remains open from 8:00 AM to 7:00 PM on regular working days.",
        ],
    )
    pages, err = extract_pdf_pages(pdf_path)
    assert err is None
    assert len(pages) == 2
    assert pages[0][0] == 1
    assert "75 percent attendance" in pages[0][1]
    assert pages[1][0] == 2
    assert "8:00 AM to 7:00 PM" in pages[1][1]


def test_sync_documents_persists_and_reports_unreadable(tmp_path) -> None:
    docs_dir = tmp_path / "docs"
    vs_dir = tmp_path / "vectorstore"
    docs_dir.mkdir()

    _create_sample_pdf(
        docs_dir / "exam_policy.pdf",
        ["Minimum 75% attendance is compulsory for keeping the term at KJSIT."],
    )
    (docs_dir / "broken.pdf").write_bytes(b"corrupted bytes")

    rag1 = CampusRAG(
        documents_dir=docs_dir,
        vectorstore_dir=vs_dir,
        collection_name="test_sync",
    )
    report1 = rag1.sync_documents()

    assert len(report1["indexed_files"]) == 1
    assert report1["indexed_files"][0]["filename"] == "exam_policy.pdf"
    assert len(report1["unreadable_files"]) == 1
    assert report1["unreadable_files"][0]["filename"] == "broken.pdf"
    assert report1["total_chunks"] >= 1

    # Simulate application restart pointing to the same persistent vectorstore
    rag2 = CampusRAG(
        documents_dir=docs_dir,
        vectorstore_dir=vs_dir,
        collection_name="test_sync",
    )
    report2 = rag2.sync_documents()
    assert "exam_policy.pdf" in report2["skipped_unchanged"]
    assert report2["total_chunks"] == report1["total_chunks"]


def test_unrelated_and_ambiguous_questions_refuse(tmp_path) -> None:
    docs_dir = tmp_path / "docs"
    vs_dir = tmp_path / "vectorstore"
    docs_dir.mkdir()

    _create_sample_pdf(
        docs_dir / "exam_policy.pdf",
        [
            "Continuous Assessment carries 40% weightage and End Semester Exam carries 60%. "
            "Minimum 75% attendance is mandatory for all courses."
        ],
    )

    rag = CampusRAG(
        documents_dir=docs_dir,
        vectorstore_dir=vs_dir,
        collection_name="test_refusal",
        groq_client=_FakeGroqClient("Should never be called for unrelated query"),
    )
    rag.sync_documents()

    unrelated = rag.answer_question("Who won the FIFA World Cup?")
    assert unrelated["refused"] is True
    assert unrelated["answer"] == Config.REFUSAL_MESSAGE
    assert unrelated["sources"] == []

    ambiguous = rag.answer_question("Tell me about the rules.")
    assert ambiguous["refused"] is True
    assert ambiguous["answer"] == Config.REFUSAL_MESSAGE
    assert ambiguous["sources"] == []


def test_answerable_question_returns_grounded_answer_and_sources(tmp_path) -> None:
    docs_dir = tmp_path / "docs"
    vs_dir = tmp_path / "vectorstore"
    docs_dir.mkdir()

    _create_sample_pdf(
        docs_dir / "library_rules.pdf",
        [
            "KJSIT Library is open from 8.00 a.m. to 7.00 p.m. on regular college working days, "
            "and from 10.00 a.m. to 5.00 p.m. on holidays during examination only."
        ],
    )

    fake_reply = (
        "On regular college working days, the KJSIT Library is open from 8.00 a.m. to 7.00 p.m., "
        "and on holidays during examinations from 10.00 a.m. to 5.00 p.m."
    )
    rag = CampusRAG(
        documents_dir=docs_dir,
        vectorstore_dir=vs_dir,
        collection_name="test_answerable",
        groq_client=_FakeGroqClient(fake_reply),
    )
    rag.sync_documents()

    result = rag.answer_question("What are the library timings?")
    assert result["refused"] is False
    assert "8.00 a.m. to 7.00 p.m." in result["answer"]
    assert result["sources"]
    assert result["sources"][0]["filename"] == "library_rules.pdf"
    assert result["sources"][0]["page"] == 1


def test_grounding_rejects_hallucinated_numbers(tmp_path) -> None:
    rag = CampusRAG(
        documents_dir=tmp_path / "docs",
        vectorstore_dir=tmp_path / "vs",
        collection_name="test_grounding",
    )
    chunks = [
        RetrievedChunk(
            text="Minimum 75% attendance is required for theory and practical sessions.",
            source="exam_rules.pdf",
            page=3,
            similarity=0.80,
        )
    ]
    is_ok, ans = rag._verify_grounding(
        "Students need 95% attendance and must pay Rs. 50000 penalty.",
        chunks,
    )
    assert is_ok is False
    assert ans == Config.REFUSAL_MESSAGE
