"""Flask API endpoint tests for the KJSIT Campus FAQ Chatbot."""

from __future__ import annotations

from types import SimpleNamespace

import pymupdf

from app import create_app
from config import Config
from rag import CampusRAG


def _create_pdf(path, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()


class _StubGroq:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **_kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


def _build_test_app(tmp_path, groq_reply: str | None = None, groq_key: str = ""):
    docs_dir = tmp_path / "docs"
    vs_dir = tmp_path / "vs"
    docs_dir.mkdir()
    _create_pdf(
        docs_dir / "examination_rules.pdf",
        "Minimum 75% attendance shall be compulsory for Theory, Tutorial and Practical sessions.",
    )
    client = _StubGroq(groq_reply) if groq_reply is not None else None
    rag = CampusRAG(
        documents_dir=docs_dir,
        vectorstore_dir=vs_dir,
        collection_name="test_flask_chat",
        groq_api_key=groq_key,
        groq_client=client,
    )
    return create_app(rag_engine=rag, sync_on_startup=True)


def test_home_page_renders(tmp_path) -> None:
    app = _build_test_app(tmp_path, groq_reply="ok")
    client = app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"KJSIT Campus FAQ Assistant" in resp.data
    assert b"examination_rules.pdf" in resp.data


def test_health_endpoint(tmp_path) -> None:
    app = _build_test_app(tmp_path, groq_reply="ok")
    client = app.test_client()
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["total_chunks"] >= 1
    assert data["documents"][0]["filename"] == "examination_rules.pdf"


def test_chat_rejects_empty_and_oversized_input(tmp_path) -> None:
    app = _build_test_app(tmp_path, groq_reply="ok")
    client = app.test_client()

    resp_empty = client.post("/api/chat", json={"question": "   "})
    assert resp_empty.status_code == 400

    resp_long = client.post("/api/chat", json={"question": "a" * 1001})
    assert resp_long.status_code == 400


def test_chat_missing_groq_key_returns_503(tmp_path) -> None:
    app = _build_test_app(tmp_path, groq_reply=None, groq_key="your_groq_api_key")
    client = app.test_client()

    resp = client.post(
        "/api/chat", json={"question": "What is the minimum attendance requirement?"}
    )
    assert resp.status_code == 503
    data = resp.get_json()
    assert "GROQ_API_KEY" in data["error"]


def test_chat_refuses_unrelated_question(tmp_path) -> None:
    app = _build_test_app(tmp_path, groq_reply="Should not be returned")
    client = app.test_client()

    resp = client.post("/api/chat", json={"question": "Who won the FIFA World Cup?"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["refused"] is True
    assert data["answer"] == Config.REFUSAL_MESSAGE
    assert data["sources"] == []


def test_chat_returns_grounded_answer_with_sources(tmp_path) -> None:
    app = _build_test_app(
        tmp_path,
        groq_reply="Minimum 75% attendance is compulsory for Theory, Tutorial and Practical sessions.",
    )
    client = app.test_client()

    resp = client.post(
        "/api/chat", json={"question": "What is the minimum attendance requirement?"}
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["refused"] is False
    assert "75%" in data["answer"]
    assert data["sources"][0]["filename"] == "examination_rules.pdf"
    assert data["sources"][0]["page"] == 1
