"""Flask web application for the KJSIT Campus FAQ Chatbot."""

from __future__ import annotations

import logging
from typing import Any

from flask import Flask, jsonify, render_template, request

from config import Config
from rag import CampusRAG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(rag_engine: CampusRAG | None = None, sync_on_startup: bool = True) -> Flask:
    """Create and configure the Flask application."""
    Config.ensure_directories()

    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    if rag_engine is None:
        rag_engine = CampusRAG()

    if sync_on_startup:
        report = rag_engine.sync_documents()
        logger.info(
            "Startup sync complete: %d indexed, %d unchanged, %d unreadable, %d total chunks",
            len(report["indexed_files"]),
            len(report["skipped_unchanged"]),
            len(report["unreadable_files"]),
            report["total_chunks"],
        )
        for item in report["unreadable_files"]:
            logger.warning(
                "Unreadable PDF detected: %s (%s)",
                item["filename"],
                item["reason"],
            )

    app.extensions["rag"] = rag_engine

    @app.get("/")
    def index():
        """Render the KJSIT Campus FAQ Assistant chat interface."""
        rag: CampusRAG = app.extensions["rag"]
        return render_template(
            "index.html",
            documents=rag.get_indexed_documents(),
            unreadable_files=rag.last_sync_report.get("unreadable_files", []),
            groq_configured=Config.has_valid_groq_key(),
        )

    @app.get("/api/health")
    def health():
        """Return indexing status, available documents, and service readiness."""
        rag: CampusRAG = app.extensions["rag"]
        docs = rag.get_indexed_documents()
        return jsonify(
            {
                "status": "ok",
                "model": rag.groq_model,
                "embedding_model": rag.embedding_model_name,
                "groq_configured": Config.has_valid_groq_key() or rag._groq_client is not None,
                "total_chunks": rag._collection.count(),
                "documents": docs,
                "unreadable_files": rag.last_sync_report.get("unreadable_files", []),
            }
        )

    @app.post("/api/chat")
    def chat():
        """Answer a student question strictly from indexed KJSIT documents."""
        rag: CampusRAG = app.extensions["rag"]
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        question = payload.get("question")

        if not isinstance(question, str) or not question.strip():
            return jsonify({"error": "Please enter a non-empty question."}), 400

        question = question.strip()
        if len(question) > 1000:
            return (
                jsonify({"error": "Question is too long (maximum 1000 characters)."}),
                400,
            )

        try:
            result = rag.answer_question(question)
            return jsonify(
                {
                    "answer": result["answer"],
                    "sources": result["sources"],
                    "refused": result["refused"],
                }
            )
        except ValueError as exc:
            # Missing or invalid Groq API key configuration
            logger.error("Configuration error during chat: %s", exc)
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            logger.exception("Unexpected error during chat generation: %s", exc)
            return (
                jsonify(
                    {
                        "error": (
                            "Unable to generate a response right now. "
                            "Please verify your Groq API key and internet connection."
                        )
                    }
                ),
                502,
            )

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=Config.PORT, debug=Config.DEBUG)
