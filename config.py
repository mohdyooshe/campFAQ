"""Configuration settings for the KJSIT Campus FAQ Chatbot."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Central configuration loaded from environment variables with sensible defaults."""

    BASE_DIR: Path = BASE_DIR
    DOCUMENTS_DIR: Path = Path(
        os.getenv("DOCUMENTS_DIR", str(BASE_DIR / "data" / "college_documents"))
    )
    VECTORSTORE_DIR: Path = Path(
        os.getenv("VECTORSTORE_DIR", str(BASE_DIR / "vectorstore"))
    )

    # Groq LLM Settings
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    GROQ_TEMPERATURE: float = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
    GROQ_MAX_TOKENS: int = int(os.getenv("GROQ_MAX_TOKENS", "700"))

    # Embedding & ChromaDB Settings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
    CHROMA_COLLECTION_NAME: str = os.getenv(
        "CHROMA_COLLECTION_NAME", "kjsit_college_documents"
    ).strip()

    # Chunking & Retrieval Settings
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "900"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    TOP_K: int = int(os.getenv("TOP_K", "6"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.32"))
    MIN_GROUNDING_OVERLAP: float = float(os.getenv("MIN_GROUNDING_OVERLAP", "0.15"))

    # Flask Server Settings
    PORT: int = int(os.getenv("PORT", "5000"))
    DEBUG: bool = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    # Exact Refusal Message required when answer is unavailable or irrelevant
    REFUSAL_MESSAGE: str = (
        "I don't know. The required information was not found in the available college documents."
    )

    @classmethod
    def ensure_directories(cls) -> None:
        """Ensure required data and vectorstore directories exist."""
        cls.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        cls.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def has_valid_groq_key(cls) -> bool:
        """Check whether a non-placeholder Groq API key is configured."""
        return bool(cls.GROQ_API_KEY) and cls.GROQ_API_KEY not in {
            "your_groq_api_key",
            "your_groq_api_key_here",
        }
