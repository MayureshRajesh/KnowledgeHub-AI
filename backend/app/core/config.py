"""
Application configuration module.

Loads settings from environment variables and .env file
using Pydantic Settings for type-safe configuration management.
"""

from pathlib import Path

from pydantic import computed_field
from pydantic_settings import BaseSettings


# Resolve project root (backend/) relative to this file's location.
_BACKEND_DIR: Path = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # General
    PROJECT_NAME: str = "KnowledgeHub AI"
    VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # CORS
    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000"]

    # File uploads
    UPLOAD_DIR: str = str(_BACKEND_DIR / "uploads")
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: set[str] = {".pdf", ".docx"}
    ALLOWED_MIME_TYPES: set[str] = {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }

    # ChromaDB
    CHROMA_DB_PATH: str = str(_BACKEND_DIR / "chroma_db")

    # LLM Provider
    LLM_PROVIDER: str = ""
    GEMINI_API_KEY: str = ""

    # Gemini AI
    GOOGLE_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.0-flash"
    GEMINI_TEMPERATURE: float = 0.3

    # Chunking
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    CHUNKING_STRATEGY: str = "recursive"  # "fixed" or "recursive"

    # Embedding
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = 32

    # Vector DB
    VECTOR_DB_PATH: str = "./storage/chromadb"
    VECTOR_COLLECTION_NAME: str = "knowledgehub"
    TOP_K_RESULTS: int = 5
    SIMILARITY_THRESHOLD: float = 0.5

    @computed_field  # type: ignore[prop-decorator]
    @property
    def MAX_UPLOAD_SIZE_BYTES(self) -> int:
        """Maximum upload size in bytes, derived from the MB setting."""
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @computed_field  # type: ignore[prop-decorator]
    @property
    def UPLOAD_DIR_PATH(self) -> Path:
        """Resolved absolute Path for the upload directory."""
        return Path(self.UPLOAD_DIR).resolve()

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


def get_settings() -> Settings:
    """Return application settings instance."""
    return Settings()
