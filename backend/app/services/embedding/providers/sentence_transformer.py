"""
Sentence Transformer embedding provider.

Wraps ``sentence-transformers`` behind the ``EmbeddingProvider`` ABC.

Key design decisions:
- **Lazy loading**: The model is NOT loaded at construction time.
  It is loaded on the first ``embed_texts()`` call. This ensures
  tests and imports remain fast, and CI doesn't need the model.
- **Async via ``asyncio.to_thread()``**: SentenceTransformer's
  ``encode()`` is CPU-intensive and would block the FastAPI event loop.
  We offload it to a thread pool.
- **Batch encoding**: Uses the model's built-in batching for efficiency.
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger
from app.services.embedding.provider import EmbeddingProvider

logger = get_logger(__name__)


class SentenceTransformerProvider(EmbeddingProvider):
    """Embedding provider backed by the sentence-transformers library.

    Default model: ``all-MiniLM-L6-v2`` (384 dimensions, fast, good quality).
    Configurable via ``Settings.EMBEDDING_MODEL``.
    """

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.EMBEDDING_MODEL
        self._batch_size = settings.EMBEDDING_BATCH_SIZE
        # Lazy-loaded — set to None until first use.
        self._model: Any | None = None
        self._dimension: int | None = None

    def _load_model(self) -> None:
        """Load the model on first use (lazy initialization).

        This avoids:
        - Slow import times during app startup
        - Model download during test collection
        - Memory allocation when the service is constructed but not used
        """
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        logger.info("Loading embedding model: %s", self._model_name)
        self._model = SentenceTransformer(self._model_name)
        # Determine embedding dimension from a test encoding.
        test_embedding = self._model.encode(["test"], batch_size=1)
        self._dimension = len(test_embedding[0])
        logger.info(
            "Embedding model loaded: %s (dim=%d)",
            self._model_name,
            self._dimension,
        )

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings, offloading CPU work to a thread.

        Uses ``asyncio.to_thread()`` so the FastAPI event loop
        is never blocked by the encoding computation.
        """
        self._load_model()

        # Offload CPU-bound encoding to a worker thread.
        embeddings = await asyncio.to_thread(
            self._model.encode,
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )

        # Convert numpy arrays to plain Python lists for serialization.
        return [embedding.tolist() for embedding in embeddings]

    def get_dimension(self) -> int:
        """Return embedding dimensionality. Loads model if needed."""
        self._load_model()
        assert self._dimension is not None
        return self._dimension

    def get_model_name(self) -> str:
        """Return the configured model name."""
        return self._model_name
