"""
Embedding service — generates vector representations of text.

Depends on the ``EmbeddingProvider`` interface, NOT a concrete
implementation. This allows swapping embedding backends (local models,
API services) without modifying service logic.
"""

from __future__ import annotations

from app.core.logging import get_logger
from app.schemas.chunk import ChunkEmbedding, ChunkMetadata
from app.services.embedding.provider import EmbeddingProvider

logger = get_logger(__name__)


class EmbeddingService:
    """Generates embeddings via a pluggable provider.

    All embedding methods delegate to the injected ``EmbeddingProvider``.
    The service adds batching orchestration and structured output
    (e.g., ``ChunkEmbedding`` objects keyed by chunk ID).
    """

    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider

    async def embed_chunks(
        self, chunks: list[ChunkMetadata]
    ) -> list[ChunkEmbedding]:
        """Generate embeddings for a list of chunks.

        Args:
            chunks: Chunks with metadata (text is used for encoding).

        Returns:
            A list of ``ChunkEmbedding`` objects, one per chunk.
        """
        if not chunks:
            return []

        texts = [chunk.text for chunk in chunks]

        logger.info(
            "Embedding %d chunks with model=%s",
            len(texts),
            self._provider.get_model_name(),
        )

        embeddings = await self._provider.embed_texts(texts)

        result = [
            ChunkEmbedding(
                chunk_id=chunk.chunk_id,
                embedding=embedding,
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        logger.info("Embedding complete: %d vectors generated", len(result))
        return result

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string for similarity search.

        Args:
            query: The search query text.

        Returns:
            A dense vector representation of the query.
        """
        results = await self._provider.embed_texts([query])
        return results[0]

    async def embed_document(self, text: str) -> list[float]:
        """Embed an entire document's text as a single vector.

        Useful for document-level similarity comparisons.

        Args:
            text: Full document text.

        Returns:
            A dense vector representation of the document.
        """
        results = await self._provider.embed_texts([text])
        return results[0]
