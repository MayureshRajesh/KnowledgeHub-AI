"""
Embedding provider abstraction.

Defines the ``EmbeddingProvider`` ABC that decouples the
``EmbeddingService`` from any specific embedding backend.

This allows swapping providers (Sentence Transformers, OpenAI,
VoyageAI, BGE, Instructor, Nomic, etc.) without changing the
service or any upstream code.
"""

from __future__ import annotations

import abc


class EmbeddingProvider(abc.ABC):
    """Abstract embedding provider interface.

    Concrete implementations wrap a specific embedding backend
    (local model, API service, etc.) behind a uniform interface.
    """

    @abc.abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            A list of dense vectors, one per input text.
        """

    @abc.abstractmethod
    def get_dimension(self) -> int:
        """Return the dimensionality of the embedding vectors."""

    @abc.abstractmethod
    def get_model_name(self) -> str:
        """Return the name/identifier of the embedding model."""
