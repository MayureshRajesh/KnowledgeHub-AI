"""
Embedding service package.

Re-exports the public API so consumers can write::

    from app.services.embedding import EmbeddingService, EmbeddingProvider
"""

from app.services.embedding.provider import EmbeddingProvider
from app.services.embedding.service import EmbeddingService

__all__ = ["EmbeddingProvider", "EmbeddingService"]
