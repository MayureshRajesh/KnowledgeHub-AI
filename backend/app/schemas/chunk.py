"""
Pydantic schemas for chunking and embeddings.

Chunk data and embedding vectors are intentionally separated:
- ``ChunkMetadata`` carries all the text + metadata for a chunk.
- ``ChunkEmbedding`` carries only the vector, keyed by chunk ID.

Embeddings are internal implementation details and are never exposed
in API responses.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """A single text chunk with rich metadata.

    Designed to carry everything needed for vector DB storage
    (text, position, provenance, integrity hash) without coupling
    to embedding vectors.
    """

    chunk_id: str = Field(..., description="Unique chunk identifier (UUID)")
    document_id: str = Field(..., description="Parent document ID")
    filename: str = Field(..., description="Original filename for provenance")
    page_number: int | None = Field(
        default=None, description="Source page (1-indexed), None if unknown"
    )
    chunk_index: int = Field(..., ge=0, description="0-indexed position in document")
    text: str = Field(..., description="Chunk text content")
    start_char: int = Field(..., ge=0, description="Start character offset in full text")
    end_char: int = Field(..., ge=0, description="End character offset in full text")
    word_count: int = Field(..., ge=0, description="Number of words in chunk")
    checksum: str = Field(
        ..., description="SHA-256 hex digest of chunk text for integrity"
    )
    created_at: datetime = Field(..., description="UTC timestamp of chunk creation")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible metadata — stored alongside vectors in ChromaDB",
    )


class ChunkEmbedding(BaseModel):
    """Embedding vector for a chunk.

    Internal only — never included in API responses.
    Separated from ChunkMetadata so chunk data can exist
    independently of the embedding provider.
    """

    chunk_id: str = Field(..., description="References ChunkMetadata.chunk_id")
    embedding: list[float] = Field(..., description="Dense vector representation")
