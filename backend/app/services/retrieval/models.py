"""
Data models for search requests and retrieval results.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Input payload for semantic vector search."""

    query: str = Field(..., description="User query text to search for semantically")
    top_k: int | None = Field(default=None, ge=1, description="Number of results to retrieve")
    document_id: str | None = Field(default=None, description="Optional document ID to restrict search to")
    min_score: float | None = Field(default=None, ge=0.0, le=1.0, description="Minimum similarity score threshold")


class SearchResult(BaseModel):
    """A single retrieved chunk with its semantic similarity score.

    Supports both original model fields and alias properties for JSON serialization compatibility.
    """

    document_id: str = Field(..., description="ID of the parent document")
    filename: str = Field(..., description="Original filename of the parent document")
    page_number: int | None = Field(default=None, description="Source page number of the chunk (1-indexed)")
    chunk_index: int = Field(..., description="0-indexed position of chunk in document")
    text: str = Field(..., description="Extracted text chunk content")
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Semantic similarity score (higher is more similar)")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Metadata dictionary stored with the chunk")

    # API responses compatibility fields (from API ROUTES spec example)
    score: float | None = Field(default=None, description="Alias for similarity_score (score)")
    page: int | None = Field(default=None, description="Alias for page_number (page)")

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        if self.score is None:
            self.score = self.similarity_score
        if self.page is None:
            self.page = self.page_number


class RetrievalResponse(BaseModel):
    """Structured response containing all matching search results."""

    query: str = Field(..., description="Original search query text")
    top_k: int = Field(..., description="Effective top_k value used")
    results: list[SearchResult] = Field(..., description="List of search hits sorted by similarity descending")
    processing_time_ms: float = Field(..., ge=0.0, description="Query execution time in milliseconds")
