"""
Data models for the AI chat feature.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Input payload for the chat endpoint."""

    question: str = Field(..., description="User question to answer using uploaded documents")
    top_k: int = Field(default=5, ge=1, description="Number of relevant chunks to retrieve")


class ChatSource(BaseModel):
    """A single source citation returned alongside the AI answer."""

    document: str = Field(..., description="Original filename of the source document")
    page: int | None = Field(default=None, description="Page number where the content was found")
    score: float = Field(..., ge=0.0, le=1.0, description="Similarity score of the retrieved chunk")


class ChatResponse(BaseModel):
    """Structured response from the RAG chat pipeline."""

    answer: str = Field(..., description="AI-generated answer grounded in document context")
    sources: list[ChatSource] = Field(default_factory=list, description="Source citations for the answer")
    retrieved_chunks: int = Field(..., ge=0, description="Number of chunks retrieved from the vector store")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="Average similarity score across retrieved chunks")
    retrieval_time_ms: float = Field(..., ge=0.0, description="Time spent on semantic retrieval in milliseconds")
    generation_time_ms: float = Field(..., ge=0.0, description="Time spent on Gemini generation in milliseconds")
    processing_time_ms: float = Field(..., ge=0.0, description="Total end-to-end processing time in milliseconds")
