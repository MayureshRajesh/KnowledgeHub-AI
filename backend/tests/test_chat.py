"""
Tests for the AI chat (RAG) pipeline.

Covers prompt building, the full chat flow, empty retrieval,
citation formatting, confidence calculation, and Gemini failure handling.
All external dependencies (RetrievalService, GeminiService) are mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from app.core.config import Settings
from app.services.gemini.service import GeminiService
from app.services.rag.models import ChatResponse, ChatSource
from app.services.rag.prompt_builder import PromptBuilder
from app.services.rag.service import RAGService
from app.services.retrieval.models import RetrievalResponse, SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_search_result(
    filename: str = "test.pdf",
    page_number: int | None = 3,
    chunk_index: int = 0,
    text: str = "Sample chunk text.",
    similarity_score: float = 0.90,
) -> SearchResult:
    """Build a minimal SearchResult for test fixtures."""
    return SearchResult(
        document_id="doc-1",
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        similarity_score=similarity_score,
    )


def _make_retrieval_response(
    results: list[SearchResult] | None = None,
    query: str = "test question",
) -> RetrievalResponse:
    """Build a RetrievalResponse wrapping the given results."""
    if results is None:
        results = [_make_search_result()]
    return RetrievalResponse(
        query=query,
        top_k=5,
        results=results,
        processing_time_ms=50.0,
    )


def _build_rag_service(
    retrieval_response: RetrievalResponse | None = None,
    gemini_answer: str = "Mocked Gemini answer.",
    gemini_side_effect: Exception | None = None,
) -> RAGService:
    """Create a RAGService with mocked dependencies."""
    settings = Settings(GOOGLE_API_KEY="test-key")

    mock_retrieval = AsyncMock()
    mock_retrieval.retrieve.return_value = (
        retrieval_response or _make_retrieval_response()
    )

    mock_gemini = AsyncMock(spec=GeminiService)
    if gemini_side_effect:
        mock_gemini.generate.side_effect = gemini_side_effect
    else:
        mock_gemini.generate.return_value = gemini_answer

    return RAGService(
        settings=settings,
        retrieval_service=mock_retrieval,
        gemini_service=mock_gemini,
    )


# ---------------------------------------------------------------------------
# PromptBuilder Tests
# ---------------------------------------------------------------------------

class TestPromptBuilder:
    """Tests for the isolated prompt builder."""

    def test_formats_chunks_with_metadata(self) -> None:
        """Prompt includes numbered chunks with filename, page, and the question."""
        chunks = [
            _make_search_result(filename="doc_a.pdf", page_number=5, text="Alpha content."),
            _make_search_result(filename="doc_b.pdf", page_number=12, text="Beta content."),
        ]
        prompt = PromptBuilder.build(question="What is alpha?", chunks=chunks)

        # Chunks are numbered
        assert "[1]" in prompt
        assert "[2]" in prompt
        # Source metadata present
        assert "doc_a.pdf" in prompt
        assert "Page 5" in prompt
        assert "doc_b.pdf" in prompt
        assert "Page 12" in prompt
        # Chunk content included
        assert "Alpha content." in prompt
        assert "Beta content." in prompt
        # Question included
        assert "What is alpha?" in prompt
        # System instruction present
        assert "KnowledgeHub AI" in prompt

    def test_formats_chunk_without_page(self) -> None:
        """Chunks with no page number show only the filename."""
        chunks = [_make_search_result(filename="notes.pdf", page_number=None, text="Chunk text.")]
        prompt = PromptBuilder.build(question="Test?", chunks=chunks)

        assert "notes.pdf" in prompt
        assert "Page" not in prompt

    def test_empty_chunks(self) -> None:
        """Empty chunk list produces a prompt with a fallback context message."""
        prompt = PromptBuilder.build(question="Anything?", chunks=[])

        assert "No context provided" in prompt
        assert "Anything?" in prompt


# ---------------------------------------------------------------------------
# RAGService Tests
# ---------------------------------------------------------------------------

class TestRAGService:
    """Tests for the RAG orchestration service."""

    @pytest.mark.asyncio
    async def test_chat_success(self) -> None:
        """Full pipeline returns a valid ChatResponse with answer, sources, and timing."""
        results = [
            _make_search_result(filename="iso.pdf", page_number=5, similarity_score=0.92),
            _make_search_result(filename="iso.pdf", page_number=6, similarity_score=0.88),
        ]
        service = _build_rag_service(
            retrieval_response=_make_retrieval_response(results),
            gemini_answer="According to ISO, leadership shall...",
        )
        response = await service.chat(question="What is leadership?", top_k=5)

        assert isinstance(response, ChatResponse)
        assert response.answer == "According to ISO, leadership shall..."
        assert response.retrieved_chunks == 2
        assert len(response.sources) == 2
        assert response.processing_time_ms >= 0
        assert response.retrieval_time_ms >= 0
        assert response.generation_time_ms >= 0

    @pytest.mark.asyncio
    async def test_empty_retrieval_returns_fallback(self) -> None:
        """No chunks → returns fallback answer, empty sources, and null confidence."""
        service = _build_rag_service(
            retrieval_response=_make_retrieval_response(results=[]),
        )
        response = await service.chat(question="Unknown topic?")

        assert "couldn't find" in response.answer.lower()
        assert response.sources == []
        assert response.retrieved_chunks == 0
        assert response.confidence is None
        assert response.generation_time_ms == 0.0

    @pytest.mark.asyncio
    async def test_empty_retrieval_skips_gemini(self) -> None:
        """Gemini must NOT be called when retrieval returns zero chunks."""
        service = _build_rag_service(
            retrieval_response=_make_retrieval_response(results=[]),
        )
        await service.chat(question="Anything?")

        # Verify Gemini was never invoked
        service._gemini.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_question_raises_400(self) -> None:
        """Blank question raises HTTPException with status 400."""
        service = _build_rag_service()

        with pytest.raises(HTTPException) as exc_info:
            await service.chat(question="   ")

        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_gemini_failure_propagates(self) -> None:
        """Gemini API error is propagated as HTTPException."""
        service = _build_rag_service(
            gemini_side_effect=HTTPException(status_code=502, detail="Gemini failed"),
        )

        with pytest.raises(HTTPException) as exc_info:
            await service.chat(question="Valid question")

        assert exc_info.value.status_code == 502


# ---------------------------------------------------------------------------
# Citation Tests
# ---------------------------------------------------------------------------

class TestCitationFormatting:
    """Tests for source citation mapping."""

    @pytest.mark.asyncio
    async def test_citations_map_correctly(self) -> None:
        """Sources correctly map document, page, and score from SearchResult."""
        results = [
            _make_search_result(filename="report.pdf", page_number=10, similarity_score=0.95),
            _make_search_result(filename="guide.docx", page_number=None, similarity_score=0.82),
        ]
        service = _build_rag_service(
            retrieval_response=_make_retrieval_response(results),
        )
        response = await service.chat(question="Test question")

        assert response.sources[0].document == "report.pdf"
        assert response.sources[0].page == 10
        assert response.sources[0].score == 0.95

        assert response.sources[1].document == "guide.docx"
        assert response.sources[1].page is None
        assert response.sources[1].score == 0.82


# ---------------------------------------------------------------------------
# Confidence Tests
# ---------------------------------------------------------------------------

class TestConfidence:
    """Tests for the confidence (average similarity) calculation."""

    @pytest.mark.asyncio
    async def test_confidence_is_average_similarity(self) -> None:
        """Confidence equals the mean of all retrieved similarity scores."""
        results = [
            _make_search_result(similarity_score=0.90),
            _make_search_result(similarity_score=0.80),
        ]
        service = _build_rag_service(
            retrieval_response=_make_retrieval_response(results),
        )
        response = await service.chat(question="Test")

        # (0.90 + 0.80) / 2 = 0.85
        assert response.confidence == 0.85

    @pytest.mark.asyncio
    async def test_confidence_single_chunk(self) -> None:
        """Confidence with a single chunk equals that chunk's score."""
        results = [_make_search_result(similarity_score=0.93)]
        service = _build_rag_service(
            retrieval_response=_make_retrieval_response(results),
        )
        response = await service.chat(question="Test")

        assert response.confidence == 0.93
