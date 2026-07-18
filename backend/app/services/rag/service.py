"""
RAG (Retrieval-Augmented Generation) service.

Orchestrates the full chat pipeline: retrieval → prompt building → Gemini generation.
Returns grounded answers with source citations and timing breakdown.
"""

from __future__ import annotations

import time

from fastapi import HTTPException

from app.core.config import Settings
from app.core.logging import get_logger
from app.services.gemini.service import GeminiService
from app.services.retrieval.service import RetrievalService
from app.services.rag.models import ChatResponse, ChatSource
from app.services.rag.prompt_builder import PromptBuilder

logger = get_logger(__name__)

_EMPTY_RETRIEVAL_ANSWER = "I couldn't find relevant information in the uploaded documents."


class RAGService:
    """Orchestrates retrieval-augmented generation for document Q&A.

    Coordinates RetrievalService (for semantic search) and GeminiService
    (for answer generation) into a single pipeline.
    """

    def __init__(
        self,
        settings: Settings,
        retrieval_service: RetrievalService,
        gemini_service: GeminiService,
    ) -> None:
        self._settings = settings
        self._retrieval = retrieval_service
        self._gemini = gemini_service

    async def chat(self, question: str, top_k: int = 5) -> ChatResponse:
        """Process a user question through the full RAG pipeline.

        Args:
            question: User's natural-language question.
            top_k: Number of relevant chunks to retrieve.

        Returns:
            ChatResponse with grounded answer, sources, and timing.

        Raises:
            HTTPException: 400 if question is empty.
        """
        if not question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        start_time = time.perf_counter()

        # ── Step 1: Retrieve relevant chunks ──────────────────────────
        retrieval_start = time.perf_counter()
        retrieval_response = await self._retrieval.retrieve(
            query=question,
            top_k=top_k,
        )
        retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000.0

        results = retrieval_response.results

        logger.info(
            "Retrieval complete: %d chunks found in %.1fms",
            len(results), retrieval_time_ms,
        )

        # ── Step 2: Handle empty retrieval (skip Gemini) ──────────────
        if not results:
            total_time_ms = (time.perf_counter() - start_time) * 1000.0
            logger.info("No relevant chunks found — skipping Gemini generation")
            return ChatResponse(
                answer=_EMPTY_RETRIEVAL_ANSWER,
                sources=[],
                retrieved_chunks=0,
                confidence=None,
                retrieval_time_ms=round(retrieval_time_ms, 1),
                generation_time_ms=0.0,
                processing_time_ms=round(total_time_ms, 1),
            )

        # ── Step 3: Build prompt ──────────────────────────────────────
        prompt = PromptBuilder.build(question=question, chunks=results)

        # ── Step 4: Generate answer via Gemini ────────────────────────
        generation_start = time.perf_counter()
        answer = await self._gemini.generate(prompt)
        generation_time_ms = (time.perf_counter() - generation_start) * 1000.0

        logger.info("Gemini generation complete in %.1fms", generation_time_ms)

        # ── Step 5: Build source citations ────────────────────────────
        sources = [
            ChatSource(
                document=result.filename,
                page=result.page_number,
                score=round(result.similarity_score, 4),
            )
            for result in results
        ]

        # ── Step 6: Compute confidence (average similarity) ──────────
        confidence = round(
            sum(r.similarity_score for r in results) / len(results), 4
        )

        total_time_ms = (time.perf_counter() - start_time) * 1000.0

        logger.info(
            "RAG pipeline complete: retrieval=%.1fms, generation=%.1fms, total=%.1fms",
            retrieval_time_ms, generation_time_ms, total_time_ms,
        )

        return ChatResponse(
            answer=answer,
            sources=sources,
            retrieved_chunks=len(results),
            confidence=confidence,
            retrieval_time_ms=round(retrieval_time_ms, 1),
            generation_time_ms=round(generation_time_ms, 1),
            processing_time_ms=round(total_time_ms, 1),
        )
