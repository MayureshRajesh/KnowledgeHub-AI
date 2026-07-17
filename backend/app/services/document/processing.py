"""
Document processing orchestrator.

Separated from ``DocumentService`` (CRUD) to maintain single-responsibility:
- ``DocumentService`` handles upload, list, delete, metadata.
- ``DocumentProcessingService`` handles the AI pipeline:
  Extract → Clean → Chunk Metadata → Chunk → Embed → Ready.

This class knows nothing about HTTP, file storage, or metadata persistence.
It operates purely on file paths and returns structured results.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from app.core.logging import get_logger
from app.schemas.chunk import ChunkEmbedding, ChunkMetadata
from app.schemas.extraction import ExtractionResult
from app.services.chunking import ChunkingService
from app.services.embedding import EmbeddingService
from app.services.extraction import ExtractionService
from app.services.extraction.exceptions import ExtractionError
from app.services.vectorstore.service import VectorStoreService

logger = get_logger(__name__)


@dataclass
class ProcessingResult:
    """Internal result of the processing pipeline.

    Contains everything needed for downstream consumers (e.g., vector
    store ingestion) but is NOT directly serialized to API responses.
    The API layer picks only the stats it needs.
    """

    document_id: str
    extraction_result: ExtractionResult
    chunks: list[ChunkMetadata] = field(default_factory=list)
    embeddings: list[ChunkEmbedding] = field(default_factory=list)
    processing_time_ms: float = 0.0


class DocumentProcessingService:
    """Orchestrates the full document intelligence pipeline.

    Pipeline stages:
    1. Extract text (PDF/DOCX → structured pages)
    2. Clean text (Unicode, whitespace, control chars)
    3. Chunk (split into overlapping segments with metadata)
    4. Embed (generate dense vectors via provider)
    5. Vector Storage (store text, embeddings, and metadata in ChromaDB)

    Each stage is handled by a dedicated service, injected via
    the constructor for testability and SOLID compliance.
    """

    def __init__(
        self,
        extraction_service: ExtractionService,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingService,
        vectorstore_service: VectorStoreService | None = None,
    ) -> None:
        self._extraction = extraction_service
        self._chunking = chunking_service
        self._embedding = embedding_service
        self._vectorstore = vectorstore_service

    async def process_document(
        self,
        file_path: Path,
        document_id: str,
        filename: str,
    ) -> ProcessingResult:
        """Run the full processing pipeline on a document.

        Args:
            file_path: Absolute path to the document on disk.
            document_id: Unique document identifier.
            filename: Original filename for provenance metadata.

        Returns:
            A ``ProcessingResult`` with extraction output, chunks,
            embeddings, and timing stats.

        Raises:
            ExtractionError: If text extraction fails.
            Exception: Propagated from chunking or embedding stages.
        """
        start_time = time.perf_counter()

        logger.info(
            "Processing started: document=%s file=%s",
            document_id,
            filename,
        )

        # Stage 1: Extract and clean text.
        extraction_result = await self._extraction.extract(
            file_path, document_id, filename
        )

        if not extraction_result.extracted_text.strip():
            raise ExtractionError(
                f"No text could be extracted from '{filename}'"
            )

        # Stage 2: Chunk the extracted text.
        chunks = self._chunking.chunk_document(extraction_result)

        # Stage 3: Generate embeddings for all chunks.
        embeddings = await self._embedding.embed_chunks(chunks)

        # Stage 4: Store chunks and embeddings in ChromaDB if available.
        if self._vectorstore is not None:
            await self._vectorstore.add_chunks(chunks, embeddings)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "Processing complete: document=%s chunks=%d indexed=True time=%.1fms",
            document_id,
            len(chunks),
            elapsed_ms,
        )

        return ProcessingResult(
            document_id=document_id,
            extraction_result=extraction_result,
            chunks=chunks,
            embeddings=embeddings,
            processing_time_ms=elapsed_ms,
        )

    @property
    def vectorstore(self) -> VectorStoreService:
        """Expose the injected VectorStoreService."""
        return self._vectorstore
