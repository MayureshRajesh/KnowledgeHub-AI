"""
Chunking service — delegates to a pluggable ``ChunkingStrategy``.

The service is a thin orchestrator: it takes an ``ExtractionResult``
and delegates the actual splitting to whichever strategy was injected
at construction time.
"""

from __future__ import annotations

from app.core.logging import get_logger
from app.schemas.chunk import ChunkMetadata
from app.schemas.extraction import ExtractionResult
from app.services.chunking.strategies import ChunkingStrategy

logger = get_logger(__name__)


class ChunkingService:
    """Orchestrates text chunking using a pluggable strategy.

    The strategy is injected via the constructor (Strategy pattern)
    and can be swapped at the DI layer without modifying this class.
    """

    def __init__(self, strategy: ChunkingStrategy) -> None:
        self._strategy = strategy

    def chunk_document(
        self, extraction_result: ExtractionResult
    ) -> list[ChunkMetadata]:
        """Split an extraction result into chunks.

        Uses the per-page content from the extraction result to
        map each chunk to its source page number.

        Args:
            extraction_result: Output from the extraction service.

        Returns:
            A list of ``ChunkMetadata`` objects with full provenance.
        """
        chunks = self._strategy.chunk(
            text=extraction_result.extracted_text,
            document_id=extraction_result.document_id,
            filename=extraction_result.filename,
            pages=extraction_result.pages,
        )

        logger.info(
            "Chunking complete: document=%s chunks=%d",
            extraction_result.document_id,
            len(chunks),
        )
        return chunks
