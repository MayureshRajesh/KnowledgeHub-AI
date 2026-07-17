"""
Extraction service — facade over format-specific extractors.

Picks the right extractor by file extension, runs text extraction,
applies cleaning, and returns a uniform ``ExtractionResult``.
"""

from __future__ import annotations

from pathlib import Path

from app.core.logging import get_logger
from app.schemas.extraction import ExtractionResult, PageContent
from app.services.extraction.cleaner import TextCleaner
from app.services.extraction.exceptions import UnsupportedFormatError
from app.services.extraction.extractors import (
    BaseExtractor,
    DOCXExtractor,
    PDFExtractor,
)

logger = get_logger(__name__)


class ExtractionService:
    """Orchestrates document text extraction and cleaning.

    Maintains a registry of extractors keyed by file extension.
    New formats can be supported by registering additional extractors
    without modifying this class (OCP).
    """

    def __init__(self, cleaner: TextCleaner | None = None) -> None:
        self._cleaner = cleaner or TextCleaner()

        # Extractor registry — maps lowercase extension to extractor instance.
        self._extractors: dict[str, BaseExtractor] = {
            ".pdf": PDFExtractor(),
            ".docx": DOCXExtractor(),
        }

    def register_extractor(
        self, extension: str, extractor: BaseExtractor
    ) -> None:
        """Register a custom extractor for a file extension.

        This allows extending supported formats without modifying
        the service class itself.
        """
        self._extractors[extension.lower()] = extractor

    async def extract(
        self, file_path: Path, document_id: str, filename: str
    ) -> ExtractionResult:
        """Extract and clean text from a document.

        Args:
            file_path: Path to the document file on disk.
            document_id: Unique document identifier.
            filename: Original filename for provenance.

        Returns:
            A cleaned ``ExtractionResult`` with per-page content.

        Raises:
            UnsupportedFormatError: If no extractor is registered for
                the file's extension.
            ExtractionError: If extraction fails.
        """
        extension = Path(filename).suffix.lower()
        extractor = self._extractors.get(extension)

        if extractor is None:
            raise UnsupportedFormatError(extension)

        logger.info(
            "Extracting text: file=%s format=%s", filename, extension
        )

        # 1. Extract raw text.
        result = await extractor.extract(file_path, document_id, filename)

        # 2. Clean full text.
        cleaned_full_text = self._cleaner.clean(result.extracted_text)

        # 3. Clean per-page text.
        cleaned_pages: list[PageContent] = []
        for page in result.pages:
            cleaned_page_text = self._cleaner.clean(page.text)
            cleaned_pages.append(
                PageContent(
                    page_number=page.page_number,
                    text=cleaned_page_text,
                    char_count=len(cleaned_page_text),
                    metadata=page.metadata,
                )
            )

        # 4. Rebuild result with cleaned text.
        cleaned_result = ExtractionResult(
            document_id=result.document_id,
            filename=result.filename,
            page_count=result.page_count,
            total_characters=len(cleaned_full_text),
            extracted_text=cleaned_full_text,
            pages=cleaned_pages,
            metadata=result.metadata,
        )

        logger.info(
            "Extraction complete: file=%s pages=%d chars=%d",
            filename,
            cleaned_result.page_count,
            cleaned_result.total_characters,
        )
        return cleaned_result
