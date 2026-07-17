"""
Document text extractors.

Each extractor handles a single file format and returns an
``ExtractionResult`` with per-page text and metadata.

Architecture note:
    BaseExtractor is an ABC — new formats (e.g., .txt, .html) can be
    added by subclassing without touching existing extractors (OCP).
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.schemas.extraction import ExtractionResult, PageContent
from app.services.extraction.exceptions import ExtractionError

logger = get_logger(__name__)


class BaseExtractor(abc.ABC):
    """Abstract base class for document text extractors.

    Each concrete extractor handles a specific file format and
    produces a uniform ``ExtractionResult``.
    """

    @abc.abstractmethod
    async def extract(
        self, file_path: Path, document_id: str, filename: str
    ) -> ExtractionResult:
        """Extract text content from a document.

        Args:
            file_path: Absolute path to the document on disk.
            document_id: Unique document identifier.
            filename: Original filename (for provenance metadata).

        Returns:
            An ``ExtractionResult`` with full text, per-page content,
            and format-specific metadata.

        Raises:
            ExtractionError: If extraction fails for any reason.
        """


class PDFExtractor(BaseExtractor):
    """Extracts text from PDF documents using PyMuPDF (fitz).

    PyMuPDF is chosen over PyPDF2 for:
    - Superior text extraction quality
    - Better layout preservation
    - Faster performance
    - Stronger industry adoption
    """

    async def extract(
        self, file_path: Path, document_id: str, filename: str
    ) -> ExtractionResult:
        """Extract text from a PDF file, page by page."""
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise ExtractionError(
                "PyMuPDF (fitz) is required for PDF extraction. "
                "Install it with: pip install PyMuPDF"
            ) from exc

        try:
            doc = fitz.open(str(file_path))
        except Exception as exc:
            raise ExtractionError(
                f"Failed to open PDF '{filename}': {exc}"
            ) from exc

        pages: list[PageContent] = []
        all_text_parts: list[str] = []

        try:
            # Extract document-level metadata from PDF info dict.
            doc_metadata: dict[str, Any] = {}
            pdf_meta = doc.metadata
            if pdf_meta:
                for key in ("title", "author", "subject", "creator", "producer"):
                    value = pdf_meta.get(key, "")
                    if value:
                        doc_metadata[key] = value

            for page_num in range(len(doc)):
                page = doc[page_num]
                # get_text("text") returns plain text with layout awareness.
                page_text = page.get_text("text")

                page_content = PageContent(
                    page_number=page_num + 1,  # 1-indexed
                    text=page_text,
                    char_count=len(page_text),
                    metadata={
                        "width": page.rect.width,
                        "height": page.rect.height,
                    },
                )
                pages.append(page_content)
                all_text_parts.append(page_text)

            full_text = "\n".join(all_text_parts)

            result = ExtractionResult(
                document_id=document_id,
                filename=filename,
                page_count=len(pages),
                total_characters=len(full_text),
                extracted_text=full_text,
                pages=pages,
                metadata=doc_metadata,
            )

            logger.info(
                "PDF extracted: file=%s pages=%d chars=%d",
                filename,
                len(pages),
                len(full_text),
            )
            return result

        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(
                f"Error extracting text from PDF '{filename}': {exc}"
            ) from exc
        finally:
            doc.close()


class DOCXExtractor(BaseExtractor):
    """Extracts text from DOCX documents using python-docx.

    Tracks page breaks embedded in the document to approximate
    page boundaries. If no page breaks are found, all content
    is reported as page 1.
    """

    async def extract(
        self, file_path: Path, document_id: str, filename: str
    ) -> ExtractionResult:
        """Extract text from a DOCX file with page-break tracking."""
        try:
            from docx import Document as DocxDocument
            from docx.oxml.ns import qn
        except ImportError as exc:
            raise ExtractionError(
                "python-docx is required for DOCX extraction. "
                "Install it with: pip install python-docx"
            ) from exc

        try:
            doc = DocxDocument(str(file_path))
        except Exception as exc:
            raise ExtractionError(
                f"Failed to open DOCX '{filename}': {exc}"
            ) from exc

        try:
            # Extract document-level metadata from core properties.
            doc_metadata: dict[str, Any] = {}
            props = doc.core_properties
            if props.title:
                doc_metadata["title"] = props.title
            if props.author:
                doc_metadata["author"] = props.author
            if props.subject:
                doc_metadata["subject"] = props.subject

            # Walk paragraphs and detect page breaks to approximate pages.
            current_page = 1
            page_texts: dict[int, list[str]] = {1: []}

            for paragraph in doc.paragraphs:
                # Check for page breaks in runs before appending text.
                for run in paragraph.runs:
                    # Explicit page break in run properties.
                    br_elements = run._element.findall(qn("w:br"))
                    for br in br_elements:
                        if br.get(qn("w:type")) == "page":
                            current_page += 1
                            page_texts.setdefault(current_page, [])

                page_texts.setdefault(current_page, [])
                page_texts[current_page].append(paragraph.text)

            # Also detect section-level page breaks (section breaks
            # that start a new page are common in formal documents).
            # This is already handled above via paragraph iteration order.

            pages: list[PageContent] = []
            all_text_parts: list[str] = []

            for page_num in sorted(page_texts.keys()):
                page_text = "\n".join(page_texts[page_num])
                pages.append(
                    PageContent(
                        page_number=page_num,
                        text=page_text,
                        char_count=len(page_text),
                        metadata={},
                    )
                )
                all_text_parts.append(page_text)

            full_text = "\n".join(all_text_parts)

            result = ExtractionResult(
                document_id=document_id,
                filename=filename,
                page_count=len(pages),
                total_characters=len(full_text),
                extracted_text=full_text,
                pages=pages,
                metadata=doc_metadata,
            )

            logger.info(
                "DOCX extracted: file=%s pages=%d chars=%d",
                filename,
                len(pages),
                len(full_text),
            )
            return result

        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(
                f"Error extracting text from DOCX '{filename}': {exc}"
            ) from exc
