"""
Pydantic schemas for text extraction results.

Defines structured output from the extraction pipeline,
including per-page content and document-level metadata.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text and metadata for a single document page."""

    page_number: int = Field(..., ge=1, description="1-indexed page number")
    text: str = Field(..., description="Cleaned text content of the page")
    char_count: int = Field(..., ge=0, description="Character count of the page text")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Format-specific page metadata (e.g., dimensions, fonts)",
    )


class ExtractionResult(BaseModel):
    """Complete extraction output for a document.

    Contains both the full concatenated text and a per-page breakdown,
    plus document-level metadata like page count and character count.
    """

    document_id: str = Field(..., description="ID of the source document")
    filename: str = Field(..., description="Original filename")
    page_count: int = Field(..., ge=0, description="Total number of pages extracted")
    total_characters: int = Field(
        ..., ge=0, description="Total character count across all pages"
    )
    extracted_text: str = Field(..., description="Full concatenated text")
    pages: list[PageContent] = Field(
        ..., description="Per-page text and metadata"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Format-specific document metadata (e.g., author, title)",
    )
