"""
Pydantic schemas for the document upload system.

Defines request/response models used by the document API routes
and the document service layer.
"""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    """Lifecycle status of an uploaded document.

    Status transitions:
        UPLOADED → PROCESSING → READY → INDEXED
                       ↘ FAILED
    """

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    INDEXED = "indexed"


class DocumentMetadata(BaseModel):
    """Complete metadata record for a stored document."""

    id: str = Field(..., description="Unique document identifier (UUID)")
    filename: str = Field(..., description="Secure UUID-based filename on disk")
    original_filename: str = Field(..., description="Original filename from the client")
    content_type: str = Field(..., description="Detected MIME type")
    extension: str = Field(..., description="File extension including the dot")
    size_bytes: int = Field(..., ge=0, description="File size in bytes")
    uploaded_at: datetime = Field(..., description="UTC timestamp of upload")
    status: DocumentStatus = Field(
        default=DocumentStatus.UPLOADED,
        description="Current processing status",
    )
    # Populated after processing — None until document is processed.
    page_count: int | None = Field(
        default=None, description="Number of pages extracted"
    )
    chunk_count: int | None = Field(
        default=None, description="Number of chunks created"
    )


class DocumentUploadResponse(BaseModel):
    """Response returned after a successful file upload."""

    message: str = Field(
        default="Document uploaded successfully",
        description="Human-readable status message",
    )
    document: DocumentMetadata


class DocumentListResponse(BaseModel):
    """Response containing a list of all stored documents."""

    total: int = Field(..., ge=0, description="Total number of documents")
    documents: list[DocumentMetadata]


class ProcessDocumentResponse(BaseModel):
    """Response returned after processing completes.

    Contains only aggregate stats — embeddings are internal
    implementation details and are never exposed via the API.
    """

    status: str = Field(..., description="Processing result status")
    document_id: str = Field(..., description="ID of the processed document")
    chunks_created: int = Field(..., ge=0, description="Number of chunks produced")
    processing_time_ms: float = Field(..., ge=0, description="Wall-clock time in ms")
    pages: int = Field(..., ge=0, description="Number of pages extracted")
    characters: int = Field(..., ge=0, description="Total characters extracted")


class ErrorResponse(BaseModel):
    """Standardized error response body."""

    detail: str = Field(..., description="Human-readable error message")
    error_code: str = Field(..., description="Machine-readable error code")

