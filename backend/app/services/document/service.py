"""
Document service — orchestrates validation, storage, and metadata.

This is the single entry point that API routes call for all
document-related CRUD operations. AI processing is delegated to
``DocumentProcessingService`` to maintain single-responsibility.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from fastapi import UploadFile

from app.core.config import Settings
from app.core.logging import get_logger
from app.schemas.document import (
    DocumentMetadata,
    DocumentStatus,
    ProcessDocumentResponse,
)
from app.services.document.exceptions import (
    DocumentNotFoundError,
    DocumentStorageError,
)
from app.services.document.storage import DocumentStorage
from app.services.document.validator import DocumentValidator

if TYPE_CHECKING:
    from app.services.document.processing import DocumentProcessingService

logger = get_logger(__name__)


class DocumentService:
    """High-level document management facade.

    Handles CRUD operations (upload, list, get, delete) and delegates
    AI processing to ``DocumentProcessingService``.
    """

    def __init__(
        self,
        settings: Settings,
        processing_service: DocumentProcessingService | None = None,
    ) -> None:
        self._settings = settings
        self._validator = DocumentValidator(settings)
        self._storage = DocumentStorage(settings)

        # Optional — injected when processing capabilities are needed.
        # None by default for backward compatibility (existing tests
        # construct DocumentService with only settings).
        self._processing = processing_service

        # Metadata store — simple JSON file, thread-safe.
        self._metadata_path: Path = settings.UPLOAD_DIR_PATH / "metadata.json"
        self._lock = Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def upload(self, file: UploadFile) -> DocumentMetadata:
        """
        Validate, store, and record metadata for an uploaded file.

        Returns:
            The ``DocumentMetadata`` record for the newly stored file.
        """
        original_filename = file.filename or "unknown"

        # 1. Validate
        extension, content_type, size_bytes = await self._validator.validate(file)

        # 2. Generate a secure filename.
        doc_id = uuid.uuid4().hex
        secure_filename = f"{doc_id}{extension}"

        # 3. Read content and save.
        content = await file.read()
        try:
            await self._storage.save(content, secure_filename)
        except DocumentStorageError:
            logger.error("Storage failed for %s", original_filename)
            raise

        # 4. Build metadata record.
        metadata = DocumentMetadata(
            id=doc_id,
            filename=secure_filename,
            original_filename=original_filename,
            content_type=content_type,
            extension=extension,
            size_bytes=size_bytes,
            uploaded_at=datetime.now(timezone.utc),
            status=DocumentStatus.UPLOADED,
        )

        # 5. Persist metadata.
        self._save_metadata(metadata)

        logger.info(
            "Document uploaded: id=%s original=%s size=%d",
            doc_id,
            original_filename,
            size_bytes,
        )
        return metadata

    def list_documents(self) -> list[DocumentMetadata]:
        """Return all stored document metadata records."""
        store = self._load_store()
        return [DocumentMetadata(**doc) for doc in store.values()]

    def get_document(self, document_id: str) -> DocumentMetadata:
        """
        Retrieve metadata for a single document.

        Raises:
            DocumentNotFoundError: If the ID does not exist.
        """
        store = self._load_store()
        raw = store.get(document_id)
        if raw is None:
            raise DocumentNotFoundError(document_id)
        return DocumentMetadata(**raw)

    async def delete_document(self, document_id: str) -> None:
        """
        Delete a document's file and metadata.

        Raises:
            DocumentNotFoundError: If the ID does not exist.
        """
        store = self._load_store()
        raw = store.get(document_id)
        if raw is None:
            raise DocumentNotFoundError(document_id)

        metadata = DocumentMetadata(**raw)

        # Remove the file from disk.
        await self._storage.delete(metadata.filename)

        # Remove metadata.
        self._remove_metadata(document_id)

        # Remove vector embeddings if processing is configured
        if self._processing is not None:
            try:
                await self._processing.vectorstore.delete_document(document_id)
            except Exception as exc:
                logger.warning(
                    "Failed to delete vectors for document %s: %s",
                    document_id,
                    exc
                )

        logger.info(
            "Document deleted: id=%s original=%s",
            document_id,
            metadata.original_filename,
        )

    async def process(self, document_id: str) -> ProcessDocumentResponse:
        """Run the AI processing pipeline on an uploaded document.

        Delegates to ``DocumentProcessingService`` for the actual
        Extract → Clean → Chunk → Embed pipeline. This method
        manages status transitions and error handling.

        Args:
            document_id: ID of a previously uploaded document.

        Returns:
            A ``ProcessDocumentResponse`` with aggregate stats only
            (embeddings are never exposed in API responses).

        Raises:
            DocumentNotFoundError: If the document ID does not exist.
            RuntimeError: If the processing service is not configured.
        """
        if self._processing is None:
            raise RuntimeError(
                "DocumentProcessingService is not configured. "
                "Inject it via the constructor to enable processing."
            )

        # 1. Load metadata and verify the document exists.
        metadata = self.get_document(document_id)

        # 2. Resolve the file path on disk.
        file_path = self._settings.UPLOAD_DIR_PATH / metadata.filename
        if not file_path.exists():
            raise DocumentStorageError(
                f"File not found on disk: {metadata.filename}"
            )

        # 3. Update status to PROCESSING.
        self._update_status(document_id, DocumentStatus.PROCESSING)

        try:
            # 4. Delegate to the processing pipeline.
            result = await self._processing.process_document(
                file_path=file_path,
                document_id=document_id,
                filename=metadata.original_filename,
            )

            # 5. Update metadata with processing results.
            self._update_status(
                document_id,
                DocumentStatus.READY,
                page_count=result.extraction_result.page_count,
                chunk_count=len(result.chunks),
            )

            logger.info(
                "Document processed: id=%s chunks=%d time=%.1fms",
                document_id,
                len(result.chunks),
                result.processing_time_ms,
            )

            return ProcessDocumentResponse(
                status="success",
                document_id=document_id,
                chunks_created=len(result.chunks),
                processing_time_ms=result.processing_time_ms,
                pages=result.extraction_result.page_count,
                characters=result.extraction_result.total_characters,
            )

        except Exception:
            # Mark as FAILED on any unhandled error.
            self._update_status(document_id, DocumentStatus.FAILED)
            logger.error(
                "Processing failed for document: %s", document_id,
                exc_info=True,
            )
            raise

    # ------------------------------------------------------------------
    # Status management
    # ------------------------------------------------------------------

    def _update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        page_count: int | None = None,
        chunk_count: int | None = None,
    ) -> None:
        """Update document status and optional processing metadata."""
        with self._lock:
            if not self._metadata_path.exists():
                return
            try:
                text = self._metadata_path.read_text(encoding="utf-8")
                store = json.loads(text) if text.strip() else {}
            except (json.JSONDecodeError, OSError):
                store = {}

            if document_id in store:
                store[document_id]["status"] = status.value
                if page_count is not None:
                    store[document_id]["page_count"] = page_count
                if chunk_count is not None:
                    store[document_id]["chunk_count"] = chunk_count
                self._write_store(store)

    # ------------------------------------------------------------------
    # Metadata persistence (JSON file store)
    # ------------------------------------------------------------------

    def _load_store(self) -> dict[str, dict]:
        """Load the entire metadata store from disk."""
        with self._lock:
            if not self._metadata_path.exists():
                return {}
            try:
                text = self._metadata_path.read_text(encoding="utf-8")
                return json.loads(text) if text.strip() else {}
            except (json.JSONDecodeError, OSError) as exc:
                logger.error("Failed to load metadata store: %s", exc)
                return {}

    def _write_store(self, store: dict[str, dict]) -> None:
        """Write the entire metadata store to disk."""
        self._metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self._metadata_path.write_text(
            json.dumps(store, indent=2, default=str),
            encoding="utf-8",
        )

    def _save_metadata(self, metadata: DocumentMetadata) -> None:
        """Add or update a single metadata record in the store."""
        with self._lock:
            store = self._load_store.__wrapped__(self) if hasattr(self._load_store, '__wrapped__') else {}
            # Re-read without lock (we already hold it).
            if self._metadata_path.exists():
                try:
                    text = self._metadata_path.read_text(encoding="utf-8")
                    store = json.loads(text) if text.strip() else {}
                except (json.JSONDecodeError, OSError):
                    store = {}
            store[metadata.id] = metadata.model_dump(mode="json")
            self._write_store(store)

    def _remove_metadata(self, document_id: str) -> None:
        """Remove a single metadata record from the store."""
        with self._lock:
            if not self._metadata_path.exists():
                return
            try:
                text = self._metadata_path.read_text(encoding="utf-8")
                store = json.loads(text) if text.strip() else {}
            except (json.JSONDecodeError, OSError):
                store = {}
            store.pop(document_id, None)
            self._write_store(store)
