"""
Document file validation.

Validates uploaded files against configured constraints
(extension, MIME type, size) before they reach storage.
"""

import mimetypes
from pathlib import PurePosixPath

from fastapi import UploadFile

from app.core.config import Settings
from app.core.logging import get_logger
from app.services.document.exceptions import DocumentValidationError

logger = get_logger(__name__)


class DocumentValidator:
    """Validates uploaded files against application settings."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def validate_extension(self, filename: str) -> str:
        """
        Validate and return the file extension.

        Raises:
            DocumentValidationError: If the extension is not in the allowed set.
        """
        extension = PurePosixPath(filename).suffix.lower()
        if not extension:
            raise DocumentValidationError("File has no extension")
        if extension not in self._settings.ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(self._settings.ALLOWED_EXTENSIONS))
            raise DocumentValidationError(
                f"File extension '{extension}' is not allowed. "
                f"Allowed: {allowed}"
            )
        return extension

    def validate_mime_type(self, content_type: str | None, filename: str) -> str:
        """
        Validate and return the MIME type.

        Falls back to guessing from the filename if the client-provided
        content type is missing or generic.

        Raises:
            DocumentValidationError: If the MIME type is not in the allowed set.
        """
        mime_type = content_type

        # Fall back to guessing if the client sent nothing useful.
        if not mime_type or mime_type == "application/octet-stream":
            guessed, _ = mimetypes.guess_type(filename)
            mime_type = guessed or "application/octet-stream"

        if mime_type not in self._settings.ALLOWED_MIME_TYPES:
            allowed = ", ".join(sorted(self._settings.ALLOWED_MIME_TYPES))
            raise DocumentValidationError(
                f"MIME type '{mime_type}' is not allowed. Allowed: {allowed}"
            )
        return mime_type

    def validate_file_size(self, size: int) -> None:
        """
        Validate that the file does not exceed the configured limit.

        Raises:
            DocumentValidationError: If the file is too large.
        """
        max_bytes = self._settings.MAX_UPLOAD_SIZE_BYTES
        if size > max_bytes:
            max_mb = self._settings.MAX_UPLOAD_SIZE_MB
            raise DocumentValidationError(
                f"File size ({size:,} bytes) exceeds the "
                f"maximum allowed size ({max_mb} MB)"
            )

    @staticmethod
    def validate_not_empty(size: int) -> None:
        """
        Reject zero-byte files.

        Raises:
            DocumentValidationError: If the file is empty.
        """
        if size == 0:
            raise DocumentValidationError("Uploaded file is empty (0 bytes)")

    async def validate(self, file: UploadFile) -> tuple[str, str, int]:
        """
        Run all validations on an uploaded file.

        Reads the file content to determine its actual size, then
        rewinds the stream so downstream consumers can re-read it.

        Returns:
            A tuple of ``(extension, content_type, size_bytes)``.

        Raises:
            DocumentValidationError: If any check fails.
        """
        filename = file.filename or "unknown"

        logger.debug("Validating file: %s", filename)

        # 1. Extension check (fast, no I/O needed).
        extension = self.validate_extension(filename)

        # 2. MIME type check.
        content_type = self.validate_mime_type(file.content_type, filename)

        # 3. Read the full content to get the real size.
        content = await file.read()
        size_bytes = len(content)

        # 4. Rewind so the storage layer can read the stream again.
        await file.seek(0)

        # 5. Empty-file check.
        self.validate_not_empty(size_bytes)

        # 6. Size-limit check.
        self.validate_file_size(size_bytes)

        logger.info(
            "Validation passed: file=%s ext=%s mime=%s size=%d",
            filename,
            extension,
            content_type,
            size_bytes,
        )
        return extension, content_type, size_bytes
