"""
Document file storage.

Handles writing uploaded files to disk and removing them.
All operations are async and include path-traversal protection.
"""

from pathlib import Path

import aiofiles

from app.core.config import Settings
from app.core.logging import get_logger
from app.services.document.exceptions import DocumentStorageError

logger = get_logger(__name__)

# Read/write in 64 KiB chunks to avoid loading huge files into memory.
_CHUNK_SIZE: int = 64 * 1024


class DocumentStorage:
    """Manages file persistence in the configured upload directory."""

    def __init__(self, settings: Settings) -> None:
        self._upload_dir = settings.UPLOAD_DIR_PATH

    def _resolve_safe_path(self, filename: str) -> Path:
        """
        Build the full path and verify it stays within the upload directory.

        Raises:
            DocumentStorageError: If the resolved path escapes the upload dir.
        """
        target = (self._upload_dir / filename).resolve()
        if not str(target).startswith(str(self._upload_dir.resolve())):
            raise DocumentStorageError("Path traversal detected")
        return target

    async def save(self, file_content: bytes, filename: str) -> Path:
        """
        Write *file_content* to ``<upload_dir>/<filename>``.

        Returns:
            The resolved ``Path`` of the written file.

        Raises:
            DocumentStorageError: On any I/O failure.
        """
        target = self._resolve_safe_path(filename)

        try:
            self._upload_dir.mkdir(parents=True, exist_ok=True)
            async with aiofiles.open(target, "wb") as f:
                # Write in chunks to keep memory bounded.
                for offset in range(0, len(file_content), _CHUNK_SIZE):
                    await f.write(file_content[offset : offset + _CHUNK_SIZE])

            logger.info("File saved: %s (%d bytes)", target.name, len(file_content))
            return target

        except OSError as exc:
            logger.error("Failed to save file %s: %s", filename, exc)
            raise DocumentStorageError(f"Failed to save file: {exc}") from exc

    async def delete(self, filename: str) -> None:
        """
        Remove a file from disk.

        Raises:
            DocumentStorageError: If the file cannot be deleted.
        """
        target = self._resolve_safe_path(filename)

        try:
            if target.exists():
                target.unlink()
                logger.info("File deleted: %s", target.name)
            else:
                logger.warning("File already missing on disk: %s", target.name)
        except OSError as exc:
            logger.error("Failed to delete file %s: %s", filename, exc)
            raise DocumentStorageError(f"Failed to delete file: {exc}") from exc

    def exists(self, filename: str) -> bool:
        """Check whether a file exists in the upload directory."""
        target = self._resolve_safe_path(filename)
        return target.is_file()

    @property
    def upload_dir(self) -> Path:
        """Return the resolved upload directory path."""
        return self._upload_dir
