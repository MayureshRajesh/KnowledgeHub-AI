"""
Chunking strategies for splitting extracted text into chunks.

Two strategies are provided:
- ``FixedSizeChunker``: Splits by character count with configurable overlap.
- ``RecursiveCharacterChunker``: Recursively splits by semantic separators
  (paragraphs → lines → sentences → words) to preserve meaning boundaries.

Both strategies produce ``ChunkMetadata`` objects with full provenance
(page number, character offsets, checksum, word count).

Architecture note:
    ``ChunkingStrategy`` is an ABC — the Strategy pattern allows the
    ``ChunkingService`` to swap algorithms at runtime via configuration.
"""

from __future__ import annotations

import abc
import hashlib
import uuid
from datetime import datetime, timezone

from app.core.logging import get_logger
from app.schemas.chunk import ChunkMetadata
from app.schemas.extraction import PageContent

logger = get_logger(__name__)


def _compute_checksum(text: str) -> str:
    """Return the SHA-256 hex digest of the given text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _map_offset_to_page(
    offset: int, page_offsets: list[tuple[int, int, int]]
) -> int | None:
    """Map a character offset to a 1-indexed page number.

    Args:
        offset: Character position in the full concatenated text.
        page_offsets: List of (page_number, start_offset, end_offset) tuples
            sorted by start_offset.

    Returns:
        The page number containing the offset, or None if mapping
        is unavailable.
    """
    for page_number, start, end in page_offsets:
        if start <= offset < end:
            return page_number
    return None


def _build_page_offsets(
    pages: list[PageContent] | None,
) -> list[tuple[int, int, int]]:
    """Build a list of (page_number, start_char, end_char) from pages.

    Accounts for the newline separator between pages that is used
    when concatenating page texts into a single string.
    """
    if not pages:
        return []

    offsets: list[tuple[int, int, int]] = []
    current = 0
    for page in pages:
        end = current + len(page.text)
        offsets.append((page.page_number, current, end))
        # +1 for the "\n" separator between pages.
        current = end + 1
    return offsets


class ChunkingStrategy(abc.ABC):
    """Abstract chunking strategy — pluggable algorithms for text splitting."""

    @abc.abstractmethod
    def chunk(
        self,
        text: str,
        document_id: str,
        filename: str,
        pages: list[PageContent] | None = None,
    ) -> list[ChunkMetadata]:
        """Split text into chunks with metadata.

        Args:
            text: Full extracted text to split.
            document_id: Parent document ID for provenance.
            filename: Original filename for metadata.
            pages: Optional per-page content for page-number mapping.

        Returns:
            A list of ``ChunkMetadata`` objects.
        """


class FixedSizeChunker(ChunkingStrategy):
    """Splits text into fixed-size character chunks with configurable overlap.

    Simple and predictable — useful when semantic boundaries are
    not important or the text lacks clear structure.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        if overlap >= chunk_size:
            raise ValueError(
                f"Overlap ({overlap}) must be less than chunk_size ({chunk_size})"
            )
        self._chunk_size = chunk_size
        self._overlap = overlap

    def chunk(
        self,
        text: str,
        document_id: str,
        filename: str,
        pages: list[PageContent] | None = None,
    ) -> list[ChunkMetadata]:
        """Split text by character count with overlap."""
        if not text.strip():
            return []

        page_offsets = _build_page_offsets(pages)
        chunks: list[ChunkMetadata] = []
        step = self._chunk_size - self._overlap
        now = datetime.now(timezone.utc)

        start = 0
        chunk_index = 0

        while start < len(text):
            end = min(start + self._chunk_size, len(text))
            chunk_text = text[start:end]

            # Skip empty trailing chunks.
            if not chunk_text.strip():
                break

            chunks.append(
                ChunkMetadata(
                    chunk_id=uuid.uuid4().hex,
                    document_id=document_id,
                    filename=filename,
                    page_number=_map_offset_to_page(start, page_offsets),
                    chunk_index=chunk_index,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                    word_count=len(chunk_text.split()),
                    checksum=_compute_checksum(chunk_text),
                    created_at=now,
                    metadata={},
                )
            )

            chunk_index += 1
            start += step

            # Avoid creating a tiny final chunk that is mostly overlap.
            if start < len(text) and len(text) - start < self._overlap:
                break

        logger.debug(
            "FixedSizeChunker: %d chunks (size=%d, overlap=%d)",
            len(chunks),
            self._chunk_size,
            self._overlap,
        )
        return chunks


class RecursiveCharacterChunker(ChunkingStrategy):
    """Recursively splits text by semantic separators.

    Tries to split at paragraph breaks first, then lines, then
    sentences, then words. This preserves semantic boundaries
    where possible while respecting the chunk size limit.

    Separator hierarchy: ``["\\n\\n", "\\n", ". ", " ", ""]``
    """

    # Default separator hierarchy — ordered from strongest to weakest
    # semantic boundary.
    _DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError(
                f"Overlap ({overlap}) must be less than chunk_size ({chunk_size})"
            )
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._separators = separators or list(self._DEFAULT_SEPARATORS)

    def chunk(
        self,
        text: str,
        document_id: str,
        filename: str,
        pages: list[PageContent] | None = None,
    ) -> list[ChunkMetadata]:
        """Split text recursively by semantic separators."""
        if not text.strip():
            return []

        page_offsets = _build_page_offsets(pages)
        raw_chunks = self._split_recursive(text, self._separators)
        now = datetime.now(timezone.utc)

        # Merge small fragments and build metadata.
        chunks: list[ChunkMetadata] = []
        current_pos = 0

        for idx, chunk_text in enumerate(raw_chunks):
            # Find the actual position in the original text.
            # We search from current_pos to handle repeated text correctly.
            found_pos = text.find(chunk_text, current_pos)
            if found_pos == -1:
                # Fallback: use accumulated position.
                found_pos = current_pos

            start_char = found_pos
            end_char = found_pos + len(chunk_text)

            chunks.append(
                ChunkMetadata(
                    chunk_id=uuid.uuid4().hex,
                    document_id=document_id,
                    filename=filename,
                    page_number=_map_offset_to_page(start_char, page_offsets),
                    chunk_index=idx,
                    text=chunk_text,
                    start_char=start_char,
                    end_char=end_char,
                    word_count=len(chunk_text.split()),
                    checksum=_compute_checksum(chunk_text),
                    created_at=now,
                    metadata={},
                )
            )
            current_pos = end_char

        logger.debug(
            "RecursiveCharacterChunker: %d chunks (size=%d, overlap=%d)",
            len(chunks),
            self._chunk_size,
            self._overlap,
        )
        return chunks

    def _split_recursive(
        self, text: str, separators: list[str]
    ) -> list[str]:
        """Recursively split text using the separator hierarchy.

        For each separator level:
        1. Split the text by that separator.
        2. Merge consecutive splits until they approach chunk_size.
        3. If any merged piece still exceeds chunk_size, recurse with
           the next (finer) separator.
        """
        if len(text) <= self._chunk_size:
            return [text] if text.strip() else []

        if not separators:
            # No separators left — hard-split by character count.
            return self._hard_split(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        # Split by the current separator.
        if separator == "":
            # Empty separator = character-level split.
            return self._hard_split(text)

        parts = text.split(separator)
        chunks: list[str] = []
        current_chunk = ""

        for part in parts:
            # Build candidate by appending the next part.
            candidate = (
                current_chunk + separator + part if current_chunk else part
            )

            if len(candidate) <= self._chunk_size:
                current_chunk = candidate
            else:
                # Flush current chunk if it has content.
                if current_chunk.strip():
                    chunks.append(current_chunk)

                # If the part itself exceeds chunk_size, recurse deeper.
                if len(part) > self._chunk_size:
                    sub_chunks = self._split_recursive(
                        part, remaining_separators
                    )
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = part

        # Flush remaining text.
        if current_chunk.strip():
            chunks.append(current_chunk)

        # Apply overlap by prepending the tail of the previous chunk
        # to each subsequent chunk.
        if self._overlap > 0 and len(chunks) > 1:
            chunks = self._apply_overlap(chunks)

        return chunks

    def _hard_split(self, text: str) -> list[str]:
        """Hard-split text by character count (last resort)."""
        chunks: list[str] = []
        step = self._chunk_size - self._overlap
        for i in range(0, len(text), step):
            chunk = text[i : i + self._chunk_size]
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        """Prepend overlap characters from the previous chunk.

        Trims the current chunk body so the total length (overlap + body)
        does not exceed ``chunk_size``.
        """
        result = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            overlap_text = prev[-self._overlap :] if len(prev) >= self._overlap else prev
            combined = overlap_text + chunks[i]
            # Trim to chunk_size to prevent unbounded growth.
            if len(combined) > self._chunk_size:
                combined = combined[: self._chunk_size]
            result.append(combined)
        return result
