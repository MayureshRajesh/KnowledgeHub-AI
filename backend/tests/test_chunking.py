"""
Tests for the chunking service.

Covers:
- Fixed-size chunking with overlap
- Recursive character chunking with semantic boundaries
- Chunk metadata correctness (all fields)
- Edge cases: empty text, short text, single character
- Page number mapping from extraction result
"""

import pytest

from app.schemas.extraction import ExtractionResult, PageContent
from app.services.chunking.service import ChunkingService
from app.services.chunking.strategies import (
    FixedSizeChunker,
    RecursiveCharacterChunker,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_text(length: int) -> str:
    """Generate repeating text of a given character length."""
    base = "This is a test sentence for chunking. "
    return (base * (length // len(base) + 1))[:length]


def _make_extraction_result(
    text: str,
    pages: list[PageContent] | None = None,
    document_id: str = "test_doc",
    filename: str = "test.pdf",
) -> ExtractionResult:
    """Build an ExtractionResult for testing."""
    if pages is None:
        pages = [
            PageContent(
                page_number=1,
                text=text,
                char_count=len(text),
                metadata={},
            )
        ]
    return ExtractionResult(
        document_id=document_id,
        filename=filename,
        page_count=len(pages),
        total_characters=len(text),
        extracted_text=text,
        pages=pages,
        metadata={},
    )


# ---------------------------------------------------------------------------
# FixedSizeChunker tests
# ---------------------------------------------------------------------------


class TestFixedSizeChunker:
    """Tests for the fixed-size chunking strategy."""

    def test_basic_chunking(self) -> None:
        """Text is split into chunks of the configured size."""
        text = _make_text(1000)
        chunker = FixedSizeChunker(chunk_size=200, overlap=0)
        chunks = chunker.chunk(text, "doc1", "test.pdf")

        assert len(chunks) > 1
        # Each chunk (except possibly the last) should be 200 chars.
        for chunk in chunks[:-1]:
            assert len(chunk.text) == 200

    def test_overlap(self) -> None:
        """Consecutive chunks overlap by the configured amount."""
        text = _make_text(500)
        chunker = FixedSizeChunker(chunk_size=200, overlap=50)
        chunks = chunker.chunk(text, "doc1", "test.pdf")

        assert len(chunks) > 1
        # Check that consecutive chunks have overlapping content.
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1].text[-50:]
            curr_head = chunks[i].text[:50]
            assert prev_tail == curr_head

    def test_metadata_fields(self) -> None:
        """Every chunk has all required metadata fields populated."""
        text = _make_text(500)
        chunker = FixedSizeChunker(chunk_size=200, overlap=50)
        chunks = chunker.chunk(text, "doc1", "test.pdf")

        for idx, chunk in enumerate(chunks):
            assert chunk.chunk_id  # Non-empty UUID
            assert chunk.document_id == "doc1"
            assert chunk.filename == "test.pdf"
            assert chunk.chunk_index == idx
            assert chunk.start_char >= 0
            assert chunk.end_char > chunk.start_char
            assert chunk.word_count > 0
            assert chunk.checksum  # Non-empty SHA-256
            assert chunk.created_at is not None
            assert len(chunk.text) > 0

    def test_empty_text(self) -> None:
        """Empty text produces no chunks."""
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk("", "doc1", "test.pdf")
        assert chunks == []

    def test_whitespace_only_text(self) -> None:
        """Whitespace-only text produces no chunks."""
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk("   \n\n\t  ", "doc1", "test.pdf")
        assert chunks == []

    def test_text_smaller_than_chunk_size(self) -> None:
        """Short text produces exactly one chunk."""
        chunker = FixedSizeChunker(chunk_size=1000, overlap=50)
        chunks = chunker.chunk("Short text", "doc1", "test.pdf")
        assert len(chunks) == 1
        assert chunks[0].text == "Short text"

    def test_overlap_must_be_less_than_chunk_size(self) -> None:
        """ValueError if overlap >= chunk_size."""
        with pytest.raises(ValueError, match="Overlap"):
            FixedSizeChunker(chunk_size=100, overlap=100)

    def test_checksum_deterministic(self) -> None:
        """Same text produces the same checksum."""
        chunker = FixedSizeChunker(chunk_size=100, overlap=0)
        chunks1 = chunker.chunk("Hello world", "doc1", "test.pdf")
        chunks2 = chunker.chunk("Hello world", "doc2", "test.pdf")
        assert chunks1[0].checksum == chunks2[0].checksum


# ---------------------------------------------------------------------------
# RecursiveCharacterChunker tests
# ---------------------------------------------------------------------------


class TestRecursiveCharacterChunker:
    """Tests for the recursive character chunking strategy."""

    def test_basic_recursive_chunking(self) -> None:
        """Text with paragraph breaks is split at paragraph boundaries."""
        paragraphs = ["Paragraph one content. " * 5] * 5
        text = "\n\n".join(paragraphs)

        chunker = RecursiveCharacterChunker(chunk_size=200, overlap=0)
        chunks = chunker.chunk(text, "doc1", "test.pdf")

        assert len(chunks) > 1

    def test_respects_chunk_size(self) -> None:
        """No chunk exceeds the configured size (within overlap tolerance)."""
        text = _make_text(2000)
        chunk_size = 300
        overlap = 50
        chunker = RecursiveCharacterChunker(
            chunk_size=chunk_size, overlap=overlap
        )
        chunks = chunker.chunk(text, "doc1", "test.pdf")

        # Allow some tolerance for overlap prepending.
        max_allowed = chunk_size + overlap
        for chunk in chunks:
            assert len(chunk.text) <= max_allowed, (
                f"Chunk {chunk.chunk_index} exceeds max: "
                f"{len(chunk.text)} > {max_allowed}"
            )

    def test_metadata_completeness(self) -> None:
        """Recursive chunker produces chunks with all metadata fields."""
        text = _make_text(500)
        chunker = RecursiveCharacterChunker(chunk_size=200, overlap=30)
        chunks = chunker.chunk(text, "doc2", "report.pdf")

        for chunk in chunks:
            assert chunk.chunk_id
            assert chunk.document_id == "doc2"
            assert chunk.filename == "report.pdf"
            assert chunk.start_char >= 0
            assert chunk.end_char > 0
            assert chunk.word_count > 0
            assert chunk.checksum
            assert chunk.created_at is not None

    def test_empty_text(self) -> None:
        """Empty text produces no chunks."""
        chunker = RecursiveCharacterChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk("", "doc1", "test.pdf")
        assert chunks == []

    def test_short_text_single_chunk(self) -> None:
        """Short text that fits in one chunk returns a single chunk."""
        chunker = RecursiveCharacterChunker(chunk_size=1000, overlap=50)
        chunks = chunker.chunk("A short document.", "doc1", "test.pdf")
        assert len(chunks) == 1
        assert chunks[0].text == "A short document."

    def test_overlap_must_be_less_than_chunk_size(self) -> None:
        """ValueError if overlap >= chunk_size."""
        with pytest.raises(ValueError, match="Overlap"):
            RecursiveCharacterChunker(chunk_size=100, overlap=100)


# ---------------------------------------------------------------------------
# ChunkingService tests
# ---------------------------------------------------------------------------


class TestChunkingService:
    """Tests for the ChunkingService orchestrator."""

    def test_service_with_fixed_strategy(self) -> None:
        """Service delegates to the fixed-size strategy."""
        strategy = FixedSizeChunker(chunk_size=200, overlap=50)
        service = ChunkingService(strategy=strategy)

        result = _make_extraction_result(_make_text(500))
        chunks = service.chunk_document(result)

        assert len(chunks) > 1
        assert chunks[0].document_id == "test_doc"

    def test_service_with_recursive_strategy(self) -> None:
        """Service delegates to the recursive strategy."""
        strategy = RecursiveCharacterChunker(chunk_size=200, overlap=30)
        service = ChunkingService(strategy=strategy)

        result = _make_extraction_result(_make_text(500))
        chunks = service.chunk_document(result)

        assert len(chunks) > 0

    def test_page_number_mapping(self) -> None:
        """Chunks are mapped to the correct page numbers."""
        page1_text = "Page one content. " * 20
        page2_text = "Page two content. " * 20
        full_text = page1_text + "\n" + page2_text

        pages = [
            PageContent(
                page_number=1,
                text=page1_text,
                char_count=len(page1_text),
                metadata={},
            ),
            PageContent(
                page_number=2,
                text=page2_text,
                char_count=len(page2_text),
                metadata={},
            ),
        ]

        result = _make_extraction_result(full_text, pages=pages)
        strategy = FixedSizeChunker(chunk_size=100, overlap=0)
        service = ChunkingService(strategy=strategy)
        chunks = service.chunk_document(result)

        # First chunks should be page 1, later chunks page 2.
        assert chunks[0].page_number == 1
        assert chunks[-1].page_number == 2

    def test_chunk_index_sequential(self) -> None:
        """Chunk indices are sequential starting from 0."""
        result = _make_extraction_result(_make_text(500))
        strategy = FixedSizeChunker(chunk_size=100, overlap=0)
        service = ChunkingService(strategy=strategy)
        chunks = service.chunk_document(result)

        for idx, chunk in enumerate(chunks):
            assert chunk.chunk_index == idx
