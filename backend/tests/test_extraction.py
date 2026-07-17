"""
Tests for the text extraction pipeline.

Covers:
- PDF text extraction via PyMuPDF
- DOCX text extraction via python-docx
- Text cleaning (whitespace, Unicode, control characters)
- ExtractionResult model correctness
- Unsupported format error handling
"""

import tempfile
from pathlib import Path

import pytest

from app.services.extraction.cleaner import (
    TextCleaner,
    normalize_unicode,
    normalize_whitespace,
    remove_control_characters,
    strip_header_footer_patterns,
)
from app.services.extraction.exceptions import (
    ExtractionError,
    UnsupportedFormatError,
)
from app.services.extraction.extractors import DOCXExtractor, PDFExtractor
from app.services.extraction.service import ExtractionService


# ---------------------------------------------------------------------------
# Text Cleaner tests
# ---------------------------------------------------------------------------


class TestTextCleaner:
    """Tests for individual cleaning functions and the pipeline."""

    def test_normalize_unicode(self) -> None:
        """NFC normalization combines decomposed characters."""
        # é as e + combining accent (NFD) → single é (NFC)
        decomposed = "e\u0301"
        result = normalize_unicode(decomposed)
        assert result == "\u00e9"
        assert len(result) == 1

    def test_remove_control_characters(self) -> None:
        """Control characters are removed, but newlines and tabs are kept."""
        text = "Hello\x00World\x01\nNext\tLine\x07"
        result = remove_control_characters(text)
        assert "\x00" not in result
        assert "\x01" not in result
        assert "\x07" not in result
        assert "\n" in result
        assert "\t" in result
        assert "HelloWorld" in result

    def test_normalize_whitespace(self) -> None:
        """Multiple spaces collapse; 3+ newlines become double newline."""
        text = "Hello    World\n\n\n\nNext paragraph"
        result = normalize_whitespace(text)
        assert "Hello World" in result
        assert "\n\n\n" not in result
        assert "\n\n" in result

    def test_strip_header_footer_patterns(self) -> None:
        """Common page number patterns are removed."""
        text = "Some content\nPage 1 of 10\nMore content\n- 5 -\nEnd"
        result = strip_header_footer_patterns(text)
        assert "Page 1 of 10" not in result
        assert "Some content" in result
        assert "More content" in result

    def test_cleaner_pipeline(self) -> None:
        """Full cleaning pipeline processes text end-to-end."""
        cleaner = TextCleaner()
        dirty = "  Hello\x00   World  \n\n\n\n  Page 1 of 5  \n  "
        result = cleaner.clean(dirty)
        assert "\x00" not in result
        assert "Page 1 of 5" not in result
        assert result == result.strip()  # No leading/trailing whitespace

    def test_cleaner_custom_pipeline(self) -> None:
        """Custom pipeline runs only the specified steps."""
        # Pipeline with only whitespace normalization
        cleaner = TextCleaner(pipeline=[normalize_whitespace])
        text = "Hello    World"
        result = cleaner.clean(text)
        assert result == "Hello World"

    def test_cleaner_empty_text(self) -> None:
        """Cleaning empty text returns empty string."""
        cleaner = TextCleaner()
        assert cleaner.clean("") == ""
        assert cleaner.clean("   ") == ""


# ---------------------------------------------------------------------------
# PDF Extractor tests
# ---------------------------------------------------------------------------


class TestPDFExtractor:
    """Tests for the PyMuPDF-based PDF extractor."""

    @pytest.mark.asyncio
    async def test_extract_pdf(self, tmp_path: Path) -> None:
        """Extract text from a minimal PDF created with PyMuPDF."""
        import fitz

        # Create a minimal PDF with text.
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Hello from PyMuPDF test")
        pdf_path = tmp_path / "test.pdf"
        doc.save(str(pdf_path))
        doc.close()

        extractor = PDFExtractor()
        result = await extractor.extract(pdf_path, "doc123", "test.pdf")

        assert result.document_id == "doc123"
        assert result.filename == "test.pdf"
        assert result.page_count == 1
        assert result.total_characters > 0
        assert "Hello from PyMuPDF test" in result.extracted_text
        assert len(result.pages) == 1
        assert result.pages[0].page_number == 1

    @pytest.mark.asyncio
    async def test_extract_multi_page_pdf(self, tmp_path: Path) -> None:
        """Extract text from a multi-page PDF."""
        import fitz

        doc = fitz.open()
        for i in range(3):
            page = doc.new_page()
            page.insert_text((50, 50), f"Page {i + 1} content")
        pdf_path = tmp_path / "multi.pdf"
        doc.save(str(pdf_path))
        doc.close()

        extractor = PDFExtractor()
        result = await extractor.extract(pdf_path, "doc456", "multi.pdf")

        assert result.page_count == 3
        assert len(result.pages) == 3
        for i, page in enumerate(result.pages):
            assert page.page_number == i + 1
            assert f"Page {i + 1} content" in page.text

    @pytest.mark.asyncio
    async def test_extract_pdf_invalid_file(self, tmp_path: Path) -> None:
        """Extraction fails gracefully for corrupted files."""
        bad_pdf = tmp_path / "bad.pdf"
        bad_pdf.write_bytes(b"not a pdf at all")

        extractor = PDFExtractor()
        with pytest.raises(ExtractionError, match="Failed to open PDF"):
            await extractor.extract(bad_pdf, "doc_bad", "bad.pdf")


# ---------------------------------------------------------------------------
# DOCX Extractor tests
# ---------------------------------------------------------------------------


class TestDOCXExtractor:
    """Tests for the python-docx-based DOCX extractor."""

    @pytest.mark.asyncio
    async def test_extract_docx(self, tmp_path: Path) -> None:
        """Extract text from a minimal DOCX."""
        from docx import Document

        doc = Document()
        doc.add_paragraph("First paragraph of DOCX")
        doc.add_paragraph("Second paragraph of DOCX")
        docx_path = tmp_path / "test.docx"
        doc.save(str(docx_path))

        extractor = DOCXExtractor()
        result = await extractor.extract(docx_path, "doc_docx", "test.docx")

        assert result.document_id == "doc_docx"
        assert result.filename == "test.docx"
        assert result.page_count >= 1
        assert "First paragraph of DOCX" in result.extracted_text
        assert "Second paragraph of DOCX" in result.extracted_text

    @pytest.mark.asyncio
    async def test_extract_docx_invalid_file(self, tmp_path: Path) -> None:
        """Extraction fails gracefully for corrupted DOCX files."""
        bad_docx = tmp_path / "bad.docx"
        bad_docx.write_bytes(b"not a docx")

        extractor = DOCXExtractor()
        with pytest.raises(ExtractionError, match="Failed to open DOCX"):
            await extractor.extract(bad_docx, "doc_bad", "bad.docx")


# ---------------------------------------------------------------------------
# ExtractionService tests
# ---------------------------------------------------------------------------


class TestExtractionService:
    """Tests for the ExtractionService facade."""

    @pytest.mark.asyncio
    async def test_extract_pdf_with_cleaning(self, tmp_path: Path) -> None:
        """Service extracts and cleans PDF text."""
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "  Cleaned   text  \x00  ")
        pdf_path = tmp_path / "clean_test.pdf"
        doc.save(str(pdf_path))
        doc.close()

        service = ExtractionService()
        result = await service.extract(pdf_path, "doc_clean", "clean_test.pdf")

        assert result.document_id == "doc_clean"
        # Control character should be removed by cleaning.
        assert "\x00" not in result.extracted_text

    @pytest.mark.asyncio
    async def test_unsupported_format(self, tmp_path: Path) -> None:
        """Service raises UnsupportedFormatError for unknown extensions."""
        txt_file = tmp_path / "file.txt"
        txt_file.write_text("hello")

        service = ExtractionService()
        with pytest.raises(UnsupportedFormatError, match=".txt"):
            await service.extract(txt_file, "doc_txt", "file.txt")

    @pytest.mark.asyncio
    async def test_extraction_result_model(self, tmp_path: Path) -> None:
        """ExtractionResult has all expected fields populated."""
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Model test content")
        pdf_path = tmp_path / "model_test.pdf"
        doc.save(str(pdf_path))
        doc.close()

        service = ExtractionService()
        result = await service.extract(pdf_path, "doc_model", "model_test.pdf")

        assert result.document_id == "doc_model"
        assert result.filename == "model_test.pdf"
        assert result.page_count > 0
        assert result.total_characters > 0
        assert isinstance(result.pages, list)
        assert isinstance(result.metadata, dict)
