"""
Shared test fixtures for the document upload test suite.

Provides a pre-configured ``TestClient`` with an isolated temp
upload directory, plus helpers to create minimal valid PDF and DOCX files.
"""

import io
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app


# ---------------------------------------------------------------------------
# Helpers to build minimal valid files
# ---------------------------------------------------------------------------

def _make_minimal_pdf(size_bytes: int | None = None) -> bytes:
    """
    Return the bytes of a minimal valid PDF.

    If *size_bytes* is given, the content is padded to reach that size.
    """
    base = b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\nxref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \ntrailer<</Size 3/Root 1 0 R>>\nstartxref\n109\n%%EOF\n"
    if size_bytes and len(base) < size_bytes:
        # Pad with whitespace (valid in PDF before %%EOF).
        padding = b" " * (size_bytes - len(base))
        base = base[:-6] + padding + b"%%EOF\n"
    return base


def _make_minimal_docx(size_bytes: int | None = None) -> bytes:
    """
    Return the bytes of a minimal valid DOCX (Office Open XML).

    If *size_bytes* is given, extra padding is added inside the ZIP.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Test</w:t></w:r></w:p></w:body>"
            "</w:document>",
        )
        if size_bytes and buf.tell() < size_bytes:
            zf.writestr("padding.bin", b"\x00" * (size_bytes - buf.tell()))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_upload_dir(tmp_path: Path) -> Generator[Path, None, None]:
    """Create a temporary upload directory for test isolation."""
    upload_dir = tmp_path / "test_uploads"
    upload_dir.mkdir()
    yield upload_dir
    # Cleanup is handled by tmp_path, but be explicit.
    shutil.rmtree(upload_dir, ignore_errors=True)


@pytest.fixture()
def test_settings(tmp_upload_dir: Path) -> Settings:
    """Return settings pointing at the temporary upload directory."""
    return Settings(
        UPLOAD_DIR=str(tmp_upload_dir),
        MAX_UPLOAD_SIZE_MB=1,  # 1 MB limit for faster tests
    )


@pytest.fixture()
def client(test_settings: Settings) -> Generator[TestClient, None, None]:
    """
    Provide a ``TestClient`` whose document service uses a temp directory.
    """
    from app.dependencies.document import get_document_service
    from app.services.document import DocumentService

    def _override() -> DocumentService:
        return DocumentService(settings=test_settings)

    app.dependency_overrides[get_document_service] = _override
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture()
def sample_pdf_bytes() -> bytes:
    """Minimal valid PDF content."""
    return _make_minimal_pdf()


@pytest.fixture()
def sample_docx_bytes() -> bytes:
    """Minimal valid DOCX content."""
    return _make_minimal_docx()


@pytest.fixture()
def oversized_pdf_bytes() -> bytes:
    """PDF content exceeding the 1 MB test limit."""
    return _make_minimal_pdf(size_bytes=2 * 1024 * 1024)
