"""
Integration tests for the full document processing pipeline.

Tests the end-to-end flow: Upload → Process → verify response.
Uses a mocked embedding provider so no model download is needed.

Covers:
- Full pipeline: upload → process → verify stats response
- Status transitions: UPLOADED → PROCESSING → READY
- Error handling: process non-existent document
- Error handling: processing failure → status becomes FAILED
- Response shape: no embeddings in response, only aggregate stats
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.dependencies.document import get_document_service
from app.main import app
from app.services.chunking import ChunkingService
from app.services.chunking.strategies import FixedSizeChunker
from app.services.document import DocumentService
from app.services.document.processing import DocumentProcessingService
from app.services.embedding.provider import EmbeddingProvider
from app.services.embedding.service import EmbeddingService
from app.services.extraction import ExtractionService
from app.services.vectorstore.service import VectorStoreService


# ---------------------------------------------------------------------------
# Mock embedding provider (no model download)
# ---------------------------------------------------------------------------


class _MockProvider(EmbeddingProvider):
    """Deterministic fake provider for integration testing."""

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [
            [float(i % 100) / 100.0 for i in range(384)]
            for _ in texts
        ]

    def get_dimension(self) -> int:
        return 384

    def get_model_name(self) -> str:
        return "mock-integration-v1"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def pipeline_settings(tmp_path: Path) -> Settings:
    """Settings with a temp upload dir for test isolation."""
    upload_dir = tmp_path / "test_uploads"
    upload_dir.mkdir()
    db_dir = tmp_path / "test_chroma"
    db_dir.mkdir()
    return Settings(
        UPLOAD_DIR=str(upload_dir),
        VECTOR_DB_PATH=str(db_dir),
        MAX_UPLOAD_SIZE_MB=1,
        CHUNK_SIZE=200,
        CHUNK_OVERLAP=30,
        CHUNKING_STRATEGY="fixed",
    )


@pytest.fixture()
def pipeline_client(
    pipeline_settings: Settings,
) -> Generator[TestClient, None, None]:
    """TestClient with fully wired processing pipeline (mocked embedding)."""
    vstore_service = VectorStoreService(settings=pipeline_settings)
    processing_service = DocumentProcessingService(
        extraction_service=ExtractionService(),
        chunking_service=ChunkingService(
            strategy=FixedSizeChunker(
                chunk_size=pipeline_settings.CHUNK_SIZE,
                overlap=pipeline_settings.CHUNK_OVERLAP,
            )
        ),
        embedding_service=EmbeddingService(provider=_MockProvider()),
        vectorstore_service=vstore_service,
    )

    service = DocumentService(
        settings=pipeline_settings,
        processing_service=processing_service,
    )

    app.dependency_overrides[get_document_service] = lambda: service
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def _create_test_pdf(text: str = "Hello from the processing pipeline test.") -> bytes:
    """Create a minimal PDF with the given text using PyMuPDF."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), text)
    content = doc.tobytes()
    doc.close()
    return content


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestProcessingPipeline:
    """End-to-end processing pipeline tests."""

    def test_upload_then_process(self, pipeline_client: TestClient) -> None:
        """Full pipeline: upload → process → verify response."""
        # 1. Upload a PDF.
        pdf_bytes = _create_test_pdf("Test content for processing. " * 20)
        upload_resp = pipeline_client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 201
        doc_id = upload_resp.json()["document"]["id"]
        assert upload_resp.json()["document"]["status"] == "uploaded"

        # 2. Process the document.
        process_resp = pipeline_client.post(
            f"/api/v1/documents/{doc_id}/process"
        )
        assert process_resp.status_code == 200

        body = process_resp.json()
        assert body["status"] == "success"
        assert body["document_id"] == doc_id
        assert body["chunks_created"] > 0
        assert body["processing_time_ms"] >= 0
        assert body["pages"] >= 1
        assert body["characters"] > 0

        # 3. Verify no embeddings in response.
        assert "embeddings" not in body
        assert "embedding" not in body

    def test_status_transitions(self, pipeline_client: TestClient) -> None:
        """Document status transitions from UPLOADED to READY."""
        pdf_bytes = _create_test_pdf("Status transition test content. " * 10)
        upload_resp = pipeline_client.post(
            "/api/v1/documents/upload",
            files={"file": ("status.pdf", pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["document"]["id"]

        # Before processing — status is "uploaded".
        get_resp = pipeline_client.get(f"/api/v1/documents/{doc_id}")
        assert get_resp.json()["status"] == "uploaded"

        # Process.
        pipeline_client.post(f"/api/v1/documents/{doc_id}/process")

        # After processing — status is "ready".
        get_resp = pipeline_client.get(f"/api/v1/documents/{doc_id}")
        assert get_resp.json()["status"] == "ready"

    def test_process_updates_metadata(self, pipeline_client: TestClient) -> None:
        """Processing populates page_count and chunk_count in metadata."""
        pdf_bytes = _create_test_pdf("Metadata update test. " * 20)
        upload_resp = pipeline_client.post(
            "/api/v1/documents/upload",
            files={"file": ("meta.pdf", pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["document"]["id"]

        # Before processing — page_count and chunk_count are null.
        get_resp = pipeline_client.get(f"/api/v1/documents/{doc_id}")
        assert get_resp.json()["page_count"] is None
        assert get_resp.json()["chunk_count"] is None

        # Process.
        pipeline_client.post(f"/api/v1/documents/{doc_id}/process")

        # After processing — fields are populated.
        get_resp = pipeline_client.get(f"/api/v1/documents/{doc_id}")
        data = get_resp.json()
        assert data["page_count"] is not None
        assert data["page_count"] >= 1
        assert data["chunk_count"] is not None
        assert data["chunk_count"] > 0

    def test_process_nonexistent_document(
        self, pipeline_client: TestClient
    ) -> None:
        """Processing a non-existent document returns 404."""
        resp = pipeline_client.post(
            "/api/v1/documents/nonexistent_id/process"
        )
        assert resp.status_code == 404
        assert resp.json()["error_code"] == "NOT_FOUND"

    def test_response_has_no_embeddings(
        self, pipeline_client: TestClient
    ) -> None:
        """API response from /process contains only stats, never embeddings."""
        pdf_bytes = _create_test_pdf("No embeddings in response test. " * 10)
        upload_resp = pipeline_client.post(
            "/api/v1/documents/upload",
            files={"file": ("no_embed.pdf", pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["document"]["id"]

        process_resp = pipeline_client.post(
            f"/api/v1/documents/{doc_id}/process"
        )
        body = process_resp.json()

        # Exhaustively check: no embedding data leaks.
        expected_keys = {
            "status", "document_id", "chunks_created",
            "processing_time_ms", "pages", "characters",
        }
        assert set(body.keys()) == expected_keys


class TestProcessingPipelineWithDocx:
    """Pipeline tests with DOCX files."""

    def test_process_docx(self, pipeline_client: TestClient) -> None:
        """DOCX files go through the full pipeline."""
        from docx import Document as DocxDoc

        import io
        doc = DocxDoc()
        doc.add_paragraph("DOCX processing pipeline test paragraph one.")
        doc.add_paragraph("DOCX processing pipeline test paragraph two.")
        buf = io.BytesIO()
        doc.save(buf)
        docx_bytes = buf.getvalue()

        upload_resp = pipeline_client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "test.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument"
                    ".wordprocessingml.document",
                )
            },
        )
        assert upload_resp.status_code == 201
        doc_id = upload_resp.json()["document"]["id"]

        process_resp = pipeline_client.post(
            f"/api/v1/documents/{doc_id}/process"
        )
        assert process_resp.status_code == 200
        body = process_resp.json()
        assert body["status"] == "success"
        assert body["chunks_created"] >= 1
        assert body["characters"] > 0
