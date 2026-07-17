"""
End-to-end integration tests for semantic search retrieval.

Verifies the full pipeline flow:
Upload document → Process (including text extraction, chunking, embedding,
and storing in ChromaDB) → Semantic search endpoint → Validating results and filters.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.dependencies.document import get_document_service, get_retrieval_service
from app.main import app
from app.services.chunking import ChunkingService
from app.services.chunking.strategies import FixedSizeChunker
from app.services.document import DocumentService
from app.services.document.processing import DocumentProcessingService
from app.services.embedding import EmbeddingService
from app.services.embedding.provider import EmbeddingProvider
from app.services.extraction import ExtractionService
from app.services.vectorstore.service import VectorStoreService
from app.services.retrieval.service import RetrievalService


# ---------------------------------------------------------------------------
# Mock embedding provider for speed and isolation
# ---------------------------------------------------------------------------


class MockIntegrationEmbeddingProvider(EmbeddingProvider):
    """Deterministic embedding provider that maps specific words to query matching vectors."""

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        for text in texts:
            # If text has CPU, return high value vectors.
            if "CPU" in text or "cpu" in text.lower():
                vector = [0.9] * 384
            elif "Photosynthesis" in text or "photosynthesis" in text.lower():
                vector = [0.1] * 384
            else:
                vector = [0.5] * 384
            embeddings.append(vector)
        return embeddings

    def get_dimension(self) -> int:
        return 384

    def get_model_name(self) -> str:
        return "mock-integration-retrieval-v1"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def custom_settings(tmp_path: Path) -> Settings:
    """Isolate settings for integration test runs."""
    upload_dir = tmp_path / "uploads_integration"
    upload_dir.mkdir()
    db_dir = tmp_path / "chroma_integration"
    db_dir.mkdir()
    
    return Settings(
        UPLOAD_DIR=str(upload_dir),
        VECTOR_DB_PATH=str(db_dir),
        VECTOR_COLLECTION_NAME="integration_knowledge",
        CHUNK_SIZE=200,
        CHUNK_OVERLAP=0,
        CHUNKING_STRATEGY="fixed",
        TOP_K_RESULTS=5,
        SIMILARITY_THRESHOLD=0.3
    )


@pytest.fixture()
def client(custom_settings: Settings) -> Generator[TestClient, None, None]:
    """Wired FastAPI client containing real VectorStore and mock Embeddings."""
    # Shared vectorstore service
    vstore_service = VectorStoreService(settings=custom_settings)
    
    # Mock embedding service
    embed_service = EmbeddingService(provider=MockIntegrationEmbeddingProvider())
    
    processing_service = DocumentProcessingService(
        extraction_service=ExtractionService(),
        chunking_service=ChunkingService(
            strategy=FixedSizeChunker(
                chunk_size=custom_settings.CHUNK_SIZE,
                overlap=custom_settings.CHUNK_OVERLAP
            )
        ),
        embedding_service=embed_service,
        vectorstore_service=vstore_service
    )

    doc_service = DocumentService(
        settings=custom_settings,
        processing_service=processing_service
    )
    
    ret_service = RetrievalService(
        settings=custom_settings,
        embedding_service=embed_service,
        vectorstore_service=vstore_service
    )

    # Apply overrides
    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_retrieval_service] = lambda: ret_service
    
    with TestClient(app) as c:
        yield c
        
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _create_fitz_pdf(text: str, filename: str = "test.pdf") -> bytes:
    """Build a minimal PDF with specified text using PyMuPDF."""
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestSemanticRetrievalIntegration:
    """Validates the full semantic pipeline and the search endpoint."""

    def test_pipeline_and_semantic_search(self, client: TestClient) -> None:
        """Upload, Process, Search, and check matched output."""
        # 1. Upload Document 1 (CPU Content)
        doc1_pdf = _create_fitz_pdf("A CPU executes process scheduling instructions.", "cpu.pdf")
        r_upload1 = client.post(
            "/api/v1/documents/upload",
            files={"file": ("cpu.pdf", doc1_pdf, "application/pdf")},
        )
        assert r_upload1.status_code == 201
        doc1_id = r_upload1.json()["document"]["id"]

        # 2. Upload Document 2 (Photosynthesis Content)
        doc2_pdf = _create_fitz_pdf("Photosynthesis converts solar energy to chemical energy.", "biology.pdf")
        r_upload2 = client.post(
            "/api/v1/documents/upload",
            files={"file": ("biology.pdf", doc2_pdf, "application/pdf")},
        )
        assert r_upload2.status_code == 201
        doc2_id = r_upload2.json()["document"]["id"]

        # 3. Process Document 1 and 2
        r_proc1 = client.post(f"/api/v1/documents/{doc1_id}/process")
        assert r_proc1.status_code == 200
        
        r_proc2 = client.post(f"/api/v1/documents/{doc2_id}/process")
        assert r_proc2.status_code == 200

        # 4. Search Semantically for CPU
        # Query: "CPU scheduling query" maps to [0.9] vectors.
        # CPU document maps to [0.9] vectors (distance = 0.0, similarity = 1.0)
        # Photosynthesis document maps to [0.1] vectors (distance = 0.8 * 384 sum, similarity = low)
        r_search = client.post(
            "/api/v1/search",
            json={"query": "CPU scheduling query", "top_k": 2}
        )
        assert r_search.status_code == 200
        body = r_search.json()
        
        assert body["query"] == "CPU scheduling query"
        assert len(body["results"]) >= 1
        
        # CPU document should be the top match
        top_hit = body["results"][0]
        assert top_hit["filename"] == "cpu.pdf"
        assert "CPU" in top_hit["text"]
        assert top_hit["similarity_score"] > 0.9
        assert top_hit["score"] == top_hit["similarity_score"]

    def test_search_filters(self, client: TestClient) -> None:
        """Validate document_id and minimum similarity score filters."""
        # Upload & Process
        pdf_bytes = _create_fitz_pdf("CPU process execution details.", "cpu_details.pdf")
        r_upload = client.post(
            "/api/v1/documents/upload",
            files={"file": ("cpu_details.pdf", pdf_bytes, "application/pdf")},
        )
        doc_id = r_upload.json()["document"]["id"]
        client.post(f"/api/v1/documents/{doc_id}/process")

        # Test Filter: min_score
        # A query for CPU with high similarity
        r_search_thresh = client.post(
            "/api/v1/search",
            json={"query": "CPU process", "min_score": 0.95}
        )
        assert r_search_thresh.status_code == 200
        # Should match if similarity score is 1.0 (exact match)
        assert len(r_search_thresh.json()["results"]) == 1

        # Test Filter: min_score too high
        r_search_high = client.post(
            "/api/v1/search",
            json={"query": "CPU process", "min_score": 1.1} # should fail validation or return 0
        )
        # Pydantic validation handles max 1.0
        assert r_search_high.status_code == 422 # Pydantic error

        # Test Filter: document_id restriction
        # Search with wrong document ID -> should return 0 results
        r_search_doc = client.post(
            "/api/v1/search",
            json={"query": "CPU process", "document_id": "nonexistent_doc_id"}
        )
        assert r_search_doc.status_code == 200
        assert len(r_search_doc.json()["results"]) == 0
