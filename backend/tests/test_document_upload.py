"""
Tests for the document upload system.

Covers:
- Successful PDF and DOCX uploads
- Invalid extension rejection
- Oversized file rejection
- Empty file rejection
- Duplicate filename handling
- Document retrieval by ID
- Document listing
- Document deletion
- Not-found error handling
"""

import pytest
from fastapi.testclient import TestClient


class TestDocumentUpload:
    """Upload endpoint tests."""

    def test_upload_pdf_success(
        self, client: TestClient, sample_pdf_bytes: bytes
    ) -> None:
        """POST /upload with a valid PDF returns 201 and correct metadata."""
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("report.pdf", sample_pdf_bytes, "application/pdf")},
        )

        assert response.status_code == 201
        body = response.json()
        assert body["message"] == "Document uploaded successfully"

        doc = body["document"]
        assert doc["original_filename"] == "report.pdf"
        assert doc["extension"] == ".pdf"
        assert doc["content_type"] == "application/pdf"
        assert doc["status"] == "uploaded"
        assert doc["size_bytes"] > 0
        assert doc["id"]
        assert doc["filename"].endswith(".pdf")

    def test_upload_docx_success(
        self, client: TestClient, sample_docx_bytes: bytes
    ) -> None:
        """POST /upload with a valid DOCX returns 201 and correct metadata."""
        response = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "notes.docx",
                    sample_docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )

        assert response.status_code == 201
        doc = response.json()["document"]
        assert doc["original_filename"] == "notes.docx"
        assert doc["extension"] == ".docx"
        assert doc["status"] == "uploaded"

    def test_upload_invalid_extension(self, client: TestClient) -> None:
        """POST /upload with a .txt file returns 400."""
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("readme.txt", b"hello world", "text/plain")},
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error_code"] == "VALIDATION_ERROR"
        assert ".txt" in body["detail"]

    def test_upload_oversized_file(
        self, client: TestClient, oversized_pdf_bytes: bytes
    ) -> None:
        """POST /upload with a file exceeding MAX_UPLOAD_SIZE_MB returns 400."""
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("huge.pdf", oversized_pdf_bytes, "application/pdf")},
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error_code"] == "VALIDATION_ERROR"
        assert "exceeds" in body["detail"].lower()

    def test_upload_empty_file(self, client: TestClient) -> None:
        """POST /upload with a 0-byte file returns 400."""
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error_code"] == "VALIDATION_ERROR"
        assert "empty" in body["detail"].lower()

    def test_upload_duplicate_filenames(
        self, client: TestClient, sample_pdf_bytes: bytes
    ) -> None:
        """Two uploads with the same original filename produce unique IDs."""
        r1 = client.post(
            "/api/v1/documents/upload",
            files={"file": ("same.pdf", sample_pdf_bytes, "application/pdf")},
        )
        r2 = client.post(
            "/api/v1/documents/upload",
            files={"file": ("same.pdf", sample_pdf_bytes, "application/pdf")},
        )

        assert r1.status_code == 201
        assert r2.status_code == 201

        id1 = r1.json()["document"]["id"]
        id2 = r2.json()["document"]["id"]
        assert id1 != id2

        # Both should preserve the original filename.
        assert r1.json()["document"]["original_filename"] == "same.pdf"
        assert r2.json()["document"]["original_filename"] == "same.pdf"


class TestDocumentRetrieval:
    """GET endpoints tests."""

    def test_list_documents_empty(self, client: TestClient) -> None:
        """GET / with no uploads returns an empty list."""
        response = client.get("/api/v1/documents/")
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 0
        assert body["documents"] == []

    def test_list_documents_after_upload(
        self, client: TestClient, sample_pdf_bytes: bytes
    ) -> None:
        """GET / after an upload returns the uploaded document."""
        client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
        )

        response = client.get("/api/v1/documents/")
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        assert body["documents"][0]["original_filename"] == "test.pdf"

    def test_get_document_by_id(
        self, client: TestClient, sample_pdf_bytes: bytes
    ) -> None:
        """GET /{id} returns the correct document metadata."""
        upload = client.post(
            "/api/v1/documents/upload",
            files={"file": ("lookup.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = upload.json()["document"]["id"]

        response = client.get(f"/api/v1/documents/{doc_id}")
        assert response.status_code == 200
        assert response.json()["id"] == doc_id
        assert response.json()["original_filename"] == "lookup.pdf"

    def test_get_document_not_found(self, client: TestClient) -> None:
        """GET /{id} with a non-existent ID returns 404."""
        response = client.get("/api/v1/documents/nonexistent123")
        assert response.status_code == 404
        assert response.json()["error_code"] == "NOT_FOUND"


class TestDocumentDeletion:
    """DELETE endpoint tests."""

    def test_delete_document(
        self, client: TestClient, sample_pdf_bytes: bytes
    ) -> None:
        """DELETE /{id} removes the document and returns 200."""
        upload = client.post(
            "/api/v1/documents/upload",
            files={"file": ("todelete.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = upload.json()["document"]["id"]

        # Delete.
        response = client.delete(f"/api/v1/documents/{doc_id}")
        assert response.status_code == 200
        assert "deleted" in response.json()["message"].lower()

        # Verify it's gone.
        get_response = client.get(f"/api/v1/documents/{doc_id}")
        assert get_response.status_code == 404

    def test_delete_document_not_found(self, client: TestClient) -> None:
        """DELETE /{id} with a non-existent ID returns 404."""
        response = client.delete("/api/v1/documents/nonexistent456")
        assert response.status_code == 404
        assert response.json()["error_code"] == "NOT_FOUND"
