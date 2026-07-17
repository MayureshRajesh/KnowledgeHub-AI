"""
Unit tests for the VectorStoreService.

Uses an isolated temporary directory for ChromaDB PersistentClient to ensure
test isolation and zero pollution of development data.
"""

from datetime import datetime, timezone
import hashlib
from pathlib import Path

import pytest

from app.core.config import Settings
from app.schemas.chunk import ChunkEmbedding, ChunkMetadata
from app.services.vectorstore.exceptions import CollectionNotFound, VectorStorageError
from app.services.vectorstore.service import VectorStoreService


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    """Create isolated settings with temporary upload and vector DB paths."""
    upload_dir = tmp_path / "test_uploads"
    upload_dir.mkdir()
    db_dir = tmp_path / "test_chroma"
    db_dir.mkdir()
    
    return Settings(
        UPLOAD_DIR=str(upload_dir),
        VECTOR_DB_PATH=str(db_dir),
        VECTOR_COLLECTION_NAME="test_collection_kb"
    )


@pytest.fixture()
def vector_service(temp_settings: Settings) -> VectorStoreService:
    """Instantiate VectorStoreService with test configurations."""
    return VectorStoreService(settings=temp_settings)


def _create_test_chunk(
    chunk_id: str,
    doc_id: str = "doc_abc",
    text: str = "Standard test text chunk for vector database storage.",
    idx: int = 0
) -> ChunkMetadata:
    """Helper to construct ChunkMetadata."""
    return ChunkMetadata(
        chunk_id=chunk_id,
        document_id=doc_id,
        filename="test_file.pdf",
        page_number=2,
        chunk_index=idx,
        text=text,
        start_char=0,
        end_char=len(text),
        word_count=len(text.split()),
        checksum=hashlib.sha256(text.encode()).hexdigest(),
        created_at=datetime.now(timezone.utc),
        metadata={}
    )


def _create_test_embedding(chunk_id: str, dimension: int = 384) -> ChunkEmbedding:
    """Helper to construct ChunkEmbedding with deterministic vector."""
    # Deterministic vector elements
    val = float(int(hashlib.md5(chunk_id.encode()).hexdigest(), 16) % 100) / 100.0
    embedding = [val] * dimension
    return ChunkEmbedding(
        chunk_id=chunk_id,
        embedding=embedding
    )


# ---------------------------------------------------------------------------
# VectorStoreService tests
# ---------------------------------------------------------------------------


class TestVectorStoreService:
    """Tests for VectorStoreService CRUD and query operations."""

    @pytest.mark.asyncio
    async def test_create_and_exists_collection(self, vector_service: VectorStoreService) -> None:
        """Creating collection makes collection_exists return True."""
        assert not await vector_service.collection_exists()
        await vector_service.create_collection()
        assert await vector_service.collection_exists()

    @pytest.mark.asyncio
    async def test_add_and_count_chunks(self, vector_service: VectorStoreService) -> None:
        """Adding chunks successfully inserts them and updates the count."""
        chunks = [
            _create_test_chunk("chk_1", doc_id="doc_1", text="First chunk content."),
            _create_test_chunk("chk_2", doc_id="doc_1", text="Second chunk content."),
        ]
        embeddings = [
            _create_test_embedding("chk_1"),
            _create_test_embedding("chk_2"),
        ]

        await vector_service.add_chunks(chunks, embeddings)
        assert await vector_service.count() == 2

    @pytest.mark.asyncio
    async def test_search_vectors(self, vector_service: VectorStoreService) -> None:
        """Semantic search retrieves the nearest vectors with correct metadata."""
        chunks = [
            _create_test_chunk("chk_a", doc_id="doc_a", text="The CPU executes process instructions.", idx=0),
            _create_test_chunk("chk_b", doc_id="doc_a", text="Photosynthesis converts light to energy.", idx=1),
        ]
        embeddings = [
            # Ensure query embedding matches cpu chunk closely
            ChunkEmbedding(chunk_id="chk_a", embedding=[1.0] * 384),
            ChunkEmbedding(chunk_id="chk_b", embedding=[0.0] * 384),
        ]

        await vector_service.add_chunks(chunks, embeddings)
        
        # Query with embedding matching chk_a
        query_vector = [0.9] * 384
        hits = await vector_service.search(query_embedding=query_vector, limit=1)

        assert len(hits) == 1
        assert hits[0]["id"] == "chk_a"
        assert hits[0]["document"] == "The CPU executes process instructions."
        assert hits[0]["metadata"]["document_id"] == "doc_a"
        assert hits[0]["metadata"]["filename"] == "test_file.pdf"
        assert hits[0]["metadata"]["page_number"] == 2
        assert hits[0]["metadata"]["chunk_index"] == 0

    @pytest.mark.asyncio
    async def test_search_with_where_filter(self, vector_service: VectorStoreService) -> None:
        """Search filters results by metadata (where dictionary)."""
        chunks = [
            _create_test_chunk("chk_f1", doc_id="doc_filtered_1", text="CPU process scheduling algorithms."),
            _create_test_chunk("chk_f2", doc_id="doc_filtered_2", text="CPU process thread virtualization."),
        ]
        # Same embeddings
        embeddings = [
            ChunkEmbedding(chunk_id="chk_f1", embedding=[0.5] * 384),
            ChunkEmbedding(chunk_id="chk_f2", embedding=[0.5] * 384),
        ]

        await vector_service.add_chunks(chunks, embeddings)

        # Query and restrict filter to doc_filtered_2
        query_vector = [0.5] * 384
        hits = await vector_service.search(
            query_embedding=query_vector,
            limit=2,
            where={"document_id": "doc_filtered_2"}
        )

        assert len(hits) == 1
        assert hits[0]["id"] == "chk_f2"

    @pytest.mark.asyncio
    async def test_delete_document_vectors(self, vector_service: VectorStoreService) -> None:
        """Deleting a document removes all its chunks but keeps other documents' chunks."""
        chunks = [
            _create_test_chunk("chk_x1", doc_id="doc_x", text="Content for document X."),
            _create_test_chunk("chk_y1", doc_id="doc_y", text="Content for document Y."),
        ]
        embeddings = [
            _create_test_embedding("chk_x1"),
            _create_test_embedding("chk_y1"),
        ]

        await vector_service.add_chunks(chunks, embeddings)
        assert await vector_service.count() == 2

        # Delete doc_x
        await vector_service.delete_document("doc_x")
        assert await vector_service.count() == 1

        # Search should only return chk_y1
        hits = await vector_service.search(query_embedding=[0.5]*384, limit=2)
        assert len(hits) == 1
        assert hits[0]["id"] == "chk_y1"

    @pytest.mark.asyncio
    async def test_delete_collection(self, vector_service: VectorStoreService) -> None:
        """Deleting the collection unregisters it and sets count to 0."""
        await vector_service.create_collection()
        assert await vector_service.collection_exists()

        await vector_service.delete_collection()
        assert not await vector_service.collection_exists()
        assert await vector_service.count() == 0

    @pytest.mark.asyncio
    async def test_search_nonexistent_collection_raises(self, vector_service: VectorStoreService) -> None:
        """Searching a nonexistent collection raises CollectionNotFound exception."""
        # Ensure collection does not exist
        if await vector_service.collection_exists():
            await vector_service.delete_collection()

        with pytest.raises(CollectionNotFound):
            await vector_service.search(query_embedding=[0.1]*384, limit=5)
