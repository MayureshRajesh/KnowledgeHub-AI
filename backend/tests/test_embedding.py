"""
Tests for the embedding service.

Uses a mock EmbeddingProvider — no model download required.
Covers:
- EmbeddingService with mocked provider
- embed_chunks() returns correct ChunkEmbedding objects
- embed_query() returns a single vector
- embed_document() returns a single vector
- Provider abstraction works with any implementation
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pytest

from app.schemas.chunk import ChunkEmbedding, ChunkMetadata
from app.services.embedding.provider import EmbeddingProvider
from app.services.embedding.service import EmbeddingService


# ---------------------------------------------------------------------------
# Mock provider — returns deterministic fake embeddings
# ---------------------------------------------------------------------------


class MockEmbeddingProvider(EmbeddingProvider):
    """Fake provider that returns deterministic vectors.

    Each text is embedded as a fixed-dimension vector where each
    element is derived from the text hash. This avoids downloading
    any model while still testing the full service contract.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension
        self.call_count = 0

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic fake embeddings."""
        self.call_count += 1
        embeddings = []
        for text in texts:
            # Deterministic: same text → same embedding.
            hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
            embedding = [
                float((hash_val + i) % 1000) / 1000.0
                for i in range(self._dimension)
            ]
            embeddings.append(embedding)
        return embeddings

    def get_dimension(self) -> int:
        return self._dimension

    def get_model_name(self) -> str:
        return "mock-model-v1"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_provider() -> MockEmbeddingProvider:
    """Return a fresh mock embedding provider."""
    return MockEmbeddingProvider(dimension=384)


@pytest.fixture()
def embedding_service(mock_provider: MockEmbeddingProvider) -> EmbeddingService:
    """Return an EmbeddingService backed by the mock provider."""
    return EmbeddingService(provider=mock_provider)


def _make_chunk(
    chunk_id: str = "chunk1",
    document_id: str = "doc1",
    text: str = "Test chunk text",
    chunk_index: int = 0,
) -> ChunkMetadata:
    """Create a ChunkMetadata for testing."""
    return ChunkMetadata(
        chunk_id=chunk_id,
        document_id=document_id,
        filename="test.pdf",
        page_number=1,
        chunk_index=chunk_index,
        text=text,
        start_char=0,
        end_char=len(text),
        word_count=len(text.split()),
        checksum=hashlib.sha256(text.encode()).hexdigest(),
        created_at=datetime.now(timezone.utc),
        metadata={},
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEmbeddingService:
    """Tests for EmbeddingService with mocked provider."""

    @pytest.mark.asyncio
    async def test_embed_chunks_returns_correct_count(
        self, embedding_service: EmbeddingService
    ) -> None:
        """embed_chunks() returns one ChunkEmbedding per input chunk."""
        chunks = [
            _make_chunk(chunk_id=f"c{i}", text=f"Chunk number {i}", chunk_index=i)
            for i in range(5)
        ]

        results = await embedding_service.embed_chunks(chunks)

        assert len(results) == 5
        for result in results:
            assert isinstance(result, ChunkEmbedding)

    @pytest.mark.asyncio
    async def test_embed_chunks_correct_chunk_ids(
        self, embedding_service: EmbeddingService
    ) -> None:
        """Each ChunkEmbedding references the correct chunk ID."""
        chunks = [
            _make_chunk(chunk_id="alpha", text="Alpha text", chunk_index=0),
            _make_chunk(chunk_id="beta", text="Beta text", chunk_index=1),
        ]

        results = await embedding_service.embed_chunks(chunks)

        assert results[0].chunk_id == "alpha"
        assert results[1].chunk_id == "beta"

    @pytest.mark.asyncio
    async def test_embed_chunks_correct_dimension(
        self, embedding_service: EmbeddingService, mock_provider: MockEmbeddingProvider
    ) -> None:
        """Embeddings have the expected dimensionality."""
        chunks = [_make_chunk()]
        results = await embedding_service.embed_chunks(chunks)

        assert len(results[0].embedding) == mock_provider.get_dimension()

    @pytest.mark.asyncio
    async def test_embed_empty_chunks(
        self, embedding_service: EmbeddingService
    ) -> None:
        """Empty chunk list returns empty result."""
        results = await embedding_service.embed_chunks([])
        assert results == []

    @pytest.mark.asyncio
    async def test_embed_query(
        self, embedding_service: EmbeddingService, mock_provider: MockEmbeddingProvider
    ) -> None:
        """embed_query() returns a single vector."""
        result = await embedding_service.embed_query("What is AI?")

        assert isinstance(result, list)
        assert len(result) == mock_provider.get_dimension()
        assert all(isinstance(v, float) for v in result)

    @pytest.mark.asyncio
    async def test_embed_document(
        self, embedding_service: EmbeddingService, mock_provider: MockEmbeddingProvider
    ) -> None:
        """embed_document() returns a single vector for the full text."""
        result = await embedding_service.embed_document(
            "This is a full document about artificial intelligence."
        )

        assert isinstance(result, list)
        assert len(result) == mock_provider.get_dimension()

    @pytest.mark.asyncio
    async def test_deterministic_embeddings(
        self, embedding_service: EmbeddingService
    ) -> None:
        """Same text always produces the same embedding."""
        result1 = await embedding_service.embed_query("deterministic test")
        result2 = await embedding_service.embed_query("deterministic test")
        assert result1 == result2

    @pytest.mark.asyncio
    async def test_different_texts_different_embeddings(
        self, embedding_service: EmbeddingService
    ) -> None:
        """Different texts produce different embeddings."""
        result1 = await embedding_service.embed_query("text one")
        result2 = await embedding_service.embed_query("text two")
        assert result1 != result2

    @pytest.mark.asyncio
    async def test_provider_is_called(
        self, embedding_service: EmbeddingService, mock_provider: MockEmbeddingProvider
    ) -> None:
        """The provider's embed_texts is called when the service embeds."""
        await embedding_service.embed_query("hello")
        assert mock_provider.call_count == 1


class TestEmbeddingProviderInterface:
    """Tests for the EmbeddingProvider abstraction."""

    def test_mock_provider_dimension(self) -> None:
        """Mock provider reports the configured dimension."""
        provider = MockEmbeddingProvider(dimension=128)
        assert provider.get_dimension() == 128

    def test_mock_provider_model_name(self) -> None:
        """Mock provider reports its model name."""
        provider = MockEmbeddingProvider()
        assert provider.get_model_name() == "mock-model-v1"

    def test_custom_dimension(self) -> None:
        """Provider supports custom dimensionality."""
        provider = MockEmbeddingProvider(dimension=768)
        service = EmbeddingService(provider=provider)
        # Service can be constructed with any provider dimension.
        assert provider.get_dimension() == 768
