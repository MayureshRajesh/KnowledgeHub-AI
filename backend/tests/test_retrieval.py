"""
Unit tests for the RetrievalService.

Uses mocks for the underlying VectorStoreService and EmbeddingService to test
retrieval logic, similarity threshold filtering, and result mapping.
"""

from datetime import datetime, timezone
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.core.config import Settings
from app.services.retrieval.service import RetrievalService
from app.services.retrieval.exceptions import SearchError
from app.services.retrieval.models import RetrievalResponse


@pytest.fixture()
def mock_embedding_service() -> MagicMock:
    """Mock the EmbeddingService."""
    service = MagicMock()
    service.embed_query = AsyncMock(return_value=[0.1, 0.2, 0.3])
    return service


@pytest.fixture()
def mock_vectorstore_service() -> MagicMock:
    """Mock the VectorStoreService."""
    service = MagicMock()
    # Mock search response with deterministic distances
    service.search = AsyncMock(return_value=[
        {
            "id": "chunk_1",
            "document": "CPU scheduling handles allocation of CPU processes.",
            "distance": 0.1,  # Similarity = 1 - 0.1 = 0.9
            "metadata": {
                "document_id": "doc_1",
                "filename": "os.pdf",
                "page_number": 3,
                "chunk_index": 0,
            }
        },
        {
            "id": "chunk_2",
            "document": "Virtual memory abstracts physical memory addressing.",
            "distance": 0.6,  # Similarity = 1 - 0.6 = 0.4
            "metadata": {
                "document_id": "doc_1",
                "filename": "os.pdf",
                "page_number": 5,
                "chunk_index": 1,
            }
        }
    ])
    return service


@pytest.fixture()
def retrieval_service(
    mock_embedding_service: MagicMock,
    mock_vectorstore_service: MagicMock
) -> RetrievalService:
    """Instantiate RetrievalService with mocks."""
    settings = Settings(
        TOP_K_RESULTS=5,
        SIMILARITY_THRESHOLD=0.3
    )
    return RetrievalService(
        settings=settings,
        embedding_service=mock_embedding_service,
        vectorstore_service=mock_vectorstore_service
    )


# ---------------------------------------------------------------------------
# RetrievalService tests
# ---------------------------------------------------------------------------


class TestRetrievalService:
    """Tests for semantic search retrieval logic and threshold filtering."""

    @pytest.mark.asyncio
    async def test_retrieve_success(
        self,
        retrieval_service: RetrievalService,
        mock_embedding_service: MagicMock,
        mock_vectorstore_service: MagicMock
    ) -> None:
        """Successful retrieve executes pipeline and returns sorted mapped results."""
        response = await retrieval_service.retrieve(query="os process scheduling")

        assert isinstance(response, RetrievalResponse)
        assert response.query == "os process scheduling"
        assert len(response.results) == 2

        # Verify sorting (descending by score: 0.9 followed by 0.4)
        assert response.results[0].similarity_score == 0.9
        assert response.results[0].score == 0.9  # alias score
        assert response.results[0].text == "CPU scheduling handles allocation of CPU processes."
        assert response.results[0].page_number == 3
        assert response.results[0].page == 3  # alias page

        assert response.results[1].similarity_score == 0.4
        assert response.results[1].text == "Virtual memory abstracts physical memory addressing."

        # Verify underlying calls
        mock_embedding_service.embed_query.assert_called_once_with("os process scheduling")
        mock_vectorstore_service.search.assert_called_once()

    @pytest.mark.asyncio
    async def test_retrieve_min_score_filter(
        self,
        retrieval_service: RetrievalService
    ) -> None:
        """Min score threshold filters out low-similarity chunks."""
        # Using a min_score threshold of 0.5 should filter out chunk_2 (similarity = 0.4)
        response = await retrieval_service.retrieve(
            query="os process scheduling",
            min_score=0.5
        )

        assert len(response.results) == 1
        assert response.results[0].document_id == "doc_1"
        assert response.results[0].text.startswith("CPU scheduling")

    @pytest.mark.asyncio
    async def test_retrieve_by_document(
        self,
        retrieval_service: RetrievalService,
        mock_vectorstore_service: MagicMock
    ) -> None:
        """retrieve_by_document correctly passes document_id filter to vector store."""
        await retrieval_service.retrieve_by_document(
            query="virtual memory",
            document_id="doc_xyz",
            top_k=2
        )

        mock_vectorstore_service.search.assert_called_once_with(
            query_embedding=[0.1, 0.2, 0.3],
            limit=2,
            where={"document_id": "doc_xyz"}
        )

    @pytest.mark.asyncio
    async def test_empty_query_raises_search_error(
        self,
        retrieval_service: RetrievalService
    ) -> None:
        """Empty query text immediately raises a SearchError."""
        with pytest.raises(SearchError, match="Search query cannot be empty"):
            await retrieval_service.retrieve(query="   ")
