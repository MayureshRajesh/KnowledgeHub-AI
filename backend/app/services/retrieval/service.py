"""
Retrieval service managing semantic search.

Combines EmbeddingService (to embed queries) and VectorStoreService (to search vector databases)
to return highly relevant text chunks, completely abstracted from underlying database details.
"""

from __future__ import annotations

import time
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger
from app.services.embedding.service import EmbeddingService
from app.services.vectorstore.service import VectorStoreService
from app.services.retrieval.models import RetrievalResponse, SearchResult
from app.services.retrieval.exceptions import SearchError

logger = get_logger(__name__)


class RetrievalService:
    """Orchestrates semantic retrieval by coordinating embedding generation and vector search.

    Abstracts database-specific structures by receiving plain queries and returning
    fully resolved SearchResult and RetrievalResponse models.
    """

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        vectorstore_service: VectorStoreService,
    ) -> None:
        self._settings = settings
        self._embedding = embedding_service
        self._vectorstore = vectorstore_service

    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
        document_id: str | None = None,
    ) -> RetrievalResponse:
        """Embed the query and run semantic search in ChromaDB.

        Args:
            query: User's plain text search question.
            top_k: Maximum number of relevant chunks to retrieve. Defaults to Settings.TOP_K_RESULTS.
            min_score: Minimum similarity score threshold [0.0 - 1.0].
            document_id: Optional document ID to restrict search.

        Returns:
            RetrievalResponse with search results.
        """
        start_time = time.perf_counter()

        # Fallbacks to settings defaults
        limit = top_k if top_k is not None else self._settings.TOP_K_RESULTS
        threshold = min_score if min_score is not None else self._settings.SIMILARITY_THRESHOLD

        logger.info("Executing retrieve: query='%s', top_k=%d, min_score=%s, document_id=%s",
                    query, limit, threshold, document_id)

        if not query.strip():
            raise SearchError("Search query cannot be empty.")

        try:
            # 1. Generate query embedding
            query_embedding = await self._embedding.embed_query(query)

            # 2. Build metadata filter
            where_filter = None
            if document_id:
                where_filter = {"document_id": document_id}

            # 3. Perform semantic search
            hits = await self._vectorstore.search(
                query_embedding=query_embedding,
                limit=limit,
                where=where_filter,
            )

            # 4. Map hits to SearchResult and apply threshold filtering
            results = []
            for hit in hits:
                distance = hit.get("distance", 1.0)
                # Since collection hnsw:space is cosine: similarity = 1.0 - distance
                similarity_score = max(0.0, min(1.0, 1.0 - distance))

                if similarity_score < threshold:
                    continue

                metadata_payload = hit.get("metadata", {})
                page_num = metadata_payload.get("page_number")
                # Parse to integer if present (ChromaDB stores int, but ensure type safety)
                page_number = int(page_num) if page_num is not None else None

                results.append(
                    SearchResult(
                        document_id=metadata_payload.get("document_id", ""),
                        filename=metadata_payload.get("filename", ""),
                        page_number=page_number,
                        chunk_index=int(metadata_payload.get("chunk_index", 0)),
                        text=hit.get("document", ""),
                        similarity_score=similarity_score,
                        metadata=metadata_payload,
                    )
                )

            # 5. Sort descending by similarity score
            results.sort(key=lambda x: x.similarity_score, reverse=True)

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            logger.info("Retrieve complete: %d hits found (filtered from raw %d), time=%.1fms",
                        len(results), len(hits), elapsed_ms)

            return RetrievalResponse(
                query=query,
                top_k=limit,
                results=results,
                processing_time_ms=elapsed_ms,
            )

        except Exception as exc:
            logger.error("Error during search retrieval: %s", exc)
            if not isinstance(exc, SearchError):
                raise SearchError(f"Retrieval search failed: {exc}") from exc
            raise

    async def retrieve_by_document(
        self,
        query: str,
        document_id: str,
        top_k: int | None = None,
    ) -> RetrievalResponse:
        """Filter semantic search to a specific document ID.

        Args:
            query: Plain text query.
            document_id: ID of the document to restrict the search to.
            top_k: Optional limit on results.
        """
        return await self.retrieve(query=query, top_k=top_k, document_id=document_id)

    async def retrieve_with_filters(
        self,
        query: str,
        filters: dict[str, Any],
        top_k: int | None = None,
    ) -> RetrievalResponse:
        """Execute semantic search with generic metadata filter mapping.

        Args:
            query: Plain text query.
            filters: Key-value dictionary representing metadata filters.
            top_k: Optional limit on results.
        """
        start_time = time.perf_counter()
        limit = top_k if top_k is not None else self._settings.TOP_K_RESULTS

        if not query.strip():
            raise SearchError("Search query cannot be empty.")

        try:
            query_embedding = await self._embedding.embed_query(query)
            
            hits = await self._vectorstore.search(
                query_embedding=query_embedding,
                limit=limit,
                where=filters,
            )

            results = []
            for hit in hits:
                distance = hit.get("distance", 1.0)
                similarity_score = max(0.0, min(1.0, 1.0 - distance))

                metadata_payload = hit.get("metadata", {})
                page_num = metadata_payload.get("page_number")
                page_number = int(page_num) if page_num is not None else None

                results.append(
                    SearchResult(
                        document_id=metadata_payload.get("document_id", ""),
                        filename=metadata_payload.get("filename", ""),
                        page_number=page_number,
                        chunk_index=int(metadata_payload.get("chunk_index", 0)),
                        text=hit.get("document", ""),
                        similarity_score=similarity_score,
                        metadata=metadata_payload,
                    )
                )

            results.sort(key=lambda x: x.similarity_score, reverse=True)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            return RetrievalResponse(
                query=query,
                top_k=limit,
                results=results,
                processing_time_ms=elapsed_ms,
            )
        except Exception as exc:
            logger.error("Error in retrieve_with_filters: %s", exc)
            raise SearchError(f"Filter-based retrieval failed: {exc}") from exc
