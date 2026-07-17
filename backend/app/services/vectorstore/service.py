"""
Vector store service implemented using ChromaDB.

Handles persistent vector operations such as collection lifecycle, bulk insert,
metadata filtering, count, deletion, and semantic search.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import chromadb

from app.core.config import Settings
from app.core.logging import get_logger
from app.schemas.chunk import ChunkEmbedding, ChunkMetadata
from app.services.vectorstore.exceptions import CollectionNotFound, VectorStorageError

logger = get_logger(__name__)


class VectorStoreService:
    """Manages semantic vector operations using ChromaDB.

    Reuses a single persistent client and caches collection references to
    avoid overhead of repeated database openings and collections retrieval.
    All disk I/O operations are offloaded to separate threads using
    ``asyncio.to_thread`` to keep the FastAPI event loop responsive.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        db_path = Path(settings.VECTOR_DB_PATH).resolve()
        
        # Initialize the persistent client
        logger.info("Initializing ChromaDB PersistentClient at: %s", db_path)
        self._client = chromadb.PersistentClient(path=str(db_path))
        self._collection_name = settings.VECTOR_COLLECTION_NAME
        self._collection = None

    def _get_collection(self) -> Any:
        """Helper to lazily retrieve and cache the collection reference.

        Uses cosine similarity ("hnsw:space": "cosine") to make mapping of
        distances to similarity scores straightforward (similarity = 1 - distance).
        """
        if self._collection is None:
            try:
                self._collection = self._client.get_or_create_collection(
                    name=self._collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
            except Exception as exc:
                logger.error("Failed to retrieve or create collection: %s", exc)
                raise VectorStorageError(f"Failed to retrieve or create collection: {exc}") from exc
        return self._collection

    async def create_collection(self) -> None:
        """Create the collection if it doesn't already exist."""
        await asyncio.to_thread(self._get_collection)

    async def collection_exists(self, name: str | None = None) -> bool:
        """Check if the collection exists in ChromaDB.

        Args:
            name: Optional collection name. Defaults to configured collection name.
        """
        target_name = name or self._collection_name
        try:
            await asyncio.to_thread(self._client.get_collection, name=target_name)
            return True
        except Exception:
            return False

    async def add_chunks(
        self, chunks: list[ChunkMetadata], embeddings: list[ChunkEmbedding]
    ) -> None:
        """Batch insert chunks, metadata, and their embeddings into the collection.

        Args:
            chunks: List of ChunkMetadata schemas with text and metadata fields.
            embeddings: List of ChunkEmbedding schemas carrying the raw vectors.
        """
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise VectorStorageError("Mismatch between chunk count and embedding count.")

        collection = await asyncio.to_thread(self._get_collection)

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        vectors = [emb.embedding for emb in embeddings]
        
        # Prepare metadata safe for ChromaDB (no None values, datetimes formatted as ISO strings)
        metadatas = []
        for chunk in chunks:
            meta = {
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "chunk_index": chunk.chunk_index,
                "word_count": chunk.word_count,
                "checksum": chunk.checksum,
                "created_at": chunk.created_at.isoformat(),
            }
            if chunk.page_number is not None:
                meta["page_number"] = chunk.page_number
            metadatas.append(meta)

        try:
            logger.info("Batch inserting %d chunks into collection '%s'", len(ids), self._collection_name)
            await asyncio.to_thread(
                collection.add,
                ids=ids,
                documents=documents,
                embeddings=vectors,
                metadatas=metadatas
            )
        except Exception as exc:
            logger.error("Failed to add vectors to ChromaDB: %s", exc)
            raise VectorStorageError(f"Failed to add vectors: {exc}") from exc

    async def search(
        self,
        query_embedding: list[float],
        limit: int,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query ChromaDB for nearest neighbor vectors.

        Args:
            query_embedding: Dense embedding vector of the search query.
            limit: Maximum number of records to return (top_k).
            where: Metadata filtering options (e.g. {"document_id": "..."}).

        Returns:
            A list of dictionary records containing id, document (text), metadata, and distance.
        """
        exists = await self.collection_exists()
        if not exists:
            raise CollectionNotFound(self._collection_name)

        collection = await asyncio.to_thread(self._get_collection)

        try:
            # Query collection with one search query vector
            results = await asyncio.to_thread(
                collection.query,
                query_embeddings=[query_embedding],
                n_results=limit,
                where=where,
                include=["documents", "metadatas", "distances"]
            )
        except Exception as exc:
            logger.error("Failed to query ChromaDB collection: %s", exc)
            raise VectorStorageError(f"Search query execution failed: {exc}") from exc

        # Parse ChromaDB output format
        if not results or not results.get("ids") or len(results["ids"][0]) == 0:
            return []

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        hits = []
        for i in range(len(ids)):
            hits.append({
                "id": ids[i],
                "document": documents[i],
                "metadata": metadatas[i],
                "distance": distances[i],
            })
        return hits

    async def delete_document(self, document_id: str) -> None:
        """Remove all chunks associated with a specific document ID.

        Args:
            document_id: The document_id to match.
        """
        exists = await self.collection_exists()
        if not exists:
            return

        collection = await asyncio.to_thread(self._get_collection)
        try:
            logger.info("Deleting vectors for document_id: %s", document_id)
            await asyncio.to_thread(collection.delete, where={"document_id": document_id})
        except Exception as exc:
            logger.error("Failed to delete vectors for document %s: %s", document_id, exc)
            raise VectorStorageError(f"Deletion failed: {exc}") from exc

    async def delete_collection(self) -> None:
        """Delete the collection from ChromaDB."""
        exists = await self.collection_exists()
        if not exists:
            return

        try:
            logger.info("Deleting collection '%s' from ChromaDB", self._collection_name)
            await asyncio.to_thread(self._client.delete_collection, name=self._collection_name)
            self._collection = None
        except Exception as exc:
            logger.error("Failed to delete collection '%s': %s", self._collection_name, exc)
            raise VectorStorageError(f"Failed to delete collection: {exc}") from exc

    async def count(self) -> int:
        """Return the total number of vectors in the collection.

        Returns 0 if collection does not exist.
        """
        exists = await self.collection_exists()
        if not exists:
            return 0

        collection = await asyncio.to_thread(self._get_collection)
        try:
            return await asyncio.to_thread(collection.count)
        except Exception as exc:
            logger.error("Failed to count vectors in collection: %s", exc)
            raise VectorStorageError(f"Failed to count vectors: {exc}") from exc
