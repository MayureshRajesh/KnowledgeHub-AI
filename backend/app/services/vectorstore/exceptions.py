"""
Custom exceptions for the vector store service.

These inherit from the base DocumentError so that global exception handlers
can catch and format them appropriately.
"""

from app.services.document.exceptions import DocumentError


class VectorStorageError(DocumentError):
    """Base exception for all vector storage operations."""

    def __init__(self, message: str = "Vector storage operation failed", error_code: str = "VECTOR_STORAGE_ERROR") -> None:
        super().__init__(message=message, error_code=error_code)


class CollectionNotFound(VectorStorageError):
    """Raised when an operation is performed on a collection that does not exist."""

    def __init__(self, collection_name: str) -> None:
        super().__init__(
            message=f"ChromaDB collection not found: {collection_name}",
            error_code="COLLECTION_NOT_FOUND"
        )
