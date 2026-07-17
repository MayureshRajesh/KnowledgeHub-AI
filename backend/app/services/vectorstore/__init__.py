"""
Vector store service package.

Re-exports VectorStoreService and custom exceptions for consumer access.
"""

from app.services.vectorstore.exceptions import CollectionNotFound, VectorStorageError
from app.services.vectorstore.service import VectorStoreService

__all__ = ["VectorStoreService", "CollectionNotFound", "VectorStorageError"]
