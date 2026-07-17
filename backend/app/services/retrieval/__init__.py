"""
Retrieval service package.

Re-exports RetrievalService and custom exceptions for consumer access.
"""

from app.services.retrieval.exceptions import RetrievalError, SearchError
from app.services.retrieval.service import RetrievalService

__all__ = ["RetrievalService", "RetrievalError", "SearchError"]
