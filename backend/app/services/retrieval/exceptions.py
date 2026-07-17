"""
Custom exceptions for the retrieval service.
"""

from app.services.document.exceptions import DocumentError


class RetrievalError(DocumentError):
    """Base exception for all retrieval operations."""

    def __init__(self, message: str = "Retrieval operation failed", error_code: str = "RETRIEVAL_ERROR") -> None:
        super().__init__(message=message, error_code=error_code)


class SearchError(RetrievalError):
    """Raised when semantic vector search fails or query is invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message, error_code="SEARCH_ERROR")
