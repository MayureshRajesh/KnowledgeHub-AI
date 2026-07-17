"""
Custom exceptions for the document service.

These exceptions are raised by the service layer and caught by
the API layer to return appropriate HTTP responses.
"""


class DocumentError(Exception):
    """Base exception for all document-related errors."""

    def __init__(self, message: str, error_code: str = "DOCUMENT_ERROR") -> None:
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


class DocumentValidationError(DocumentError):
    """Raised when a file fails validation (type, size, content)."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message, error_code="VALIDATION_ERROR")


class DocumentNotFoundError(DocumentError):
    """Raised when a document ID does not exist in the store."""

    def __init__(self, document_id: str) -> None:
        super().__init__(
            message=f"Document not found: {document_id}",
            error_code="NOT_FOUND",
        )


class DocumentStorageError(DocumentError):
    """Raised when a disk I/O operation fails."""

    def __init__(self, message: str = "File storage operation failed") -> None:
        super().__init__(message=message, error_code="STORAGE_ERROR")
