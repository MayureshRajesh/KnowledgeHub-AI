"""
Custom exceptions for the extraction service.

These exceptions integrate with the document exception hierarchy
so the existing exception handlers in main.py can catch them.
"""

from app.services.document.exceptions import DocumentError


class ExtractionError(DocumentError):
    """Raised when text extraction fails for a document."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message, error_code="EXTRACTION_ERROR")


class UnsupportedFormatError(ExtractionError):
    """Raised when a document's format has no registered extractor."""

    def __init__(self, extension: str) -> None:
        super().__init__(
            message=f"No extractor available for format: '{extension}'"
        )
        self.error_code = "UNSUPPORTED_FORMAT"
