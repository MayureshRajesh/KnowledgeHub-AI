"""
Document service package.

Re-exports the public API so consumers can write::

    from app.services.document import DocumentService
    from app.services.document import DocumentProcessingService
"""

from app.services.document.processing import DocumentProcessingService
from app.services.document.service import DocumentService

__all__ = ["DocumentService", "DocumentProcessingService"]
