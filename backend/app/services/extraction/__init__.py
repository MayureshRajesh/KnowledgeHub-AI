"""
Extraction service package.

Re-exports the public API so consumers can write::

    from app.services.extraction import ExtractionService
"""

from app.services.extraction.service import ExtractionService

__all__ = ["ExtractionService"]
