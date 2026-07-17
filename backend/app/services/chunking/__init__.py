"""
Chunking service package.

Re-exports the public API so consumers can write::

    from app.services.chunking import ChunkingService
"""

from app.services.chunking.service import ChunkingService

__all__ = ["ChunkingService"]
