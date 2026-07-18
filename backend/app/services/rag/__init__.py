"""
RAG service package.

Re-exports RAGService for consumer access.
"""

from app.services.rag.service import RAGService

__all__ = ["RAGService"]
