"""
Gemini service package.

Re-exports GeminiService for consumer access.
"""

from app.services.gemini.service import GeminiService

__all__ = ["GeminiService"]
