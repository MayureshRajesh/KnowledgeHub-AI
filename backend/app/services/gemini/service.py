"""
Reusable Gemini API client.

Wraps the google-genai SDK to provide a single ``generate`` method
that any service (RAG, summarizer, title generator) can depend on.
"""

from __future__ import annotations

from google import genai
from google.genai import types
from fastapi import HTTPException

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class GeminiService:
    """Thin wrapper around the Google Gemini API.

    Reads API key, model name, and temperature from application settings.
    Raises ``HTTPException`` on failure so FastAPI can return a meaningful response.
    """

    def __init__(self, settings: Settings) -> None:
        # GOOGLE_API_KEY is the primary key; fall back to GEMINI_API_KEY for backward compat
        api_key = settings.GOOGLE_API_KEY or settings.GEMINI_API_KEY
        if not api_key:
            logger.warning("No Gemini API key configured (GOOGLE_API_KEY / GEMINI_API_KEY)")

        self._client = genai.Client(api_key=api_key)
        self._model = settings.GEMINI_MODEL
        self._temperature = settings.GEMINI_TEMPERATURE

    async def generate(self, prompt: str) -> str:
        """Send a prompt to Gemini and return the generated text.

        Args:
            prompt: The fully constructed prompt string.

        Returns:
            Generated text response from Gemini.

        Raises:
            HTTPException: 502 on API errors, 503 on timeout.
        """
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self._temperature,
                ),
            )
            return response.text

        except TimeoutError as exc:
            logger.error("Gemini request timed out: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Gemini API request timed out. Please try again.",
            ) from exc

        except Exception as exc:
            logger.error("Gemini API error: %s", exc)
            raise HTTPException(
                status_code=502,
                detail=f"Gemini API request failed: {exc}",
            ) from exc
