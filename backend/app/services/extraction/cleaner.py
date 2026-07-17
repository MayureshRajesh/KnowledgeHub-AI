"""
Text cleaning pipeline for extracted document text.

Each cleaning step is a standalone function for testability.
``TextCleaner`` composes them into a configurable pipeline.
"""

from __future__ import annotations

import re
import unicodedata

from app.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Individual cleaning functions
# ---------------------------------------------------------------------------

def normalize_unicode(text: str) -> str:
    """Apply NFC Unicode normalization.

    NFC ensures that characters with multiple representations
    (e.g., é vs e + combining accent) are stored consistently.
    """
    return unicodedata.normalize("NFC", text)


def remove_control_characters(text: str) -> str:
    """Remove non-printable control characters except newlines and tabs.

    Preserves \\n (0x0A), \\r (0x0D), and \\t (0x09) since they
    carry structural meaning in extracted text.
    """
    return "".join(
        ch for ch in text
        if not unicodedata.category(ch).startswith("C")
        or ch in ("\n", "\r", "\t")
    )


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace while preserving paragraph breaks.

    - Multiple spaces/tabs → single space
    - 3+ consecutive newlines → double newline (paragraph break)
    - Strips leading/trailing whitespace from each line
    """
    # Collapse horizontal whitespace (spaces, tabs) to single space.
    text = re.sub(r"[^\S\n]+", " ", text)
    # Collapse 3+ newlines to double newline (paragraph separator).
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing whitespace from each line.
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines)


def strip_header_footer_patterns(text: str) -> str:
    """Remove common header/footer patterns from extracted text.

    Targets patterns like:
    - "Page 1 of 10", "Page 1", "- 1 -"
    - Repeated lines that appear on every page (simplified heuristic)
    """
    # Remove "Page X of Y" patterns.
    text = re.sub(r"(?i)\bpage\s+\d+\s+of\s+\d+\b", "", text)
    # Remove standalone page numbers like "- 1 -" or "— 3 —".
    text = re.sub(r"^[\s\-—]*\d+[\s\-—]*$", "", text, flags=re.MULTILINE)
    return text


# ---------------------------------------------------------------------------
# Cleaner class
# ---------------------------------------------------------------------------

# Default pipeline order — each function takes and returns a string.
_DEFAULT_PIPELINE: list[callable] = [
    normalize_unicode,
    remove_control_characters,
    normalize_whitespace,
    strip_header_footer_patterns,
]


class TextCleaner:
    """Composable text cleaning pipeline.

    The default pipeline applies:
    1. Unicode normalization (NFC)
    2. Control character removal
    3. Whitespace normalization
    4. Header/footer pattern stripping

    Custom pipelines can be injected via the constructor for
    domain-specific cleaning (e.g., legal, medical documents).
    """

    def __init__(
        self,
        pipeline: list[callable] | None = None,
    ) -> None:
        self._pipeline = pipeline or list(_DEFAULT_PIPELINE)

    def clean(self, text: str) -> str:
        """Run the full cleaning pipeline on the input text."""
        result = text
        for step in self._pipeline:
            result = step(result)

        # Final trim.
        result = result.strip()

        logger.debug(
            "Text cleaned: %d chars → %d chars", len(text), len(result)
        )
        return result
