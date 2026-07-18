"""
Prompt construction for the RAG pipeline.

Isolated from Gemini so prompts are easy to iterate on
without touching service logic.
"""

from __future__ import annotations

from app.services.retrieval.models import SearchResult


class PromptBuilder:
    """Builds grounded prompts from retrieved document chunks.

    Each chunk is formatted as a numbered block with source metadata
    so Gemini can reference pages naturally in its answer.
    """

    _SYSTEM_INSTRUCTION = (
        "You are KnowledgeHub AI.\n\n"
        "You answer questions ONLY using the provided document context.\n\n"
        "Rules:\n"
        "• Do not invent facts.\n"
        "• Do not use outside knowledge.\n"
        "• If the answer cannot be found, clearly say so.\n"
        "• Cite page numbers naturally when appropriate.\n"
        "• Keep answers concise and accurate."
    )

    @classmethod
    def build(cls, question: str, chunks: list[SearchResult]) -> str:
        """Build a complete prompt from a question and retrieved chunks.

        Args:
            question: The user's original question.
            chunks: Retrieved document chunks with metadata.

        Returns:
            Fully formatted prompt string ready for Gemini.
        """
        context_blocks = []
        for i, chunk in enumerate(chunks, start=1):
            source_label = chunk.filename or "Unknown"
            if chunk.page_number is not None:
                source_label += f", Page {chunk.page_number}"

            context_blocks.append(f"[{i}] ({source_label})\n{chunk.text}")

        context_section = "\n\n".join(context_blocks) if context_blocks else "(No context provided)"

        return (
            f"{cls._SYSTEM_INSTRUCTION}\n\n"
            f"Context:\n{context_section}\n\n"
            f"Question:\n{question}"
        )
