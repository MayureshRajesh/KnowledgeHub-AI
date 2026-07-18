"""
AI chat API routes.

Thin route handler that delegates RAG logic to
:class:`~app.services.rag.RAGService`.
"""

from fastapi import APIRouter, Depends, status

from app.dependencies.document import get_rag_service
from app.services.rag.service import RAGService
from app.services.rag.models import ChatRequest, ChatResponse

router = APIRouter(
    prefix="/api/v1/chat",
    tags=["Chat"],
)


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="AI-powered document Q&A",
    description="Ask a question and get a grounded answer using retrieved document context via Gemini.",
)
async def chat(
    request: ChatRequest,
    service: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    """Run the full RAG pipeline: retrieve → build prompt → generate answer."""
    return await service.chat(
        question=request.question,
        top_k=request.top_k,
    )
