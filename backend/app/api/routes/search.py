"""
Semantic search API routes.

Thin route handlers that delegate search logic to
:class:`~app.services.retrieval.RetrievalService`.
"""

from fastapi import APIRouter, Depends, status

from app.dependencies.document import get_retrieval_service
from app.services.retrieval.service import RetrievalService
from app.services.retrieval.models import SearchRequest, RetrievalResponse

router = APIRouter(
    prefix="/api/v1/search",
    tags=["Search"],
)


@router.post(
    "",
    response_model=RetrievalResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic vector search",
    description="Search documents semantically using natural language queries. Returns relevant text chunks with similarity scores.",
)
async def semantic_search(
    request: SearchRequest,
    service: RetrievalService = Depends(get_retrieval_service),
) -> RetrievalResponse:
    """Run query embedding, search ChromaDB, and return matched document chunks."""
    return await service.retrieve(
        query=request.query,
        top_k=request.top_k,
        min_score=request.min_score,
        document_id=request.document_id,
    )
