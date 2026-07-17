"""
Document API routes.

Thin route handlers that delegate all business logic to
:class:`~app.services.document.DocumentService`.
"""

from fastapi import APIRouter, Depends, UploadFile, status

from app.dependencies.document import get_document_service
from app.schemas.document import (
    DocumentListResponse,
    DocumentMetadata,
    DocumentUploadResponse,
    ProcessDocumentResponse,
)
from app.services.document import DocumentService

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"],
)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document",
    description="Upload a PDF or DOCX file. Returns document metadata on success.",
)
async def upload_document(
    file: UploadFile,
    service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Accept a file upload, validate, store, and return metadata."""
    metadata = await service.upload(file)
    return DocumentUploadResponse(document=metadata)


@router.get(
    "/",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all documents",
)
def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """Return metadata for every stored document."""
    documents = service.list_documents()
    return DocumentListResponse(total=len(documents), documents=documents)


@router.get(
    "/{document_id}",
    response_model=DocumentMetadata,
    status_code=status.HTTP_200_OK,
    summary="Get document metadata",
)
def get_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentMetadata:
    """Return metadata for a single document by its ID."""
    return service.get_document(document_id)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a document",
)
async def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> dict[str, str]:
    """Remove a document's file and metadata."""
    await service.delete_document(document_id)
    return {"message": f"Document {document_id} deleted successfully"}


@router.post(
    "/{document_id}/process",
    response_model=ProcessDocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Process a document",
    description=(
        "Run the document intelligence pipeline: "
        "extract text, clean, chunk, and generate embeddings. "
        "Returns aggregate processing stats (embeddings are not exposed)."
    ),
)
async def process_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> ProcessDocumentResponse:
    """Trigger the extraction → chunking → embedding pipeline."""
    return await service.process(document_id)