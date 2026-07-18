"""
FastAPI dependency providers for document services.

Wires up all services in the document intelligence pipeline
with proper dependency injection. Each provider function constructs
a service with its required dependencies.

Usage in routes::

    from app.dependencies.document import get_document_service

    @router.post("/upload")
    async def upload(
        file: UploadFile,
        service: DocumentService = Depends(get_document_service),
    ):
        ...
"""

from app.core.config import Settings, get_settings
from app.services.chunking import ChunkingService
from app.services.chunking.strategies import (
    ChunkingStrategy,
    FixedSizeChunker,
    RecursiveCharacterChunker,
)
from app.services.document import DocumentService
from app.services.document.processing import DocumentProcessingService
from app.services.embedding import EmbeddingService
from app.services.embedding.provider import EmbeddingProvider
from app.services.embedding.providers.sentence_transformer import (
    SentenceTransformerProvider,
)
from app.services.extraction import ExtractionService
from app.services.vectorstore.service import VectorStoreService
from app.services.retrieval.service import RetrievalService


def _build_chunking_strategy(settings: Settings) -> ChunkingStrategy:
    """Select the chunking strategy based on configuration.

    This factory keeps strategy selection logic out of the service
    layer. Adding a new strategy only requires extending this function
    and the config enum — no service changes needed.
    """
    if settings.CHUNKING_STRATEGY == "fixed":
        return FixedSizeChunker(
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
        )
    # Default to recursive (better semantic boundaries).
    return RecursiveCharacterChunker(
        chunk_size=settings.CHUNK_SIZE,
        overlap=settings.CHUNK_OVERLAP,
    )


def get_embedding_provider() -> EmbeddingProvider:
    """Return the configured embedding provider.

    Currently returns ``SentenceTransformerProvider``. When additional
    providers are added (OpenAI, VoyageAI, etc.), this function can
    read a config value to select the appropriate implementation.
    """
    return SentenceTransformerProvider(settings=get_settings())


def get_extraction_service() -> ExtractionService:
    """Construct and return an ExtractionService."""
    return ExtractionService()


def get_chunking_service() -> ChunkingService:
    """Construct and return a ChunkingService with the configured strategy."""
    settings = get_settings()
    strategy = _build_chunking_strategy(settings)
    return ChunkingService(strategy=strategy)


def get_embedding_service() -> EmbeddingService:
    """Construct and return an EmbeddingService with the configured provider."""
    provider = get_embedding_provider()
    return EmbeddingService(provider=provider)


# Module-level cache to enforce singleton behavior for the ChromaDB client
_vectorstore_service_instance = None


def get_vectorstore_service() -> VectorStoreService:
    """Return a cached VectorStoreService instance to reuse a single ChromaDB PersistentClient."""
    global _vectorstore_service_instance
    if _vectorstore_service_instance is None:
        from app.services.vectorstore.service import VectorStoreService
        _vectorstore_service_instance = VectorStoreService(settings=get_settings())
    return _vectorstore_service_instance


def get_retrieval_service() -> RetrievalService:
    """Construct and return a RetrievalService with embedding and vectorstore services."""
    from app.services.retrieval.service import RetrievalService
    return RetrievalService(
        settings=get_settings(),
        embedding_service=get_embedding_service(),
        vectorstore_service=get_vectorstore_service(),
    )


def get_processing_service() -> DocumentProcessingService:
    """Construct and return a DocumentProcessingService with all dependencies."""
    return DocumentProcessingService(
        extraction_service=get_extraction_service(),
        chunking_service=get_chunking_service(),
        embedding_service=get_embedding_service(),
        vectorstore_service=get_vectorstore_service(),
    )


def get_document_service() -> DocumentService:
    """Construct and return a DocumentService with processing capabilities.

    The processing service is injected so the ``/process`` endpoint
    can trigger the full pipeline.
    """
    return DocumentService(
        settings=get_settings(),
        processing_service=get_processing_service(),
    )


def get_gemini_service() -> "GeminiService":
    """Construct and return a GeminiService with the configured API key and model."""
    from app.services.gemini.service import GeminiService
    return GeminiService(settings=get_settings())


def get_rag_service() -> "RAGService":
    """Construct and return a RAGService with retrieval and Gemini dependencies."""
    from app.services.rag.service import RAGService
    return RAGService(
        settings=get_settings(),
        retrieval_service=get_retrieval_service(),
        gemini_service=get_gemini_service(),
    )

