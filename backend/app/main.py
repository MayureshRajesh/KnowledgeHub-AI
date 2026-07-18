"""
KnowledgeHub AI — FastAPI application entrypoint.

Configures middleware, logging, exception handlers, and route registration.
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes.documents import router as document_router
from app.api.routes.search import router as search_router
from app.api.routes.chat import router as chat_router
from app.core.config import get_settings
from app.core.logging import setup_logging, get_logger
from app.middleware.cors import setup_cors
from app.services.document.exceptions import (
    DocumentError,
    DocumentNotFoundError,
    DocumentStorageError,
    DocumentValidationError,
)
from app.services.extraction.exceptions import ExtractionError
from app.services.vectorstore.exceptions import CollectionNotFound, VectorStorageError
from app.services.retrieval.exceptions import RetrievalError, SearchError

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

settings = get_settings()
setup_logging(level="DEBUG" if settings.DEBUG else "INFO")
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Run startup and shutdown tasks."""
    # --- Startup ---
    settings.UPLOAD_DIR_PATH.mkdir(parents=True, exist_ok=True)
    logger.info("Upload directory ready: %s", settings.UPLOAD_DIR_PATH)
    
    # Ensure Vector DB directory exists
    from pathlib import Path
    Path(settings.VECTOR_DB_PATH).mkdir(parents=True, exist_ok=True)
    logger.info("Vector DB directory ready: %s", settings.VECTOR_DB_PATH)

    # Initialize ChromaDB collection on startup so search doesn't fail on empty DB
    try:
        from app.dependencies.document import get_vectorstore_service
        vstore = get_vectorstore_service()
        await vstore.create_collection()
        logger.info("Vector DB collection ready: %s", settings.VECTOR_COLLECTION_NAME)
    except Exception as exc:
        logger.error("Failed to initialize Vector DB collection: %s", exc)
    
    logger.info("%s v%s started", settings.PROJECT_NAME, settings.VERSION)
    yield
    # --- Shutdown ---
    logger.info("%s shutting down", settings.PROJECT_NAME)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Enterprise AI Knowledge Assistant",
    lifespan=lifespan,
)

# Middleware
setup_cors(app)

# Routes
app.include_router(document_router)
app.include_router(search_router)
app.include_router(chat_router)


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(DocumentValidationError)
async def handle_validation_error(
    request: Request, exc: DocumentValidationError
) -> JSONResponse:
    """Return 400 for validation failures (bad extension, MIME, empty file)."""
    logger.warning("Validation error: %s", exc.message)
    return JSONResponse(
        status_code=400,
        content={"detail": exc.message, "error_code": exc.error_code},
    )


@app.exception_handler(DocumentNotFoundError)
async def handle_not_found_error(
    request: Request, exc: DocumentNotFoundError
) -> JSONResponse:
    """Return 404 when a document ID is not found."""
    logger.warning("Not found: %s", exc.message)
    return JSONResponse(
        status_code=404,
        content={"detail": exc.message, "error_code": exc.error_code},
    )


@app.exception_handler(DocumentStorageError)
async def handle_storage_error(
    request: Request, exc: DocumentStorageError
) -> JSONResponse:
    """Return 500 for internal storage failures."""
    logger.error("Storage error: %s", exc.message)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal storage error occurred",
            "error_code": exc.error_code,
        },
    )


@app.exception_handler(ExtractionError)
async def handle_extraction_error(
    request: Request, exc: ExtractionError
) -> JSONResponse:
    """Return 422 when text extraction fails."""
    logger.warning("Extraction error: %s", exc.message)
    return JSONResponse(
        status_code=422,
        content={"detail": exc.message, "error_code": exc.error_code},
    )


@app.exception_handler(CollectionNotFound)
async def handle_collection_not_found(
    request: Request, exc: CollectionNotFound
) -> JSONResponse:
    """Return 404 when collection does not exist."""
    logger.warning("Collection not found: %s", exc.message)
    return JSONResponse(
        status_code=404,
        content={"detail": exc.message, "error_code": exc.error_code},
    )


@app.exception_handler(SearchError)
async def handle_search_error(
    request: Request, exc: SearchError
) -> JSONResponse:
    """Return 400 for search query errors."""
    logger.warning("Search query error: %s", exc.message)
    return JSONResponse(
        status_code=400,
        content={"detail": exc.message, "error_code": exc.error_code},
    )


@app.exception_handler(VectorStorageError)
async def handle_vector_storage_error(
    request: Request, exc: VectorStorageError
) -> JSONResponse:
    """Return 500 for database storage failures."""
    logger.error("Vector storage error: %s", exc.message)
    return JSONResponse(
        status_code=500,
        content={"detail": exc.message, "error_code": exc.error_code},
    )


@app.exception_handler(RetrievalError)
async def handle_retrieval_error(
    request: Request, exc: RetrievalError
) -> JSONResponse:
    """Return 500 for general retrieval failures."""
    logger.error("Retrieval error: %s", exc.message)
    return JSONResponse(
        status_code=500,
        content={"detail": exc.message, "error_code": exc.error_code},
    )


@app.exception_handler(DocumentError)
async def handle_document_error(
    request: Request, exc: DocumentError
) -> JSONResponse:
    """Catch-all for any unhandled document errors."""
    logger.error("Document error: %s", exc.message)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal error occurred",
            "error_code": exc.error_code,
        },
    )


# ---------------------------------------------------------------------------
# Root endpoints (preserved from original)
# ---------------------------------------------------------------------------

@app.get("/")
def root() -> dict[str, str]:
    return {
        "status": "running",
        "project": "KnowledgeHub AI"
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "healthy"
    }