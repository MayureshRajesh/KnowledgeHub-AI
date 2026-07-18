# KnowledgeHub AI

A RAG (Retrieval-Augmented Generation) based knowledge management application built with a Python FastAPI backend, Chroma vector database, and modern Frontend application.

## Project Structure

```text
knowledgehub-ai/
│
├── backend/                    # FastAPI Python Backend
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   │       ├── documents.py        # Document CRUD + processing endpoints
│   │   │       ├── search.py           # Semantic retrieval search endpoint
│   │   │       └── chat.py             # AI chat (RAG) endpoint
│   │   ├── core/
│   │   │   ├── config.py               # Settings (env-var driven)
│   │   │   └── logging.py              # Structured logging setup
│   │   ├── dependencies/
│   │   │   └── document.py             # FastAPI Depends() providers
│   │   ├── middleware/
│   │   │   └── cors.py                 # CORS middleware
│   │   ├── models/                     # Database models (future)
│   │   ├── schemas/
│   │   │   ├── document.py             # Document request/response models
│   │   │   ├── extraction.py           # ExtractionResult, PageContent
│   │   │   └── chunk.py                # ChunkMetadata, ChunkEmbedding
│   │   ├── services/
│   │   │   ├── document/
│   │   │   │   ├── exceptions.py       # Custom exceptions
│   │   │   │   ├── validator.py        # File validation
│   │   │   │   ├── storage.py          # Async file I/O
│   │   │   │   ├── service.py          # CRUD orchestration layer
│   │   │   │   └── processing.py       # AI pipeline orchestrator (Chroma integration)
│   │   │   ├── extraction/
│   │   │   │   ├── extractors.py       # PDF (PyMuPDF) & DOCX extractors
│   │   │   │   ├── cleaner.py          # Text cleaning pipeline
│   │   │   │   ├── service.py          # Extraction facade
│   │   │   │   └── exceptions.py       # Extraction errors
│   │   │   ├── chunking/
│   │   │   │   ├── strategies.py       # Fixed-size & recursive chunkers
│   │   │   │   └── service.py          # Chunking orchestrator
│   │   │   ├── embedding/
│   │   │   │   ├── provider.py         # EmbeddingProvider ABC
│   │   │   │   ├── providers/
│   │   │   │   │   └── sentence_transformer.py  # SentenceTransformer impl
│   │   │   │   └── service.py          # Embedding service
│   │   │   ├── llm_provider/           # LLM provider abstraction (future)
│   │   │   ├── gemini/                 # Reusable Gemini API client
│   │   │   │   └── service.py          # Gemini wrapper (generate text)
│   │   │   ├── rag/                    # RAG chat pipeline
│   │   │   │   ├── models.py           # ChatRequest, ChatSource, ChatResponse
│   │   │   │   ├── prompt_builder.py   # Grounded prompt construction
│   │   │   │   └── service.py          # RAG orchestrator (retrieve → prompt → generate)
│   │   │   ├── retrieval/              # Semantic retrieval package
│   │   │   │   ├── exceptions.py       # Retrieval exceptions
│   │   │   │   ├── models.py           # Search models (Request, Result, Response)
│   │   │   │   └── service.py          # Query embedding + search coordinator
│   │   │   └── vectorstore/            # Vector store package
│   │   │       ├── exceptions.py       # Collection/Chroma exceptions
│   │   │       ├── models.py           # Vector database schemas
│   │   │       └── service.py          # ChromaDB persistent client wrapper
│   │   ├── utils/                      # Utility helpers
│   │   └── main.py                     # Application entrypoint
│   │
│   ├── uploads/                # Uploaded documents storage
│   ├── tests/                  # Pytest test suite
│   ├── requirements.txt
│   └── .env                    # Environment variables
│
├── frontend/                   # Frontend Web Application
├── docs/                       # Project documentation
├── .gitignore
└── README.md
```

## Architecture

### Service Responsibilities

| Service | Responsibility |
|---------|---------------|
| **DocumentService** | CRUD operations: upload, list, get, delete. Deletes metadata, local files, and semantic vectors in ChromaDB. |
| **DocumentProcessingService** | Full pipeline coordinator: extract → clean → chunk → embed → store in ChromaDB. |
| **VectorStoreService** | ChromaDB interface: manages collection life cycle, adds chunk embeddings, searches nearest neighbors, deletes document vectors. |
| **RetrievalService** | High-level query executor: embeds search term, queries vector store, handles score mappings, and applies threshold filters. |
| **GeminiService** | Reusable Gemini API wrapper. Any service (RAG, summarizer, title generator) can depend on it. |
| **RAGService** | Orchestrates retrieval-augmented generation: retrieve chunks → build prompt → call Gemini → return grounded answer with citations. |
| **ExtractionService** | Text extraction facade. Picks extractor by format, runs cleaning. |
| **PDFExtractor** | Extracts page-by-page text from PDFs using PyMuPDF. |
| **DOCXExtractor** | Extracts paragraphs from DOCX files using python-docx. |
| **TextCleaner** | Composable text cleaning pipeline (Unicode, whitespace, etc.). |
| **ChunkingService** | Delegates to a pluggable chunking strategy. |
| **FixedSizeChunker** | Splits text by character count with configurable overlap. |
| **RecursiveCharacterChunker** | Recursively splits by semantic separators (paragraphs → sentences → words). |
| **EmbeddingService** | Generates embeddings via a pluggable provider. |
| **EmbeddingProvider** | Abstract interface — swap backends without changing service code. |
| **SentenceTransformerProvider** | Wraps sentence-transformers with lazy loading + async execution. |

---

### Document Processing Pipeline

```mermaid
flowchart TD
    A["📄 Upload"] --> B["📝 Extract"]
    B --> C["✂️ Chunk"]
    C --> D["🧠 Embed"]
    D --> E[("ChromaDB")]
```

Documents are marked as **READY** only after successfully traversing the entire processing pipeline and indexing into the vector store.

---

### AI Chat Pipeline

```mermaid
flowchart TD
    A["❓ Question"] --> B["🧠 Embed Query"]
    B --> C[("Semantic Search")]
    C --> D["📚 Top K Chunks"]
    D --> E["🔧 Prompt Builder"]
    E --> F["✨ Gemini"]
    F --> G["💬 Grounded Answer"]
```

---

## Vector Store Schema (ChromaDB)

Each chunk is stored in a configurable ChromaDB collection containing:

- **ID**: `chunk_id` (UUID generated during chunking)
- **Document**: Plain text chunk content
- **Embedding**: Dense float vector (e.g. 384 dimensions for `all-MiniLM-L6-v2`)
- **Metadata**:
  - `document_id`: Parent document UUID
  - `filename`: Original upload name
  - `page_number`: 1-indexed source page (if available)
  - `chunk_index`: Sequence position index
  - `word_count`: Number of words in chunk
  - `checksum`: SHA-256 hash of the chunk text
  - `created_at`: Creation timestamp (formatted as ISO-8601 string)

---

## Setup Instructions

### Backend Setup

1. **Navigate to the backend directory:**
   ```bash
   cd backend
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env` file in the `backend/` directory (a template is included). Key settings:

   | Variable             | Default              | Description                              |
   |----------------------|----------------------|------------------------------------------|
   | `PORT`               | `8000`               | Server port                              |
   | `HOST`               | `0.0.0.0`            | Server bind address                      |
   | `MAX_UPLOAD_SIZE_MB` | `10`                 | Maximum upload file size in MB           |
   | `CHUNK_SIZE`         | `512`                | Chunk size in characters                 |
   | `CHUNK_OVERLAP`      | `50`                 | Overlap between consecutive chunks       |
   | `CHUNKING_STRATEGY`  | `recursive`          | Chunking algorithm: `fixed` or `recursive` |
   | `EMBEDDING_MODEL`    | `all-MiniLM-L6-v2`  | Sentence-transformers model name         |
   | `EMBEDDING_BATCH_SIZE` | `32`               | Batch size for embedding generation      |
   | `VECTOR_DB_PATH`     | `./storage/chromadb` | Local persistent directory for ChromaDB  |
   | `VECTOR_COLLECTION_NAME`| `knowledgehub`    | ChromaDB collection name                 |
   | `TOP_K_RESULTS`      | `5`                  | Default count of search matches to return |
   | `SIMILARITY_THRESHOLD`| `0.5`               | Default minimum similarity score [0.0 - 1.0]|
   | `GOOGLE_API_KEY`     | `""`                 | Google Gemini API key                    |
   | `GEMINI_MODEL`       | `gemini-2.0-flash`   | Gemini model identifier                  |
   | `GEMINI_TEMPERATURE` | `0.3`                | Generation temperature (lower = more factual) |

5. **Run the server:**
   ```bash
   python -m uvicorn app.main:app --reload
   ```

6. **Run tests:**
   ```bash
   python -m pytest tests/ -v
   ```

---

## REST API Docs

### 1. Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@/path/to/document.pdf"
```

**Response** (`201 Created`):
```json
{
  "message": "Document uploaded successfully",
  "document": {
    "id": "a1b2c3d4e5f6...",
    "filename": "a1b2c3d4e5f6...pdf",
    "original_filename": "document.pdf",
    "content_type": "application/pdf",
    "extension": ".pdf",
    "size_bytes": 102400,
    "uploaded_at": "2026-07-17T09:00:00Z",
    "status": "uploaded",
    "page_count": null,
    "chunk_count": null
  }
}
```

### 2. Process a document

Processes local document and indexes chunks into ChromaDB:

```bash
curl -X POST http://localhost:8000/api/v1/documents/{document_id}/process
```

**Response** (`200 OK`):
```json
{
  "status": "success",
  "document_id": "a1b2c3d4e5f6...",
  "chunks_created": 15,
  "processing_time_ms": 342.5,
  "pages": 5,
  "characters": 12500
}
```

### 3. Semantic Search

Searches matching text chunks across all indexed documents:

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is process scheduling?",
    "top_k": 3,
    "min_score": 0.4
  }'
```

**Response** (`200 OK`):
```json
{
  "query": "What is process scheduling?",
  "top_k": 3,
  "results": [
    {
      "document_id": "a1b2c3d4e5f6...",
      "filename": "operating_systems.pdf",
      "page_number": 8,
      "page": 8,
      "chunk_index": 12,
      "text": "Process scheduling is an essential OS module that allocates CPU cores...",
      "similarity_score": 0.9325,
      "score": 0.9325,
      "metadata": {
        "document_id": "a1b2c3d4e5f6...",
        "filename": "operating_systems.pdf",
        "chunk_index": 12,
        "word_count": 86,
        "checksum": "3b4f9c34a...",
        "created_at": "2026-07-17T09:12:00"
      }
    }
  ],
  "processing_time_ms": 142.1
}
```

### 4. Delete a document

Deletes metadata, local files, and removes all stored vectors from ChromaDB:

```bash
curl -X DELETE http://localhost:8000/api/v1/documents/{document_id}
```

**Response** (`200 OK`):
```json
{
  "message": "Document a1b2c3d4e5f6... deleted successfully"
}
```

### 5. AI Chat (RAG)

Ask a question and get a grounded answer using retrieved document context:

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the leadership policy?",
    "top_k": 5
  }'
```

**Response** (`200 OK`):
```json
{
  "answer": "According to ISO/IEC 27001, top management shall establish an information security policy...",
  "sources": [
    {
      "document": "ISO27001.pdf",
      "page": 5,
      "score": 0.91
    },
    {
      "document": "ISO27001.pdf",
      "page": 6,
      "score": 0.88
    }
  ],
  "retrieved_chunks": 5,
  "confidence": 0.90,
  "retrieval_time_ms": 62.3,
  "generation_time_ms": 612.5,
  "processing_time_ms": 674.8
}
```

**Empty Retrieval Response:**
```json
{
  "answer": "I couldn't find relevant information in the uploaded documents.",
  "sources": [],
  "retrieved_chunks": 0,
  "confidence": null,
  "retrieval_time_ms": 45.2,
  "generation_time_ms": 0.0,
  "processing_time_ms": 45.2
}
```

---

## Error Handling

| Status | Error Code | Description |
|--------|------------|-------------|
| `400`  | `VALIDATION_ERROR` | Empty, oversized, or unsupported upload formats. |
| `400`  | `SEARCH_ERROR` | Empty query parameter passed to search endpoint. |
| `400`  | — | Empty question passed to chat endpoint. |
| `404`  | `NOT_FOUND` | Requested document ID was not found. |
| `404`  | `COLLECTION_NOT_FOUND` | ChromaDB collection does not exist yet. |
| `422`  | `EXTRACTION_ERROR` | Text extraction pipeline parsing failed. |
| `500`  | `STORAGE_ERROR` | Local disk write failure. |
| `500`  | `VECTOR_STORAGE_ERROR` | ChromaDB database read/write failures. |
| `502`  | — | Gemini API request failed. |
| `503`  | — | Gemini API request timed out. |
