# PDF Q&A Assistant — Implementation Guide
**Course:** CAP 942 | **Student:** Alexandros Karales
**Stack:** FastAPI · Streamlit · ChromaDB · SQLite · Ollama (mistral) · uv

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Project Initialization — `feature/project-setup`](#2-feature-project-setup)
3. [PDF Upload Endpoint — `feature/pdf-upload`](#3-feature-pdf-upload)
4. [ChromaDB Ingestion — `feature/chromadb-ingest`](#4-feature-chromadb-ingest)
5. [SQLite Metadata — `feature/sqlite-metadata`](#5-feature-sqlite-metadata)
6. [RAG Query Engine — `feature/rag-query`](#6-feature-rag-query)
7. [Streamlit Frontend — `feature/streamlit-ui`](#7-feature-streamlit-ui)
8. [Documentation — `feature/docs`](#8-feature-docs)
9. [Running the App](#9-running-the-app)
10. [Git Reference](#10-git-reference)

---

## 1. Prerequisites

Complete these once, before touching any code.

### 1.1 Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv --version   # confirm it works
```

### 1.2 Install Ollama and pull the model

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral
ollama serve &   # start in background to test
ollama run mistral "Say hello"   # confirm the model responds
```

### 1.3 Confirm Python 3.11

```bash
uv python install 3.11
uv python list   # 3.11.x should appear
```

---

## 2. `feature/project-setup`

### 2.1 Create the folder structure

```bash
cd ~
mkdir -p projects/pdf-qa-assistant
cd projects/pdf-qa-assistant

mkdir -p backend frontend data/chroma uploads

touch backend/__init__.py \
      backend/main.py \
      backend/ingest.py \
      backend/query.py \
      backend/database.py \
      backend/models.py \
      frontend/__init__.py \
      frontend/app.py \
      README.md \
      .gitignore

echo "3.11" > .python-version
```

### 2.2 `pyproject.toml`

```toml
[project]
name = "pdf-qa-assistant"
version = "0.1.0"
description = "CAP 942 Capstone — Local PDF Q&A with RAG"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.111.0",
    "uvicorn[standard]>=0.30.0",
    "streamlit>=1.35.0",
    "chromadb>=0.5.0",
    "sqlalchemy>=2.0.0",
    "pydantic>=2.7.0",
    "pypdf>=4.2.0",
    "httpx>=0.27.0",
    "python-multipart>=0.0.9",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

Install all dependencies:

```bash
uv sync
```

### 2.3 `.gitignore`

```gitignore
__pycache__/
*.pyc
.env
data/
uploads/
.uv/
*.db
*.sqlite
```

### 2.4 Initialize git

```bash
git init
git add .
git commit -m "chore: initial project scaffold"
git checkout -b feature/project-setup
git add .
git commit -m "chore: project setup with uv and folder structure"
```

---

## 3. `feature/pdf-upload`

### Branch setup

```bash
git checkout main
git checkout -b feature/pdf-upload
```

### 3.1 `backend/models.py`

```python
"""Pydantic v2 schemas for request and response validation."""

from pydantic import BaseModel, ConfigDict


class UploadResponse(BaseModel):
    """Response returned after a successful PDF upload."""

    model_config = ConfigDict(from_attributes=True)

    message: str
    filename: str
    doc_id: str
    chunk_count: int


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str
    doc_id: str


class QueryResponse(BaseModel):
    """Response returned after a RAG query."""

    answer: str
    sources: list[str]
```

### 3.2 `backend/main.py`

```python
"""FastAPI application entry point for PDF Q&A Assistant."""

import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.models import UploadResponse, QueryRequest, QueryResponse
from backend.ingest import ingest_pdf
from backend.query import run_rag_query
from backend.database import init_db, save_upload_record

UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="PDF Q&A Assistant",
    description="CAP 942 Capstone — local RAG over uploaded PDFs",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    """Initialize the SQLite database on app startup."""
    init_db()


@app.get("/health")
def health_check() -> dict:
    """Return a simple health check response."""
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    """
    Accept a PDF file, save it to disk, extract text,
    chunk it, embed it into ChromaDB, and record metadata in SQLite.

    Args:
        file: The uploaded PDF file.

    Returns:
        UploadResponse with doc_id and chunk count.

    Raises:
        HTTPException: If the file is not a PDF.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    doc_id = str(uuid.uuid4())
    save_path = UPLOADS_DIR / f"{doc_id}.pdf"

    contents = await file.read()
    save_path.write_bytes(contents)

    chunk_count = ingest_pdf(str(save_path), doc_id)
    save_upload_record(filename=file.filename, doc_id=doc_id)

    return UploadResponse(
        message="PDF uploaded and indexed successfully.",
        filename=file.filename,
        doc_id=doc_id,
        chunk_count=chunk_count,
    )


@app.post("/query", response_model=QueryResponse)
def query_pdf(request: QueryRequest) -> QueryResponse:
    """
    Accept a natural-language question and a doc_id, retrieve
    relevant chunks from ChromaDB, and return an LLM-generated answer.

    Args:
        request: QueryRequest containing the question and doc_id.

    Returns:
        QueryResponse with the generated answer and source excerpts.
    """
    answer, sources = run_rag_query(
        question=request.question,
        doc_id=request.doc_id,
    )
    return QueryResponse(answer=answer, sources=sources)
```

### Git commit

```bash
git add backend/models.py backend/main.py
git commit -m "feat: add PDF upload endpoint and Pydantic schemas"
```

---

## 4. `feature/chromadb-ingest`

### Branch setup

```bash
git checkout main
git merge feature/pdf-upload
git checkout -b feature/chromadb-ingest
```

### 4.1 `backend/ingest.py`

```python
"""PDF text extraction, chunking, and ChromaDB ingestion."""

from pathlib import Path
import chromadb
from pypdf import PdfReader

CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "pdf_chunks"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def get_chroma_collection() -> chromadb.Collection:
    """
    Initialize a persistent ChromaDB client and return the collection.

    Returns:
        A ChromaDB collection object.
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract all text from a PDF file using pypdf.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        The full extracted text as a single string.
    """
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks of a fixed character length.

    Args:
        text: The full text to split.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of characters to overlap between consecutive chunks.

    Returns:
        A list of text chunk strings.
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def ingest_pdf(pdf_path: str, doc_id: str) -> int:
    """
    Full pipeline: extract text from a PDF, chunk it, and store
    all chunks in ChromaDB with the doc_id as a metadata filter.

    Args:
        pdf_path: Path to the saved PDF file.
        doc_id: Unique identifier for this document (used as metadata).

    Returns:
        The number of chunks stored in ChromaDB.
    """
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)

    collection = get_chroma_collection()

    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id} for _ in chunks]

    collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    return len(chunks)
```

### Git commit

```bash
git add backend/ingest.py
git commit -m "feat: PDF text extraction, chunking, and ChromaDB ingestion"
```

---

## 5. `feature/sqlite-metadata`

### Branch setup

```bash
git checkout main
git merge feature/chromadb-ingest
git checkout -b feature/sqlite-metadata
```

### 5.1 `backend/database.py`

```python
"""SQLite database setup and upload metadata tracking via SQLAlchemy."""

from datetime import datetime
from sqlalchemy import create_engine, Column, String, Integer, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./data/uploads.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class UploadRecord(Base):
    """ORM model representing a single PDF upload event."""

    __tablename__ = "uploads"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    doc_id = Column(String, unique=True, nullable=False)
    uploaded_at = Column(DateTime, default=datetime.utcnow)


def init_db() -> None:
    """
    Create all database tables if they do not already exist.
    Called once on FastAPI startup.
    """
    Base.metadata.create_all(bind=engine)


def save_upload_record(filename: str, doc_id: str) -> None:
    """
    Insert a new upload record into the SQLite database.

    Args:
        filename: The original filename of the uploaded PDF.
        doc_id: The UUID assigned to this document.
    """
    db = SessionLocal()
    try:
        record = UploadRecord(filename=filename, doc_id=doc_id)
        db.add(record)
        db.commit()
    finally:
        db.close()


def list_uploads() -> list[dict]:
    """
    Retrieve all upload records from the database.

    Returns:
        A list of dicts with keys: id, filename, doc_id, uploaded_at.
    """
    db = SessionLocal()
    try:
        records = db.query(UploadRecord).order_by(UploadRecord.uploaded_at.desc()).all()
        return [
            {
                "id": r.id,
                "filename": r.filename,
                "doc_id": r.doc_id,
                "uploaded_at": str(r.uploaded_at),
            }
            for r in records
        ]
    finally:
        db.close()
```

### Git commit

```bash
git add backend/database.py
git commit -m "feat: SQLite upload metadata tracking with SQLAlchemy"
```

---

## 6. `feature/rag-query`

### Branch setup

```bash
git checkout main
git merge feature/sqlite-metadata
git checkout -b feature/rag-query
```

### 6.1 `backend/query.py`

```python
"""RAG query logic: embed question, retrieve chunks, call Ollama."""

import httpx
from backend.ingest import get_chroma_collection

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"
TOP_K = 3


def retrieve_chunks(question: str, doc_id: str, top_k: int = TOP_K) -> list[str]:
    """
    Query ChromaDB for the most relevant chunks for a given question,
    filtered to a specific document.

    Args:
        question: The user's natural-language question.
        doc_id: The document to search within.
        top_k: Number of top results to retrieve.

    Returns:
        A list of the most relevant text chunks.
    """
    collection = get_chroma_collection()
    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        where={"doc_id": doc_id},
    )
    return results["documents"][0] if results["documents"] else []


def build_prompt(question: str, chunks: list[str]) -> str:
    """
    Construct the RAG prompt by combining retrieved context with the question.

    Args:
        question: The user's original question.
        chunks: Retrieved text chunks used as context.

    Returns:
        A formatted prompt string ready to send to Ollama.
    """
    context = "\n\n---\n\n".join(chunks)
    return (
        f"You are a helpful assistant. Use only the context below to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def call_ollama(prompt: str) -> str:
    """
    Send a prompt to the locally running Ollama server and return the response.

    Args:
        prompt: The full RAG prompt string.

    Returns:
        The model's text response.

    Raises:
        httpx.HTTPStatusError: If the Ollama server returns an error.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    response = httpx.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["response"]


def run_rag_query(question: str, doc_id: str) -> tuple[str, list[str]]:
    """
    Full RAG pipeline: retrieve relevant chunks, build a prompt,
    call Ollama, and return the answer with source excerpts.

    Args:
        question: The user's question.
        doc_id: The document to query.

    Returns:
        A tuple of (answer_string, list_of_source_chunks).
    """
    chunks = retrieve_chunks(question, doc_id)
    if not chunks:
        return "No relevant content found in the document.", []

    prompt = build_prompt(question, chunks)
    answer = call_ollama(prompt)
    return answer, chunks
```

### Git commit

```bash
git add backend/query.py
git commit -m "feat: RAG query pipeline with ChromaDB retrieval and Ollama"
```

---

## 7. `feature/streamlit-ui`

### Branch setup

```bash
git checkout main
git merge feature/rag-query
git checkout -b feature/streamlit-ui
```

### 7.1 `frontend/app.py`

```python
"""Streamlit frontend for the PDF Q&A Assistant."""

import streamlit as st
import httpx

API_BASE = "http://localhost:8000"


def upload_pdf(file) -> dict | None:
    """
    POST the uploaded PDF file to the FastAPI /upload endpoint.

    Args:
        file: A Streamlit UploadedFile object.

    Returns:
        The JSON response dict from FastAPI, or None on error.
    """
    try:
        response = httpx.post(
            f"{API_BASE}/upload",
            files={"file": (file.name, file.read(), "application/pdf")},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"Upload failed: {exc}")
        return None


def ask_question(question: str, doc_id: str) -> dict | None:
    """
    POST a question to the FastAPI /query endpoint.

    Args:
        question: The user's natural-language question.
        doc_id: The document identifier returned during upload.

    Returns:
        The JSON response dict from FastAPI, or None on error.
    """
    try:
        response = httpx.post(
            f"{API_BASE}/query",
            json={"question": question, "doc_id": doc_id},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"Query failed: {exc}")
        return None


def main() -> None:
    """Render the full Streamlit UI."""
    st.set_page_config(page_title="PDF Q&A Assistant", page_icon="📄")
    st.title("📄 PDF Q&A Assistant")
    st.caption("CAP 942 Capstone — Powered by Ollama (mistral) + ChromaDB")

    # --- Upload Section ---
    st.header("Step 1: Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        if st.button("Upload & Index"):
            with st.spinner("Uploading and indexing…"):
                result = upload_pdf(uploaded_file)
            if result:
                st.session_state["doc_id"] = result["doc_id"]
                st.session_state["filename"] = result["filename"]
                st.success(
                    f"✅ **{result['filename']}** indexed — "
                    f"{result['chunk_count']} chunks stored."
                )

    # --- Q&A Section ---
    if "doc_id" in st.session_state:
        st.divider()
        st.header("Step 2: Ask a Question")
        st.info(f"Active document: **{st.session_state['filename']}**")

        question = st.text_input("Your question", placeholder="What is this document about?")

        if st.button("Ask") and question.strip():
            with st.spinner("Thinking…"):
                result = ask_question(question, st.session_state["doc_id"])
            if result:
                st.subheader("Answer")
                st.write(result["answer"])

                with st.expander("View source chunks used"):
                    for i, chunk in enumerate(result["sources"], 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.text(chunk)
    else:
        st.info("Upload a PDF above to get started.")


if __name__ == "__main__":
    main()
```

### Git commit

```bash
git add frontend/app.py
git commit -m "feat: Streamlit UI with PDF upload and Q&A interface"
```

---

## 8. `feature/docs`

### Branch setup

```bash
git checkout main
git merge feature/streamlit-ui
git checkout -b feature/docs
```

### 8.1 `README.md`

```markdown
# PDF Q&A Assistant

CAP 942 Capstone Project — A local web app that lets you upload a PDF and ask
questions about it in plain English, powered by Ollama (mistral) and ChromaDB.

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI + Uvicorn |
| Vector DB | ChromaDB |
| Metadata DB | SQLite + SQLAlchemy |
| LLM | Ollama (mistral) |
| Package Manager | uv |
| Python | 3.11 (WSL2 Ubuntu) |

## Setup

### 1. Install uv
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

### 2. Install Ollama and pull mistral
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral
```

### 3. Clone and install dependencies
```bash
git clone <your-repo-url>
cd pdf-qa-assistant
uv sync
```

## Running

Open **3 terminal tabs** in WSL2:

**Tab 1 — LLM server**
```bash
ollama serve
```

**Tab 2 — Backend**
```bash
cd ~/projects/pdf-qa-assistant
uv run uvicorn backend.main:app --reload --port 8000
```

**Tab 3 — Frontend**
```bash
cd ~/projects/pdf-qa-assistant
uv run streamlit run frontend/app.py
```

Then open http://localhost:8501 in your browser.

## Architecture

```
User → Streamlit (upload PDF / type question)
          ↓
       FastAPI
       ├── /upload → pypdf extracts text → chunks → ChromaDB
       │                                           → SQLite (metadata)
       └── /query  → ChromaDB top-3 chunks → Ollama prompt → answer
          ↓
       Streamlit displays answer
```
```

### Git commit

```bash
git add README.md
git commit -m "docs: complete README with setup, architecture, and run instructions"
git checkout main
git merge feature/docs
```

---

## 9. Running the App

```bash
# Tab 1
ollama serve

# Tab 2
cd ~/projects/pdf-qa-assistant
uv run uvicorn backend.main:app --reload --port 8000

# Tab 3
cd ~/projects/pdf-qa-assistant
uv run streamlit run frontend/app.py
```

Open **http://localhost:8501** in your browser (inside Windows, not WSL).

### Quick sanity checks

```bash
# Backend health
curl http://localhost:8000/health
# Expected: {"status":"ok"}

# API docs (interactive)
# Open http://localhost:8000/docs in your browser
```

---

## 10. Git Reference

### Branch order and commit style

| Branch | Commit prefix | Purpose |
|---|---|---|
| `feature/project-setup` | `chore:` | Scaffold, pyproject.toml, .gitignore |
| `feature/pdf-upload` | `feat:` | `/upload` endpoint, Pydantic schemas |
| `feature/chromadb-ingest` | `feat:` | `ingest.py` — chunk + embed |
| `feature/sqlite-metadata` | `feat:` | `database.py` — upload records |
| `feature/rag-query` | `feat:` | `query.py` — RAG pipeline |
| `feature/streamlit-ui` | `feat:` | `frontend/app.py` |
| `feature/docs` | `docs:` | README |

### Merge pattern

```bash
git checkout main
git merge feature/<name>
git branch -d feature/<name>   # optional cleanup
```

---

*Generated for CAP 942 — all code runs locally, no paid APIs required.*
