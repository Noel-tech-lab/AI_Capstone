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