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
