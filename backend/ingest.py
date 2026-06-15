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
