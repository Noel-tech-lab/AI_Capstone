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

