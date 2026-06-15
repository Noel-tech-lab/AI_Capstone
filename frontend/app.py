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
    POST a question to the FastAPI /question endpoint.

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
        st.error(f"Question failed: {exc}")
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
