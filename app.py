"""
app.py

Streamlit UI for the Document-Based RAG Search Assistant.

This app loads the persistent ChromaDB index. If the index doesn't exist
yet or is empty (e.g. a fresh deploy on Streamlit Community Cloud where
chroma_db/ is not committed to the repo), it automatically builds it from
documents/ on first load, using the same document loader / chunker /
embedding model / vector store classes as `ingest.py` (see
src/ingestion.py). `python ingest.py` remains available for manual,
explicit re-indexing whenever documents/ changes.

Streamlit's @st.cache_resource ensures this only happens once per running
app process - it is not repeated on every rerun/interaction.
"""

import os

import streamlit as st
from dotenv import load_dotenv

from src.rag_pipeline import RAGPipeline

load_dotenv()

DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", "documents")
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
DEFAULT_TOP_K = int(os.getenv("TOP_K", "4"))

EXAMPLE_QUESTIONS = [
    "What is inheritance in Java?",
    "What is dependency injection in Spring Boot?",
    "What is the purpose of the Spring IoC container?",
    "What is a REST API?",
    "Who invented the Java programming language?",
    "What is the population of Japan?",
]

st.set_page_config(page_title="RAG Search Assistant", page_icon="📚", layout="centered")


@st.cache_resource(show_spinner="Loading vector store and embedding model (first run may build the index)...")
def load_pipeline():
    # auto_ingest=True (the default) means: if chroma_db/ is missing or
    # empty, this call builds it from documents/ automatically. Cached by
    # @st.cache_resource, so this only runs once per app process, not on
    # every rerun.
    return RAGPipeline(
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME,
        top_k=DEFAULT_TOP_K,
        documents_dir=DOCUMENTS_DIR,
    )


def confidence_badge(confidence: str) -> str:
    colors = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}
    return f"{colors.get(confidence, '⚪')} **{confidence}**"


st.title("📚 Document-Based RAG Search Assistant")
st.caption("Topic: Java, Spring Boot & Generative AI")
st.write(
    "Ask a question and get an answer grounded strictly in the sample "
    "document collection. If the documents don't contain the answer, the "
    "assistant will say so instead of guessing."
)

# --- Load pipeline (auto-builds the index on first run if needed) ---
try:
    pipeline = load_pipeline()
    if pipeline.vector_store.count() == 0:
        # Should not normally happen (auto_ingest builds it above), but
        # kept as a clear, honest failure message in case ingestion
        # somehow produced zero chunks (e.g. an empty documents/ folder).
        st.error(
            "The vector store is empty and automatic ingestion produced no "
            "chunks. Check that `documents/` contains supported files "
            "(.txt/.md/.pdf), then reload this page, or run `python ingest.py` "
            "manually."
        )
        st.stop()
except Exception as exc:
    st.error(f"Failed to load the RAG pipeline: {exc}")
    st.stop()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks to retrieve (top_k)", min_value=1, max_value=8, value=DEFAULT_TOP_K)
    show_chunks = st.checkbox("Show retrieved chunks", value=True)
    st.markdown("---")
    st.subheader("Example questions")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state["question_input"] = q
    st.markdown("---")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.pop("last_result", None)
        st.session_state["question_input"] = ""
        st.rerun()

question = st.text_input(
    "Your question", key="question_input", placeholder="e.g. What is dependency injection?"
)
ask_clicked = st.button("Ask", type="primary")

if ask_clicked and question.strip():
    with st.spinner("Retrieving relevant chunks and generating an answer..."):
        result = pipeline.answer(question, top_k=top_k)
    st.session_state["last_result"] = {"question": question, "result": result}

if "last_result" in st.session_state:
    q = st.session_state["last_result"]["question"]
    result = st.session_state["last_result"]["result"]

    st.markdown("### Answer")
    if result["refused"]:
        st.warning(result["answer"])
    else:
        st.success(result["answer"])

    st.markdown("### Confidence")
    st.markdown(confidence_badge(result["confidence"]))

    st.markdown("### Sources")
    if result["sources"]:
        for src in result["sources"]:
            location = src.get("section") or (
                f"page {src['page']}" if src.get("page") else None
            )
            location_str = f" — {location}" if location else ""
            score_str = f" (relevance: {src['score']:.2f})" if src.get("score") is not None else ""
            st.markdown(f"- **{src['source']}**{location_str}{score_str}")
    else:
        st.markdown("_No sufficiently relevant source found._")

    if show_chunks and result["chunks"]:
        with st.expander("Retrieved chunks (debug view)"):
            for i, chunk in enumerate(result["chunks"], start=1):
                location = chunk.get("section") or (
                    f"page {chunk['page']}" if chunk.get("page") else "N/A"
                )
                st.markdown(
                    f"**Chunk {i}** — `{chunk['source']}` ({location}) — "
                    f"score: `{chunk['score']:.3f}`"
                )
                st.code(chunk["text"], language=None)

st.markdown("---")
st.caption(
    "This assistant answers ONLY from the documents in `documents/`. "
    "It will not use the language model's general knowledge."
)
