"""
ingestion.py

Shared ingestion logic used by BOTH:
- ingest.py       (manual, explicit re-indexing from the command line)
- app.py           (automatic first-run indexing, e.g. on Streamlit
                     Community Cloud, where a pre-built chroma_db/ is not
                     committed to the repository)

Keeping this logic in one place means both entry points reuse the exact
same document loader, chunker, embedding model, and vector store classes -
there is no duplicated RAG logic between the CLI script and the app.
"""

from typing import Optional

from src.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_documents
from src.document_loader import load_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


def build_index(
    documents_dir: str,
    persist_directory: str,
    collection_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model: Optional[EmbeddingModel] = None,
) -> VectorStore:
    """
    Load documents from `documents_dir`, chunk them, compute embeddings,
    and write them into a persistent ChromaDB collection, replacing any
    existing contents. Returns the resulting VectorStore.
    """
    print(f"[ingestion] Loading documents from '{documents_dir}'...")
    sections = load_documents(documents_dir)
    if not sections:
        raise RuntimeError(f"No supported documents found in '{documents_dir}'.")
    print(f"[ingestion] Loaded {len(sections)} raw section(s) from source files.")

    print(f"[ingestion] Chunking (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})...")
    chunks = chunk_documents(sections, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"[ingestion] Produced {len(chunks)} chunk(s).")

    embedder = embedding_model or EmbeddingModel()

    print("[ingestion] Computing embeddings for all chunks...")
    texts = [c.text for c in chunks]
    embeddings = embedder.encode(texts)

    print(f"[ingestion] Writing to persistent vector store at '{persist_directory}'...")
    store = VectorStore(persist_directory=persist_directory, collection_name=collection_name)
    store.reset()  # rebuild cleanly every time ingestion runs

    ids = [c.chunk_id for c in chunks]
    metadatas = [
        {
            "source": c.source,
            "section": c.section or "",
            "page": c.page if c.page is not None else -1,
        }
        for c in chunks
    ]
    store.add_documents(ids=ids, texts=texts, embeddings=embeddings, metadatas=metadatas)

    print(
        f"[ingestion] Done. {store.count()} chunk(s) stored in collection "
        f"'{collection_name}' at '{persist_directory}'."
    )
    return store


def ensure_index(
    documents_dir: str,
    persist_directory: str,
    collection_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model: Optional[EmbeddingModel] = None,
) -> VectorStore:
    """
    Return a VectorStore for (persist_directory, collection_name),
    automatically building the index from `documents_dir` first if the
    store doesn't exist yet or is empty.

    This is what lets app.py be deployed (e.g. to Streamlit Community
    Cloud) WITHOUT a pre-committed chroma_db/ folder: on first load, if
    there's nothing in the store, it transparently runs the same
    ingestion logic that `python ingest.py` runs manually. On every
    subsequent load where the store already has data, this is just a
    cheap read - no rebuilding happens.
    """
    store = VectorStore(persist_directory=persist_directory, collection_name=collection_name)
    if store.count() == 0:
        print(
            f"[ingestion] Vector store at '{persist_directory}' is empty or "
            "missing. Running automatic ingestion from documents/..."
        )
        store = build_index(
            documents_dir=documents_dir,
            persist_directory=persist_directory,
            collection_name=collection_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,
        )
    return store
