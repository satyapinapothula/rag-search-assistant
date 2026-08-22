"""
ingest.py

Standalone ingestion script. Run this manually (once, or whenever
documents/ changes) to build/rebuild the persistent ChromaDB vector store:

    python ingest.py

This keeps document loading / chunking / embedding out of the Streamlit
app's startup path in the common case, so `streamlit run app.py` just
loads the already-built index instead of rebuilding it every time.

NOTE: app.py can also build the index automatically on its own if it
finds the store missing/empty (see src/ingestion.py::ensure_index) - this
matters for deployments like Streamlit Community Cloud where chroma_db/
is not committed to the repository. Both this script and the app call the
exact same underlying logic in src/ingestion.py, so there is no duplicated
RAG code between them.
"""

import os
import sys
import time

from dotenv import load_dotenv

from src.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.ingestion import build_index

load_dotenv()

DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", "documents")
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", DEFAULT_CHUNK_SIZE))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP))


def main():
    start = time.time()
    try:
        store = build_index(
            documents_dir=DOCUMENTS_DIR,
            persist_directory=PERSIST_DIR,
            collection_name=COLLECTION_NAME,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
    except RuntimeError as exc:
        print(f"[ingest] {exc}")
        sys.exit(1)

    elapsed = time.time() - start
    print(f"[ingest] Finished in {elapsed:.1f}s. Total chunks stored: {store.count()}")


if __name__ == "__main__":
    main()
