"""
vector_store.py

Wraps ChromaDB to provide:
- Persistent vector database creation
- Document (chunk) insertion with metadata
- Loading an existing, already-populated vector store
- Similarity search over stored embeddings

Using chromadb.PersistentClient means the index is written to disk, so the
Streamlit app can simply load the existing store instead of rebuilding it
on every startup. Building the store is a separate step (ingest.py).
"""

from typing import Dict, List, Optional

DEFAULT_PERSIST_DIR = "chroma_db"
DEFAULT_COLLECTION_NAME = "rag_documents"


class VectorStore:
    """Thin wrapper around a persistent ChromaDB collection."""

    def __init__(
        self,
        persist_directory: str = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "chromadb is required. Install it with 'pip install chromadb'."
            ) from exc

        self.persist_directory = persist_directory
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(path=persist_directory)
        # get_or_create_collection lets us both build a new store (ingest.py)
        # and load an existing one (app.py) with the same code path.
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Number of chunks currently stored."""
        return self._collection.count()

    def reset(self) -> None:
        """Delete all existing chunks (used when re-ingesting from scratch)."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict],
        batch_size: int = 128,
    ) -> None:
        """Insert chunks (with their precomputed embeddings) into the store."""
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self._collection.add(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )
        # PersistentClient writes to disk automatically; no explicit
        # "save" call is required with modern chromadb versions.

    def similarity_search(
        self, query_embedding: List[float], top_k: int = 4
    ) -> List[Dict]:
        """
        Return the top_k most similar chunks to the query embedding.

        Each result dict contains: text, source, section, page, distance.
        A smaller distance means higher similarity (cosine distance).
        """
        if self.count() == 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
        )

        output: List[Dict] = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(documents, metadatas, distances):
            section = meta.get("section") or None
            page = meta.get("page")
            if page in (None, -1):
                page = None
            output.append(
                {
                    "text": doc,
                    "source": meta.get("source"),
                    "section": section,
                    "page": page,
                    "distance": dist,
                }
            )

        return output
