"""
rag_pipeline.py

Ties together the retriever and generator into a single, simple interface
that app.py (Streamlit) and tests/test_rag.py can both use:

    pipeline = RAGPipeline()
    result = pipeline.answer("What is dependency injection?")

result is a dict:
{
    "answer": "...",
    "confidence": "HIGH" | "MEDIUM" | "LOW",
    "sources": [{"source": ..., "section": ..., "page": ...}, ...],
    "chunks": [...],   # full retrieved chunks, for optional display
}
"""

from typing import Dict, List, Optional

from src.embeddings import EmbeddingModel
from src.generator import AnswerGenerator, NO_ANSWER_MESSAGE
from src.ingestion import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, ensure_index
from src.retriever import DEFAULT_TOP_K, Retriever
from src.vector_store import VectorStore


class RAGPipeline:
    def __init__(
        self,
        persist_directory: str = "chroma_db",
        collection_name: str = "rag_documents",
        top_k: int = DEFAULT_TOP_K,
        embedding_model: Optional[EmbeddingModel] = None,
        generator: Optional[AnswerGenerator] = None,
        documents_dir: str = "documents",
        auto_ingest: bool = True,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.top_k = top_k
        self.embedding_model = embedding_model or EmbeddingModel()

        if auto_ingest:
            # If the persistent store is missing/empty (e.g. a fresh
            # Streamlit Community Cloud deployment with no committed
            # chroma_db/), automatically build it from documents_dir using
            # the exact same loader/chunker/embedding/vector-store classes
            # ingest.py uses. If the store already has data, this is just
            # a cheap existence check - nothing is rebuilt.
            self.vector_store = ensure_index(
                documents_dir=documents_dir,
                persist_directory=persist_directory,
                collection_name=collection_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                embedding_model=self.embedding_model,
            )
        else:
            self.vector_store = VectorStore(
                persist_directory=persist_directory, collection_name=collection_name
            )

        self.retriever = Retriever(self.vector_store, self.embedding_model)
        self.generator = generator or AnswerGenerator()

    def answer(self, question: str, top_k: Optional[int] = None) -> Dict:
        chunks = self.retriever.retrieve(question, top_k=top_k or self.top_k)
        result = self.generator.generate(question, chunks)

        sources: List[Dict] = []
        seen = set()
        for chunk in result.used_chunks:
            key = (chunk["source"], chunk.get("section"), chunk.get("page"))
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "source": chunk["source"],
                    "section": chunk.get("section"),
                    "page": chunk.get("page"),
                    "score": chunk.get("score"),
                }
            )

        return {
            "answer": result.answer,
            "confidence": result.confidence,
            "sources": sources,
            "chunks": chunks,  # all retrieved chunks (even if refused), for transparency
            "refused": result.refused,
        }
