"""
retriever.py

Given a user question, embeds it and performs a similarity search against
the vector store, returning the most relevant chunks along with a
normalized 0-1 relevance "score" (derived from ChromaDB's cosine distance).

This score is later used both for the confidence indication (HIGH/MEDIUM/
LOW) and for the hallucination-prevention evidence check in generator.py.
"""

from typing import Dict, List

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore

DEFAULT_TOP_K = 4


def distance_to_score(distance: float) -> float:
    """
    Convert a ChromaDB cosine distance into a 0-1 relevance score.

    For normalized vectors, ChromaDB's cosine distance is defined as
    (1 - cosine_similarity). So `1 - distance` recovers the cosine
    similarity directly, which we clamp to [0, 1] for display and
    thresholding. This is a simple, direct conversion - not a calibrated
    probability - but it keeps scores aligned with the well-understood
    behavior of cosine similarity (e.g. unrelated sentence pairs from a
    model like all-MiniLM-L6-v2 typically score well under 0.3, while
    genuinely relevant pairs score notably higher).
    """
    score = 1.0 - distance
    return max(0.0, min(1.0, score))


class Retriever:
    """Combines an embedding model and a vector store to retrieve chunks."""

    def __init__(self, vector_store: VectorStore, embedding_model: EmbeddingModel):
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[Dict]:
        """
        Retrieve the top_k most relevant chunks for `query`.

        Returns a list of dicts shaped like:
        {
            "text": "...",
            "source": "spring_boot.md",
            "section": "Dependency Injection",
            "page": None,
            "score": 0.82,
        }
        sorted by score, highest first.
        """
        query_embedding = self.embedding_model.encode_one(query)
        raw_results = self.vector_store.similarity_search(query_embedding, top_k=top_k)

        results = []
        for item in raw_results:
            results.append(
                {
                    "text": item["text"],
                    "source": item["source"],
                    "section": item.get("section"),
                    "page": item.get("page"),
                    "score": round(distance_to_score(item["distance"]), 4),
                }
            )

        results.sort(key=lambda r: r["score"], reverse=True)
        return results
