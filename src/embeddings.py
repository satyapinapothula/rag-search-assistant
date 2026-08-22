"""
embeddings.py

Wraps a local, open-source Sentence Transformer model so the rest of the
pipeline doesn't need to know anything about the underlying embedding
library. This means embeddings run locally, for free, with no paid API
required.

Selected model: "all-MiniLM-L6-v2"
- Small (~80MB), fast, runs comfortably on CPU.
- Produces 384-dimensional embeddings.
- Good general-purpose semantic similarity performance for this project's
  scale (a handful of short educational documents).
"""

from typing import List

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class EmbeddingModel:
    """Thin wrapper around SentenceTransformer for encoding text to vectors."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "sentence-transformers is required. Install it with "
                "'pip install sentence-transformers'."
            ) from exc

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> List[List[float]]:
        """Encode a list of texts into a list of embedding vectors."""
        if not texts:
            return []
        vectors = self._model.encode(
            texts, show_progress_bar=False, convert_to_numpy=True
        )
        return vectors.tolist()

    def encode_one(self, text: str) -> List[float]:
        """Encode a single text into one embedding vector."""
        return self.encode([text])[0]
