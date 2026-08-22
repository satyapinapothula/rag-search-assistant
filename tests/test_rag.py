"""
tests/test_rag.py

Small, self-contained test/evaluation script (no pytest dependency
required, though it's compatible with pytest too) that demonstrates:

1. An answerable question returns a grounded answer with sources.
2. An unanswerable question is correctly refused.
3. Source references are always returned in the expected shape.
4. Confidence/relevance is always returned.

Run with:
    python -m tests.test_rag
or:
    pytest tests/test_rag.py
"""

import os
import sys

# Ensure the project root is on sys.path so `from src....` imports work
# whether this file is run directly or via pytest.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.rag_pipeline import RAGPipeline  # noqa: E402

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")


def get_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline(persist_directory=PERSIST_DIR, collection_name=COLLECTION_NAME)
    if pipeline.vector_store.count() == 0:
        raise RuntimeError(
            "Vector store is empty. Run `python ingest.py` before running tests."
        )
    return pipeline


def test_answerable_question():
    pipeline = get_pipeline()
    result = pipeline.answer("What is dependency injection?")

    assert not result["refused"], "Expected an answerable question to be answered, not refused."
    assert result["answer"], "Answer text should not be empty."
    assert result["sources"], "Expected at least one source for an answerable question."
    assert result["confidence"] in ("HIGH", "MEDIUM", "LOW")
    print("[PASS] test_answerable_question")
    print(f"       answer: {result['answer'][:120]}...")
    print(f"       sources: {result['sources']}")
    print(f"       confidence: {result['confidence']}")


def test_unanswerable_question():
    pipeline = get_pipeline()
    result = pipeline.answer("What is the population of Japan?")

    assert result["refused"], "Expected an unrelated question to be refused."
    assert "do not contain enough information" in result["answer"].lower()
    assert result["confidence"] == "LOW"
    print("[PASS] test_unanswerable_question")
    print(f"       answer: {result['answer']}")
    print(f"       confidence: {result['confidence']}")


def test_sources_shape():
    pipeline = get_pipeline()
    result = pipeline.answer("What is a REST API?")
    for source in result["sources"]:
        assert "source" in source
        assert "section" in source
        assert "page" in source
    print("[PASS] test_sources_shape")


def test_confidence_present():
    pipeline = get_pipeline()
    for question in ["What is inheritance in Java?", "What is the population of Japan?"]:
        result = pipeline.answer(question)
        assert result["confidence"] in ("HIGH", "MEDIUM", "LOW")
    print("[PASS] test_confidence_present")


def run_all():
    test_answerable_question()
    test_unanswerable_question()
    test_sources_shape()
    test_confidence_present()
    print("\nAll tests passed.")


if __name__ == "__main__":
    run_all()
