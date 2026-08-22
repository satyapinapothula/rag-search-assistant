"""
generator.py

Turns retrieved chunks + a user question into a final grounded answer.

This module is the core of hallucination prevention. It works in two
layers, as required by the spec:

1. EVIDENCE CHECK (code-level safeguard, not just a prompt):
   Before the LLM is ever called, we check whether the retrieved chunks
   are relevant enough (based on retrieval score and count). If they are
   not, we immediately return the "not enough information" refusal
   WITHOUT calling the LLM at all. This guarantees the refusal behavior
   even if the LLM would have been willing to guess.

2. STRICT PROMPTING (secondary safeguard):
   When the evidence check passes, the LLM is instructed - in the system
   prompt - to answer ONLY from the provided context and to say so
   explicitly if the context is insufficient. This is a safeguard, not a
   guarantee: an LLM prompt alone cannot fully prevent hallucination,
   which is why layer 1 exists.

LLM provider:
   Supports OpenAI or Gemini via environment variables (LLM_PROVIDER,
   LLM_API_KEY, LLM_MODEL). If no API key is configured, the generator
   falls back to a simple LOCAL extractive mode so the whole pipeline can
   still be run and demonstrated end-to-end without any paid API - this
   fallback still only ever uses the retrieved context, never outside
   knowledge.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

NO_ANSWER_MESSAGE = "The documents do not contain enough information to answer this question."

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the "
    "provided context from a document collection. "
    "Answer ONLY using the provided context. If the context does not "
    "contain enough information to answer the question, explicitly state "
    "that the documents do not contain enough information. "
    "Do not use outside knowledge. Do not guess or make up facts. "
    "Keep the answer concise and directly grounded in the context."
)

# ---------------------------------------------------------------------------
# Configurable thresholds (hallucination prevention + confidence labeling)
# ---------------------------------------------------------------------------
# Minimum relevance score (0-1) the TOP retrieved chunk must have for us to
# even attempt an answer. Below this, we refuse without calling the LLM.
MIN_EVIDENCE_SCORE = float(os.getenv("MIN_EVIDENCE_SCORE", "0.30"))

# Confidence classification thresholds, based on the top retrieved score.
HIGH_CONFIDENCE_THRESHOLD = float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", "0.60"))
MEDIUM_CONFIDENCE_THRESHOLD = float(os.getenv("MEDIUM_CONFIDENCE_THRESHOLD", "0.40"))


@dataclass
class GenerationResult:
    answer: str
    confidence: str  # HIGH / MEDIUM / LOW
    used_chunks: List[Dict]
    refused: bool


def classify_confidence(top_score: float) -> str:
    """
    Simple retrieval-score-based confidence label. This is NOT a
    calibrated probability - it is a heuristic indication of how closely
    the retrieved evidence matched the question, intended to give the
    user a quick sense of how much to trust the answer.
    """
    if top_score >= HIGH_CONFIDENCE_THRESHOLD:
        return "HIGH"
    if top_score >= MEDIUM_CONFIDENCE_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def has_sufficient_evidence(chunks: List[Dict]) -> bool:
    """
    The core hallucination-prevention gate. Returns False if there is no
    chunk at all, or the best chunk's relevance score is below the
    configured MIN_EVIDENCE_SCORE threshold.
    """
    if not chunks:
        return False
    top_score = max(c["score"] for c in chunks)
    return top_score >= MIN_EVIDENCE_SCORE


def build_context(chunks: List[Dict]) -> str:
    """Format retrieved chunks into a single context block for the LLM."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        location = chunk.get("section") or (
            f"page {chunk['page']}" if chunk.get("page") else None
        )
        header = f"[Source {i}: {chunk['source']}" + (f", {location}" if location else "") + "]"
        blocks.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# LLM provider backends
# ---------------------------------------------------------------------------

def _call_openai(question: str, context: str, model: str, api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.0,
        max_tokens=500,
    )
    return response.choices[0].message.content.strip()


def _call_gemini(question: str, context: str, model: str, api_key: str) -> str:
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    gemini_model = genai.GenerativeModel(model_name=model, system_instruction=SYSTEM_PROMPT)
    response = gemini_model.generate_content(f"Context:\n{context}\n\nQuestion: {question}")
    return response.text.strip()


def _call_local_fallback(question: str, context: str, chunks: List[Dict]) -> str:
    """
    A dependency-free, no-API-key fallback generator. It does NOT invoke
    any external LLM. It builds a short, grounded answer by directly
    surfacing the most relevant retrieved sentences, exactly as they
    appear in the source documents.

    This exists so the project runs end-to-end (per the "the project must
    actually run" requirement) even without an OpenAI/Gemini API key
    configured, while still strictly honoring the "context-only, no
    outside knowledge" rule - it literally cannot hallucinate because it
    only ever echoes retrieved text.
    """
    top_chunk = chunks[0]
    text = top_chunk["text"].strip()
    # Keep the extractive answer readable: take the first ~2 sentences.
    import re

    sentences = re.split(r"(?<=[.!?])\s+", text)
    snippet = " ".join(sentences[:3]).strip()
    return snippet


class AnswerGenerator:
    """Generates a grounded answer, or refuses, based on retrieved chunks."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "local")).lower()
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.model = model or os.getenv(
            "LLM_MODEL",
            "gpt-4o-mini" if self.provider == "openai" else "gemini-1.5-flash",
        )

        # If a provider requiring an API key is selected but no key is
        # present, gracefully fall back to local mode rather than crashing,
        # and make that visible to the caller via a flag.
        if self.provider in ("openai", "gemini") and not self.api_key:
            print(
                f"[generator] LLM_PROVIDER='{self.provider}' but no LLM_API_KEY "
                "found. Falling back to local extractive mode."
            )
            self.provider = "local"

    def generate(self, question: str, chunks: List[Dict]) -> GenerationResult:
        """
        Main entry point. Applies the evidence check FIRST (hallucination
        prevention layer 1), and only calls the LLM if evidence is
        sufficient (layer 2 applies the strict system prompt).
        """
        # --- Layer 1: evidence / hallucination-prevention gate ---
        if not has_sufficient_evidence(chunks):
            return GenerationResult(
                answer=NO_ANSWER_MESSAGE,
                confidence="LOW",
                used_chunks=[],
                refused=True,
            )

        top_score = max(c["score"] for c in chunks)
        confidence = classify_confidence(top_score)
        context = build_context(chunks)

        # --- Layer 2: strictly-prompted LLM generation ---
        try:
            if self.provider == "openai":
                answer = _call_openai(question, context, self.model, self.api_key)
            elif self.provider == "gemini":
                answer = _call_gemini(question, context, self.model, self.api_key)
            else:
                answer = _call_local_fallback(question, context, chunks)
        except Exception as exc:
            # If the LLM call fails (e.g. network/API error), do NOT
            # silently invent an answer. Surface the failure clearly.
            answer = (
                "An error occurred while generating the answer from the "
                f"language model ({exc}). Please check your API key/network "
                "configuration and try again."
            )
            confidence = "LOW"

        # A final textual safety net: if the LLM itself says it cannot
        # answer, normalize to the standard refusal message and LOW
        # confidence so the UI behavior stays consistent either way.
        if _looks_like_refusal(answer):
            return GenerationResult(
                answer=NO_ANSWER_MESSAGE,
                confidence="LOW",
                used_chunks=[],
                refused=True,
            )

        return GenerationResult(
            answer=answer,
            confidence=confidence,
            used_chunks=chunks,
            refused=False,
        )


def _looks_like_refusal(answer: str) -> bool:
    """Detect if the LLM itself declared the context insufficient."""
    lowered = answer.lower()
    markers = [
        "do not contain enough information",
        "does not contain enough information",
        "cannot answer",
        "can't answer",
        "no relevant information",
        "not enough information",
    ]
    return any(marker in lowered for marker in markers)
