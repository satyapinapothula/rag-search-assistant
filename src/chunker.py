"""
chunker.py

Splits the raw sections produced by document_loader.py into meaningful,
retrieval-sized chunks, while preserving metadata (source, section, page).

Chunking strategy:
- We split on paragraph boundaries first, then greedily pack paragraphs
  into chunks up to `chunk_size` characters.
- If a single paragraph is longer than `chunk_size`, it is further split
  on sentence boundaries so we never blindly cut in the middle of a word
  at an arbitrary tiny interval.
- Consecutive chunks overlap by `chunk_overlap` characters so that context
  near chunk boundaries isn't lost.

chunk_size and chunk_overlap are configurable (see config defaults below).
"""

import re
from dataclasses import dataclass
from typing import List, Optional

from src.document_loader import RawSection

# Default, configurable chunking parameters as requested in the spec.
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100


@dataclass
class Chunk:
    """A single retrieval-ready chunk of text with its metadata."""
    text: str
    source: str
    chunk_id: str
    section: Optional[str] = None
    page: Optional[int] = None


def _split_into_sentences(text: str) -> List[str]:
    """Very lightweight sentence splitter (no heavy NLP dependency)."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def _split_long_paragraph(paragraph: str, chunk_size: int) -> List[str]:
    """Break an overly long paragraph into sentence-based pieces that each
    fit within chunk_size, avoiding mid-word cuts."""
    sentences = _split_into_sentences(paragraph)
    if not sentences:
        return []

    pieces: List[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            # If a single sentence itself exceeds chunk_size, hard-split it
            # on whitespace as a last resort (rare edge case).
            if len(sentence) > chunk_size:
                words = sentence.split(" ")
                buf = ""
                for word in words:
                    cand = f"{buf} {word}".strip() if buf else word
                    if len(cand) <= chunk_size:
                        buf = cand
                    else:
                        if buf:
                            pieces.append(buf)
                        buf = word
                if buf:
                    pieces.append(buf)
                current = ""
            else:
                current = sentence
    if current:
        pieces.append(current)
    return pieces


def _pack_paragraphs(paragraphs: List[str], chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Greedily combine paragraphs (or pre-split pieces of long paragraphs)
    into chunks close to chunk_size, adding a character-based overlap
    between consecutive chunks so context isn't lost at boundaries.
    """
    # First, ensure no individual piece is longer than chunk_size.
    pieces: List[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            pieces.append(para)
        else:
            pieces.extend(_split_long_paragraph(para, chunk_size))

    if not pieces:
        return []

    chunks: List[str] = []
    current = ""

    for piece in pieces:
        candidate = f"{current}\n\n{piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Start the next chunk with an overlap taken from the tail of
            # the previous chunk, so nearby context carries forward.
            if chunk_overlap > 0 and current:
                overlap_text = current[-chunk_overlap:]
                current = f"{overlap_text}\n\n{piece}".strip()
                # Guard against the overlap itself pushing us over the limit
                if len(current) > chunk_size:
                    current = piece
            else:
                current = piece

    if current:
        chunks.append(current)

    return chunks


def chunk_section(
    section: RawSection,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """Split one RawSection's text into a list of chunk strings."""
    paragraphs = [p.strip() for p in section.text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [section.text.strip()]
    return _pack_paragraphs(paragraphs, chunk_size, chunk_overlap)


def chunk_documents(
    sections: List[RawSection],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """
    Turn a list of RawSection objects into a flat list of Chunk objects,
    each carrying source / section / page metadata and a unique chunk_id.
    """
    all_chunks: List[Chunk] = []
    global_counter = 0  # guarantees globally unique chunk_ids, even when two
    # sections share the same heading text (e.g. an H1 title and an H2
    # subsection both named "Dependency Injection").

    for section in sections:
        pieces = chunk_section(section, chunk_size, chunk_overlap)
        for idx, piece in enumerate(pieces):
            if section.section:
                label = section.section
            elif section.page is not None:
                label = f"page-{section.page}"
            else:
                label = "full"
            chunk_id = f"{section.source}::{label}::{idx}::{global_counter}"
            global_counter += 1
            all_chunks.append(
                Chunk(
                    text=piece,
                    source=section.source,
                    chunk_id=chunk_id,
                    section=section.section,
                    page=section.page,
                )
            )

    return all_chunks
