"""
document_loader.py

Responsible for loading raw documents (.txt, .md, .pdf) from a folder and
turning them into a list of "raw sections": plain text plus metadata
(source filename, page number for PDFs, section/heading for Markdown).

The output of this module is intentionally *not yet chunked*. Chunking
(splitting into retrieval-sized pieces) is handled separately in
chunker.py so each module has a single, clear responsibility.
"""

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class RawSection:
    """A piece of document text before chunking, with its metadata."""
    text: str
    source: str
    section: Optional[str] = None
    page: Optional[int] = None


def clean_text(text: str) -> str:
    """
    Normalize whitespace while preserving meaningful content and paragraph
    structure. This removes excessive blank lines / repeated spaces that
    commonly appear in extracted PDF text or messy markdown, without
    collapsing the document into a single line.
    """
    if not text:
        return ""

    # Normalize Windows/Mac line endings to \n
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse runs of spaces/tabs (but not newlines) into a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse 3+ blank lines into a single blank line (keep paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip trailing whitespace on each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def _load_txt(path: str) -> List[RawSection]:
    """Load a plain .txt file as a single raw section."""
    filename = os.path.basename(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    cleaned = clean_text(raw)
    if not cleaned:
        return []
    return [RawSection(text=cleaned, source=filename, section=None, page=None)]


def _load_md(path: str) -> List[RawSection]:
    """
    Load a Markdown file and split it into sections based on headings
    (#, ##, ###, ...). Each section's heading text is preserved in the
    'section' metadata field. If the file has no headings, the whole file
    becomes a single section with section=None.
    """
    filename = os.path.basename(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    raw = clean_text(raw)
    if not raw:
        return []

    heading_pattern = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(raw))

    if not matches:
        return [RawSection(text=raw, source=filename, section=None, page=None)]

    sections: List[RawSection] = []

    # Any content before the first heading (rare, but handle gracefully)
    if matches[0].start() > 0:
        preamble = raw[: matches[0].start()].strip()
        if preamble:
            sections.append(
                RawSection(text=preamble, source=filename, section=None, page=None)
            )

    for i, match in enumerate(matches):
        heading_text = match.group(2).strip()
        content_start = match.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        body = raw[content_start:content_end].strip()

        # Skip headings with no body text (e.g. a top-level "# Title" that is
        # immediately followed by a "##" subsection) - they carry no
        # standalone retrievable content of their own.
        if not body:
            continue

        # Combine the heading with its body so the heading text itself is
        # searchable, then keep the heading separately as metadata.
        section_text = f"{heading_text}\n{body}".strip()
        if section_text:
            sections.append(
                RawSection(
                    text=section_text,
                    source=filename,
                    section=heading_text,
                    page=None,
                )
            )

    return sections


def _load_pdf(path: str) -> List[RawSection]:
    """
    Load a PDF file, extracting text page by page using pypdf. Each page
    becomes its own raw section so page numbers can be preserved in
    metadata and shown as a source reference.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "pypdf is required to load PDF files. Install it with "
            "'pip install pypdf'."
        ) from exc

    filename = os.path.basename(path)
    reader = PdfReader(path)
    sections: List[RawSection] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            # Some PDF pages (e.g. scanned images) may fail to extract text.
            page_text = ""

        cleaned = clean_text(page_text)
        if cleaned:
            sections.append(
                RawSection(text=cleaned, source=filename, section=None, page=page_number)
            )

    return sections


def load_document(path: str) -> List[RawSection]:
    """Load a single document file based on its extension."""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".txt":
        return _load_txt(path)
    if ext == ".md":
        return _load_md(path)
    if ext == ".pdf":
        return _load_pdf(path)

    raise ValueError(
        f"Unsupported file type '{ext}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def load_documents(folder: str) -> List[RawSection]:
    """
    Load every supported document in a folder and return a flat list of
    RawSection objects, ready to be passed into the chunker.
    """
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Documents folder not found: {folder}")

    all_sections: List[RawSection] = []
    filenames = sorted(os.listdir(folder))

    for filename in filenames:
        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue  # skip unsupported files (e.g. .DS_Store)

        full_path = os.path.join(folder, filename)
        try:
            sections = load_document(full_path)
            all_sections.extend(sections)
        except Exception as exc:
            # Don't let one bad file crash the entire ingestion run.
            print(f"[document_loader] Failed to load '{filename}': {exc}")

    return all_sections
