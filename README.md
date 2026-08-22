# RAG Search Assistant — Java, Spring Boot & Generative AI

A Retrieval-Augmented Generation (RAG) question-answering system that answers
questions **only** from a small collection of sample documents about Java,
Spring Boot, and Generative AI — instead of relying on a language model's
general knowledge. If the documents don't contain the answer, the system
explicitly says so instead of guessing.

---

## 1. Project Overview

Traditional LLMs answer from what they memorized during training, which
means they can "hallucinate" confident-sounding but wrong answers, and they
have no knowledge of your own private documents. RAG fixes this by:

1. Splitting your documents into small chunks.
2. Turning each chunk into a vector embedding (a numeric representation of
   its meaning).
3. Storing those embeddings in a vector database.
4. At question time, embedding the question and finding the most similar
   chunks.
5. Giving the LLM *only* those chunks as context, with an explicit
   instruction not to use outside knowledge.

This project implements that full pipeline end-to-end, plus a **code-level
safeguard** (not just a prompt) that refuses to answer when retrieval
doesn't find anything relevant enough.

---

## 2. Features

- Loads `.txt`, `.md`, and `.pdf` documents.
- Cleans whitespace while preserving paragraph/section structure.
- Preserves metadata: filename, PDF page number, Markdown section/heading.
- Configurable chunking (size + overlap), splitting on paragraph/sentence
  boundaries rather than arbitrary fixed intervals.
- Local, free embeddings via Sentence Transformers (no paid embedding API).
- Persistent vector storage with ChromaDB (build once with `ingest.py`,
  reuse in the app).
- Configurable top-k similarity search with a relevance score per chunk.
- **Hallucination prevention implemented in code**: an evidence-score
  threshold gate that refuses to call the LLM at all when nothing relevant
  enough was retrieved.
- Simple HIGH / MEDIUM / LOW confidence indication based on retrieval
  scores.
- Every answer includes source references (filename + section/page).
- Simple Streamlit UI with example questions, sources, confidence, and an
  optional "retrieved chunks" debug view.
- Small test suite demonstrating both answerable and unanswerable
  behavior.

---

## 3. Architecture

```
Documents (.txt/.md/.pdf)
        │
        ▼
Document Loader  (src/document_loader.py)
        │  cleans text, keeps filename / page / section metadata
        ▼
Chunker  (src/chunker.py)
        │  paragraph/sentence-aware chunks, configurable size + overlap
        ▼
Embeddings  (src/embeddings.py)
        │  Sentence Transformer model → vectors
        ▼
ChromaDB Vector Store  (src/vector_store.py)
        │  persisted to disk via ingest.py (manual) OR automatically by
        │  app.py on first load if the store is missing/empty
        │  (src/ingestion.py — shared by both, no duplicated logic)
        ▼
   ┌─────────────────────────────┐
   │   (at query time)           │
   │  User Question               │
   │        │                     │
   │        ▼                     │
   │  Question Embedding          │
   │        │                     │
   │        ▼                     │
   │  Similarity Search (Retriever)│
   │        │                     │
   │        ▼                     │
   │  Relevant Chunks + Scores    │
   │        │                     │
   │        ▼                     │
   │  Evidence Check  ─── fails ──► "Not enough information" (LOW, no LLM call)
   │        │ passes              │
   │        ▼                     │
   │  LLM (strict context-only    │
   │  prompt)  (src/generator.py) │
   │        │                     │
   │        ▼                     │
   │  Answer + Sources + Confidence│
   └─────────────────────────────┘
```

`src/rag_pipeline.py` wires all of the above into one `RAGPipeline` class
used by both `app.py` (Streamlit) and `tests/test_rag.py`.

---

## 4. Technologies Used

| Purpose            | Technology                                   |
|---------------------|-----------------------------------------------|
| Language            | Python 3.10+                                 |
| Embeddings          | `sentence-transformers` — **all-MiniLM-L6-v2** (local, free, 384-dim) |
| Vector database     | ChromaDB (persistent, cosine similarity)     |
| PDF extraction      | `pypdf`                                       |
| UI                  | Streamlit                                     |
| LLM (answer gen.)   | OpenAI or Google Gemini (configurable), with a dependency-free local fallback |
| Config              | `python-dotenv`                               |

**Why all-MiniLM-L6-v2?** It's small (~80MB), fast on CPU, requires no paid
API key, and gives solid general-purpose semantic similarity for a
document set of this size.

**Why not force a paid LLM?** So the project can be run and demonstrated
immediately without requiring an API key (see [§9](#9-api-key-configuration)
and the "Local fallback" note in §15). It's still recommended to configure
OpenAI or Gemini for the best answer quality.

---

## 5. Project Structure

```
rag-search-assistant/
├── documents/
│   ├── java_basics.md
│   ├── oop.md
│   ├── spring_boot.md
│   ├── dependency_injection.md
│   ├── rest_api.md
│   └── generative_ai.md
├── src/
│   ├── __init__.py
│   ├── document_loader.py   # load + clean .txt/.md/.pdf, keep metadata
│   ├── chunker.py            # paragraph/sentence-aware chunking
│   ├── embeddings.py         # Sentence Transformer wrapper
│   ├── vector_store.py       # ChromaDB persistence + similarity search
│   ├── retriever.py          # question embedding + retrieval + scoring
│   ├── generator.py          # evidence check + LLM prompting + confidence
│   ├── ingestion.py          # shared build_index/ensure_index logic (used by ingest.py AND app.py)
│   └── rag_pipeline.py       # orchestrates retriever + generator (auto-ingests if store is empty)
├── tests/
│   ├── __init__.py
│   └── test_rag.py           # answerable / unanswerable / sources / confidence
├── app.py                    # Streamlit UI
├── ingest.py                 # one-time/standalone ingestion script
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 6. Installation

```bash
git clone <your-repo-url>
cd rag-search-assistant
```

## 7. Virtual Environment Setup

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
```

## 8. Dependency Installation

```bash
pip install -r requirements.txt
```

## 9. API Key Configuration

```bash
cp .env.example .env
```

Edit `.env`:

```
LLM_PROVIDER=openai        # or "gemini", or "local" for no API key
LLM_API_KEY=your_api_key_here
LLM_MODEL=gpt-4o-mini       # or a Gemini model name, e.g. gemini-1.5-flash
```

If `LLM_PROVIDER` is `openai` or `gemini` but `LLM_API_KEY` is empty, the
system automatically falls back to `local` mode and prints a warning — it
will not crash. `.env` is already listed in `.gitignore` so your key is
never committed.

## 10. Document Ingestion

You can build the persistent vector store manually, ahead of time
(recommended for local development — re-run this whenever you add or edit
files in `documents/`):

```bash
python ingest.py
```

This loads all documents, cleans and chunks them, computes embeddings, and
writes them to a persistent `chroma_db/` folder. The first run will
download the `all-MiniLM-L6-v2` model (a few hundred MB) from Hugging Face,
which requires an internet connection.

You do **not** have to run this before starting the app — see §11.

## 11. Running the Streamlit Application

```bash
streamlit run app.py
```

The app loads the existing `chroma_db/` index if one is already present
and populated. **If it's missing or empty, `app.py` automatically builds
it from `documents/` on first load**, using the exact same loader /
chunker / embedding model / vector store code as `ingest.py` (shared in
`src/ingestion.py` — no duplicated logic). This is cached with Streamlit's
`@st.cache_resource`, so it only happens once per running app process, not
on every rerun or button click. `python ingest.py` remains available
whenever you want to explicitly rebuild the index (e.g. after editing
`documents/`).

---

## 11a. Deploying to Streamlit Community Cloud

Because the app can build its own index automatically, you can deploy
this project to [Streamlit Community Cloud](https://share.streamlit.io)
without committing a pre-built `chroma_db/` folder.

1. **Push the repository to GitHub** (see the exact Git commands in the
   project delivery notes / commit checklist below). Make sure `.env`,
   `venv/`, `__pycache__/`, and `chroma_db/` are *not* committed — they're
   already excluded via `.gitignore`.
2. On [share.streamlit.io](https://share.streamlit.io), click **New app**,
   pick your repository/branch, and set:
   - **Main file path:** `app.py`
   - **Python version:** 3.10 (matches local development; set under
     "Advanced settings" if available)
3. **Secrets (optional):** if you want real LLM-generated answers instead
   of the local extractive fallback, add your key under the app's
   **Settings → Secrets** as:
   ```toml
   LLM_PROVIDER = "openai"
   LLM_API_KEY = "your_api_key_here"
   LLM_MODEL = "gpt-4o-mini"
   ```
   Streamlit Cloud exposes these as environment variables at runtime, so
   `os.getenv(...)` in the code picks them up the same way `.env` does
   locally. If you skip this, `LLM_PROVIDER` defaults to `local` and the
   app works with **zero API keys** — the local extractive generator
   never invents answers, since it only ever echoes retrieved context.
4. **Deploy.** On first load, since there's no `chroma_db/` in the repo,
   the app will show the "Loading vector store... (first run may build
   the index)" spinner while it downloads `all-MiniLM-L6-v2` and ingests
   `documents/`. This can take a minute or two on the free tier; every
   subsequent visit (while the app instance stays warm) reuses the
   already-built index instantly.
5. **Storage note:** Streamlit Community Cloud's filesystem is ephemeral —
   if the app is redeployed or its container restarts, the automatically
   built `chroma_db/` is lost and simply gets rebuilt again on the next
   load. This is expected and by design; it costs a slightly slower first
   load, not broken behavior.

---

## 12. Example Questions

At least 4 answerable, 1 unanswerable, and 1 completely unrelated question
are built into the sidebar as clickable buttons:

1. What is inheritance in Java? *(answerable)*
2. What is dependency injection in Spring Boot? *(answerable)*
3. What is the purpose of the Spring IoC container? *(answerable)*
4. What is a REST API? *(answerable)*
5. Who invented the Java programming language? *(unanswerable — not in the docs)*
6. What is the population of Japan? *(unrelated — should be refused)*

## 13. Example Answerable Result

```
Answer:
Dependency injection allows dependencies to be supplied to an object
rather than the object creating them itself. Spring's IoC container
instantiates, configures, and wires beans together based on configuration
metadata, and supports constructor, setter, and field injection.

Sources:
- dependency_injection.md — Section: Dependency Injection (relevance: 0.78)
- dependency_injection.md — Section: The Spring IoC Container (relevance: 0.71)

Confidence:
HIGH
```

## 14. Example Unanswerable Result

```
Answer:
The documents do not contain enough information to answer this question.

Sources:
No sufficiently relevant source found.

Confidence:
LOW
```

This happens for both "Who invented the Java programming language?" (a
plausible-sounding question the sample docs simply don't cover) and "What
is the population of Japan?" (completely unrelated to the topic) — in
both cases the system refuses rather than falling back on the LLM's own
knowledge.

---

## 15. How Hallucination Prevention Works

Two layers, and **only one of them is a prompt** — the other is code:

1. **Evidence check (code, `src/generator.py::has_sufficient_evidence`)**
   Before the LLM is ever called, the top retrieval score is compared
   against `MIN_EVIDENCE_SCORE` (default `0.30`, configurable via `.env`).
   If no chunk clears that bar, the pipeline immediately returns the fixed
   refusal message and **never calls the LLM at all**. This is a hard gate,
   not a suggestion.

2. **Strict system prompt (LLM, when evidence *is* sufficient)**
   ```
   Answer ONLY using the provided context. If the context does not contain
   enough information, explicitly state that the documents do not contain
   enough information. Do not use outside knowledge.
   ```
   As a further safety net, if the LLM's own response contains phrases like
   "not enough information" or "cannot answer," the pipeline normalizes it
   to the standard refusal message and LOW confidence.

**Important honesty note:** a prompt alone can never *guarantee* an LLM
won't hallucinate — that's exactly why layer 1 (the evidence-score gate) is
implemented in code and runs regardless of what the LLM would have said.

**Local fallback note:** when no LLM API key is configured
(`LLM_PROVIDER=local`), the system uses a simple, dependency-free
"extractive" generator that returns the most relevant retrieved sentences
verbatim. It cannot hallucinate by construction, since it never generates
new text — it only echoes retrieved context. This exists purely so the
whole project can be run and demonstrated with zero API cost; for more
naturally phrased answers, configure OpenAI or Gemini.

---

## 16. How Retrieval Works

1. The user's question is embedded with the same Sentence Transformer
   model used at ingestion time.
2. `VectorStore.similarity_search` queries ChromaDB for the `top_k` chunks
   with the smallest cosine distance to the question embedding.
3. `Retriever` converts each cosine distance into a 0–1 relevance `score`
   (`score = 1 - distance`, clamped to `[0, 1]`) and returns chunks sorted
   by score, each carrying `text`, `source`, `section`/`page`, and `score`.

`top_k` is configurable (`.env` or the Streamlit sidebar slider).

---

## 17. How Confidence Is Calculated

Confidence is a **simple retrieval-score heuristic**, not a calibrated
statistical probability:

| Top retrieval score | Confidence |
|---|---|
| ≥ `HIGH_CONFIDENCE_THRESHOLD` (default 0.60) | HIGH |
| ≥ `MEDIUM_CONFIDENCE_THRESHOLD` (default 0.40) | MEDIUM |
| below both, or no evidence at all | LOW |

All three thresholds are configurable via `.env`. A LOW confidence answer
that wasn't refused simply means "the best matching chunk was only
moderately/weakly similar" — it's a signal to double check, not a
probability of correctness.

---

## 18. Limitations

- Confidence/relevance is a heuristic based only on embedding similarity,
  not a true measure of factual correctness.
- Sample documents are intentionally small; retrieval quality (and thus
  answer quality) depends on document coverage.
- `all-MiniLM-L6-v2` is a lightweight general-purpose model; a larger or
  domain-tuned embedding model could improve retrieval precision.
- The local extractive fallback produces less naturally phrased answers
  than a real LLM call — it's meant as a no-API-key demo mode, not a
  production-quality generator.
- Sentence splitting for long paragraphs uses a lightweight regex-based
  approach rather than a full NLP sentence tokenizer, which is sufficient
  for this document set but not linguistically perfect for all edge cases.
- PDF text extraction quality depends on how the PDF was produced; scanned
  image-only PDFs (no embedded text layer) will yield no extractable text
  without OCR, which this project does not implement.

## 19. Possible Future Improvements

- Add OCR support (e.g. `pytesseract`) for scanned/image-based PDFs.
- Support incremental ingestion (only re-embed changed files) instead of a
  full rebuild on every `ingest.py` run.
- Add re-ranking of retrieved chunks with a cross-encoder for higher
  precision.
- Add conversation memory for multi-turn follow-up questions.
- Add citation-level highlighting of the exact sentence(s) used in the
  answer.
- Add automated evaluation metrics (e.g. retrieval recall@k) against a
  labeled question set.

---

## Testing

A small test/evaluation script is included:

```bash
python ingest.py          # build the index first
python -m tests.test_rag   # or: pytest tests/test_rag.py
```

It demonstrates:
1. An answerable question returns a grounded answer with sources.
2. An unanswerable/unrelated question is correctly refused.
3. Sources are always returned in the expected shape.
4. Confidence is always present.

---

## Interview-Ready Architecture Summary

"I built a RAG pipeline with clearly separated stages: a document loader
that supports txt/md/pdf and keeps metadata like filename, page number,
and Markdown section; a chunker that splits on paragraph/sentence
boundaries with configurable size and overlap; a Sentence Transformer
embedding step that runs locally and needs no paid API; a persistent
ChromaDB vector store built once via a separate ingestion script so the
UI doesn't rebuild the index on every launch; a retriever that converts
cosine distance into a 0-1 relevance score; and a generator that gates LLM
calls behind a code-level evidence threshold — so hallucination
prevention doesn't rely on the LLM 'behaving' via a prompt alone, it's
enforced structurally. If the retrieved evidence is too weak, the system
returns a fixed refusal message and never calls the LLM at all. When
evidence is sufficient, the LLM is instructed, in its system prompt, to
answer only from the given context. Every answer carries its source
filename/section/page and a simple HIGH/MEDIUM/LOW confidence label
derived from the retrieval score."
