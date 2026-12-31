# Smart Knowledge Base for Agents — Financial (AGENT_KB)

A document-grounded knowledge retrieval system designed to help AI agents answer financial-domain questions using information from provided documents, with traceable evidence and explicit handling of unsupported queries.

## Overview

Financial documents often contain detailed policies, procedures, definitions, and domain-specific information spread across multiple PDF files. Retrieving the correct information requires more than a general-purpose chatbot: responses must be grounded in the source material, relevant passages must be retrieved accurately, and unsupported claims must be avoided.

**Smart Knowledge Base for Agents — Financial** aims to address this challenge through structured document ingestion, **metadata-routed hybrid semantic and lexical retrieval**, local cross-encoder reranking, and evidence-grounded response generation.

The goal is to make financial knowledge more accessible to AI agents while preserving document provenance and reducing unsupported answers.

## Problem Statement

Traditional document-search systems can struggle with questions that require understanding context across multiple pages or connecting related information across documents. General-purpose language models can also generate plausible-sounding responses that are not supported by the available evidence.

In financial applications, these limitations can reduce reliability and make it difficult to verify the information behind an answer.

This project explores a **domain-agnostic, zero-hardcoding** knowledge retrieval architecture that combines pre-search document metadata routing, 3-way hybrid retrieval (dense FAISS + BM25 + TF-IDF), local ONNX cross-encoder reranking, parent-page context expansion, and source-aware answer generation.

## Key Objectives

- **Document-grounded question answering:** Generate responses using retrieved evidence from the supplied PDF collection.
- **Hybrid semantic & lexical retrieval:** Identify relevant passages by fusing `BAAI/bge-small-en-v1.5` dense embeddings (FAISS), BM25, and TF-IDF via Reciprocal Rank Fusion (RRF), refined by a local `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder.
- **Pre-search metadata routing:** Scope retrieval to relevant documents using auto-generated document cards (title, entity, type, period, jurisdiction, topics, summary) reinforced by a DF-gated, year-excluded lexical safety net.
- **Source traceability:** Preserve document names and original PDF page numbers so retrieved evidence can be verified via inline `[document_name p.N]` citations.
- **Explicit missing-information handling:** Clearly state when specific requested facts or figures are not present in the excerpts, include stated caveats/reasons, and clearly label any related illustrative examples.
- **Query-level observability:** Capture structured per-step retrieval and generation traces (with optional Langfuse export) to make system behaviour easy to inspect and evaluate.
- **Extensible architecture:** Support any uploaded PDF collection through clean, environment-configurable FastAPI endpoints.

## How It Works

1. **Document ingestion (`app/ingest.py`)** — Extract PDF text and structured Markdown tables (`pymupdf` `find_tables()`), preserving source-document and original page-level provenance.
2. **Text chunking & document cards** — Split passages into chunks with metadata while auto-generating domain-agnostic document cards (entity, period, type, jurisdiction, topics, summary).
3. **Hybrid indexing (`app/hybrid_rerank.py`)** — Build per-collection TF-IDF matrices alongside normalized `BAAI/bge-small-en-v1.5` dense embeddings (384-dim) in FAISS `IndexFlatIP` (`data/<collection>/dense.faiss`).
4. **Universal metadata routing (`metadata_filter`)** — Scope the corpus to matching documents before chunk search; keeps single-entity lookups tight while including companion memos/handbooks on multi-source queries.
5. **Scoped 3-way hybrid retrieval** — Fuse TF-IDF (n-gram 1–2), per-aspect BM25, and FAISS dense cosine similarity via RRF inside the routed document pool with short-fragment down-weighting.
6. **Local ONNX cross-encoder reranking** — Score candidates (`80/140/210` pool) with `Xenova/ms-marco-MiniLM-L-6-v2` (zero API calls) using an adaptive margin cutoff (`narrow=18`, `medium=45`, `broad=95`), with batched LLM relevance filtering as fallback.
7. **Post-reranking parent-page expansion** — Reassemble coherent page blocks around top reranked child chunks (`MAX_CONTEXT_CHARS=200,000`) so split tables, footnotes, disclaimers, and worked examples stay intact.
8. **Grounded answer generation** — Generate concise, citation-backed responses (`[document_name p.N]`) using only retrieved evidence, with explicit missing-info disclosure and zero filler preamble.
9. **2-turn agentic gap check (`agentic_gap_check`)** — On `medium`/`broad` or incomplete drafts, extract 0–3 targeted gap queries, run a local hybrid + rerank follow-up search, and re-synthesize when novel evidence is found.

## System Architecture

![Complete System Architecture — Universal Hybrid RAG (v7)](docs/architecture_v7.jpg)

The `v7` architecture separates document routing, hybrid retrieval, local reranking, and language-model generation — running cleanly on free-tier LLM APIs and local ONNX models:

| Component | Module | Responsibility |
|---|---|---|
| PDF ingestion & tables | `kb/app/ingest.py` | Extract text + Markdown tables, build document cards, TF-IDF, and FAISS index |
| Chunking & configuration | `kb/app/config.py` | Env-driven budgets (`K=18/45/95`), model endpoints, and pipeline toggles |
| Embedding & reranking | `kb/app/hybrid_rerank.py` | Local ONNX `BGE-small` FAISS `IndexFlatIP`, `MiniLM` cross-encoder, parent-page expansion |
| Routing, retrieval & synthesis | `kb/app/retrieve.py` | Metadata router, DF-gated safety net, 3-way RRF, gap check, grounded answer generation |
| LLM client | `kb/app/llm.py` | OpenAI-compatible client with HTTP 429 `retry-after` backoff and token tracking |
| API & UI layer | `kb/app/main.py`, `kb/app/static/` | FastAPI endpoints (`/health`, `/index`, `/query`), interactive UI (ngrok-safe), Swagger `/docs` |
| Observability & evaluation | `kb/app/tracing.py`, `kb/run_eval.py` | Per-step JSON traces, `langfuse_export.json`, resumable benchmark runner |

**Note:** Persistent graph database expansion (e.g. Neo4j / validated entity-relation graph) is retained on the roadmap under **Future Improvements**.

## API Design

### `GET /health`

Returns server readiness and the active LLM model (`{"status": "ok", "model": "..."}`).

### `POST /index`

Indexes a supplied document collection (`.zip` of PDFs).

- Accepts `collection_name` and uploaded PDF archive.
- Extracts text and Markdown tables while retaining page-level provenance.
- Builds document cards, TF-IDF matrices, and `data/<collection>/dense.faiss` embeddings.
- Returns indexing status and collection metadata.

### `POST /query`

Answers a question using an indexed collection.

- Accepts `collection_name` and `query`.
- Runs metadata routing, 3-way hybrid retrieval, cross-encoder reranking, parent-page expansion, grounded synthesis, and optional 2-turn agentic gap check.
- Returns `{ answer, chunks, collection_name, trace, usage }` with inline `[document_name p.N]` citations and a structured per-step execution trace.

## Reliability and Evaluation

Reliability is a core design consideration for financial-domain question answering.

The system should be evaluated on:

- **Answer precision:** Whether generated answers contain supported, relevant information.
- **Answer recall:** Whether the answer covers the information required by the question.
- **Context precision:** Whether retrieved passages are relevant to the question.
- **Context recall:** Whether retrieval captures the evidence needed to answer the question.
- **Citation correctness:** Whether cited documents and page numbers support the associated claims.
- **Out-of-domain rejection:** Whether unrelated or unsupported questions clearly disclose missing information without fabricating claims.
- **Latency and cost:** The time and model cost associated with processing queries.

### Verified Benchmark Results (`benchmark_100.jsonl`, `gemini-3.5-flash-lite`)

| Metric | DeepSeek (`HEAD` / prior table) | `v3` (BM25+TF-IDF+Filter) | `v4` (`BGE`+CE+Parent) | `v5` (`+Gap`, `K=12/30/65`) | **`v7` (`+Router`, `K=18/45/95`)** |
|---|---|---|---|---|---|
| **Answer Precision** (`120B` sep-bool, `n=12`*) | `90.0%` *(C32 only, `n=1`)* | — | — | `70.7%` | **`77.8%`** *(v8: `70.4%`)* |
| **Answer Recall** (`120B` sep-bool, `n=12`*) | `69.2%` *(C32 only, `n=1`)* | — | — | **`72.9%`** | `60.7%` *(v8: `55.6%`)* |
| **Answer P / R** (`120B` sep-bool, `n=15`*) | — | — | — | 76.6% / **64.6%** | **79.4%** / 55.8% |
| **Answer P / R** (`120B` sep-bool, `n=11`*) | — | 61.0% / 26.7% | — | **86.1% / 60.8%** | **83.3%** / 50.0% |
| **Context Precision** (Gemini, paired `n=37`) | 78.4% *(prior table)* | **69.0%** (78.3% all 100) | — | 34.1% (39.4% n=60) | 28.3% |
| **Context Recall** (raw / cap, paired `n=37`) | 81.2% *(prior table)* | 26.0% / 21.9% | — | 32.9% / 26.7% | **39.2% / 34.0%** |
| **Avg Relevant / Total Chunks** (`n=37`) | — | 5.2 / 11.3 | — | 10.6 / 27.5 | **16.2 / 48.9 (3.1×)** |
| **Any-Gold-Page Hit** (`n=98` common) | — | 81/97 (83.5%) | 90/97 (92.8%) | 89/97 (91.8%) | **95/97 (97.9%)** (97/99 = 98.0% all) |
| **Gold-Page Recall** (`n=98` common) | — | 12.6% | 18.1% | 21.1% | **29.5%** (30.3% all 100) |
| **Chunk Overlap P / R** (`n=98` common) | — | **88.0%** / 26.0% | 83.5% / 35.1% | 82.9% / 38.0% | 81.7% / **45.5%** (46.1% all) |
| **Numeric-Fig Recall** (`n=98` common) | — | 19.3% | **27.9%** | 26.1% | 25.8% (26.3% all 100) |
| **Router Doc P / R** (`n=98` common) | — | 73.7% / 75.6% | 73.9% / 75.2% | **74.6%** / 75.3% | 70.4% / **84.4%** (84.7% all) |
| **Bare Refusals** (`n=98` common) | — | 23/98 | 19/98 | **17/98** | **17/98** (18/100) |
| **Latency (min / med / avg / max)** | 16.3–66.6s (80.0s git avg) | **4.9 / 8.7 / 10.6 / 68.2s** | 5.0 / 15.0 / 16.0 / 143.7s | 9.0 / 30.2 / 30.8 / 97.5s | 7.6 / 37.3 / 38.3 / **88.8s** |
| **Cost (avg / total 100 Qs)** | \$0.00531 / \$0.5308 | **\$0.00132 / \$0.1297** | \$0.00196 / \$0.1925 | \$0.00357 / \$0.3502 | \$0.00484 / \$0.4837 |

*\*`openai/gpt-oss-120b` separated-boolean judge. Single-pass `v7` beat a 2-part Map-Reduce `v8` ablation (+7.3 pts AnsP, +5.1 pts AnsR, `88.8s` vs `157.9s` max latency). Full metrics and corpus notes (three benchmark PDFs absent from `data/dev/store.pkl`) are recorded in [`kb/dev_scores.json`](kb/dev_scores.json) and [`kb/ARCHITECTURE_WRITEUP.md`](kb/ARCHITECTURE_WRITEUP.md).*

## Expected Use Cases

- Searching financial reference documents using natural-language questions.
- Retrieving policy and procedure information from a supplied document collection.
- Tracing an answer to its supporting document and page.
- Synthesizing related information across multiple documents via metadata routing and hybrid retrieval.
- Providing a document-grounded retrieval layer for AI agents.
- Identifying questions that cannot be answered from the available knowledge base.

These are intended use cases; suitability for production financial workflows requires further validation.

### Prerequisites & Quick Start

- Python 3.10+
- PDF extraction & table parsing (`pymupdf`)
- Local ONNX embeddings & cross-encoder (`fastembed`, `faiss-cpu` — auto-cached on first run)
- An OpenAI-compatible LLM API key (e.g., Google AI Studio free tier `gemini-3.5-flash-lite`)
- FastAPI + Uvicorn (included in `kb/requirements.txt`)

```bash
cd kb
pip install -r requirements.txt
cp .env.example .env   # add your API key (never commit .env)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Interactive UI: `http://localhost:8000/` | Health: `http://localhost:8000/health` | Swagger Docs: `http://localhost:8000/docs`

See [`kb/README.md`](kb/README.md) for detailed API/evaluation commands and [`kb/ARCHITECTURE_WRITEUP.md`](kb/ARCHITECTURE_WRITEUP.md) for architecture ablations.

### Cloud Deployment (Docker)

The included [`Dockerfile`](Dockerfile) and [`.dockerignore`](.dockerignore) run anywhere supporting Docker containers on port `7860` (`${PORT:-7860}`). Plan for **~1.5–2 GB RAM** when hosting the full `dev` collection (`store.pkl` + `dense.faiss` + local ONNX models):

- **Oracle Cloud Always Free ARM VM** *(up to 4 OCPU / 24 GB RAM / 200 GB persistent disk, $0/mo, always-on)*
- **Google Cloud Run** *(2 GB+ RAM, generous monthly free tier, scales to zero)*
- **Any VPS / PaaS** supporting Docker (Railway, Fly.io, Render paid tier, etc.)

```bash
docker build -t agent-kb .
docker run -p 7860:7860 \
  -e OPENCODE_API_KEY="your_api_key" \
  -e OPENCODE_URL="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions" \
  -e KB_MODEL="gemini-3.5-flash-lite" \
  agent-kb
```

*(Note: Hugging Face Spaces currently requires a paid PRO plan for Docker/Gradio compute.)*

## Future Improvements

- Improve retrieval accuracy across complex, multi-document questions.
- Calibrate evidence sufficiency thresholds against supported and unsupported queries.
- Expand graph relationships using validated entities and metadata.
- Strengthen citation validation and claim-to-evidence traceability.
- Add automated regression tests for indexing, retrieval, and no-data behaviour.
- Evaluate latency, scalability, and operating cost under realistic workloads.
- Integrate the retrieval layer with broader AI-agent workflows.

## License

Released under the [MIT License](LICENSE).
