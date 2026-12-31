# Smart Knowledge Base for Agents — Financial (`AGENT_KB`)

A **domain-agnostic, zero-hardcoding** hybrid RAG engine for multi-document knowledge bases (financial filings, regulatory handbooks, technical papers, and any uploaded PDF corpus). Built to run on **free-tier LLM APIs + local ONNX models** with full trace auditability and inline page-level citations.

---

## Architecture (`v7` — Final Production Build)

```
POST /query
   │
   ▼
1. Universal Metadata Router (metadata_filter)
   • LLM reads auto-built Document Cards (title, entity, type, period,
     jurisdiction, topics, summary[:420])
   • Keeps single-entity lookups tight; includes companion memos/handbooks/FAQs
     on multi-source queries
   • DF-gated, year-excluded lexical safety net (zero hardcoded entities)
   │
   ▼
2. Scoped 3-Way Hybrid RRF (scoped_retrieval_and_coverage_selection)
   • TF-IDF (n-gram 1–2) + BM25 (per-aspect coverage) +
     BAAI/bge-small-en-v1.5 dense cosine (FAISS IndexFlatIP, 384-dim)
   • Scoped strictly inside the routed doc pool; short fragments down-weighted
   │
   ▼
3. Local ONNX Cross-Encoder Reranking (cross_encoder_rerank)
   • Xenova/ms-marco-MiniLM-L-6-v2 (zero API calls, adaptive margin cutoff)
   • Pool: 80 / 140 / 210  →  Target K: narrow=18, medium=45, broad=95
   │
   ▼
4. Post-Reranking Parent-Page Expansion (parent_page_expansion)
   • Rebuilds coherent page blocks in relevance order (MAX_CONTEXT_CHARS=200,000)
     so split tables, footnotes, disclaimers, and worked examples stay intact
   │
   ▼
5. Grounded Synthesis + 2-Turn Agentic Gap Check
   • Single-pass synthesis (gemini-3.5-flash-lite, 1M context window)
   • Exact verbatim figures/units/dates, explicit missing-info disclosure,
     zero filler preamble, mandatory [document_name p.N] citations
   • On medium/broad or incomplete drafts: extracts 0–3 gap queries, runs local
     hybrid + rerank follow-up, merges novel hits, and re-synthesizes
```

| Layer | Implementation |
|---|---|
| **PDF Ingestion** | `pymupdf` text + `find_tables()` Markdown table extraction (`KB_EXTRACT_TABLES=1`) |
| **Dense Embeddings** | `BAAI/bge-small-en-v1.5` (local ONNX via `fastembed`), normalized cosine in FAISS `IndexFlatIP` |
| **Lexical Retrieval** | Scoped TF-IDF (`ngram_range=(1,2)`) + BM25 fused via 3-way Reciprocal Rank Fusion (RRF) |
| **Reranker** | `Xenova/ms-marco-MiniLM-L-6-v2` (local ONNX cross-encoder, zero API cost) |
| **API & UI** | FastAPI (`kb/app/main.py`) with `/health`, `/index`, `/query`, interactive UI, Swagger `/docs` |
| **Observability** | Structured per-step `trace` JSON, `kb/langfuse_export.json`, optional live Langfuse |

---

## Verified Benchmark Results (`benchmark_100.jsonl`, `gemini-3.5-flash-lite`)

| Metric | DeepSeek (`HEAD` / prior table) | `v3` (BM25+TF-IDF+Filter) | `v4` (`BGE`+CE+Parent) | `v5` (`+Gap`, `K=12/30/65`) | **`v7` (`+Router`, `K=18/45/95`)** |
|---|---|---|---|---|---|
| **Answer Precision** (`120B` sep-bool, `n=12`*) | `90.0%` *(C32 only, `n=1`)* | — | — | `70.7%` | **`77.8%`** *(v8: `70.4%`)* |
| **Answer Recall** (`120B` sep-bool, `n=12`*) | `69.2%` *(C32 only, `n=1`)* | — | — | **`72.9%`** | `60.7%` *(v8: `55.6%`)* |
| **Answer P / R** (`120B` sep-bool, `n=15`*) | — | — | — | `76.6% / `**`64.6%`** | **`79.4%`**`/ 55.8%` |
| **Answer P / R** (`120B` sep-bool, `n=11`*) | — | `61.0% / 26.7%` | — | **`86.1% / 60.8%`** | **`83.3%`**`/ 50.0%` |
| **Context Precision** (Gemini, paired `n=37`) | `78.4%` *(prior table)* | **`69.0%`** (`78.3%` all 100) | — | `34.1%` (`39.4%` n=60) | `28.3%` |
| **Context Recall** (raw / cap, paired `n=37`) | `81.2%` *(prior table)* | `26.0% / 21.9%` | — | `32.9% / 26.7%` | **`39.2% / 34.0%`** |
| **Avg Relevant / Total Chunks** (`n=37`) | — | `5.2 / 11.3` | — | `10.6 / 27.5` | **`16.2 / 48.9` (`3.1×`)** |
| **Any-Gold-Page Hit** (`n=98` common) | — | `81/97 (83.5%)` | `90/97 (92.8%)` | `89/97 (91.8%)` | **`95/97 (97.9%)`** (`97/99 = 98.0%` all) |
| **Gold-Page Recall** (`n=98` common) | — | `12.6%` | `18.1%` | `21.1%` | **`29.5%`** (`30.3%` all 100) |
| **Chunk Overlap P / R** (`n=98` common) | — | **`88.0%`** / `26.0%` | `83.5% / 35.1%` | `82.9% / 38.0%` | `81.7% / `**`45.5%`** (`46.1%` all) |
| **Numeric-Fig Recall** (`n=98` common) | — | `19.3%` | **`27.9%`** | `26.1%` | `25.8%` (`26.3%` all 100) |
| **Router Doc P / R** (`n=98` common) | — | `73.7% / 75.6%` | `73.9% / 75.2%` | **`74.6%`** / `75.3%` | `70.4% / `**`84.4%`** (`84.7%` all) |
| **Bare Refusals** (`n=98` common) | — | `23/98` | `19/98` | **`17/98`** | **`17/98`** (`18/100`) |
| **Latency (min / med / avg / max)** | `16.3–66.6s` (`80.0s` git avg) | **`4.9 / 8.7 / 10.6 / 68.2s`** | `5.0 / 15.0 / 16.0 / 143.7s` | `9.0 / 30.2 / 30.8 / 97.5s` | `7.6 / 37.3 / 38.3 / `**`88.8s`** |
| **Cost (avg / total 100 Qs)** | `$0.00531 / $0.5308` | **`$0.00132 / $0.1297`** | `$0.00196 / $0.1925` | `$0.00357 / $0.3502` | `$0.00484 / $0.4837` |

*\*`openai/gpt-oss-120b` separated-boolean judge (avoids single-call `matched_ids`/`extra_ids` contradictions). Full methodology, `v8` ablation (single-pass `v7` beat 2-part Map-Reduce `v8` by +7.3 pts AnsP / +5.1 pts AnsR and 88.8s vs 157.9s max latency), and per-query notes are in [`kb/dev_scores.json`](kb/dev_scores.json) and [`kb/ARCHITECTURE_WRITEUP.md`](kb/ARCHITECTURE_WRITEUP.md).*

*Known corpus note:* `data/dev/store.pkl` is missing three PDFs referenced by `benchmark_100.jsonl` (`2026-05960.pdf`: 603 gold chunks, `fact-sheet-20260319.pdf`: 83, `Guidelines on Management of Problem Loans.pdf`: 21), capping maximum achievable recall on those questions.

---

## Quick Start

```bash
cd kb
pip install -r requirements.txt
cp .env.example .env   # add your API key (never commit .env)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **UI:** `http://localhost:8000/`
- **Health:** `http://localhost:8000/health`
- **API Docs:** `http://localhost:8000/docs`
- **Detailed setup & endpoints:** [`kb/README.md`](kb/README.md)
- **Architecture & ablations:** [`kb/ARCHITECTURE_WRITEUP.md`](kb/ARCHITECTURE_WRITEUP.md)

### Repository Layout
```
├── README.md
├── .gitignore
└── kb/
    ├── README.md
    ├── ARCHITECTURE_WRITEUP.md
    ├── .env.example
    ├── requirements.txt
    ├── run_eval.py
    ├── export_langfuse.py
    ├── tunnel_ngrok.py
    ├── dev_results.json       # 100/100 v7 traces
    ├── dev_scores.json        # Verified multi-version metrics
    ├── langfuse_export.json   # 100 Langfuse trace exports
    ├── scripts/
    │   └── test_trace.py
    └── app/
        ├── main.py            # FastAPI server (/health, /index, /query)
        ├── config.py          # Env-driven v7 pipeline configuration
        ├── llm.py             # OpenAI-compatible client w/ 429 retry-after backoff
        ├── ingest.py          # PDF + table extraction, doc cards, TF-IDF + FAISS build
        ├── hybrid_rerank.py   # BGE-small FAISS, MiniLM cross-encoder, parent-page expansion
        ├── retrieve.py        # Router, 3-way RRF, rerank, gap-check, grounded synthesis
        ├── tracing.py         # Optional Langfuse tracing
        └── static/            # Interactive query/endpoints UI (ngrok-safe headers)
```
