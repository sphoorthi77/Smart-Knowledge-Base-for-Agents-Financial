# Smart Knowledge Base for Agents

A **domain-agnostic, zero-hardcoding** hybrid RAG engine designed for multi-document knowledge bases (financial filings, regulatory handbooks, technical papers, and any uploaded PDF corpus). Built to run on **free-tier LLM APIs + local ONNX models** with full trace auditability.

---

## Quick Start

### 1. Environment Setup
Install dependencies (includes `faiss-cpu`, `pymupdf`, and `fastembed` for local ONNX embeddings & cross-encoder reranking):
```bash
pip install -r requirements.txt
```

Create `kb/.env` (gitignored — **never commit API keys**):
```env
OPENCODE_API_KEY=your_api_key_here
OPENCODE_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
KB_MODEL=gemini-3.5-flash-lite
PRICE_IN_PER_M=0.10
PRICE_OUT_PER_M=0.40

# Pipeline tuning (v7 defaults)
DENSE=1
KB_USE_RERANKER=1
KB_PARENT_EXPAND=1
KB_AGENTIC_GAP=1
KB_SELF_VERIFY=0
MAX_CONTEXT_CHARS=200000

# Optional Langfuse tracing
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 2. Verify Module Integrity
```powershell
python -c "import app.main, app.retrieve, app.hybrid_rerank, app.llm, app.ingest; print('ALL MODULES OK')"
```

### 3. Launch the API Server
```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Interactive UI: `http://localhost:8000/` | Swagger Docs: `http://localhost:8000/docs` | Health: `http://localhost:8000/health`

*(Optional public tunnel via ngrok: `ngrok http 8000 --url=<your-domain>`. The static UI sends `ngrok-skip-browser-warning: true` automatically.)*

### 4. API Endpoints
- **Health Check (`GET /health`)**: returns `{"status": "ok", "model": "..."}`.
- **Index New Documents (`POST /index`)**: extracts PDF text + structured Markdown tables (`pymupdf` `find_tables()`), generates domain-agnostic document cards, builds TF-IDF matrices, and builds `data/<collection>/dense.faiss` (`BAAI/bge-small-en-v1.5`, 384-dim normalized cosine):
  ```powershell
  curl.exe -F collection_name=dev -F file=@Documents.zip http://localhost:8000/index
  ```
- **Query the Knowledge Base (`POST /query`)**:
  ```powershell
  $body = '{"collection_name":"dev","query":"Your question here"}'
  Invoke-RestMethod -Uri "http://localhost:8000/query" -Method Post -ContentType "application/json" -Body $body
  ```

### 5. Run Evaluation
```powershell
python run_eval.py --root "<path-to-Train>" --collection dev --n 100 --scores-out dev_scores.json --preds-out preds.jsonl
```
Supports `--preds-in`, `--judge-model`, `--judge-url`, `--judge-key`, and `--pace-s` for resumable cross-provider evaluation.

---

## Architecture Summary (`v7`)
1. **Universal Metadata Router (`metadata_filter`)**: LLM reads auto-generated document cards (title, entity, type, period, jurisdiction, topics, summary) to scope candidate documents before search, keeping companion memos/handbooks on multi-source queries while excluding wrong-entity/year/jurisdiction duplicates. Reinforced by a DF-gated, year-excluded lexical safety net.
2. **Scoped 3-Way Hybrid RRF (`scoped_retrieval_and_coverage_selection`)**: Combines TF-IDF (n-gram 1–2), BM25 (per-aspect coverage), and dense semantic similarity (`BAAI/bge-small-en-v1.5` via FAISS `IndexFlatIP`) strictly inside the filtered pool, with short-fragment down-weighting and breadth-adaptive budgets (`narrow=18`, `medium=45`, `broad=95`).
3. **Local ONNX Cross-Encoder Reranking (`cross_encoder_rerank`)**: Scores candidates (`80 / 140 / 210` pool) using `Xenova/ms-marco-MiniLM-L-6-v2` with zero API calls and an adaptive margin cutoff (`min_keep=10/20/40`), with batched LLM relevance filtering as fallback (`KB_USE_RERANKER=0`).
4. **Post-Reranking Parent-Page Expansion (`parent_page_expansion`)**: Reassembles full page blocks around top reranked child chunks so split tables, footnotes, disclaimers, and worked examples stay intact (`MAX_CONTEXT_CHARS=200000`).
5. **Grounded Synthesis (`llm_answer_generation`)**: Enforces strict grounding, exact verbatim figures/units/dates, explicit missing-info disclosures, zero conversational filler, and mandatory inline `[document_name p.N]` citations.
6. **2-Turn Agentic Gap Check (`agentic_gap_check`)**: Triggers on `medium`/`broad` or incomplete drafts, runs a targeted local hybrid + rerank follow-up search, and re-synthesizes if novel evidence is found.

---

## Verified Benchmark Results (`benchmark_100.jsonl`, `gemini-3.5-flash-lite`)

| Metric | DeepSeek (`HEAD` / prior table) | `v3` (BM25+TF-IDF+Filter) | `v4` (`BGE`+CE+Parent) | `v5` (`+Gap`, `K=12/30/65`) | **`v7`** (`+Router`, `K=18/45/95`) |
|---|---|---|---|---|---|
| **Answer Precision** (`120B` sep-bool, `n=11`) | `90.0%` *(C32 only, `n=1`)* | `61.0%` | — | **`86.1%`** | `83.3%` |
| **Answer Recall** (`120B` sep-bool, `n=11`) | `69.2%` *(C32 only, `n=1`)* | `26.7%` | — | **`60.8%`** | `50.0%` |
| **Answer P / R** (`120B` sep-bool, `n=15`) | — | — | — | `76.6% / `**`64.6%`** | **`79.4%`**`/ 55.8%` |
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

*Notes:* Full per-version methodology and sample sizes are recorded in [`dev_scores.json`](dev_scores.json). `dev` is missing three PDFs referenced by the benchmark (`2026-05960.pdf`: 603 gold chunks, `fact-sheet-20260319.pdf`: 83, `Guidelines on Management of Problem Loans.pdf`: 21), capping maximum achievable recall on those questions.
