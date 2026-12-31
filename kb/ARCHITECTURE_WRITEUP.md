# Smart Knowledge Base for Agents: Architecture Writeup (`v7`)

## 1. Executive Summary
Standard fixed top-$k$ RAG pipelines struggle on dense multi-document corpora for two structural reasons:
1. **Cross-Entity / Multi-Period Contamination:** Multiple documents share headings, terminology, and structure while differing only by entity, reporting period, version, or jurisdiction. Unscoped retrieval blends wrong-year or wrong-entity excerpts together.
2. **Coverage vs. Precision Trade-Off:** Benchmark queries range from single-figure lookups (`1–10` gold chunks) to exhaustive multi-document syntheses (`80–350+` gold chunks; median `81` across `benchmark_100.jsonl`). Fixed small $k$ mathematically caps recall on broad queries, while bloated contexts risk distracting lightweight synthesis models.

Our **`v7` Universal Hybrid RAG Engine** solves both without any domain-specific hardcoding or paid API requirements — combining **free-tier Gemini (`gemini-3.5-flash-lite`)** with **local ONNX semantic embeddings & cross-encoder reranking** (`fastembed` + FAISS):
- **Zero hardcoded entities, acronyms, or corpus rules** — works identically on any PDF collection uploaded via `/index`.
- **Full structured trace auditability** — every stage emits `{step_name, description, input, output}` in `/query` and exports traces to `langfuse_export.json`.

---

## 2. End-to-End `v7` Pipeline

```
User Query / POST /query
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Universal Metadata Router (metadata_filter)              │
│    • LLM reads auto-generated Document Cards (title, entity,│
│      type, period, jurisdiction, topics, summary[:420])     │
│    • Single-entity queries stay tight; multi-source queries │
│      include companion memos, summaries, handbooks & FAQs   │
│    • DF-gated, year-excluded lexical safety net (df==1 or   │
│      >=2 tokens with df<=3) restores omitted named entities │
└──────────────────────────────┬──────────────────────────────┘
                               │ Filtered Document IDs
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Scoped 3-Way Hybrid RRF                                  │
│    (scoped_retrieval_and_coverage_selection)                │
│    • TF-IDF (n-gram 1–2) + BM25 (per-aspect coverage) +     │
│      BGE-small dense cosine (FAISS IndexFlatIP, 384-dim)    │
│    • Restricted strictly to routed doc pool; short fragments│
│      (<100 chars) gently down-weighted (0.5x)               │
│    • Per-doc quota with floor; breadth-adaptive budget      │
└──────────────────────────────┬──────────────────────────────┘
                               │ Candidate Pool (80 / 140 / 210)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Local ONNX Cross-Encoder Reranking                       │
│    (cross_encoder_rerank)                                   │
│    • Xenova/ms-marco-MiniLM-L-6-v2 (zero API calls)         │
│    • Adaptive margin cutoff (margin=6.5/7.5/8.5,            │
│      floor=-3.5/-4.5/-5.5, min_keep=10/20/40)               │
│    • Target K: narrow=18, medium=45, broad=95               │
│    • Batched LLM relevance filter available as fallback     │
└──────────────────────────────┬──────────────────────────────┘
                               │ Top Reranked Child Chunks
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Post-Reranking Parent-Page Expansion                     │
│    (parent_page_expansion)                                  │
│    • Rebuilds coherent page blocks in relevance order up to │
│      MAX_CONTEXT_CHARS=200,000 so split tables, footnotes,  │
│      disclaimers, and worked examples stay intact           │
└──────────────────────────────┬──────────────────────────────┘
                               │ Grounded Evidence Context
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Grounded Answer Synthesis + 2-Turn Agentic Gap Check     │
│    (llm_answer_generation -> agentic_gap_check)             │
│    • Zero preamble; exact verbatim numbers/units/dates      │
│    • Mandatory inline [document_name p.N] citations         │
│    • Explicit missing-info disclosure + illustrative labels │
│    • On medium/broad or incomplete drafts: extracts 0–3 gap │
│      queries, runs local hybrid+rerank follow-up, merges    │
│      novel hits (score >= -3.0), and re-synthesizes         │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
Output Response: { answer, chunks, collection_name, trace, usage }
```

---

## 3. Key Engineering Decisions & Ablations

| Decision | Evidence / Measured Outcome |
| :--- | :--- |
| **DF-gated, year-excluded lexical safety net** (`app/retrieve.py`) | Eliminated false-positive wrong-doc pollution from shared adjectives/years (`precision 0.704 -> 0.811` on 99 Qs). |
| **Real dense embeddings (`BAAI/bge-small-en-v1.5`)** (`app/hybrid_rerank.py`) | Replaced 64-dim TruncatedSVD (which *hurt* offline retrieval: `PageR 0.240 -> 0.237`). Adding `BGE-small` RRF lifted 99-Q offline `PageP 0.336 -> 0.362`, `PageR 0.251 -> 0.272`, `AnyHit 92 -> 94/99`. |
| **Local ONNX cross-encoder (`ms-marco-MiniLM-L-6-v2`) vs. lite LLM filter** | In head-to-head separated-boolean `openai/gpt-oss-120b` testing (`n=6`), cross-encoder (`v5`: `81.4% AnsP / 69.4% AnsR`) beat `gemini-3.5-flash-lite` 280-char preview filtering (`v6.1`: `64.8% / 51.4%`) by **+16.6 pts P / +18.1 pts R**. |
| **Companion-source router (`topics` + `summary[:420]`)** | Lifted Router Doc Recall **+21.9 pts** on multi-doc missed queries (`60.2% -> 82.1%`, while *also* lifting Precision `62.9% -> 67.2%`) and **+9.4 pts** across the full 100-Q benchmark (`75.3% -> 84.7%`). |
| **Post-reranking parent-page expansion** | Preserved split tables/footnotes without displacing distinct child hits inside fixed `K` (unlike pre-ranking neighbor expansion, which *hurt* recall `0.280 -> 0.231`). |
| **Table extraction on ingest** (`app/ingest.py`) | `pymupdf` `find_tables()` converts PDF tables to clean Markdown tables (`KB_EXTRACT_TABLES=1`) so financial rows stay aligned. |
| **Pre-filter score sorting fix** | Kept candidate pools sorted by descending relevance score before reranking/filtering; chronological `(doc_id, page)` sorting runs only *after* filtering so deep pages aren't clipped. |

---

## 4. Verified Results Across Versions (`benchmark_100.jsonl`)

- **Model:** `gemini-3.5-flash-lite` (free tier) + local ONNX models (`BAAI/bge-small-en-v1.5`, `Xenova/ms-marco-MiniLM-L-6-v2`).
- **Deterministic Retrieval (`n=98` common Qs):**
  - `v3` → `v4` → `v5` → **`v7`**
  - Any-Gold-Page Hit: `83.5%` → `92.8%` → `91.8%` → **`97.9%`** (**`97/99 = 98.0%`** all 100)
  - Gold-Page Recall: `12.6%` → `18.1%` → `21.1%` → **`29.5%`** (**`30.3%`** all 100)
  - Chunk Overlap P/R: `88.0% / 26.0%` → `83.5% / 35.1%` → `82.9% / 38.0%` → `81.7% / `**`45.5%`** (**`46.1%`** all 100)
  - Router Doc P/R: `73.7% / 75.6%` → `73.9% / 75.2%` → `74.6% / 75.3%` → `70.4% / `**`84.4%`** (**`84.7%`** all 100)
  - Bare Refusals: `23/98` → `19/98` → **`17/98`** → **`17/98`**
- **LLM-Judged Context P/R (unmodified `Evaluation.ipynb` prompt, paired `n=37`, `A01–B02` excl. `A24`):**
  - `v3`: `CtxP=69.0% | CtxR=26.0% raw / 21.9% cap | avg 5.2 / 11.3 relevant chunks`
  - `v5`: `CtxP=34.1% | CtxR=32.9% raw / 26.7% cap | avg 10.6 / 27.5 relevant chunks`
  - **`v7`**: `CtxP=28.3% | `**`CtxR=39.2% raw / 34.0% cap | avg 16.2 / 48.9 relevant chunks (3.1×)`**
- **LLM-Judged Answer P/R (separated-boolean `openai/gpt-oss-120b`):**
  - `n=11` (Groups A/B/C): `v3` `61.0% / 26.7%` → `v5` **`86.1% / 60.8%`** → `v7` **`83.3%`** / `50.0%`
  - `n=15` (`+ A01, A08, B07, C15`): `v5` `76.6% / `**`64.6%`** → `v7` **`79.4%`** / `55.8%` (`1.00 / 1.00` on both `B07` and `C15`)
  - `n=12` (`v5` vs `v7` vs `v8` ablation): `v5` `70.7% / `**`72.9%`** → **`v7` `77.8%` / `60.7%`** → `v8` `70.4% / 55.6%` *(2-part Map-Reduce `v8` lost to single-pass `v7` by `-7.3 pts AnsP / -5.1 pts AnsR` and spiked max latency `88.8s -> 157.9s`, so single-pass `v7` was kept as final)*
- **Latency & Cost (`n=100`):**
  - `v7`: `7.56s–88.78s` (avg **`37.99s`** vs git DeepSeek baseline `80.01s`), **`$0.004837/q` (`$0.4837` total** vs DeepSeek `$0.5308`).
  - `v5`: `8.72s–97.48s` (avg `30.43s`), `$0.003526/q` (`$0.3526` total).
- **Known Corpus Limitation:** Three benchmark PDFs are absent from `data/dev/store.pkl` (`2026-05960.pdf`: 603 gold chunks, `fact-sheet-20260319.pdf`: 83, `Guidelines on Management of Problem Loans.pdf`: 21), creating an external ceiling on Group B recall.
- **Note on Original Baseline (`HEAD:457cb0e`):** `HEAD:kb/dev_scores.json` (`90.0% / 69.2%`) was scored on a single query (`C32`) rather than all 100 questions.
