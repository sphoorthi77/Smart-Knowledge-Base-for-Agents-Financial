class CollectionNotFoundError(KeyError):
    pass

def clean_doc_name(fn):
    return fn[:-4] if fn.lower().endswith('.pdf') else fn

"""Universal Hybrid RAG query engine (v7).
Pipeline (each step is logged into the structured `trace`):
 1 metadata_filter                         : LLM router reads auto-generated document cards -> scoped doc pool
                                             (+ breadth + aspects); DF-gated, year-excluded lexical safety net
 2 scoped_retrieval_and_coverage_selection : 3-way hybrid RRF (TF-IDF + per-aspect BM25 + BGE-small FAISS cosine)
                                             strictly inside the filtered pool with breadth-adaptive budgets
 3 cross_encoder_rerank                    : local ONNX ms-marco-MiniLM-L-6-v2 reranking with adaptive margin cutoff
                                             (falls back to batched LLM `relevance_filter` when disabled/unavailable)
 4 parent_page_expansion                   : rebuilds coherent page blocks around top reranked child chunks
 5 llm_answer_generation                   : grounded generation with verbatim figures and forced [doc | p.N] citations
 6 agentic_gap_check                       : optional 2-turn follow-up search & re-synthesis on incomplete/broad drafts
 (+ optional answer_self_verification when KB_SELF_VERIFY=1)
"""
import os, re, pickle, time, json, math
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from . import config as C
from .ingest import coll_dir
from .tracing import lf_trace, lf_end
from . import hybrid_rerank as HR

GENERIC_WORDS = {
    "the", "and", "for", "with", "this", "that", "from", "report", "annual",
    "document", "what", "which", "when", "where", "how", "tell", "about",
    "year", "years", "give", "every", "all", "our", "your", "are", "were",
    "will", "would", "could", "should", "does", "did", "have", "has", "had",
    "its", "their", "into", "over", "under", "more", "most", "also", "than",
    "both", "such", "some", "many", "each", "other", "then", "them", "these",
    "those", "been", "being", "having", "between", "through", "during", "before",
    "after", "above", "below", "down", "out", "off", "only", "same", "very",
    "pdf", "page", "pages", "table", "chart", "note", "item", "limited", "ltd",
    "inc", "corp", "company", "board", "governors", "system", "office", "bank",
    "credit", "risk", "risks", "market", "markets", "model", "models", "loss",
    "losses", "capital", "events", "default", "defaults", "allowance", "allowances",
    "accounting", "statement", "statements", "guidance", "guidelines", "standard",
    "standards", "handbook", "memo", "notes", "update", "updates", "rule", "rules",
    "surcharge", "exposure", "exposures", "ratio", "ratios", "framework", "frameworks",
    "proposal", "proposals", "requirement", "requirements", "interest", "rate", "rates",
    "asset", "assets", "liability", "liabilities", "equity", "debt", "loan", "loans",
    "provision", "provisions", "portfolio", "portfolios", "emerging", "technical",
    "approach", "indicator", "indicators", "predicting", "movement", "movements",
    "neural", "network", "networks", "closed", "form", "solution", "stochastic",
    "volatility", "option", "options", "derivative", "derivatives", "pricing",
    "functional", "factor", "libor", "swap", "swaps", "valuation", "adjustment",
    "benchmark", "sheet", "summary", "change", "changes", "management", "problem",
    "integrated", "reserves", "cash", "flow", "flows", "balance", "revenue",
    "receivables", "customer", "customers", "united", "states", "india"
}

def _bm25_scores(texts, query, k1=1.5, b=0.75):
    """Lightweight BM25 lexical scoring inside the already-filtered document pool."""
    qtoks = [t for t in re.findall(r"[a-z0-9]{2,}", query.lower()) if t not in GENERIC_WORDS and len(t) >= 2]
    N = len(texts)
    if N == 0 or not qtoks:
        return np.zeros(N, dtype=np.float32)
    stop = {"the","and","for","with","that","this","from","are","was","were","have","has","had","what","which",
            "how","when","where","does","did","into","its","their","they","them","about","been","will","would",
            "could","should","all","any","but","not","you","your","can","also","more","than","such","who","why"}
    qtoks = [t for t in qtoks if t not in stop]
    if not qtoks:
        return np.zeros(N, dtype=np.float32)
    toks = [re.findall(r"[a-z0-9]{2,}", t.lower()) for t in texts]
    lens = np.array([len(x) for x in toks], dtype=np.float32)
    avgdl = float(lens.mean()) or 1.0
    qset = set(qtoks)
    doc_cnts = []
    df = {qt: 0 for qt in qset}
    for d in toks:
        c = Counter(d)
        doc_cnts.append(c)
        for qt in qset:
            if qt in c:
                df[qt] += 1
    scores = np.zeros(N, dtype=np.float32)
    for i, cnt in enumerate(doc_cnts):
        if lens[i] < 10:
            continue
        denom_base = k1 * (1.0 - b + b * lens[i] / avgdl)
        s = 0.0
        for qt in qtoks:
            tf = cnt.get(qt, 0)
            if tf == 0:
                continue
            idf = math.log(1.0 + (N - df[qt] + 0.5) / (df[qt] + 0.5))
            s += idf * (tf * (k1 + 1.0)) / (tf + denom_base)
        scores[i] = s
    return scores

def _tok(s):
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))

def build_matrices(docs, chunks):
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1, max_df=0.5,
                          stop_words="english", token_pattern=r"(?u)\b[\w][\w\-\.%]*\b", dtype=np.float32)
    X = vec.fit_transform([f"{c.get('section', '')} {c.get('text', '')}" for c in chunks])
    dvec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english", dtype=np.float32)
    D = dvec.fit_transform([card_text(d) for d in docs])
    return {"vec": vec, "X": X, "dvec": dvec, "D": D}

def card_text(d):
    return " ".join([d.get("filename", ""), d.get("title", ""), d.get("entity", ""), d.get("doc_type", ""),
                     d.get("period", ""), d.get("jurisdiction", ""), " ".join(d.get("topics", []) or []),
                     d.get("summary", "")])

ROUTER_SYS = (
    "You are the retrieval planner of a multi-document knowledge base. You choose EVERY document that could "
    "contain relevant evidence to answer a question before text search happens. Respond only with JSON."
)
ROUTER_USER = """DOCUMENT CATALOGUE (id | filename | title | entity | type | period | jurisdiction | topics | summary):
{catalogue}

QUESTION: {q}

Decide:
1. doc_ids: ids of EVERY document that may contain relevant evidence. Rules:
   - Honour every entity, author, organization, time period/year, version, jurisdiction, regulator, or document type named or implied in the question.
   - If the question is about a single specific entity/company/report and does NOT ask to compare across frameworks or regulations, select ONLY that entity's matching document(s) (exclude wrong-entity, wrong-year, or wrong-jurisdiction docs).
   - If the question spans regulations, frameworks, standards, proposals, memos, handbooks, FAQs, or comparisons across sources, include ALL primary documents PLUS companion summaries, memos, change logs, handbooks, FAQs, and underlying standards that cover the same rule/topic — missing a companion source causes severe recall loss.
2. breadth: "narrow" (single fact/figure/definition/formula), "medium" (one topic explained, reconciled, or compared), or "broad" (exhaustive synthesis over many pages/aspects, multi-entity/multi-source comparison, or full review).
3. aspects: 3-8 short search phrases covering EVERY sub-topic, metric, table, footnote, exception, caveat, or worked example the answer must address, using exact source-document terminology.
JSON: {{"doc_ids":[int], "breadth":"narrow|medium|broad", "aspects":[str], "reason":"one line"}}"""

ANSWER_SYS = (
    "You are a rigorous, grounded research analyst answering questions from a document knowledge base. "
    "You must use ONLY the factual statements from the provided evidence excerpts. "
    "Never include outside knowledge, assumptions, conversational commentary, or unsupported claims."
)
ANSWER_USER = """QUESTION:
{q}

EVIDENCE (each excerpt is tagged [document | page]):
{ctx}

INSTRUCTIONS:
1. Grounding & Strict Relevance: State ONLY facts explicitly contained in the excerpts that DIRECTLY answer what the question asks. Never extrapolate, infer unstated numbers, assume, fabricate, or pad with tangential background facts that were not asked for.
2. Zero Conversational Filler: Do NOT include any introductory preamble (e.g. "Based on the provided excerpts", "In summary", or repeating the question). Begin immediately with the direct answer. Do NOT add concluding commentary or opinions.
3. Completeness & Precision: Address every specific component, entity, date, threshold, condition, definition, formula, comparison, exception, and figure asked by the question that the excerpts support. Preserve exact numbers, units, formulas, dates, and labels verbatim as written.
4. Missing Information: If the excerpts do not contain a specific fact or figure requested by the question:
   - State clearly in one concise sentence what is not provided or cannot be determined from the excerpts.
   - Include any explicit reasons, caveats, or limitations stated in the excerpts (e.g. cannot forecast, varies by case, depends on multiple factors, image-only) with citations.
   - If an illustrative example or worked calculation directly on the same topic appears in the excerpts, include its exact figures and dates, clearly labelled as illustrative, along with any stated disclaimer that it does not represent actual outcomes.
   - Do NOT add unrelated facts, meta-commentary about excerpts, or speculative alternatives.
5. Mandatory Page Citations: Every factual sentence or bullet MUST conclude with an exact citation in brackets in the format [document_name p.N] (e.g. [DocumentName p.3] or [DocumentName p.3-4]). Use the exact document name without .pdf and the exact page number from the excerpt header. Never write a factual assertion without its [document p.N] citation.
6. Style:
{style}"""

STYLE = {
    "narrow": (
        "Answer concisely and completely in direct factual sentences. Give every exact fact, formula, or figure with citations. "
        "If the excerpts do not contain the exact requested figure, state clearly that it is not provided, then include "
        "every relevant caveat, limitation, reason it cannot be determined, and any illustrative example (clearly labelled "
        "as illustrative, with its exact figures, dates, and disclaimer)."
    ),
    "medium": (
        "Organize into clear, concise headed sections or bullet points addressing EVERY sub-part of the question. "
        "Be dense, thorough, and factual: extract every relevant figure, unit, ratio, comparison, prior-period value, "
        "date, category, footnote, caveat, and limitation present in the excerpts with citations. "
        "Explicitly list any requested item that is missing from the excerpts."
    ),
    "broad": (
        "Organize into logical headed sections with bullet points covering EVERY aspect of the question. "
        "Be exhaustive across ALL provided excerpts — include every material fact, exact figure, comparison, "
        "condition, exception, risk, mitigant, caveat, and information gap supported by the excerpts. "
        "Do not add conversational fluff or redundant introductory sentences."
    )
}

VERIFY_SYS = (
    "You are a senior editor verifying a drafted answer against source excerpts. "
    "Output ONLY the final verified answer with zero commentary or preamble."
)
VERIFY_USER = """QUESTION:
{q}

EVIDENCE EXCERPTS (each tagged [document | page]):
{ctx}

DRAFT ANSWER:
{draft}

EDIT AND VERIFY STRICTLY:
1. PRECISION (HIGHEST PRIORITY): Ruthlessly DELETE any sentence, bullet, number, or qualifier that is NOT explicitly supported by the excerpts OR is tangential/unrequested background noise. Never invent causal claims, summaries, or conversational preamble. Every kept statement must be directly verifiable in the excerpts AND directly responsive to the question.
2. RECALL: Scan EVERY excerpt above for concrete facts, exact figures, units, thresholds, comparisons, dates, formulas, footnotes, caveats, limitations, disclaimers, or worked examples directly asked by the question that the draft missed. Add them concisely with exact verbatim values and citations.
3. MISSING DATA: If a requested metric is absent from the excerpts, state in one concise sentence what is not provided, cite any stated reason why, and include any directly relevant illustrative example clearly labelled as illustrative with its exact figures and disclaimer.
4. CITATIONS: Every factual sentence or bullet must end with [document_name p.N] matching the excerpt header (without .pdf). Keep output crisp, structured, dense, and purely factual."""

GAP_SYS = (
    "You identify missing evidence gaps between a question and a drafted answer. "
    "Respond only with JSON."
)
GAP_USER = """QUESTION:
{q}

DRAFT ANSWER:
{draft}

List 0 to 3 SHORT search phrases (2-6 words each, using source-document terminology) for specific facts, figures, tables, dates, caveats, or sub-questions that the question asks for AND the draft either missed or said were missing/not provided.
If the draft already answers every part of the question completely, return an empty list.
JSON: {{"missing_queries": [str, ...]}}"""

FILTER_SYS = (
    "You are a precise relevance filter selecting only genuinely useful excerpts for answering a user's question "
    "from a multi-document knowledge base. Respond only with JSON."
)
FILTER_USER = """QUESTION: {q}

EXCERPTS:
{items}

Select ONLY excerpts that directly help answer the question with distinct, substantive information.
INCLUDE excerpts that provide:
- Direct facts, figures, tables, formulas, dates, thresholds, definitions, or rules needed to answer the question
- Comparisons, conditions, exceptions, footnotes, caveats, or limitations qualifying the answer
- Worked/illustrative examples directly on the requested topic (along with their disclaimers)
- Explicit statements explaining that requested information is missing, restricted, image-only, or cannot be determined

EXCLUDE excerpts that:
- Only share generic keywords or mention the entity in passing with no substantive evidence
- Are tables of contents, cover pages, contact lists, signatures, or generic boilerplate
- Come from the wrong entity, period, or scope
- Repeat the exact same fact with no additional detail

When an excerpt genuinely helps answer ANY part of the question (even a caveat, footnote, threshold, or supporting row), KEEP it so recall stays high while excluding irrelevant noise. Keep at most {k}.
JSON: {{"relevant_ids":[int, ...]}}"""

class Engine:
    def __init__(self, llm):
        self.llm = llm
        self.cache = {}
        self.dense_cache = {}

    def load(self, name):
        p = os.path.join(coll_dir(name), "store.pkl")
        if not os.path.exists(p):
            raise CollectionNotFoundError(f"Collection '{name}' not found")
        m = os.path.getmtime(p)
        if name not in self.cache or self.cache[name][0] != m:
            with open(p, "rb") as f:
                self.cache[name] = (m, pickle.load(f))
            self.dense_cache.pop(name, None)
        return self.cache[name][1]

    def load_dense(self, name, n_chunks):
        if not getattr(C, "DENSE", True):
            return None, None
        cdir = coll_dir(name)
        idx_path, _ = HR.dense_paths(cdir)
        if not os.path.exists(idx_path):
            return None, None
        m = os.path.getmtime(idx_path)
        if name not in self.dense_cache or self.dense_cache[name][0] != m:
            idx, mdl = HR.load_dense_index(cdir, expected_n_chunks=n_chunks, model_name=getattr(C, "EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
            self.dense_cache[name] = (m, idx, mdl)
        return self.dense_cache[name][1], self.dense_cache[name][2]

    # -- step 1b: deterministic safety net ------------------------------------------------
    def lexical_docs(self, S, q):
        qv = S["dvec"].transform([q])
        sims = (S["D"] @ qv.T).toarray().ravel()
        qt = _tok(q)
        q_ent = {t for t in qt if t not in GENERIC_WORDS and len(t) >= 3}
        # Compute doc-frequency of non-numeric entity/filename tokens so common suffixes,
        # generic adjectives ("financial", "industries"), and bare years ("2025") never pull unrelated docs.
        doc_ent_tokens = []
        tok_df = Counter()
        for d in S["docs"]:
            ent_str = " ".join([d.get("entity", ""), d.get("filename", "").split("_")[0]])
            et = {t for t in _tok(ent_str) if t not in GENERIC_WORDS and len(t) >= 3 and not t.isdigit()}
            doc_ent_tokens.append((d["doc_id"], et))
            for t in et:
                tok_df[t] += 1
        hits = []
        for did, et in doc_ent_tokens:
            overlap = et & q_ent
            # Keep only uniquely identifying tokens (df==1) or multi-token matches (excluding df>3 generic terms)
            rare = {t for t in overlap if tok_df[t] == 1 and len(t) >= 3}
            multi = {t for t in overlap if tok_df[t] <= 3}
            if rare or len(multi) >= 2:
                matched = rare | multi
                hits.append((did, len(matched), matched))
        hits.sort(key=lambda t: -t[1])
        return sims, hits

    def route(self, S, q, trace, steps):
        cat = "\n".join(
            f"{d['doc_id']} | {d['filename']} | {d.get('title','')[:90]} | {d.get('entity','')[:50]} | "
            f"{d.get('doc_type','')} | {d.get('period','')} | {d.get('jurisdiction','')} | "
            f"topics={','.join((d.get('topics') or [])[:8])} | {d.get('summary','')[:420]}"
            for d in S["docs"]
        )
        sims, hits = self.lexical_docs(S, q)
        plan = {"doc_ids": [], "breadth": "medium", "aspects": []}
        cost = 0; tin = tout = 0
        t0 = time.time()
        try:
            r = self.llm.json(ROUTER_SYS, ROUTER_USER.format(catalogue=cat, q=q), max_tokens=2500,
                              name="doc_router", trace=trace)
            plan.update(r.get("json", {}))
            cost += r.get("cost", 0.0)
            tin += r.get("in", 0)
            tout += r.get("out", 0)
        except Exception as e:
            plan["error"] = str(e)[:200]

        valid = {d["doc_id"] for d in S["docs"]}
        ids = [i for i in plan.get("doc_ids", []) if isinstance(i, int) and i in valid]
        used_fallback = False
        if not ids:
            used_fallback = True
            order = np.argsort(-sims)[:4]
            ids = [int(i) for i in order if sims[i] > 0]
            if not ids and hits:
                ids = [h[0] for h in hits[:2]]
            if not ids:
                qv = S["vec"].transform([q])
                chk_sc = (S["X"] @ qv.T).toarray().ravel()
                if chk_sc.max() > 0:
                    top_chk_doc_ids = [S["chunks"][idx]["doc_id"] for idx in np.argsort(-chk_sc)[:10]]
                    ids = list(dict.fromkeys(top_chk_doc_ids))[:4]
                else:
                    ids = [int(order[0])] if len(order) > 0 else [0]
        else:
            have_entities = {S["docs"][i].get("entity", "").lower() for i in ids}
            have_files = {S["docs"][i]["filename"].lower() for i in ids}
            for did, count, strong_tokens in hits:
                d = S["docs"][did]
                d_ent = d.get("entity", "").lower()
                d_fn = d["filename"].lower()
                already_covered = (d_ent and any(d_ent in he or he in d_ent for he in have_entities if he)) or (d_fn in have_files)
                if not already_covered and count >= 1 and did not in ids:
                    ids.append(did)
                    have_entities.add(d_ent)
                    have_files.add(d_fn)

        breadth = plan.get("breadth") if plan.get("breadth") in C.K_BY_BREADTH else "medium"
        aspects = [a for a in plan.get("aspects", []) if isinstance(a, str)][:8]

        steps.append({
            "step_name": "metadata_filter",
            "description": "LLM planner reads auto-built document cards (entity/period/type/jurisdiction) and mandatorily filters the corpus; lexical safety net restores any entity named in the query",
            "input": {"query": q, "n_docs_in_collection": len(S["docs"])},
            "output": {
                "selected_docs": [S["docs"][i]["filename"] for i in ids],
                "breadth": breadth,
                "aspects": aspects,
                "reason": plan.get("reason", ""),
                "error": plan.get("error", ""),
                "used_lexical_fallback": used_fallback,
                "tokens": [tin, tout],
                "sec": round(time.time() - t0, 2)
            }
        })
        return ids, breadth, aspects, cost

    # -- step 2: scoped hybrid retrieval (TF-IDF + BM25 + Real Dense RRF) -----------------
    def select(self, S, q, ids, breadth, aspects, steps, mult=1, dense_index=None, embed_model=None):
        t0 = time.time()
        mask = np.isin(np.array([c["doc_id"] for c in S["chunks"]]), ids)
        idx = np.where(mask)[0]
        if len(idx) == 0:
            idx = np.arange(min(100, len(S["chunks"])))

        X = S["X"][idx]
        queries = [q] + aspects
        sc_tf = np.zeros(len(idx), dtype=np.float32)
        base = 1.0
        for k, a in enumerate(queries):
            s = (X @ S["vec"].transform([a]).T).toarray().ravel()
            if k == 0:
                base = float(s.max()) or 1.0
            s = np.minimum(s / base, 1.0)
            sc_tf = np.maximum(sc_tf, s * (1.0 if k == 0 else 0.85))

        # BM25 lexical scoring inside the filtered document pool, plus per-aspect guaranteed coverage
        pool_texts = [f"{S['chunks'][ci].get('section', '')} {S['chunks'][ci].get('text', '')}" for ci in idx]
        sc_bm = _bm25_scores(pool_texts, q)
        aspect_top = []
        for a in aspects:
            s_a = _bm25_scores(pool_texts, a)
            if s_a.max() > 0:
                scale = (float(sc_bm.max()) / float(s_a.max())) if sc_bm.max() > 0 else 1.0
                sc_bm = np.maximum(sc_bm, s_a * scale * 0.85)
                aspect_top.extend(list(np.argsort(-s_a)[:3]))

        # Real dense semantic cosine similarity (BAAI/bge-small-en-v1.5 via FAISS) when available
        sc_dense = None
        used_dense = False
        if dense_index is not None:
            try:
                mdl = embed_model or getattr(C, "EMBED_MODEL", "BAAI/bge-small-en-v1.5")
                q_vecs = HR.encode_queries(queries, model_name=mdl)
                sc_dense = HR.dense_scores_in_pool(dense_index, q_vecs, idx)
                used_dense = True
            except Exception:
                sc_dense = None

        r_tf = np.argsort(np.argsort(-sc_tf))
        r_bm = np.argsort(np.argsort(-sc_bm))
        rrf = 1.0 / (25.0 + r_tf) + 1.0 / (25.0 + r_bm)
        if sc_dense is not None and len(sc_dense) == len(idx):
            r_dn = np.argsort(np.argsort(-sc_dense))
            rrf = rrf + 1.25 / (25.0 + r_dn)

        sc = (rrf / (float(rrf.max()) or 1.0)).astype(np.float32)
        if sc_tf.max() == 0 and sc_bm.max() == 0 and (sc_dense is None or sc_dense.max() <= 0):
            sc[:] = 0

        lens = np.array([len(S["chunks"][idx[i]]["text"]) for i in range(len(idx))])
        sc[lens < 40] = 0
        # Gently down-weight ultra-short cover/heading fragments (<100 chars) so they don't beat real tables/notes
        short_mask = (lens >= 40) & (lens < 100)
        sc[short_mask] *= 0.5

        K = int(C.K_BY_BREADTH[breadth] * mult)
        thr = {"narrow": 0.35, "medium": 0.25, "broad": 0.18}[breadth]
        order = np.argsort(-sc)

        by_doc = {}
        for o in order:
            if sc[o] < thr:
                break
            d_id = S["chunks"][idx[o]]["doc_id"]
            if d_id not in by_doc:
                by_doc[d_id] = []
            by_doc[d_id].append(o)

        mass = {i: sum(sc[o] for o in by_doc.get(i, [])[:K]) for i in ids}
        tot = sum(mass.values()) or 1.0
        floor = max(2, K // (3 * max(1, len(ids))))
        quota = {i: max(floor, int(round(K * mass[i] / tot))) for i in ids}

        chosen = []
        for i in ids:
            chosen += by_doc.get(i, [])[:quota.get(i, floor)]
        for d_id, o_list in by_doc.items():
            if d_id not in ids:
                chosen += o_list[:floor]
        # Ensure top BM25 hits for each aspect are retained inside the candidate pool
        for ao in aspect_top:
            if lens[ao] >= 40 and ao not in chosen:
                chosen.append(int(ao))
        chosen = list(dict.fromkeys(chosen))
        chosen = sorted(chosen, key=lambda o: -sc[o])[:int(K * 1.25)]
        if not chosen:
            pos = [o for o in order if sc[o] > 0]
            if pos:
                chosen = pos[:min(8, len(pos))]
            else:
                qt = set(_tok(q)) - GENERIC_WORDS
                scores = []
                for o in range(len(idx)):
                    t_ov = len(set(_tok(S["chunks"][idx[o]]["text"])) & qt)
                    if t_ov > 0:
                        scores.append((o, t_ov))
                scores.sort(key=lambda x: -x[1])
                chosen = [x[0] for x in scores[:min(8, len(scores))]] or list(order[:min(4, len(order))])

        ctx_len = 0
        final = []
        for o in chosen:
            c = S["chunks"][idx[o]]
            ctx_len += len(c["text"]) + 40
            if ctx_len > C.MAX_CONTEXT_CHARS:
                break
            final.append((idx[o], float(sc[o])))

        # Keep `final` in DESCENDING RELEVANCE SCORE order so relevance_filter ALWAYS judges the
        # highest-scoring chunks across ALL documents and deep pages (never just p.1-30 front matter!).
        # Chronological (doc_id, page) sorting happens AFTER relevance filtering.
        final.sort(key=lambda t: (-t[1], S["chunks"][t[0]]["doc_id"], S["chunks"][t[0]]["page"]))
        steps.append({
            "step_name": "scoped_retrieval_and_coverage_selection",
            "description": "Hybrid TF-IDF + BM25 + BGE-small Dense RRF scoring restricted to the filtered pool, per aspect; breadth-adaptive K, per-document quota with floor",
            "input": {"pool_chunks": int(len(idx)), "K": K, "threshold": thr, "used_dense": used_dense, "queries": queries},
            "output": {
                "selected_chunks": len(final),
                "per_doc": {S["docs"][i]["filename"]: sum(1 for f, _ in final if S["chunks"][f]["doc_id"] == i) for i in ids},
                "sec": round(time.time() - t0, 3)
            }
        })
        return final

    # -- step 3a: local cross-encoder reranker (zero API cost, zero 429/503) --------------
    def rerank_local(self, S, q, final, k, steps, breadth="narrow"):
        t0 = time.time()
        cap = {"narrow": 80, "medium": 140, "broad": 210}.get(breadth, 140)
        cands = final[:min(len(final), cap)]
        texts = [f"{S['chunks'][i].get('section', '')} {S['chunks'][i]['text']}" for i, _ in cands]
        logits = HR.rerank_scores(q, texts, model_name=getattr(C, "RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"))
        order = np.argsort(-logits)
        top_logit = float(logits[order[0]]) if len(order) else -10.0
        # Adaptive margin cutoff: preserves recall on broad/multi-doc queries while pruning off-topic noise
        margin = {"narrow": 6.5, "medium": 7.5, "broad": 8.5}.get(breadth, 7.5)
        abs_floor = {"narrow": -3.5, "medium": -4.5, "broad": -5.5}.get(breadth, -4.5)
        cutoff = max(top_logit - margin, abs_floor)
        min_keep = min({"narrow": 10, "medium": 20, "broad": 40}.get(breadth, 10), len(order))
        selected = []
        for pos in order:
            sc_l = float(logits[pos])
            if len(selected) >= k:
                break
            if len(selected) < min_keep or sc_l >= cutoff:
                selected.append((cands[pos][0], sc_l))
        # Preserve descending reranker score order for parent-page budget allocation
        steps.append({
            "step_name": "cross_encoder_rerank",
            "description": "Local ONNX cross-encoder reranks hybrid candidates with adaptive margin cutoff (zero API calls)",
            "input": {"candidates": len(cands), "model": getattr(C, "RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")},
            "output": {
                "kept": len(selected),
                "top_logit": round(top_logit, 3),
                "cutoff": round(cutoff, 3),
                "sec": round(time.time() - t0, 3)
            }
        })
        return selected

    # -- step 3: batched LLM relevance filter over high-recall hybrid pool -----------------
    def filter_relevant(self, S, q, final, k, trace, steps, breadth="narrow"):
        t0 = time.time()
        if len(final) <= 3:
            out = final[:k]
            steps.append({
                "step_name": "relevance_filter",
                "description": "Too few candidates to judge; kept as-is",
                "input": {"candidates": len(final)},
                "output": {"kept": len(out), "batches": 0, "tokens": [0, 0], "error": "", "sec": round(time.time() - t0, 3)}
            })
            return out, 0.0

        cost = 0.0
        tin = tout = 0
        errs = []
        # High-recall candidate cap per breadth; batched cleanly so NO chunk is truncated or dropped silently.
        cap = {"narrow": 48, "medium": 135, "broad": 225}.get(breadth, 135)
        batch_size = 75
        candidates_to_judge = final[:min(len(final), cap)]
        prev_chars = 340 if len(candidates_to_judge) <= 60 else 280
        kept_all = []
        n_batches = 0

        for b_start in range(0, len(candidates_to_judge), batch_size):
            n_batches += 1
            batch = candidates_to_judge[b_start:b_start + batch_size]
            b_k = min(len(batch), max(8, k - len(kept_all)))
            items = "\n".join(
                f"[{n}] ({clean_doc_name(S['chunks'][i]['doc'])} p.{S['chunks'][i]['page']}) {S['chunks'][i]['text'][:prev_chars]}"
                for n, (i, _) in enumerate(batch)
            )
            b_keep = None
            try:
                r = self.llm.json(
                    FILTER_SYS,
                    FILTER_USER.format(q=q, items=items, k=b_k),
                    max_tokens=3000 if len(batch) > 40 else 1800,
                    name=f"relevance_filter_b{n_batches}",
                    trace=trace,
                )
                r_json = r.get("json", {})
                ids = (r_json.get("relevant_ids") or r_json.get("selected_ids") or r_json.get("ids") or [])
                valid_ids = [n for n in ids if isinstance(n, int) and 0 <= n < len(batch)]
                if valid_ids:
                    b_keep = [batch[n] for n in dict.fromkeys(valid_ids)][:b_k]
                cost += r.get("cost", 0.0)
                tin += r.get("in", 0)
                tout += r.get("out", 0)
            except Exception as e:
                errs.append(f"b{n_batches}:{str(e)[:80]}")

            # Retry once with compact previews if this batch returned empty or errored
            if not b_keep:
                try:
                    compact_items = "\n".join(
                        f"[{n}] ({clean_doc_name(S['chunks'][i]['doc'])} p.{S['chunks'][i]['page']}) {S['chunks'][i]['text'][:200]}"
                        for n, (i, _) in enumerate(batch)
                    )
                    r2 = self.llm.json(
                        FILTER_SYS,
                        FILTER_USER.format(q=q, items=compact_items, k=b_k),
                        max_tokens=2400 if len(batch) > 40 else 1400,
                        name=f"relevance_filter_b{n_batches}_retry",
                        trace=trace,
                    )
                    r2_json = r2.get("json", {})
                    ids2 = (r2_json.get("relevant_ids") or r2_json.get("selected_ids") or r2_json.get("ids") or [])
                    valid2 = [n for n in ids2 if isinstance(n, int) and 0 <= n < len(batch)]
                    if valid2:
                        b_keep = [batch[n] for n in dict.fromkeys(valid2)][:b_k]
                    cost += r2.get("cost", 0.0)
                    tin += r2.get("in", 0)
                    tout += r2.get("out", 0)
                except Exception as e2:
                    errs.append(f"b{n_batches}r:{str(e2)[:80]}")

            if b_keep:
                kept_all.extend(b_keep)
            elif n_batches == 1 and not kept_all:
                # Tight fallback only if batch 1 completely failed and we have zero verified hits
                fb_cap = 12 if breadth == "broad" else 6
                kept_all.extend(batch[:min(fb_cap, b_k)])
            if len(kept_all) >= k:
                break

        out = kept_all[:k] if kept_all else final[:min(10 if breadth == "broad" else 6, k, len(final))]
        out.sort(key=lambda t: (S["chunks"][t[0]]["doc_id"], S["chunks"][t[0]]["page"], t[0]))
        steps.append({
            "step_name": "relevance_filter",
            "description": "Batched LLM relevance filter over high-recall hybrid pool keeps only genuinely useful excerpts (high CtxP + high CtxR)",
            "input": {"candidates": len(candidates_to_judge), "batches": n_batches, "batch_size": batch_size},
            "output": {"kept": len(out), "tokens": [tin, tout], "error": " | ".join(errs)[:200], "sec": round(time.time() - t0, 2)}
        })
        return out, cost

    # -- full v7 query pipeline ---------------------------------------------------------
    def query(self, collection, q):
        t_all = time.time()
        S = self.load(collection)
        data_dir = getattr(C, "DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
        # Strictly honor the requested collection unless KB_AUTO_SWITCH_COLLECTION=1 is explicitly enabled.
        if os.getenv("KB_AUTO_SWITCH_COLLECTION", "0") == "1" and os.path.exists(data_dir):
            curr_sims, curr_hits = self.lexical_docs(S, q)
            curr_score = (float(curr_sims.max()) if len(curr_sims) > 0 else 0) + len(curr_hits) * 2
            if curr_score == 0:
                best_coll = None
                best_score = 0
                for d in os.listdir(data_dir):
                    if d != collection:
                        p = os.path.join(data_dir, d, "store.pkl")
                        if os.path.isfile(p):
                            try:
                                S_cand = self.load(d)
                                c_sims, c_hits = self.lexical_docs(S_cand, q)
                                c_score = (float(c_sims.max()) if len(c_sims) > 0 else 0) + len(c_hits) * 2
                                if c_score > best_score:
                                    best_score = c_score
                                    best_coll = (d, S_cand)
                            except Exception:
                                pass
                if best_coll and best_score > 0.05:
                    collection = best_coll[0]
                    S = best_coll[1]
        steps = []
        trace = lf_trace("kb_query", {"collection": collection, "query": q})
        ids, breadth, aspects, cost = self.route(S, q, trace, steps)

        dense_index, embed_model = self.load_dense(collection, len(S["chunks"]))
        use_rr = getattr(C, "USE_RERANKER", True)
        # Retrieve a generous hybrid pool (TF-IDF + BM25 + BGE-small RRF) for cross-encoder reranking (0 extra API cost)
        mult = {"narrow": 4.0, "medium": 3.0, "broad": 2.2}.get(breadth, 2.6) if use_rr else (2 if breadth in ("narrow", "medium") else 1.4)
        target_k = C.K_BY_BREADTH[breadth]
        final = self.select(S, q, ids, breadth, aspects, steps, mult=mult, dense_index=dense_index, embed_model=embed_model)

        # Step 3: Local cross-encoder reranking (preferred) with LLM relevance filter fallback
        if use_rr:
            try:
                final = self.rerank_local(S, q, final, target_k, steps, breadth=breadth)
            except Exception:
                final, fcost = self.filter_relevant(S, q, final, target_k, trace, steps, breadth=breadth)
                cost += fcost
        else:
            final, fcost = self.filter_relevant(S, q, final, target_k, trace, steps, breadth=breadth)
            cost += fcost

        # Step 4: Optional parent-page context expansion (keeps split tables/footnotes intact)
        if getattr(C, "PARENT_EXPAND", True) and final:
            p_blocks = HR.expand_parent_pages(
                S["chunks"], [i for i, _ in final], max_total_chars=getattr(C, "MAX_CONTEXT_CHARS", 200000), max_page_chars=3200
            )
            ctx = "\n\n".join(
                f"[{clean_doc_name(doc)} | p.{pg}] {ptext}"
                for _, pg, doc, ptext in p_blocks
            )
            steps.append({
                "step_name": "parent_page_expansion",
                "description": "Expands top reranked child chunks to coherent parent pages so split tables, footnotes, and disclaimers stay intact",
                "input": {"child_chunks": len(final)},
                "output": {"parent_pages": len(p_blocks), "context_chars": len(ctx)}
            })
        else:
            ordered_final = sorted(final, key=lambda t: (S["chunks"][t[0]]["doc_id"], S["chunks"][t[0]]["page"], t[0]))
            ctx = "\n\n".join(
                f"[{clean_doc_name(S['chunks'][i]['doc'])} | p.{S['chunks'][i]['page']}] {S['chunks'][i]['text']}"
                for i, _ in ordered_final
            )
        # Keep returned chunk list in chronological doc/page order for readability
        final = sorted(final, key=lambda t: (S["chunks"][t[0]]["doc_id"], S["chunks"][t[0]]["page"], t[0]))

        max_tok = {"narrow": 6000, "medium": 8000, "broad": 12000}[breadth]
        r = self.llm.call(
            ANSWER_SYS,
            ANSWER_USER.format(q=q, ctx=ctx, style=STYLE[breadth]),
            max_tokens=max_tok,
            name="llm_answer_generation",
            trace=trace
        )
        cost += r.get("cost", 0.0)
        final_answer = r.get("text", "")

        steps.append({
            "step_name": "llm_answer_generation",
            "description": "Grounded draft generation over the selected evidence with forced doc/page citations",
            "input": {"evidence_chunks": len(final), "context_chars": len(ctx)},
            "output": {
                "answer_chars": len(final_answer),
                "tokens": [r.get("in", 0), r.get("out", 0)],
                "cost_usd": round(r.get("cost", 0.0), 6)
            }
        })

        # Step 4b: 2-turn agentic gap-check (triggers on medium/broad or when draft flags missing info)
        draft_says_missing = bool(re.search(
            r"\b(do not contain|does not contain|not provided|not disclosed|not specified|not available|cannot be determined|cannot be forecasted|missing)\b",
            final_answer.lower()
        ))
        if getattr(C, "AGENTIC_GAP", True) and (breadth in ("medium", "broad") or draft_says_missing) and final_answer.strip():
            t_gap = time.time()
            gap_queries = []
            added_chunks = 0
            gap_err = ""
            gap_cost = 0.0
            try:
                gr = self.llm.json(
                    GAP_SYS,
                    GAP_USER.format(q=q, draft=final_answer[:3500]),
                    max_tokens=400,
                    name="agentic_gap_planner",
                    trace=trace
                )
                gap_cost += gr.get("cost", 0.0)
                gap_queries = [x.strip() for x in (gr.get("json", {}).get("missing_queries") or []) if isinstance(x, str) and x.strip()][:3]
                if gap_queries:
                    # Run targeted local hybrid search + local cross-encoder rerank (zero extra API cost!)
                    have_ids = {i for i, _ in final}
                    extra_steps = []
                    gap_pool = self.select(S, " ".join(gap_queries), ids, breadth, gap_queries, extra_steps, mult=2.0,
                                           dense_index=dense_index, embed_model=embed_model)
                    novel = [(i, sc) for i, sc in gap_pool if i not in have_ids]
                    if novel:
                        if use_rr:
                            try:
                                add_cap = 20 if breadth == "broad" else 12
                                novel_reranked = self.rerank_local(S, f"{q} {' '.join(gap_queries)}", novel, add_cap, extra_steps, breadth=breadth)
                            except Exception:
                                novel_reranked = novel[:10]
                        else:
                            novel_reranked = novel[:10]
                        # Keep only chunks with meaningful positive/marginal relevance
                        new_hits = [(i, sc) for i, sc in novel_reranked if sc >= -3.0][:15 if breadth == "broad" else 10]
                        if new_hits:
                            added_chunks = len(new_hits)
                            merged = final + new_hits
                            if getattr(C, "PARENT_EXPAND", True):
                                p_blocks = HR.expand_parent_pages(
                                    S["chunks"], [i for i, _ in merged], max_total_chars=getattr(C, "MAX_CONTEXT_CHARS", 200000)
                                )
                                ctx2 = "\n\n".join(
                                    f"[{clean_doc_name(doc)} | p.{pg}] {ptext}"
                                    for _, pg, doc, ptext in p_blocks
                                )
                            else:
                                merged_ord = sorted(merged, key=lambda t: (S["chunks"][t[0]]["doc_id"], S["chunks"][t[0]]["page"], t[0]))
                                ctx2 = "\n\n".join(
                                    f"[{clean_doc_name(S['chunks'][i]['doc'])} | p.{S['chunks'][i]['page']}] {S['chunks'][i]['text']}"
                                    for i, _ in merged_ord
                                )
                            r2 = self.llm.call(
                                ANSWER_SYS,
                                ANSWER_USER.format(q=q, ctx=ctx2, style=STYLE[breadth]),
                                max_tokens=max_tok,
                                name="llm_answer_generation_gap_filled",
                                trace=trace
                            )
                            gap_cost += r2.get("cost", 0.0)
                            if (r2.get("text") or "").strip():
                                final_answer = r2["text"]
                                final = sorted(merged, key=lambda t: (S["chunks"][t[0]]["doc_id"], S["chunks"][t[0]]["page"], t[0]))
                                ctx = ctx2
            except Exception as e:
                gap_err = str(e)[:200]
            cost += gap_cost
            steps.append({
                "step_name": "agentic_gap_check",
                "description": "Detects missing sub-questions in draft, fires targeted local hybrid+rerank follow-up search, and re-synthesizes when new evidence is found",
                "input": {"draft_flagged_missing": draft_says_missing, "missing_queries": gap_queries},
                "output": {"added_chunks": added_chunks, "cost_usd": round(gap_cost, 6), "error": gap_err, "sec": round(time.time() - t_gap, 2)}
            })

        # Step 5: Optional self-verification pass (prune unsupported claims, fill missed facts/caveats)
        if getattr(C, "SELF_VERIFY", False) and final_answer.strip():
            t_v = time.time()
            v_err = ""
            v_in = v_out = 0
            v_cost = 0.0
            try:
                vr = self.llm.call(
                    VERIFY_SYS,
                    VERIFY_USER.format(q=q, ctx=ctx, draft=final_answer),
                    max_tokens=max_tok,
                    name="answer_self_verification",
                    trace=trace
                )
                v_txt = (vr.get("text") or "").strip()
                v_in, v_out, v_cost = vr.get("in", 0), vr.get("out", 0), vr.get("cost", 0.0)
                if len(v_txt) >= 40:
                    final_answer = v_txt
                cost += v_cost
            except Exception as e:
                v_err = str(e)[:200]
            steps.append({
                "step_name": "answer_self_verification",
                "description": "Second-pass audit verifying every claim against excerpts and adding omitted figures, caveats, or illustrative examples",
                "input": {"draft_chars": len(r.get("text", "")), "evidence_chunks": len(final)},
                "output": {
                    "verified_chars": len(final_answer),
                    "tokens": [v_in, v_out],
                    "cost_usd": round(v_cost, 6),
                    "error": v_err,
                    "sec": round(time.time() - t_v, 2)
                }
            })

        chunks = [{
            "doc": S["chunks"][i]["doc"],
            "document": S["chunks"][i]["doc"],
            "page": S["chunks"][i]["page"],
            "page_numbers": [S["chunks"][i]["page"]],
            "section": S["chunks"][i].get("section", ""),
            "score": round(s, 4),
            "text": S["chunks"][i]["text"]
        } for i, s in final]

        out = {
            "answer": final_answer,
            "chunks": chunks,
            "collection_name": collection,
            "trace": steps,
            "usage": {"cost_usd": round(cost, 6), "latency_s": round(time.time() - t_all, 2)}
        }
        lf_end(trace, final_answer, out["usage"])
        return out
