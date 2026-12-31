"""Universal dense embeddings (FAISS + BGE-small ONNX), local cross-encoder reranking,
and post-retrieval parent-page context expansion.

100% domain-agnostic, zero API calls, zero rate limits:
- Works identically on any PDF collection uploaded via /index or pre-indexed on disk.
- Gracefully degrades if fastembed is unavailable.
"""
import os, json, threading
import numpy as np
import faiss

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_LOCK = threading.Lock()
_EMBEDDER = None
_EMBED_NAME = None
_RERANKER = None
_RERANK_NAME = None

def get_embedder(model_name="BAAI/bge-small-en-v1.5"):
    global _EMBEDDER, _EMBED_NAME
    with _LOCK:
        if _EMBEDDER is None or _EMBED_NAME != model_name:
            from fastembed import TextEmbedding
            _EMBEDDER = TextEmbedding(model_name=model_name)
            _EMBED_NAME = model_name
        return _EMBEDDER

def get_reranker(model_name="Xenova/ms-marco-MiniLM-L-6-v2"):
    global _RERANKER, _RERANK_NAME
    with _LOCK:
        if _RERANKER is None or _RERANK_NAME != model_name:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            _RERANKER = TextCrossEncoder(model_name=model_name)
            _RERANK_NAME = model_name
        return _RERANKER

def _chunk_embed_text(c):
    sec = (c.get("section") or "").strip()
    txt = (c.get("text") or "").strip()
    return f"{sec}\n{txt}"[:1500] if sec else txt[:1500]

def dense_paths(collection_dir):
    return (
        os.path.join(collection_dir, "dense.faiss"),
        os.path.join(collection_dir, "dense_meta.json"),
    )

def build_dense_index(chunks, collection_dir, model_name="BAAI/bge-small-en-v1.5", batch_size=128, progress=print):
    """Encodes all chunks with a real semantic embedding model and writes normalized FAISS IndexFlatIP."""
    idx_path, meta_path = dense_paths(collection_dir)
    if not chunks:
        return None
    em = get_embedder(model_name)
    texts = [_chunk_embed_text(c) for c in chunks]
    vecs = []
    n = len(texts)
    for start in range(0, n, batch_size):
        batch = texts[start:start + batch_size]
        emb = np.asarray(list(em.embed(batch, batch_size=min(batch_size, 64))), dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs.append(emb / norms)
        if progress and ((start // batch_size) % 20 == 0 or start + batch_size >= n):
            progress(f"dense embed: {min(start + batch_size, n)}/{n} chunks")
    mat = np.vstack(vecs).astype(np.float32)
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)
    faiss.write_index(index, idx_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"model": model_name, "dim": int(mat.shape[1]), "n_chunks": int(mat.shape[0])}, f, indent=2)
    return index

def load_dense_index(collection_dir, expected_n_chunks=None, model_name="BAAI/bge-small-en-v1.5"):
    idx_path, meta_path = dense_paths(collection_dir)
    if not (os.path.exists(idx_path) and os.path.exists(meta_path)):
        return None, None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if expected_n_chunks is not None and meta.get("n_chunks") != expected_n_chunks:
            return None, None
        index = faiss.read_index(idx_path)
        return index, meta.get("model", model_name)
    except Exception:
        return None, None

def encode_queries(queries, model_name="BAAI/bge-small-en-v1.5"):
    em = get_embedder(model_name)
    emb = np.asarray(list(em.embed(queries)), dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return emb / norms

def dense_scores_in_pool(index, q_vecs, pool_idx):
    """Exact cosine similarity between one or more normalized query vectors and the filtered chunk pool."""
    if index is None or len(pool_idx) == 0:
        return np.zeros(len(pool_idx), dtype=np.float32)
    # Reconstruct only vectors in the filtered pool (exact & ultra-fast on IndexFlatIP)
    pool_vecs = np.vstack([index.reconstruct(int(i)) for i in pool_idx]).astype(np.float32)
    sims = q_vecs @ pool_vecs.T  # (n_q, n_pool)
    return sims.max(axis=0).astype(np.float32)

def rerank_scores(query, texts, model_name="Xenova/ms-marco-MiniLM-L-6-v2"):
    """Local cross-encoder reranking. Returns numpy float32 array of relevance logits."""
    if not texts:
        return np.zeros(0, dtype=np.float32)
    rr = get_reranker(model_name)
    clipped = [t[:1400] for t in texts]
    return np.asarray(list(rr.rerank(query, clipped)), dtype=np.float32)

def expand_parent_pages(chunks, selected_indices, max_total_chars=85000, max_page_chars=4500):
    """Post-reranking parent-page expansion:
    Groups winning child chunks by (doc_id, page) and builds coherent full-page context blocks
    so split tables, footnotes, disclaimers, and worked examples stay intact for the answer LLM.
    Preserves the relevance order when deciding which pages fit inside max_total_chars.
    """
    # Build doc_id,page -> ordered chunk indices map
    page_chunks = {}
    for ci, c in enumerate(chunks):
        key = (c["doc_id"], c["page"])
        page_chunks.setdefault(key, []).append(ci)

    # Deduplicate pages in descending relevance order (selected_indices should be ordered best-first)
    seen_pages = []
    seen_set = set()
    for ci in selected_indices:
        key = (chunks[ci]["doc_id"], chunks[ci]["page"])
        if key not in seen_set:
            seen_set.add(key)
            seen_pages.append(key)

    # Keep highest-relevance pages that fit inside max_total_chars
    blocks = []
    total = 0
    for key in seen_pages:
        cis = page_chunks[key]
        page_text = "\n\n".join(chunks[ci]["text"] for ci in cis)
        if len(page_text) > max_page_chars:
            # Keep matched chunks first + immediate surrounding context up to max_page_chars
            sel_set = set(selected_indices)
            hit_pos = [pos for pos, ci in enumerate(cis) if ci in sel_set]
            keep_pos = set()
            for hp in hit_pos:
                for d in (-1, 0, 1):
                    if 0 <= hp + d < len(cis):
                        keep_pos.add(hp + d)
            page_text = "\n\n".join(chunks[cis[p]]["text"] for p in sorted(keep_pos))[:max_page_chars]
        cost_len = len(page_text) + 50
        if blocks and total + cost_len > max_total_chars:
            break
        blocks.append((key[0], key[1], chunks[cis[0]]["doc"], page_text))
        total += cost_len

    # Sort selected page blocks chronologically for natural reading order
    blocks.sort(key=lambda b: (b[0], b[1]))
    return blocks
