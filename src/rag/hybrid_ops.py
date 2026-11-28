"""
Multi-query RAG helpers (dedupe, MMR) with no FAISS dependency.

Used by ``retriever.py`` and unit-tested without loading the full retriever stack.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

import numpy as np


class RetrievedExample(TypedDict):
    spec: str
    rtl: str
    score: float
    id: int


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    x = x / norms
    return x.astype("float32", copy=False)


def merge_query_pools(
    queries: list[str],
    retrieve_one: Callable[[str], list[RetrievedExample]],
) -> list[RetrievedExample]:
    """
    For each non-empty query, append ``retrieve_one(query)`` hits, then dedupe by id.
    ``retrieve_one`` typically runs FAISS for a single query string.
    """
    merged: list[RetrievedExample] = []
    for q in queries:
        if not (q and str(q).strip()):
            continue
        merged.extend(retrieve_one(q))
    return _dedupe_candidates_by_id(merged)


def _dedupe_candidates_by_id(candidates: list[RetrievedExample]) -> list[RetrievedExample]:
    """
    One row per corpus ``id``. Same id always refers to the same spec/rtl; keep the
    hit with the higher FAISS score when duplicates appear from multi-query pools.
    """
    best: dict[int, RetrievedExample] = {}
    for c in candidates:
        cid = int(c["id"])
        prev = best.get(cid)
        if prev is None or float(c["score"]) > float(prev["score"]):
            best[cid] = dict(c)
    return list(best.values())


def _mmr_select_from_embeddings(
    candidates: list[RetrievedExample],
    doc_emb: np.ndarray,
    sim_q: np.ndarray,
    k: int,
    lambda_mult: float,
) -> list[RetrievedExample]:
    """
    MMR given precomputed L2-normalized doc embeddings and per-doc relevance sim_q.

    Maximizes λ * sim_q[i] - (1-λ) * max_{j in selected} sim(d_i, d_j).
    """
    if k <= 0 or not candidates:
        return []
    k = min(k, len(candidates))
    lam = float(lambda_mult)
    lam = 0.0 if lam < 0.0 else 1.0 if lam > 1.0 else lam

    doc_emb = np.asarray(doc_emb, dtype="float32")
    sim_q = np.asarray(sim_q, dtype="float32").reshape(-1)
    sim_dd = (doc_emb @ doc_emb.T).astype("float32")

    selected: list[int] = []
    remaining = set(range(len(candidates)))

    first = int(np.argmax(sim_q))
    selected.append(first)
    remaining.remove(first)

    while len(selected) < k and remaining:
        best_i = None
        best_score = None
        for i in remaining:
            redundancy = float(np.max(sim_dd[i, selected])) if selected else 0.0
            score = lam * float(sim_q[i]) - (1.0 - lam) * redundancy
            if best_score is None or score > best_score:
                best_score = score
                best_i = i
        assert best_i is not None
        selected.append(best_i)
        remaining.remove(best_i)

    out: list[RetrievedExample] = []
    for idx in selected:
        row = dict(candidates[idx])
        row["score"] = float(sim_q[idx])
        out.append(row)
    return out


def _mmr_select_multi_query(
    queries: list[str],
    candidates: list[RetrievedExample],
    encoder: Any,
    k: int,
    lambda_mult: float,
) -> list[RetrievedExample]:
    """
    MMR with relevance = max_j cosine(encode(query_j), encode(doc)).

    ``encoder`` must provide ``encode(texts: list[str], ...) -> ndarray`` (e.g. SBERT).
    """
    if k <= 0 or not candidates:
        return []
    texts = [c["spec"] for c in candidates]
    doc_emb = _l2_normalize_rows(np.asarray(encoder.encode(texts), dtype="float32"))

    q_list = [q for q in queries if q and str(q).strip()]
    if not q_list:
        return []
    q_emb = _l2_normalize_rows(np.asarray(encoder.encode(q_list), dtype="float32"))

    sim_q = np.max(doc_emb @ q_emb.T, axis=1).astype("float32")
    return _mmr_select_from_embeddings(candidates, doc_emb, sim_q, k, lambda_mult)
