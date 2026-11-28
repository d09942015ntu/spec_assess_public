"""
FAISS-based spec retrieval from the wilyub/VeriThoughtsTrainSet HuggingFace dataset.
"""

from __future__ import annotations

import os
import time
from typing import Optional, Literal, Any

# LangChain/OpenRouter may return a bad HTTP body; retry then fall back to raw RTL as query.
LLM_REWRITE_MAX_ATTEMPTS = 3

import numpy as np
import faiss
from datasets import load_dataset
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from sentence_transformers import SentenceTransformer

from ..llm_tokens import record_llm_tokens

from .hybrid_ops import (
    RetrievedExample,
    _mmr_select_from_embeddings,
    _mmr_select_multi_query,
    merge_query_pools,
)


def _aimessage_token_usage(msg: object) -> tuple[int, int]:
    """Best-effort prompt/completion tokens from LangChain AIMessage (OpenAI/OpenRouter)."""
    inp, out = 0, 0
    um = getattr(msg, "usage_metadata", None)
    if isinstance(um, dict):
        inp = int(um.get("input_tokens") or um.get("prompt_tokens") or 0)
        out = int(um.get("output_tokens") or um.get("completion_tokens") or 0)
    if inp == 0 and out == 0:
        meta = getattr(msg, "response_metadata", None) or {}
        u = meta.get("token_usage") or meta.get("usage") or {}
        if isinstance(u, dict):
            inp = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
            out = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    if inp == 0 and out == 0:
        ak = getattr(msg, "additional_kwargs", None) or {}
        u = ak.get("usage") if isinstance(ak, dict) else None
        if isinstance(u, dict):
            inp = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
            out = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    return inp, out


def resolve_rag_embed_device(device: str) -> str:
    """
    Pick a concrete device string for SentenceTransformer.

    - ``cuda`` or ``cuda:auto``: choose ``cuda:i`` with the largest **free** VRAM among
      visible CUDA devices (``torch.cuda.device_count()``), so parallel jobs can land
      on different GPUs when one is busy.
    - ``cuda:N`` or ``cpu``: returned unchanged (pinned GPU or CPU).

    Respects ``CUDA_VISIBLE_DEVICES`` (only visible indices are considered).
    """
    raw = (device or "cuda").strip()
    if not raw:
        raw = "cuda"
    low = raw.lower()
    if low == "cpu":
        return "cpu"
    if low.startswith("cuda:") and low != "cuda:auto":
        return raw
    if not (low == "cuda" or low == "cuda:auto" or low.startswith("cuda")):
        return raw

    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        n = torch.cuda.device_count()
        if n <= 0:
            return "cpu"
        if n == 1:
            return "cuda:0"

        best_i = 0
        best_free = -1
        for i in range(n):
            try:
                free, _total = torch.cuda.mem_get_info(i)
            except Exception:
                free = 0
            if free > best_free:
                best_free = free
                best_i = i
        chosen = f"cuda:{best_i}"
        print(
            f"[RAGRetriever] device={chosen} (auto: max free VRAM among {n} GPUs; "
            f"config {raw!r})",
            flush=True,
        )
        return chosen
    except Exception:
        return "cuda:0"


def load_corpus(
    split: str = "train",
    limit: Optional[int] = None,
    dataset_name: str = "wilyub/VeriThoughtsTrainSet",
) -> list[dict]:
    """Load the VeriThoughts dataset as a spec corpus."""
    ds = load_dataset(dataset_name, split=split)
    records = []
    for idx, item in enumerate(ds):
        if limit is not None and idx >= limit:
            break
        records.append({
            "id": idx,
            "spec": item["question"],
            "rtl": item["ground_truth"],
        })
    return records


def _record_to_example(rec: dict, *, score: float = 0.0) -> RetrievedExample:
    """Convert a corpus record into the standard retrieved-example shape."""
    return {
        "spec": str(rec.get("spec", "")),
        "rtl": str(rec.get("rtl", "")),
        "score": float(score),
        "id": int(rec.get("id", -1)),
    }


def _resolve_random_seed(seed: Any) -> int:
    """
    Resolve a deterministic seed for random-example retrieval.

    Precedence:
    1. explicit constructor/config value
    2. ``RAG_RANDOM_SEED`` env var
    3. ``SEED`` env var
    4. hard-coded default ``0``
    """
    candidates = [seed, os.environ.get("RAG_RANDOM_SEED"), os.environ.get("SEED"), 0]
    for value in candidates:
        if value is None or value == "":
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def build_index(
    encoder: SentenceTransformer,
    documents: list[str],
) -> faiss.Index:
    """Build a normalized FAISS inner-product index over *documents*."""
    doc_emb = encoder.encode(documents, show_progress_bar=True)
    doc_emb = np.asarray(doc_emb, dtype="float32")
    faiss.normalize_L2(doc_emb)
    index = faiss.IndexFlatIP(doc_emb.shape[1])
    index.add(doc_emb)
    return index


def build_query_from_rtl(
    rtl_text: str,
    model: str,
    base_url: str = "https://openrouter.ai/api/v1",
    api_key: str | None = None,
    max_chars: int = 4000,
) -> str:
    """Rewrite RTL into a retrieval query via OpenRouter LLM (LangChain)."""
    key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
    rtl_clip = rtl_text[:max_chars]
    llm = ChatOpenAI(
        model=model,
        temperature=0,
        base_url=base_url,
        api_key=key,
    )
    prompt = PromptTemplate(
        input_variables=["rtl"],
        template=(
            "Retrieve the specification that implements the following hardware RTL code.\n\n"
            "RTL code:\n{rtl}\n"
        ),
    )
    chain = prompt | llm
    for attempt in range(1, LLM_REWRITE_MAX_ATTEMPTS + 1):
        try:
            msg = chain.invoke({"rtl": rtl_clip})
            text = (getattr(msg, "content", None) or "").strip()
            inp, out = _aimessage_token_usage(msg)
            record_llm_tokens(inp, out)
            meta = getattr(msg, "response_metadata", None) or {}
            finish = meta.get("finish_reason")
            print(
                f"[LangChain rewrite | {model}]  "
                f"Input tokens: {inp}  |  Output tokens: {out}  |  Finish reason: {finish}"
            )
            return text
        except Exception as e:
            if attempt < LLM_REWRITE_MAX_ATTEMPTS:
                print(
                    f"[LangChain rewrite] attempt {attempt}/{LLM_REWRITE_MAX_ATTEMPTS} failed: {e!s}; retrying...",
                    flush=True,
                )
                time.sleep(0.5)
            else:
                print(
                    f"[LangChain rewrite] all {LLM_REWRITE_MAX_ATTEMPTS} attempts failed ({e!s}); "
                    "falling back to raw RTL snippet as retrieval query.",
                    flush=True,
                )
                return rtl_clip


def retrieve_top_k(
    query: str,
    encoder: SentenceTransformer,
    index: faiss.Index,
    records: list[dict],
    top_k: int = 3,
) -> list[str]:
    """Return the top-*k* spec strings most similar to *query*."""
    q_emb = encoder.encode([query])
    q_emb = np.asarray(q_emb, dtype="float32")
    faiss.normalize_L2(q_emb)
    _, idxs = index.search(q_emb, top_k)
    return [records[i]["spec"] for i in idxs[0]]


def _retrieve_top_n(
    query: str,
    encoder: SentenceTransformer,
    index: faiss.Index,
    records: list[dict],
    top_n: int,
) -> list[RetrievedExample]:
    q_emb = encoder.encode([query])
    q_emb = np.asarray(q_emb, dtype="float32")
    faiss.normalize_L2(q_emb)
    scores, idxs = index.search(q_emb, top_n)
    out: list[RetrievedExample] = []
    for s, i in zip(scores[0].tolist(), idxs[0].tolist()):
        rec = records[int(i)]
        out.append(
            {
                "spec": rec["spec"],
                "rtl": rec["rtl"],
                "score": float(s),
                "id": int(rec.get("id", i)),
            }
        )
    return out


def _mmr_select(
    query: str,
    candidates: list[RetrievedExample],
    encoder: SentenceTransformer,
    k: int,
    lambda_mult: float,
) -> list[RetrievedExample]:
    """
    MMR rerank for diversity: select k items maximizing
      λ * sim(q, d) - (1-λ) * max_{d' in S} sim(d, d').
    Assumes encoder embeddings are L2-normalized (cosine = inner product).
    """
    if k <= 0 or not candidates:
        return []

    texts = [c["spec"] for c in candidates]
    doc_emb = encoder.encode(texts)
    doc_emb = np.asarray(doc_emb, dtype="float32")
    faiss.normalize_L2(doc_emb)

    q_emb = encoder.encode([query])
    q_emb = np.asarray(q_emb, dtype="float32")
    faiss.normalize_L2(q_emb)

    sim_q = (doc_emb @ q_emb[0]).astype("float32")
    return _mmr_select_from_embeddings(candidates, doc_emb, sim_q, k, lambda_mult)


def merge_retrieve_pools(
    queries: list[str],
    encoder: SentenceTransformer,
    index: faiss.Index,
    records: list[dict],
    top_n_per_query: int,
) -> list[RetrievedExample]:
    """For each query string, take top_n_per_query FAISS hits, then dedupe by corpus id."""

    def retrieve_one(q: str) -> list[RetrievedExample]:
        return _retrieve_top_n(q, encoder, index, records, top_n_per_query)

    return merge_query_pools(queries, retrieve_one)


class RAGRetriever:
    """
    Loads the VeriThoughts spec corpus, builds a FAISS index, and retrieves
    the top-k most similar specs for a given RTL code query.
    """

    def __init__(
        self,
        embedder: str = "intfloat/e5-base-v2",
        dataset_split: str = "train",
        dataset_limit: int | None = None,
        dataset_name: str = "wilyub/VeriThoughtsTrainSet",
        use_llm_rewrite: bool = False,
        rewrite_model: str = "deepseek/deepseek-v3.2",
        base_url: str = "https://openrouter.ai/api/v1",
        api_key: str | None = None,
        query_source: Literal["rtl", "generated_spec"] = "rtl",
        top_n_pool: int = 30,
        mmr_lambda: float = 0.5,
        device: str = "cuda",
        retrieval_mode: str = "single",
        random_seed: int | None = None,
        default_example_stem: str | None = "default_refinement_example",
    ) -> None:
        self._retrieval_mode = str(retrieval_mode or "single").strip() or "single"
        self._default_example_stem = (
            str(default_example_stem or "default_refinement_example").strip()
            or "default_refinement_example"
        )
        if self._retrieval_mode == "default_single":
            self._encoder = None
            self._records = []
            self._index = None
            print(
                f"[RAGRetriever] retrieval_mode=default_single "
                f"(fixed example stem={self._default_example_stem!r}; no FAISS index)",
                flush=True,
            )
        else:
            resolved = resolve_rag_embed_device(device)
            self._encoder = SentenceTransformer(embedder, device=resolved)
            self._records = load_corpus(dataset_split, dataset_limit, dataset_name)
            documents = [r["spec"] for r in self._records]
            self._index = build_index(self._encoder, documents)
        self._use_llm_rewrite = use_llm_rewrite
        self._rewrite_model = rewrite_model
        self._base_url = base_url
        self._api_key = api_key
        self._query_source = query_source
        self._top_n_pool = int(top_n_pool) if int(top_n_pool) > 0 else 30
        self._mmr_lambda = float(mmr_lambda)
        self._random_seed = _resolve_random_seed(random_seed)
        self._rng = np.random.default_rng(self._random_seed)
        self._last_retrieval_meta: dict[str, Any] | None = None
        # random_single_fixed: lazily filled on first retrieve(); grows if later calls need more ids
        self._fixed_random_examples: list[RetrievedExample] | None = None

    def primary_retrieval_query(
        self, rtl_code: str, generated_spec: str | None = None
    ) -> str:
        """Primary FAISS query string (RTL clip, LLM rewrite, or draft spec per config)."""
        return self._build_query(rtl_code, generated_spec)

    def last_retrieval_meta(self) -> dict[str, Any] | None:
        """Metadata from the most recent ``retrieve`` call."""
        if self._last_retrieval_meta is None:
            return None
        return dict(self._last_retrieval_meta)

    def run_metadata(self) -> dict[str, Any]:
        """Run-level metadata useful for usage sidecars and experiment manifests."""
        meta: dict[str, Any] = {
            "retrieval_mode": self._retrieval_mode,
            "random_seed": self._random_seed,
        }
        if self._fixed_random_examples:
            ids = [int(e["id"]) for e in self._fixed_random_examples]
            meta["fixed_random_example_ids"] = ids
            meta["fixed_random_example_id"] = ids[0]
        return meta

    def _build_query(self, rtl_code: str, generated_spec: str | None) -> str:
        if self._query_source == "generated_spec":
            q = (generated_spec or "").strip()
            if q:
                return q[:4000]
            return rtl_code[:4000]
        if self._use_llm_rewrite:
            return build_query_from_rtl(
                rtl_code,
                model=self._rewrite_model,
                base_url=self._base_url,
                api_key=self._api_key,
            )
        return rtl_code[:4000]

    def _sample_random_examples(self, k: int) -> list[RetrievedExample]:
        """Sample *k* distinct corpus rows (without replacement)."""
        n = len(self._records)
        if n == 0:
            raise ValueError("RAG corpus is empty; cannot sample a random example.")
        k_req = max(int(k), 1)
        k_eff = min(k_req, n)
        idxs = self._rng.choice(n, size=k_eff, replace=False)
        flat = np.atleast_1d(idxs).astype(int, copy=False).tolist()
        return [_record_to_example(self._records[int(i)], score=0.0) for i in flat]

    def _ensure_fixed_random_pool(self, k_eff: int) -> None:
        """Grow ``_fixed_random_examples`` to at least *k_eff* distinct ids (cap: corpus size)."""
        n = len(self._records)
        if n == 0:
            raise ValueError("RAG corpus is empty; cannot sample a random example.")
        k_eff = min(max(int(k_eff), 1), n)
        if self._fixed_random_examples is None:
            self._fixed_random_examples = self._sample_random_examples(k_eff)
            return
        have_ids: set[int] = {int(e["id"]) for e in self._fixed_random_examples}
        while len(self._fixed_random_examples) < k_eff and len(have_ids) < n:
            remaining = [
                i for i in range(n) if int(self._records[i]["id"]) not in have_ids
            ]
            if not remaining:
                break
            pick = int(self._rng.choice(remaining))
            have_ids.add(int(self._records[pick]["id"]))
            self._fixed_random_examples.append(
                _record_to_example(self._records[pick], score=0.0)
            )

    def _retrieve_default_single(self, requested_top_k: int) -> list[RetrievedExample]:
        from ..prompts import load_default_refinement_example

        k_req = max(int(requested_top_k), 1)
        ex = load_default_refinement_example(self._default_example_stem)
        out = [dict(ex) for _ in range(k_req)]
        for row in out:
            row["score"] = 0.0
        self._last_retrieval_meta = {
            "strategy": "default_single_prompt_file",
            "retrieval_mode": "default_single",
            "default_example_stem": self._default_example_stem,
            "requested_top_k": int(requested_top_k),
            "returned_count": len(out),
            "selected_ids": [int(row["id"]) for row in out],
        }
        return out

    def _retrieve_random_single(self, mode: str, requested_top_k: int) -> list[RetrievedExample]:
        n = len(self._records)
        if n == 0:
            raise ValueError("RAG corpus is empty; cannot sample a random example.")
        k_req = int(requested_top_k)
        k_req = 1 if k_req <= 0 else k_req
        k_eff = min(k_req, n)

        if mode == "random_single_fixed":
            self._ensure_fixed_random_pool(k_eff)
            assert self._fixed_random_examples is not None
            pool = self._fixed_random_examples
            out = [dict(x) for x in pool[:k_eff]]
        else:
            out = [dict(x) for x in self._sample_random_examples(k_eff)]

        for row in out:
            row["score"] = 0.0

        self._last_retrieval_meta = {
            "strategy": "random_k_examples",
            "retrieval_mode": mode,
            "random_seed": self._random_seed,
            "requested_top_k": int(requested_top_k),
            "returned_count": len(out),
            "selected_ids": [int(s["id"]) for s in out],
            "fixed_random_example_ids": (
                [int(e["id"]) for e in self._fixed_random_examples]
                if self._fixed_random_examples is not None
                else None
            ),
            "fixed_random_example_id": (
                int(self._fixed_random_examples[0]["id"])
                if self._fixed_random_examples
                else None
            ),
        }
        return out

    def retrieve(
        self,
        rtl_code: str,
        *,
        generated_spec: str | None = None,
        top_k: int = 3,
        return_with_rtl: bool = False,
        top_n_pool: int | None = None,
        mmr_lambda: float | None = None,
        extra_retrieval_queries: list[str] | None = None,
    ) -> list[Any]:
        """
        Retrieve top-k examples.

        When ``extra_retrieval_queries`` is non-empty, builds a union FAISS pool from
        the primary query (from ``query_source`` / RTL rewrite) plus each extra string,
        dedupes by corpus ``id``, then runs MMR with relevance = max cosine to any query.

        When return_with_rtl=True, returns list of dicts: {spec, rtl, score, id}.
        Otherwise returns list[str] specs (backward compatible).
        """
        mode = self._retrieval_mode
        k = int(top_k)
        k = 3 if k <= 0 else k
        if mode == "default_single":
            selected = self._retrieve_default_single(requested_top_k=k)
            if return_with_rtl:
                return selected
            return [s["spec"] for s in selected]

        if mode in {"random_single_per_task", "random_single_fixed"}:
            selected = self._retrieve_random_single(mode, requested_top_k=k)
            if return_with_rtl:
                return selected
            return [s["spec"] for s in selected]

        if self._encoder is None or self._index is None:
            raise RuntimeError(
                f"FAISS retriever is not initialized for retrieval_mode={mode!r}"
            )

        query = self._build_query(rtl_code, generated_spec)
        pool = int(top_n_pool) if top_n_pool is not None else self._top_n_pool
        pool = max(pool, k)
        lam = float(mmr_lambda) if mmr_lambda is not None else self._mmr_lambda

        extras = [str(x).strip() for x in (extra_retrieval_queries or []) if x and str(x).strip()]
        if not extras:
            candidates = _retrieve_top_n(query, self._encoder, self._index, self._records, pool)
            selected = _mmr_select(query, candidates, self._encoder, k=k, lambda_mult=lam)
        else:
            seen: set[str] = set()
            ordered_queries: list[str] = []
            for q in [query] + extras:
                key = q.strip()
                if not key or key in seen:
                    continue
                seen.add(key)
                ordered_queries.append(q)

            merged = merge_retrieve_pools(
                ordered_queries,
                self._encoder,
                self._index,
                self._records,
                pool,
            )
            if not merged:
                candidates = _retrieve_top_n(
                    query, self._encoder, self._index, self._records, pool
                )
                selected = _mmr_select(query, candidates, self._encoder, k=k, lambda_mult=lam)
            else:
                selected = _mmr_select_multi_query(
                    ordered_queries, merged, self._encoder, k=k, lambda_mult=lam
                )
        self._last_retrieval_meta = {
            "strategy": "faiss_mmr_multi_query" if extras else "faiss_mmr",
            "retrieval_mode": mode,
            "selected_ids": [int(s["id"]) for s in selected],
            "requested_top_k": k,
            "returned_count": len(selected),
            "random_seed": self._random_seed,
        }

        if return_with_rtl:
            return selected
        return [s["spec"] for s in selected]
