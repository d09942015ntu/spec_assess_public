"""
Extra FAISS retrieval query strings (no change to primary ``query_source`` string).

Modes (``rag.retrieval_mode``):

- ``hybrid_judge_gaps``: from judge ``dimension_scores`` (needs ``rag_decision``).
- ``hybrid_rtl_heuristic_gaps``: regex / keyword cues on RTL only (no LLM).
- ``hybrid_rtl_llm_gaps``: one short LLM call → JSON ``queries`` (RTL + optional draft spec).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from ..backend.factory import BackendFactory
from ..llm_tokens import record_llm_tokens
from ..prompts import load_prompt
from ..task.rag_decision import RAG_DECISION_DIMENSION_KEYS, backend_config_for_rag_judge

# Short English phrases aligned with judge dimensions (dense retrieval).
DIMENSION_QUERY_FRAGMENTS: dict[str, str] = {
    "design_intent": (
        "hardware module design intent purpose overview functional specification"
    ),
    "input_output_ports": (
        "input output port list signal names bit widths polarity clock reset parameters"
    ),
    "logical_functionality": (
        "combinational logic boolean arithmetic multiplexer decoder truth table functionality"
    ),
    "state_transition_clock_cycle": (
        "finite state machine FSM state encoding transitions clock cycles latency sequential"
    ),
    "data_flow_control_flow": (
        "datapath pipeline control flow handshaking routing signal dependencies mux demux"
    ),
}

_GAP_JSON_ATTEMPTS = 3

# (dimension_scores key, regex on RTL) — first match per key wins; order = priority.
_RTL_HEURISTIC_RULES = [
    (
        "state_transition_clock_cycle",
        re.compile(r"(?i)\b(posedge|negedge|always_ff)\b|@\s*\(\s*(posedge|negedge)"),
    ),
    (
        "state_transition_clock_cycle",
        re.compile(r"(?i)\bcase[zxy]?\b"),
    ),
    (
        "input_output_ports",
        re.compile(r"(?i)\b(input|output|inout)\b"),
    ),
    (
        "logical_functionality",
        re.compile(r"(?i)\b(assign)\b.*\?.*:"),
    ),
    (
        "data_flow_control_flow",
        re.compile(r"(?i)\bgenerate\b|\bfor\s*\(\s*\w+\s*=\s*0\s*;"),
    ),
]


def _sanitize_json_blob(text: str) -> str:
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def parse_gap_queries_json(raw: str) -> list[str]:
    """Parse model output into a list of non-empty query strings."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    else:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            text = m.group(0)
    text = _sanitize_json_blob(text)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("top-level JSON must be an object")
    qs = data.get("queries")
    if not isinstance(qs, list):
        raise ValueError("missing or invalid 'queries' array")
    out: list[str] = []
    for item in qs:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out


def _gap_queries_llm_generate(backend: Any, prompt: str, max_queries: int) -> list[str]:
    """Run LLM + JSON parse with retries; raises if all attempts fail."""
    for attempt in range(1, _GAP_JSON_ATTEMPTS + 1):
        raw, in_tok, out_tok = backend.generate(prompt)
        record_llm_tokens(in_tok, out_tok)
        try:
            qs = parse_gap_queries_json(raw)
            if not qs:
                raise ValueError("empty queries list")
            return qs[: max(0, int(max_queries))]
        except (ValueError, json.JSONDecodeError, TypeError) as e:
            if attempt < _GAP_JSON_ATTEMPTS:
                print(
                    f"[gap_queries] invalid LLM output (attempt {attempt}/{_GAP_JSON_ATTEMPTS}): {e!s}; retrying...",
                    flush=True,
                )
                time.sleep(0.5)
            else:
                raise ValueError(
                    f"gap query LLM failed after {_GAP_JSON_ATTEMPTS} attempts: {e}"
                ) from e
    raise RuntimeError("gap_queries_llm_generate: unreachable")


def build_gap_queries_rtl_heuristic(rtl_code: str, max_queries: int) -> list[str]:
    """
    Derive up to ``max_queries`` extra retrieval phrases from RTL text (no LLM).

    Uses coarse regex cues (clocks, case, ports, ternary assigns, generate loops).
    """
    if max_queries <= 0 or not (rtl_code or "").strip():
        return []
    rtl = rtl_code
    seen_dim: set[str] = set()
    out: list[str] = []
    for dim_key, pat in _RTL_HEURISTIC_RULES:
        if dim_key in seen_dim:
            continue
        if pat.search(rtl):
            seen_dim.add(dim_key)
            frag = DIMENSION_QUERY_FRAGMENTS.get(dim_key)
            if frag and frag not in out:
                out.append(frag)
            if len(out) >= max_queries:
                break
    return out


def build_gap_retrieval_queries_rule_based(
    rag_decision: dict[str, Any] | None,
    *,
    threshold: float,
    max_queries: int,
) -> list[str]:
    """
    Pick up to ``max_queries`` phrases for dimensions with score **strictly below**
    ``threshold`` (weakest dimensions first).
    """
    if not rag_decision or max_queries <= 0:
        return []
    dims = rag_decision.get("dimension_scores") or {}
    if not isinstance(dims, dict):
        return []

    ranked: list[tuple[str, float]] = []
    for key in RAG_DECISION_DIMENSION_KEYS:
        if key not in dims:
            continue
        try:
            ranked.append((key, float(dims[key])))
        except (TypeError, ValueError):
            continue
    ranked.sort(key=lambda kv: kv[1])

    out: list[str] = []
    for key, score in ranked:
        if score >= float(threshold):
            continue
        frag = DIMENSION_QUERY_FRAGMENTS.get(key)
        if frag:
            out.append(frag)
        if len(out) >= max_queries:
            break
    return out


def build_gap_retrieval_queries_llm(
    rtl_code: str,
    generated_spec: str,
    rag_decision: dict[str, Any],
    *,
    backend: Any,
    max_queries: int,
    prompt_name: str = "retrieval_gap_queries",
    rtl_max_chars: int = 12000,
    spec_max_chars: int = 8000,
) -> list[str]:
    """LLM produces JSON ``queries``; retries then raises."""
    dims = rag_decision.get("dimension_scores") or {}
    if not isinstance(dims, dict):
        dims = {}
    tpl = load_prompt(prompt_name)
    prompt = tpl.format(
        rtl_code=rtl_code.strip()[:rtl_max_chars],
        generated_spec=generated_spec.strip()[:spec_max_chars],
        dimension_scores_json=json.dumps(dims, ensure_ascii=False, indent=2),
    )
    return _gap_queries_llm_generate(backend, prompt, max_queries)


def build_gap_retrieval_queries_rtl_llm(
    rtl_code: str,
    generated_spec: str,
    *,
    backend: Any,
    max_queries: int,
    prompt_name: str = "retrieval_rtl_gap_queries",
    rtl_max_chars: int = 12000,
    spec_max_chars: int = 4000,
    include_draft_spec: bool = True,
) -> list[str]:
    """RTL-focused (optional draft spec) gap queries via JSON ``queries``."""
    tpl = load_prompt(prompt_name)
    rtl_clip = rtl_code.strip()[:rtl_max_chars]
    if include_draft_spec and (generated_spec or "").strip():
        draft = generated_spec.strip()[:spec_max_chars]
    else:
        draft = "(not provided — rely on RTL only.)"
    prompt = tpl.format(
        rtl_code=rtl_clip,
        draft_spec_block=draft,
        max_queries=max(1, min(int(max_queries), 3)),
    )
    return _gap_queries_llm_generate(backend, prompt, max_queries)


def resolve_extra_retrieval_queries(
    rtl_code: str,
    generated_spec: str,
    rag_decision: dict[str, Any] | None,
    config: dict,
) -> tuple[list[str], str]:
    """
    Returns ``(extra_queries, source_tag)``.

    Tags include ``none``, ``rules``, ``llm``, ``rules_fallback``, ``rtl_heuristic``,
    ``rtl_llm``, ``rtl_llm_fallback_heuristic``.
    """
    rag = config.get("rag") if isinstance(config.get("rag"), dict) else {}
    mode = str(rag.get("retrieval_mode", "single") or "single").strip()
    max_q = int(rag.get("gap_query_max", 2))
    max_q = max(0, min(max_q, 3))

    if mode in {
        "single",
        "default_single",
        "random_single_per_task",
        "random_single_fixed",
    } or not mode:
        return [], "none"

    if mode == "hybrid_rtl_heuristic_gaps":
        qs = build_gap_queries_rtl_heuristic(rtl_code, max_q)
        return (qs, "rtl_heuristic") if qs else ([], "none")

    if mode == "hybrid_rtl_llm_gaps":
        try:
            api_cfg = config.get("api", {})
            judge_cfg = backend_config_for_rag_judge(config)
            backend = BackendFactory.from_config(judge_cfg, api_cfg)
            p = str(rag.get("rtl_gap_llm_prompt", "retrieval_rtl_gap_queries")).strip()
            include_draft = bool(rag.get("rtl_gap_include_draft_spec", True))
            llm_qs = build_gap_retrieval_queries_rtl_llm(
                rtl_code,
                generated_spec,
                backend=backend,
                max_queries=max_q,
                prompt_name=p or "retrieval_rtl_gap_queries",
                include_draft_spec=include_draft,
            )
            if llm_qs:
                return llm_qs, "rtl_llm"
        except Exception as e:
            print(f"[gap_queries] rtl LLM gap path failed ({e!s}); trying heuristic.", flush=True)
        fb = build_gap_queries_rtl_heuristic(rtl_code, max_q)
        if fb:
            return fb, "rtl_llm_fallback_heuristic"
        return [], "none"

    if mode == "hybrid_judge_gaps":
        if not rag_decision:
            print(
                "[gap_queries] retrieval_mode=hybrid_judge_gaps but rag_decision is missing; "
                "no extra queries.",
                flush=True,
            )
            return [], "none"

        threshold = float(rag.get("gap_query_threshold", 0.6))
        rules = build_gap_retrieval_queries_rule_based(
            rag_decision, threshold=threshold, max_queries=max_q
        )

        if rag.get("gap_query_use_llm"):
            try:
                api_cfg = config.get("api", {})
                judge_cfg = backend_config_for_rag_judge(config)
                backend = BackendFactory.from_config(judge_cfg, api_cfg)
                prompt_name = str(rag.get("gap_query_llm_prompt", "retrieval_gap_queries")).strip()
                llm_qs = build_gap_retrieval_queries_llm(
                    rtl_code,
                    generated_spec,
                    rag_decision,
                    backend=backend,
                    max_queries=max_q,
                    prompt_name=prompt_name or "retrieval_gap_queries",
                )
                if llm_qs:
                    return llm_qs, "llm"
            except Exception as e:
                print(f"[gap_queries] LLM path failed ({e!s}); falling back to rules.", flush=True)
                if rules:
                    return rules, "rules_fallback"
                return [], "none"

        if rules:
            return rules, "rules"
        return [], "none"

    print(f"[gap_queries] unknown retrieval_mode={mode!r}; no extra queries.", flush=True)
    return [], "none"
