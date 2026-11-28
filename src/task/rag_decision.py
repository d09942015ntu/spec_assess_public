"""
LLM judge: given RTL + generated SPEC, decide whether RAG-based refinement is needed.

Uses backend config from ``metric.rag_decision``; if absent, falls back to ``rtl2spec``.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

# Total attempts per judge call (initial + retries after bad/invalid output).
LLM_JUDGE_MAX_ATTEMPTS = 3

# Keys under dimension_scores (same aspects as gpt_rtl_score.txt).
RAG_DECISION_DIMENSION_KEYS = (
    "design_intent",
    "input_output_ports",
    "logical_functionality",
    "state_transition_clock_cycle",
    "data_flow_control_flow",
)

from ..backend.base import LLMBackend
from ..backend.factory import BackendFactory
from ..prompts import load_prompt
from ..utils import load_config


def backend_config_for_rag_judge(config: dict) -> dict:
    """
    Merge ``rtl2spec`` (minus generation ``prompt``) with ``metric.rag_decision``
    so the judge can reuse the same API/model or override only cloud/local fields.
    """
    rtl = dict(config.get("rtl2spec", {}))
    rtl.pop("prompt", None)
    rd = config.get("metric", {}).get("rag_decision")
    if isinstance(rd, dict) and rd:
        merged = {**rtl, **rd}
        merged.pop("prompt", None)
        return merged
    return rtl


def rag_decision_prompt_from_config(config: dict) -> str | None:
    rd = config.get("metric", {}).get("rag_decision")
    if isinstance(rd, dict):
        p = rd.get("prompt")
        if isinstance(p, str) and p.strip():
            return p.strip()
    return None


class RAGDecisionTask:
    """
    Call an LLM to score the generated spec and set ``rag_benefit_score`` / ``rag_needed``.

    Returns a dict with keys: overall_score, dimension_scores (five aspects), optional
    rag_benefit_score (0–1), rag_needed, reason.
    """

    def __init__(
        self,
        backend: LLMBackend,
        prompt_name: str | None = None,
    ) -> None:
        self._backend = backend
        name = prompt_name or "rag_decision"
        self._template = load_prompt(name)

    def decide(self, rtl_code: str, generated_spec: str) -> dict[str, Any]:
        prompt = self._template.format(
            rtl_code=rtl_code.strip(),
            generated_spec=generated_spec.strip(),
        )
        for attempt in range(1, LLM_JUDGE_MAX_ATTEMPTS + 1):
            raw, _, _ = self._backend.generate(prompt)
            try:
                return parse_rag_decision_json(raw)
            except (ValueError, json.JSONDecodeError, TypeError) as e:
                if attempt < LLM_JUDGE_MAX_ATTEMPTS:
                    print(
                        f"[rag_decision] invalid output (attempt {attempt}/{LLM_JUDGE_MAX_ATTEMPTS}): {e!s}; retrying...",
                        flush=True,
                    )
                    time.sleep(0.5)
                else:
                    raise ValueError(
                        f"RAG judge failed after {LLM_JUDGE_MAX_ATTEMPTS} attempts: {e}"
                    ) from e

    @staticmethod
    def from_config(
        config_path: str = "config/config.yaml",
        prompt_name: str | None = None,
    ) -> "RAGDecisionTask":
        config = load_config(config_path)
        api_cfg = config.get("api", {})
        judge_cfg = backend_config_for_rag_judge(config)
        backend = BackendFactory.from_config(judge_cfg, api_cfg)
        name = prompt_name if prompt_name is not None else rag_decision_prompt_from_config(config)
        return RAGDecisionTask(backend, prompt_name=name)


def _sanitize_judge_json_blob(text: str) -> str:
    """Fix placeholders / minor issues that break json.loads."""
    text = re.sub(r"<0\.0[–\-~]1\.0>", "0.5", text)
    text = re.sub(r"<0\.0\s*-\s*1\.0>", "0.5", text)
    text = re.sub(r"(\brag_needed\b\s*:\s*)true\s*\|\s*false", r"\1false", text, flags=re.I)
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def parse_rag_decision_json(raw: str) -> dict[str, Any]:
    """Parse model output into a decision dict; raises on invalid JSON shape."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    else:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            text = m.group(0)

    text = _sanitize_judge_json_blob(text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"RAG judge returned invalid JSON ({e}). First 400 chars:\n{text[:400]!r}"
        ) from e
    _validate_decision(data)
    _normalize_rag_decision(data)
    return data


def rag_needed_as_bool(decision: dict[str, Any]) -> bool:
    """Normalize ``rag_needed`` from a parsed judge dict to ``bool``."""
    v = decision.get("rag_needed")
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def rag_benefit_threshold_from_config(config: dict | None) -> float:
    """Threshold on ``rag_benefit_score`` for adaptive RAG (default 0.5). Lower → RAG more often."""
    if config is None:
        return 0.5
    rd = config.get("metric", {}).get("rag_decision")
    if isinstance(rd, dict):
        t = rd.get("rag_benefit_threshold")
        if isinstance(t, (int, float)):
            return float(t)
    return 0.5


def adaptive_rag_should_run(
    decision: dict[str, Any],
    *,
    config: dict | None = None,
    threshold: float | None = None,
) -> bool:
    """
    Whether to run retrieve+refine for ``--rag-only-if-judge``.

    If ``rag_benefit_score`` (0.0–1.0) is present, returns True when
    ``score > threshold`` (threshold from ``metric.rag_decision.rag_benefit_threshold``
    in config, or the ``threshold`` argument, default 0.5).

    Otherwise falls back to boolean ``rag_needed`` (legacy).
    """
    t = threshold if threshold is not None else rag_benefit_threshold_from_config(config)
    v = decision.get("rag_benefit_score")
    if isinstance(v, (int, float)):
        return float(v) > t
    return rag_needed_as_bool(decision)


def _validate_decision(data: dict[str, Any]) -> None:
    for k in ("overall_score", "dimension_scores", "reason"):
        if k not in data:
            raise ValueError(f"Missing key in RAG decision JSON: {k!r}")
    if "rag_needed" not in data and "rag_benefit_score" not in data:
        raise ValueError("RAG decision JSON must include rag_needed and/or rag_benefit_score")
    dims = data["dimension_scores"]
    if not isinstance(dims, dict):
        raise ValueError("dimension_scores must be an object")
    for dk in RAG_DECISION_DIMENSION_KEYS:
        if dk not in dims:
            raise ValueError(f"Missing dimension_scores.{dk!r}")
    if "rag_benefit_score" in data:
        rb = data["rag_benefit_score"]
        if not isinstance(rb, (int, float)):
            raise ValueError("rag_benefit_score must be a number")
        if not (0.0 <= float(rb) <= 1.0):
            raise ValueError("rag_benefit_score must be between 0.0 and 1.0")


def _normalize_rag_decision(data: dict[str, Any]) -> dict[str, Any]:
    """Clamp score and set ``rag_needed`` when only ``rag_benefit_score`` was returned."""
    if "rag_benefit_score" in data:
        s = max(0.0, min(1.0, float(data["rag_benefit_score"])))
        data["rag_benefit_score"] = s
    if "rag_needed" not in data and "rag_benefit_score" in data:
        data["rag_needed"] = data["rag_benefit_score"] > 0.5
    return data


def decide_rag_need(
    rtl_code: str,
    generated_spec: str,
    config_path: str = "config/config.yaml",
    prompt_name: str | None = None,
) -> dict[str, Any]:
    """
    Convenience API: load config, run judge, return decision dict.

    Args:
        rtl_code: Golden / reference RTL source.
        generated_spec: Model-generated natural language specification.
        config_path: Path to config.yaml.
        prompt_name: Prompt stem under src/prompts/; default from config or ``rag_decision``.

    Returns:
        Dict with overall_score, dimension_scores, rag_benefit_score (optional), rag_needed, reason.
    """
    task = RAGDecisionTask.from_config(config_path, prompt_name=prompt_name)
    return task.decide(rtl_code, generated_spec)
