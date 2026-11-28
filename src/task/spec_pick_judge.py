"""
LLM judge: pick whether draft or refined natural-language spec better matches RTL.

Used after refinement (no-RAG or RAG) to optionally keep the draft when the refined
version is not clearly better — without using RR-score (avoids circular optimization).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from ..backend.base import LLMBackend
from ..backend.factory import BackendFactory
from ..llm_tokens import record_llm_tokens
from ..prompts import load_prompt
from .spec_refinement import backend_config_for_refinement

LLM_PICK_MAX_ATTEMPTS = 3

_RTL_MAX = 16000
_DRAFT_MAX = 12000
_REFINED_MAX = 12000


def pick_best_prompt_from_config(config: dict) -> str:
    ref = config.get("spec_refinement")
    if isinstance(ref, dict):
        p = ref.get("pick_best_prompt")
        if isinstance(p, str) and p.strip():
            return p.strip()
    return "spec_draft_vs_refined_judge"


def pick_best_via_llm_from_config(config: dict) -> bool:
    ref = config.get("spec_refinement")
    if isinstance(ref, dict) and ref.get("pick_best_via_llm"):
        return True
    return False


def _sanitize_json_blob(text: str) -> str:
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def _extract_json_object(raw: str) -> str:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        return fence.group(1).strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        return m.group(0)
    return text


def parse_spec_pick_json(raw: str) -> dict[str, Any]:
    text = _sanitize_json_blob(_extract_json_object(raw))
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("top-level JSON must be an object")
    pref = data.get("preferred")
    if not isinstance(pref, str):
        raise ValueError("preferred must be a string")
    p = pref.strip().lower()
    if p not in ("draft", "refined"):
        raise ValueError(f"preferred must be 'draft' or 'refined', got {pref!r}")
    data["preferred"] = p
    if "reason" not in data:
        data["reason"] = ""
    elif not isinstance(data["reason"], str):
        data["reason"] = str(data["reason"])
    return data


class SpecDraftRefinedPickTask:
    """Call an LLM to choose draft vs refined spec for fidelity to RTL."""

    def __init__(
        self,
        backend: LLMBackend,
        prompt_name: str = "spec_draft_vs_refined_judge",
    ) -> None:
        self._backend = backend
        self._template = load_prompt(prompt_name)

    def pick(self, rtl_code: str, draft_spec: str, refined_spec: str) -> dict[str, Any]:
        prompt = self._template.format(
            rtl_code=str(rtl_code).strip()[:_RTL_MAX],
            draft_spec=str(draft_spec).strip()[:_DRAFT_MAX],
            refined_spec=str(refined_spec).strip()[:_REFINED_MAX],
        )
        for attempt in range(1, LLM_PICK_MAX_ATTEMPTS + 1):
            raw, in_tok, out_tok = self._backend.generate(prompt)
            record_llm_tokens(in_tok, out_tok)
            try:
                return parse_spec_pick_json(raw)
            except (ValueError, json.JSONDecodeError, TypeError) as e:
                if attempt < LLM_PICK_MAX_ATTEMPTS:
                    print(
                        f"[spec_pick_judge] invalid output (attempt {attempt}/{LLM_PICK_MAX_ATTEMPTS}): {e!s}; retrying...",
                        flush=True,
                    )
                    time.sleep(0.5)
                else:
                    raise ValueError(
                        f"spec pick judge failed after {LLM_PICK_MAX_ATTEMPTS} attempts: {e}"
                    ) from e

    @classmethod
    def from_config(
        cls,
        config: dict,
        *,
        prompt_name: str | None = None,
    ) -> "SpecDraftRefinedPickTask":
        api_cfg = config.get("api", {})
        refine_cfg = backend_config_for_refinement(config)
        backend = BackendFactory.from_config(refine_cfg, api_cfg)
        stem = (
            prompt_name.strip()
            if isinstance(prompt_name, str) and prompt_name.strip()
            else pick_best_prompt_from_config(config)
        )
        return cls(backend, prompt_name=stem)


def pick_final_spec_after_llm_judge(
    rtl_code: str,
    draft_spec: str,
    refined_spec: str,
    config: dict,
    *,
    enabled: bool,
    prompt_name: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """
    If ``enabled``, run LLM pick; return (chosen_spec, meta dict).
    If disabled, return (refined_spec, None).

    On LLM failure after retries, falls back to **refined** and returns meta with error.
    """
    if not enabled:
        return refined_spec, None
    try:
        task = SpecDraftRefinedPickTask.from_config(config, prompt_name=prompt_name)
        decision = task.pick(rtl_code, draft_spec, refined_spec)
        if decision.get("preferred") == "draft":
            return draft_spec, {"spec_pick_judge": decision, "spec_pick": "draft"}
        return refined_spec, {"spec_pick_judge": decision, "spec_pick": "refined"}
    except Exception as e:
        print(f"[spec_pick_judge] disabled pick due to error ({e!s}); keeping refined.", flush=True)
        return refined_spec, {
            "spec_pick_judge": {"preferred": "refined", "reason": f"fallback: {e!s}"},
            "spec_pick": "refined_fallback_error",
        }
