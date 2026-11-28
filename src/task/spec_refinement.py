"""
Stage-3 LLM refinement for the gen_spec RAG pipeline.

Given the RTL code, an initial spec (stage 1), and a list of top-k retrieved
reference specs (stage 2), call an LLM to produce a refined final spec.

Backend config is drawn from ``spec_refinement`` merged over ``rtl2spec`` so
the refiner reuses the generation model by default and can override only
cloud/local fields if needed.
"""

from __future__ import annotations

from typing import Any

from ..backend.base import LLMBackend
from ..backend.factory import BackendFactory
from ..llm_tokens import record_llm_tokens
from ..prompts import load_prompt
from ..utils import load_config
from .rag_decision import RAG_DECISION_DIMENSION_KEYS


def format_judge_context_for_refinement(rag_decision: dict[str, Any] | None) -> str:
    """
    Build text for the refinement prompt ``{judge_block}`` from a judge decision dict.

    When ``rag_decision`` is None (judge not run or not enabled), returns a short note so
    templates can always include ``{judge_block}``.
    """
    if not rag_decision:
        return (
            "No prior automated assessment of the draft was provided for this refinement pass. "
            "Rely on the RTL and the initial specification only."
        )
    lines: list[str] = []
    lines.append(f"overall_score: {rag_decision.get('overall_score')}")
    if "rag_benefit_score" in rag_decision:
        lines.append(f"rag_benefit_score: {rag_decision.get('rag_benefit_score')}")
    lines.append(f"rag_needed: {rag_decision.get('rag_needed')}")
    dims = rag_decision.get("dimension_scores") or {}
    lines.append("dimension_scores:")
    for dk in RAG_DECISION_DIMENSION_KEYS:
        lines.append(f"  - {dk}: {dims.get(dk)}")
    reason = rag_decision.get("reason", "")
    lines.append("reason:")
    lines.append(str(reason).strip())
    return "\n".join(lines)


def backend_config_for_refinement(config: dict) -> dict:
    """
    Merge ``rtl2spec`` (minus generation ``prompt``) with ``spec_refinement``
    so the refiner can reuse the same API/model or override cloud/local fields.
    """
    rtl = dict(config.get("rtl2spec", {}))
    rtl.pop("prompt", None)
    ref = config.get("spec_refinement")
    if isinstance(ref, dict) and ref:
        merged = {**rtl, **ref}
        merged.pop("prompt", None)
        return merged
    return rtl


def refinement_prompt_from_config(config: dict) -> str | None:
    ref = config.get("spec_refinement")
    if isinstance(ref, dict):
        p = ref.get("prompt")
        if isinstance(p, str) and p.strip():
            return p.strip()
    return None


class SpecRefinementTask:
    """Refine an initial spec using RTL + top-k retrieved reference specs."""

    def __init__(
        self,
        backend: LLMBackend,
        prompt_name: str | None = None,
    ) -> None:
        self._backend = backend
        self._explicit_prompt_name = prompt_name is not None
        self._template_default = load_prompt(prompt_name or "spec_refinement")
        self._template_with_judge: str | None = None

    def _get_template(self, *, rag_decision: dict[str, Any] | None) -> str:
        """
        Select the refinement prompt template.

        - If the caller explicitly chose a prompt_name, never auto-switch.
        - Otherwise, when a judge decision is provided, use the judge-aware template.
        """
        if self._explicit_prompt_name:
            return self._template_default
        if not rag_decision:
            return self._template_default
        if self._template_with_judge is None:
            self._template_with_judge = load_prompt("spec_refinement_with_judge")
        return self._template_with_judge

    @staticmethod
    def _format_retrieved_specs(retrieved_specs: list[Any]) -> str:
        """
        Format retrieved references for the refinement prompt.

        Supports both:
        - list[str] (legacy: spec-only)
        - list[dict] (new: {"spec": ..., "rtl": ...} pairs; may include extra keys)
        """
        parts: list[str] = []
        for i, item in enumerate(retrieved_specs, 1):
            if isinstance(item, dict):
                spec = str(item.get("spec", "")).strip()
                rtl = str(item.get("rtl", "")).strip()
                block = [f"Reference Example {i}:"]
                if spec:
                    block.append("[Reference SPEC]")
                    block.append(spec)
                if rtl:
                    block.append("")
                    block.append("[Reference RTL]")
                    block.append(rtl)
                parts.append("\n".join(block).strip())
            else:
                parts.append(f"Reference Example {i}:\n{str(item).strip()}")
        return "\n\n---\n\n".join(p for p in parts if p.strip())

    def refine(
        self,
        rtl_code: str,
        initial_spec: str,
        retrieved_specs: list[Any],
        rag_decision: dict[str, Any] | None = None,
    ) -> str:
        """
        Produce a refined spec from (RTL, initial spec, retrieved references).

        The refinement prompt template must contain the placeholders
        ``{rtl_code}``, ``{initial_spec}``, ``{retrieved_specs}``, and ``{judge_block}``.
        Pass ``rag_decision`` from ``RAGDecisionTask.decide`` on the **draft** spec when
        available so the refiner can use scores and ``reason``.
        """
        context = self._format_retrieved_specs(retrieved_specs)
        judge_block = format_judge_context_for_refinement(rag_decision)
        tpl = self._get_template(rag_decision=rag_decision)
        prompt = tpl.format(
            rtl_code=rtl_code.strip(),
            initial_spec=initial_spec.strip(),
            retrieved_specs=context,
            judge_block=judge_block,
        )
        output, in_tok, out_tok = self._backend.generate(prompt)
        record_llm_tokens(in_tok, out_tok)
        return output.strip()

    @staticmethod
    def from_config(
        config_path: str = "config/config.yaml",
        prompt_name: str | None = None,
    ) -> "SpecRefinementTask":
        config = load_config(config_path)
        api_cfg = config.get("api", {})
        refine_cfg = backend_config_for_refinement(config)
        backend = BackendFactory.from_config(refine_cfg, api_cfg)
        name = (
            prompt_name
            if prompt_name is not None
            else refinement_prompt_from_config(config)
        )
        return SpecRefinementTask(backend, prompt_name=name)
