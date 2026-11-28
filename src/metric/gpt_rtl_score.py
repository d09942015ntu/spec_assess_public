"""
GPT-RTL Score (SpecAssess paper, Sec. 3.3.2, Fig. 2).

An LLM judge compares a generated specification against a reference along five
hardware-specific aspects and returns one score in [0, 1] per aspect; the final
score is their mean.

Five aspects
------------
1. design intent
2. input/output ports
3. logical functionality
4. state transition and clock-cycle behavior
5. data flow and control flow

Reference
---------
By default (``metric.gpt_rtl_score.reference: golden_spec``) the judge compares
the generated spec with the *golden specification*, exactly as in Fig. 2 of the
paper (prompt ``src/prompts/gpt_rtl_score.txt``).

Setting ``reference: golden_rtl`` instead compares the generated spec with the
golden RTL source (prompt ``src/prompts/gpt_rtl_score_vs_rtl.txt``). This variant
is kept for experimentation; it is not the configuration reported in the paper.

Usage
-----
    from src.metric.gpt_rtl_score import GPTRTLScore

    metric = GPTRTLScore()                    # backend + reference from config.yaml
    score  = metric.compute(golden_spec, generated_spec, golden_rtl)
    score, breakdown = metric.compute_with_breakdown(golden_spec, generated_spec, golden_rtl)
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backend.base import LLMBackend

from ..llm_tokens import record_llm_tokens
from ..prompts import load_prompt
from .base import SpecMetric

_PROMPTS = {
    "golden_spec": "gpt_rtl_score",
    "golden_rtl": "gpt_rtl_score_vs_rtl",
}

_ASPECT_KEYS = [
    "design intent",
    "input/output ports",
    "logical functionality",
    "state transition and clock-cycle behavior",
    "data flow and control flow",
]


class GPTRTLScore(SpecMetric):
    """
    LLM-as-judge metric scoring a generated specification on five RTL aspects.

    Args:
        backend:     An LLMBackend instance. If None, one is created from
                     ``metric.gpt_rtl_score`` in ``config_path`` on first use.
        config_path: Path to config.yaml used when backend/reference are None.
        reference:   ``"golden_spec"`` (paper default) or ``"golden_rtl"``.
                     If None, read from ``metric.gpt_rtl_score.reference``.
    """

    def __init__(
        self,
        backend: "LLMBackend | None" = None,
        config_path: str = "config/config.yaml",
        reference: str | None = None,
    ) -> None:
        self._backend = backend
        self._config_path = config_path
        self._reference = reference
        self._template: str | None = None

    # ------------------------------------------------------------------ #
    # Lazy config
    # ------------------------------------------------------------------ #

    def _metric_cfg(self) -> dict:
        from ..utils import load_config

        config = load_config(self._config_path)
        metric = config.get("metric", {})
        return metric.get("gpt_rtl_score") or metric.get("gpt_score") or {}

    def _get_backend(self) -> "LLMBackend":
        if self._backend is None:
            from ..backend.factory import BackendFactory
            from ..utils import load_config

            api_cfg = load_config(self._config_path).get("api", {})
            self._backend = BackendFactory.from_config(self._metric_cfg(), api_cfg)
        return self._backend

    def _get_reference(self) -> str:
        if self._reference is None:
            try:
                self._reference = self._metric_cfg().get("reference", "golden_spec")
            except FileNotFoundError:
                self._reference = "golden_spec"
        if self._reference not in _PROMPTS:
            raise ValueError(
                f"metric.gpt_rtl_score.reference must be one of {sorted(_PROMPTS)}, "
                f"got {self._reference!r}"
            )
        return self._reference

    def _get_template(self) -> str:
        if self._template is None:
            self._template = load_prompt(_PROMPTS[self._get_reference()])
        return self._template

    # ------------------------------------------------------------------ #
    # Parsing
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_response(raw: str) -> tuple[float, dict[str, float]]:
        """
        Extract the per-aspect JSON from the judge's reply and return
        (mean_score, per_aspect_scores).

        Accepts bare JSON or JSON in a markdown code block. If JSON parsing
        fails, falls back to the first five numbers in [0, 1]; missing aspects
        default to 0.5.
        """
        cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()

        try:
            data = json.loads(cleaned)
            if isinstance(data, dict):
                scores = {}
                for k in _ASPECT_KEYS:
                    matched = _match_key(k, data)
                    scores[k] = float(matched) if matched is not None else 0.5
                avg = sum(scores.values()) / len(scores)
                return round(avg, 4), {k: round(v, 4) for k, v in scores.items()}
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

        floats = [float(m) for m in re.findall(r"[01](?:\.\d+)?", cleaned)]
        floats = floats[:5] + [0.5] * max(0, 5 - len(floats))
        scores = dict(zip(_ASPECT_KEYS, floats))
        avg = sum(scores.values()) / len(scores)
        return round(avg, 4), {k: round(v, 4) for k, v in scores.items()}

    # ------------------------------------------------------------------ #
    # SpecMetric interface
    # ------------------------------------------------------------------ #

    def compute(self, golden_spec: str, generated_spec: str, golden_rtl: str = "") -> float:
        score, _ = self.compute_with_breakdown(golden_spec, generated_spec, golden_rtl)
        return score

    def compute_with_breakdown(
        self,
        golden_spec: str,
        generated_spec: str,
        golden_rtl: str = "",
    ) -> tuple[float, dict[str, float]]:
        """Same as compute() but also returns the per-aspect score dict."""
        reference = self._get_reference()
        golden = golden_spec if reference == "golden_spec" else golden_rtl
        if not golden:
            raise ValueError(
                f"GPTRTLScore (reference={reference}) needs a non-empty {reference}. "
                "Use --dataset, or pass --golden-spec / --golden-rtl."
            )
        prompt = self._get_template().format(
            golden=golden.strip(),
            generated_spec=generated_spec.strip(),
        )
        raw, in_tok, out_tok = self._get_backend().generate(prompt)
        record_llm_tokens(in_tok, out_tok)
        return self._parse_response(raw.strip())


def _match_key(canonical: str, data: dict) -> float | None:
    """Case-insensitive exact, then substring, match of an aspect key in ``data``."""
    canonical_lower = canonical.lower()
    lowered = {str(k).lower(): v for k, v in data.items()}
    if canonical_lower in lowered:
        return lowered[canonical_lower]
    for k, v in lowered.items():
        if canonical_lower in k or k in canonical_lower:
            return v
    return None
