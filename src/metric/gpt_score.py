"""
GPT Score (SpecAssess paper, Sec. 3.3.2).

An LLM judge rates how similar the generated and golden specifications are in
describing the design's functionality, as a single score in [0, 1]. The prompt
(src/prompts/gpt_score.txt) is adopted unchanged from Liu et al. (DeepRTL).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backend.base import LLMBackend

from ..llm_tokens import record_llm_tokens
from ..prompts import load_prompt
from .base import SpecMetric

_GPT_SCORE_PROMPT = load_prompt("gpt_score")


class GPTScore(SpecMetric):
    """
    LLM-as-judge metric.

    Args:
        backend:     An LLMBackend instance.  If None, one is created
                     automatically from config_path on the first compute() call.
        config_path: Path to config.yaml used when backend is None.
    """

    def __init__(
        self,
        backend: LLMBackend | None = None,
        config_path: str = "config/config.yaml",
    ) -> None:
        self._backend     = backend
        self._config_path = config_path

    def _get_backend(self) -> LLMBackend:
        if self._backend is None:
            from ..backend.factory import BackendFactory
            from ..utils import load_config
            config     = load_config(self._config_path)
            metric_cfg = config.get("metric", {}).get("gpt_score", {})
            api_cfg    = config.get("api", {})
            self._backend = BackendFactory.from_config(metric_cfg, api_cfg)
        return self._backend

    def compute(self, golden_spec: str, generated_spec: str, golden_rtl: str = "") -> float:
        prompt = _GPT_SCORE_PROMPT.format(
            golden=golden_spec.strip(),
            generated=generated_spec.strip(),
        )
        backend = self._get_backend()
        raw, in_tok, out_tok = backend.generate(prompt)
        record_llm_tokens(in_tok, out_tok)
        return self._parse_score(raw.strip())

    @staticmethod
    def _parse_score(raw: str) -> float:
        match = re.search(r"[01](?:\.\d+)?", raw)
        if match:
            return min(1.0, max(0.0, float(match.group())))
        raise ValueError(f"Could not parse score from model output: {raw!r}")


# --------------------------------------------------------------------------- #
# Convenience function (preserves original flat API)
# --------------------------------------------------------------------------- #
def compute_gpt_score(
    golden_spec: str,
    generated_spec: str,
    model: str | None = None,
    config_path: str = "config/config.yaml",
) -> float:
    """
    Compute GPT Score between a golden and a generated Verilog specification.

    Args:
        golden_spec:    Ground-truth specification text.
        generated_spec: Model-generated specification text.
        model:          OpenRouter model ID (overrides config if provided).
        config_path:    Path to config.yaml.

    Returns:
        Score in [0.0, 1.0].
    """
    from ..backend.factory import BackendFactory
    from ..utils import load_config

    config     = load_config(config_path)
    metric_cfg = config.get("metric", {}).get("gpt_score", {})
    api_cfg    = config.get("api", {})

    if model:
        cloud_cfg  = {**metric_cfg.get("cloud", {}), "model": model}
        metric_cfg = {**metric_cfg, "cloud": cloud_cfg}

    backend = BackendFactory.from_config(metric_cfg, api_cfg)
    return GPTScore(backend).compute(golden_spec, generated_spec)
