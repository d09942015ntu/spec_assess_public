"""
MetricFactory – maps metric names to SpecMetric implementations.

Adding a new metric
-------------------
1. Create  src/metric/<your_metric>.py  with a class that inherits from
   SpecMetric and implements compute().
2. Import it here and add an entry to _REGISTRY.

Usage
-----
    from src.metric.factory import MetricFactory

    metric = MetricFactory.from_name("bleu")
    score  = metric.compute(golden_spec, generated_spec)

    # GPT Score (needs config.yaml for the LLM backend):
    metric = MetricFactory.from_name("gpt-score")
    score  = metric.compute(golden_spec, generated_spec)

    # All non-LLM metric names (for --metrics all):
    print(MetricFactory.TEXT_METRICS)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import SpecMetric

# ---------------------------------------------------------------------------
# Registry: name → (module_path, class_name)
# Imports are deferred so that importing MetricFactory itself has no cost —
# heavy ML libraries (torch, bert_score, sentence-transformers) are only loaded when
# a specific metric is actually instantiated.
#
# Module paths are resolved relative to this package at import time so the
# factory works correctly regardless of how the project is installed/run.
# ---------------------------------------------------------------------------
_PKG = __name__.rsplit(".", 1)[0]  # e.g. "src.metric"

_REGISTRY: dict[str, tuple[str, str]] = {
    "bleu":        (f"{_PKG}.bleu",       "BLEUScore"),
    "rouge-l":     (f"{_PKG}.rouge_l",    "ROUGELScore"),
    "bertscore-r": (f"{_PKG}.bert_score", "BERTScoreR"),
    "sbcs":        (f"{_PKG}.sbcs",       "SBCSScore"),
    "gpt-score":     (f"{_PKG}.gpt_score",     "GPTScore"),
    "gpt-rtl-score": (f"{_PKG}.gpt_rtl_score", "GPTRTLScore"),
    # RR Score: LLM oracle (spec2rtl) + simulator — handled separately in eval_spec.py
    "rr-score":      (f"{_PKG}.rr_score",      "RRScore"),
}

# Metrics that do not require an LLM backend (convenient default set).
TEXT_METRICS: list[str] = ["bleu", "rouge-l", "bertscore-r", "sbcs"]

# Metrics that require an LLM + external tools (handled specially by eval_spec.py).
LLM_METRICS: list[str] = ["gpt-score", "gpt-rtl-score", "rr-score"]


class MetricFactory:
    """
    Factory that maps a metric name to its SpecMetric implementation.

    To add a new metric:
        1. Create  src/metric/<your_metric>.py  with a class that inherits
           from SpecMetric and implements compute().
        2. Add an entry to _REGISTRY above.
    """

    @classmethod
    def available(cls) -> list[str]:
        """Return all registered metric names."""
        return list(_REGISTRY.keys())

    @classmethod
    def from_name(cls, name: str, **init_kwargs) -> "SpecMetric":
        """
        Instantiate a metric by name.

        Args:
            name:         Metric name (case-insensitive), e.g. "bleu", "gpt-score".
            **init_kwargs: Forwarded to the metric class constructor.
                          Useful for GPTScore: pass backend=<LLMBackend> or
                          config_path="path/to/config.yaml".

        Returns:
            An instantiated SpecMetric ready to call .compute() on.
        """
        key = name.lower()
        if key not in _REGISTRY:
            available = cls.available()
            raise ValueError(
                f"Unknown metric: {name!r}. "
                f"Available metrics: {available}"
            )
        module_path, class_name = _REGISTRY[key]
        import importlib
        module = importlib.import_module(module_path)
        metric_cls = getattr(module, class_name)
        return metric_cls(**init_kwargs)

    @classmethod
    def register(cls, name: str, module_path: str, class_name: str) -> None:
        """
        Dynamically register a new metric at runtime.

        Args:
            name:        Metric name (will be lowercased).
            module_path: Dotted module path, e.g. "src.metric.my_metric".
            class_name:  Class name inside that module, e.g. "MyMetric".
        """
        _REGISTRY[name.lower()] = (module_path, class_name)
