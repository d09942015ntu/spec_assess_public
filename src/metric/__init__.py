"""
src.metric – SPEC evaluation metrics.

Importing this package is lightweight (no ML libraries loaded).
Heavy metric classes are only imported when actually instantiated via
MetricFactory or by importing the individual module directly.

Quick-start
-----------
    from src.metric import MetricFactory

    metric = MetricFactory.from_name("bleu")
    score  = metric.compute(golden_spec, generated_spec)
"""

from .base import SpecMetric, Metric                   # lightweight (abc only)
from .gpt_score import GPTScore, compute_gpt_score     # lightweight (re + abc)
from .gpt_rtl_score import GPTRTLScore                 # lightweight (re + abc)
from .factory import MetricFactory, TEXT_METRICS, LLM_METRICS  # lightweight (importlib)

__all__ = [
    # Base
    "SpecMetric",
    "Metric",
    # LLM-judge metrics (no heavy ML dep at import time)
    "GPTScore",
    "compute_gpt_score",
    "GPTRTLScore",
    # Factory
    "MetricFactory",
    "TEXT_METRICS",
    "LLM_METRICS",
]
