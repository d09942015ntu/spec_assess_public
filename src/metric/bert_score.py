"""
BERTScore-R (Recall) metric.

Library : bert-score >= 0.3.13
Score   : BERTScore Recall, range roughly [0, 1].
GPU     : auto-detected via torch.cuda; batch_size=16 in compute_batch().
"""

import torch
from bert_score import score as _bert_score

from .base import SpecMetric

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class BERTScoreR(SpecMetric):
    """BERTScore Recall (no baseline rescaling)."""

    def compute(self, golden_spec: str, generated_spec: str, golden_rtl: str = "") -> float:
        _, R, _ = _bert_score(
            [generated_spec],
            [golden_spec],
            lang="en",
            rescale_with_baseline=False,
            device=_DEVICE,
            batch_size=1,
            verbose=False,
        )
        return float(R[0])

    def compute_batch(
        self,
        golden_specs: list[str],
        generated_specs: list[str],
        golden_rtls: list[str] | None = None,
    ) -> list[float]:
        _, R, _ = _bert_score(
            generated_specs,
            golden_specs,
            lang="en",
            rescale_with_baseline=False,
            device=_DEVICE,
            batch_size=16,
            verbose=False,
        )
        return R.cpu().numpy().tolist()
