"""
ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation – Longest Common Subsequence).

Library : rouge == 1.0.1
Score   : F1 of ROUGE-L, range [0, 1].
"""

from rouge import Rouge

from .base import SpecMetric


class ROUGELScore(SpecMetric):
    """ROUGE-L F1 score."""

    def __init__(self) -> None:
        self._rouge = Rouge()

    def compute(self, golden_spec: str, generated_spec: str, golden_rtl: str = "") -> float:
        scores = self._rouge.get_scores(generated_spec, golden_spec)
        return scores[0]["rouge-l"]["f"]
