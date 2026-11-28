"""
BLEU (Bilingual Evaluation Understudy) metric.

Library : nltk >= 3.8
Score   : sentence_bleu with Method-1 smoothing, range [0, 1].
"""

import string

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

nltk.download("punkt", quiet=True)

from .base import SpecMetric


def _normalize(text: str) -> str:
    return text.lower().translate(str.maketrans("", "", string.punctuation))


class BLEUScore(SpecMetric):
    """BLEU score with Method-1 smoothing."""

    def compute(self, golden_spec: str, generated_spec: str, golden_rtl: str = "") -> float:
        smooth = SmoothingFunction().method1
        return sentence_bleu(
            [_normalize(golden_spec).split()],
            _normalize(generated_spec).split(),
            smoothing_function=smooth,
        )
