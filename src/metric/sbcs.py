"""
SBCS – Sentence-BERT Cosine Similarity.

Model  : all-mpnet-base-v2 (sentence-transformers), shared via _models.py
Score  : cosine similarity, range [0, 1] (after clamping negatives to 0).
GPU    : model placed on CUDA if available; batch_size=16 in compute_batch().
"""

from sentence_transformers import util

from ._models import get_sbert
from .base import SpecMetric


class SBCSScore(SpecMetric):
    """Sentence-BERT cosine similarity.  Uses the shared SBERT singleton."""

    def compute(self, golden_spec: str, generated_spec: str, golden_rtl: str = "") -> float:
        model    = get_sbert()
        emb_gen  = model.encode(generated_spec, convert_to_tensor=True)
        emb_gold = model.encode(golden_spec,    convert_to_tensor=True)
        score    = float(util.cos_sim(emb_gen.unsqueeze(0), emb_gold.unsqueeze(0))[0][0])
        return max(0.0, min(1.0, score))

    def compute_batch(
        self,
        golden_specs: list[str],
        generated_specs: list[str],
        golden_rtls: list[str] | None = None,
    ) -> list[float]:
        model    = get_sbert()
        emb_gen  = model.encode(generated_specs, convert_to_tensor=True, batch_size=16, show_progress_bar=False)
        emb_gold = model.encode(golden_specs,    convert_to_tensor=True, batch_size=16, show_progress_bar=False)
        scores   = util.cos_sim(emb_gen, emb_gold).diagonal()
        return [max(0.0, min(1.0, float(s))) for s in scores]
