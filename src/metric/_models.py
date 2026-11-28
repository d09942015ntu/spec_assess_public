"""
Shared lazy SBERT singleton for the SBCS metric.

Loaded once on first use so importing the metric package stays cheap.

Usage (inside a metric module):
    from ._models import get_sbert
    model = get_sbert()
"""

from __future__ import annotations

_sbert = None

_SBERT_MODEL = "all-mpnet-base-v2"


def get_sbert():
    """Return the shared SentenceTransformer instance (loaded on first call)."""
    global _sbert
    if _sbert is None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _sbert = SentenceTransformer(_SBERT_MODEL, device=device)
    return _sbert
