from abc import ABC, abstractmethod


class SpecMetric(ABC):
    """
    Abstract base class for SPEC evaluation metrics.

    Every subclass compares a generated Verilog specification against
    a golden (reference) specification and returns a scalar score in [0, 1].

    Interface
    ---------
    compute(golden_spec, generated_spec, golden_rtl="") -> float

    Args:
        golden_spec:    Ground-truth specification text.
        generated_spec: Model-generated specification text.
        golden_rtl:     Ground-truth RTL code.  Only used by cross-modal
                        metrics such as GPT-RTL Score (reference=golden_rtl); others ignore it.

    Returns:
        Score in [0.0, 1.0].

    Adding a new metric
    -------------------
    1. Create  src/metric/<your_metric>.py  with a class that inherits
       from SpecMetric and implements compute().
    2. Import it in MetricFactory and add it to _registry.
    """

    @abstractmethod
    def compute(self, golden_spec: str, generated_spec: str, golden_rtl: str = "") -> float:
        """Compute the metric for a single pair. Returns score in [0, 1]."""

    def compute_batch(
        self,
        golden_specs: list[str],
        generated_specs: list[str],
        golden_rtls: list[str] | None = None,
    ) -> list[float]:
        """
        Compute the metric for a list of pairs.

        Default implementation loops over compute().
        GPU-heavy subclasses (BERTScore, SBCS) override
        this to encode all inputs in a single GPU batch for efficiency.

        Args:
            golden_specs:    Ground-truth specification texts.
            generated_specs: Model-generated specification texts.
            golden_rtls:     Golden RTL strings (only RTL-aware metrics use this).
                             Defaults to empty strings if None.

        Returns:
            List of scores in [0, 1], same length as inputs.
        """
        if golden_rtls is None:
            golden_rtls = [""] * len(golden_specs)
        return [
            self.compute(g, d, r)
            for g, d, r in zip(golden_specs, generated_specs, golden_rtls)
        ]


# Backward-compatible alias (gpt_score.py imports Metric)
Metric = SpecMetric
