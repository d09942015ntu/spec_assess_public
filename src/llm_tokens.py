"""
Accumulate input/output token counts from ``LLMBackend.generate`` calls.

Call :func:`reset_llm_token_totals` at the start of a batch CLI run,
:func:`record_llm_tokens` after each ``generate`` (or rely on tasks that record internally),
and :func:`print_llm_token_summary` at the end.
"""

from __future__ import annotations

_input_total = 0
_output_total = 0


def reset_llm_token_totals() -> None:
    global _input_total, _output_total
    _input_total = 0
    _output_total = 0


def record_llm_tokens(input_tokens: int, output_tokens: int) -> None:
    global _input_total, _output_total
    _input_total += int(input_tokens)
    _output_total += int(output_tokens)


def get_llm_token_totals() -> tuple[int, int]:
    return _input_total, _output_total


def print_llm_token_summary(label: str = "") -> None:
    """Print accumulated tokens since the last reset."""
    inp, out = get_llm_token_totals()
    total = inp + out
    prefix = f" ({label})" if label else ""
    print()
    print(f"===== LLM token totals{prefix} =====")
    print(f"  Input tokens:  {inp}")
    print(f"  Output tokens: {out}")
    print(f"  Total tokens:  {total}")
    print("=" * 40)
