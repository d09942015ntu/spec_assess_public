"""Extract and inject [SPEC_*] / [RTL_*] (and legacy [start]/[end]) prompt markers."""

from __future__ import annotations

import re

_SPEC_MARKER_PAIRS: tuple[tuple[str, str], ...] = (
    ("[SPEC_START]", "[SPEC_END]"),
    ("[start]", "[end]"),
)

_RTL_MARKER_PAIRS: tuple[tuple[str, str], ...] = (
    ("[RTL_START]", "[RTL_END]"),
    ("[start]", "[end]"),
)


def _extract_between(text: str, start: str, end: str) -> str | None:
    pattern = re.escape(start) + r"(.*?)" + re.escape(end)
    match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    body = match.group(1).strip()
    return body or None


def _extract_first(text: str, pairs: tuple[tuple[str, str], ...]) -> str | None:
    for start, end in pairs:
        extracted = _extract_between(text, start, end)
        if extracted is not None:
            return extracted
    return None


def template_has_rtl_markers(template: str) -> bool:
    return "[RTL_START]" in template and "[RTL_END]" in template


def inject_rtl_into_template(template: str, rtl_code: str) -> str:
    """Replace the body between [RTL_START] and [RTL_END] with ``rtl_code``."""
    if not template_has_rtl_markers(template):
        return template
    replacement = f"[RTL_START]\n{rtl_code.strip()}\n[RTL_END]"
    return re.sub(
        r"\[RTL_START\].*?\[RTL_END\]",
        replacement,
        template,
        count=1,
        flags=re.DOTALL,
    )


def append_rtl_to_prompt(prompt: str, rtl_code: str) -> str:
    """
    Attach RTL to a prompt.

    If the template already defines [RTL_START]/[RTL_END], inject into those markers;
    otherwise append a legacy ``[Verilog RTL]`` block (for 1_minimal / 2_spec_aware).
    """
    if template_has_rtl_markers(prompt):
        return inject_rtl_into_template(prompt, rtl_code)
    return prompt.rstrip() + "\n\n[Verilog RTL]\n" + rtl_code.strip()


def extract_spec_from_response(text: str) -> str:
    """Return text inside spec markers when present; otherwise the trimmed response."""
    extracted = _extract_first(text, _SPEC_MARKER_PAIRS)
    if extracted is not None:
        return extracted
    return text.strip()


def spec_has_markers(spec: str) -> bool:
    upper = spec.upper()
    return "[SPEC_START]" in upper and "[SPEC_END]" in upper


def wrap_spec_for_prompt(spec: str) -> str:
    """Wrap plain spec text with [SPEC_START]/[SPEC_END] for spec2rtl prompts."""
    body = spec.strip()
    if not body:
        return body
    if spec_has_markers(body):
        return body
    return f"[SPEC_START]\n{body}\n[SPEC_END]"


def extract_rtl_from_response(text: str) -> str | None:
    """Return RTL between [RTL_START]/[RTL_END] (or legacy [start]/[end]) when present."""
    return _extract_first(text, _RTL_MARKER_PAIRS)
