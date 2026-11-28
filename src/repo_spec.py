"""Compose per-module repo specs into a single design-level specification."""

from __future__ import annotations

from typing import Any


def final_module_spec(module_entry: dict[str, Any]) -> str:
    """Return the best available spec text for one generated module entry."""
    return str(module_entry.get("refined_spec") or module_entry.get("generated_spec") or "").strip()


def build_submodule_specs(
    module_order: list[str],
    top_module: str,
    module_results_by_name: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    """Collect submodule specs in bottom-up order (excluding the top module)."""
    specs: list[dict[str, str]] = []
    for module_name in module_order:
        if module_name == top_module:
            continue
        entry = module_results_by_name.get(module_name)
        if not entry:
            continue
        spec = final_module_spec(entry)
        if spec:
            specs.append({"module_name": module_name, "spec": spec})
    return specs


def compose_design_spec(
    top_module: str,
    module_order: list[str],
    module_results_by_name: dict[str, dict[str, Any]],
) -> str:
    """
    Build a hierarchical design spec: submodule sections (bottom-up) + top module.

    Used for RR-score / Spec2RTL so the model sees leaf and intermediate behavior,
    not only the top-level module summary.
    """
    submodule_specs = build_submodule_specs(module_order, top_module, module_results_by_name)
    top_spec = final_module_spec(module_results_by_name.get(top_module, {}))

    lines = [
        f"[Design Specification: {top_module}]",
        "",
        "Combined bottom-up module specifications for this design "
        "(submodules first, then the top module).",
    ]

    if submodule_specs:
        lines.extend(["", "## Submodule Specifications", ""])
        for item in submodule_specs:
            lines.append(f"### {item['module_name']}")
            lines.append(item["spec"])
            lines.append("")

    lines.extend(["", f"## Top Module Specification ({top_module})", "", top_spec or "(empty)"])
    return "\n".join(lines).strip()
