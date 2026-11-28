#!/usr/bin/env python3
"""Export RealBench system architecture manifests, tables, and Mermaid graphs."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.realbench import RealBenchDataset
from src.repo_rtl import build_repo_manifest


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_") or "node"


def _join_list(values: list[str]) -> str:
    return ";".join(values)


def _join_markdown_list(values: list[str]) -> str:
    return "<br>".join(values) if values else "-"


def _module_role(module: dict) -> str:
    parts: list[str] = []
    if module.get("is_top_module"):
        parts.append("top")
    if module.get("is_leaf"):
        parts.append("leaf")
    if not parts:
        parts.append("internal")
    return "+".join(parts)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, modules: list[dict]) -> None:
    fields = [
        "module_name",
        "source_file",
        "role",
        "dag_depth",
        "reachable_top_modules",
        "parent_modules",
        "child_modules",
        "external_modules",
        "descendant_modules",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for module in modules:
            writer.writerow(
                {
                    "module_name": module["module_name"],
                    "source_file": module["source_file"],
                    "role": _module_role(module),
                    "dag_depth": module["dag_depth"],
                    "reachable_top_modules": _join_list(module.get("reachable_top_modules", [])),
                    "parent_modules": _join_list(module.get("parent_modules", [])),
                    "child_modules": _join_list(module.get("child_modules", [])),
                    "external_modules": _join_list(module.get("external_modules", [])),
                    "descendant_modules": _join_list(module.get("descendant_modules", [])),
                }
            )


def _write_markdown(path: Path, system_name: str, manifest: dict) -> None:
    modules = manifest["modules"]
    lines = [
        f"# {system_name} Architecture Table",
        "",
        f"- Requested top modules: {len(manifest.get('requested_top_modules', []))}",
        f"- Active top modules: {len(manifest.get('top_modules', []))}",
        f"- Skipped top modules: {len(manifest.get('skipped_top_modules', []))}",
        f"- Parsed modules: {len(modules)}",
        "",
        "| Module | Source | Role | Depth | Reachable Tops | Parents | Internal Children | External Children |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    for module in modules:
        lines.append(
            "| {module} | `{source}` | {role} | {depth} | {tops} | {parents} | {children} | {external} |".format(
                module=module["module_name"],
                source=module["source_file"],
                role=_module_role(module),
                depth=module["dag_depth"],
                tops=_join_markdown_list(module.get("reachable_top_modules", [])),
                parents=_join_markdown_list(module.get("parent_modules", [])),
                children=_join_markdown_list(module.get("child_modules", [])),
                external=_join_markdown_list(module.get("external_modules", [])),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _module_node_id(module_name: str) -> str:
    return f"mod_{_slugify(module_name)}"


def _external_node_id(module_name: str) -> str:
    return f"ext_{_slugify(module_name)}"


def _write_mermaid(path: Path, system_name: str, manifest: dict) -> None:
    modules = manifest["modules"]
    module_names = {module["module_name"] for module in modules}
    external_names = sorted(
        {
            child
            for module in modules
            for child in module.get("external_modules", [])
            if child not in module_names
        }
    )

    lines = [
        "---",
        f"title: RealBench {system_name} architecture",
        "---",
        "flowchart TD",
    ]

    for module in modules:
        node_id = _module_node_id(module["module_name"])
        label_parts = [module["module_name"]]
        if module.get("is_top_module"):
            label_parts.append("top")
        if module.get("is_leaf"):
            label_parts.append("leaf")
        label = "\\n".join(label_parts)
        lines.append(f'    {node_id}["{label}"]')

    for external_name in external_names:
        node_id = _external_node_id(external_name)
        lines.append(f'    {node_id}(["{external_name}\\nexternal"])')

    for module in modules:
        src_id = _module_node_id(module["module_name"])
        for child in sorted(module.get("child_modules", [])):
            lines.append(f"    {src_id} --> {_module_node_id(child)}")
        for child in sorted(module.get("external_modules", [])):
            target_id = (
                _module_node_id(child) if child in module_names else _external_node_id(child)
            )
            lines.append(f"    {src_id} -.-> {target_id}")

    top_ids = [_module_node_id(m["module_name"]) for m in modules if m.get("is_top_module")]
    leaf_ids = [_module_node_id(m["module_name"]) for m in modules if m.get("is_leaf")]
    external_ids = [_external_node_id(name) for name in external_names]
    if top_ids:
        lines.append(f"    class {','.join(top_ids)} top;")
    if leaf_ids:
        lines.append(f"    class {','.join(leaf_ids)} leaf;")
    if external_ids:
        lines.append(f"    class {','.join(external_ids)} external;")
    lines.extend(
        [
            "    classDef top fill:#e3f2fd,stroke:#1e88e5,stroke-width:2px;",
            "    classDef leaf fill:#e8f5e9,stroke:#43a047;",
            "    classDef external fill:#fff3e0,stroke:#fb8c00,stroke-dasharray: 5 5;",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_overview_mermaid(path: Path, manifests: dict[str, dict]) -> None:
    lines = [
        "---",
        "title: RealBench System Architecture Overview",
        "---",
        "flowchart LR",
        "    classDef top fill:#e3f2fd,stroke:#1e88e5,stroke-width:2px;",
        "    classDef leaf fill:#e8f5e9,stroke:#43a047;",
        "    classDef system fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px;",
        "    classDef skipped fill:#ffebee,stroke:#e53935,stroke-dasharray: 5 5;",
    ]

    system_node_ids: list[str] = []
    skipped_node_ids: list[str] = []
    top_node_ids: list[str] = []
    leaf_node_ids: list[str] = []

    for system_name, manifest in manifests.items():
        system_slug = _slugify(system_name)
        system_id = f"sys_{system_slug}"
        system_node_ids.append(system_id)
        requested = len(manifest.get("requested_top_modules", []))
        active = len(manifest.get("top_modules", []))
        skipped = len(manifest.get("skipped_top_modules", []))
        lines.append(
            f'    {system_id}["{system_name}\\nrequested tops: {requested}\\nactive tops: {active}\\nskipped tops: {skipped}"]'
        )
        lines.append(f"    subgraph cluster_{system_slug}[{system_name}]")
        lines.append("        direction TB")

        for module in manifest["modules"]:
            node_id = f"{system_slug}__{_module_node_id(module['module_name'])}"
            label_parts = [module["module_name"], f"depth={module['dag_depth']}"]
            if module.get("is_top_module"):
                label_parts.append("top")
                top_node_ids.append(node_id)
            if module.get("is_leaf"):
                label_parts.append("leaf")
                leaf_node_ids.append(node_id)
            label = "\\n".join(label_parts)
            lines.append(f'        {node_id}["{label}"]')

        for module in manifest["modules"]:
            src_id = f"{system_slug}__{_module_node_id(module['module_name'])}"
            for child in sorted(module.get("child_modules", [])):
                child_id = f"{system_slug}__{_module_node_id(child)}"
                lines.append(f"        {src_id} --> {child_id}")

        if manifest.get("skipped_top_modules"):
            for skipped_top in manifest["skipped_top_modules"]:
                skipped_id = f"{system_slug}__skip_{_slugify(skipped_top)}"
                skipped_node_ids.append(skipped_id)
                lines.append(f'        {skipped_id}["{skipped_top}\\nskipped by preprocess"]')
                lines.append(f"        {system_id} -.-> {skipped_id}")

        lines.append("    end")
        top_modules = manifest.get("top_modules", [])
        if top_modules:
            first_top_id = f"{system_slug}__{_module_node_id(top_modules[0])}"
            lines.append(f"    {system_id} --> {first_top_id}")

    if system_node_ids:
        lines.append(f"    class {','.join(system_node_ids)} system;")
    if top_node_ids:
        lines.append(f"    class {','.join(sorted(set(top_node_ids)))} top;")
    if leaf_node_ids:
        lines.append(f"    class {','.join(sorted(set(leaf_node_ids)))} leaf;")
    if skipped_node_ids:
        lines.append(f"    class {','.join(sorted(set(skipped_node_ids)))} skipped;")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_mermaid_pdf(input_path: Path, output_path: Path) -> None:
    puppeteer_cfg = {
        "args": ["--no-sandbox", "--disable-setuid-sandbox"],
    }
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        delete=False,
    ) as fh:
        json.dump(puppeteer_cfg, fh)
        puppeteer_cfg_path = Path(fh.name)
    cmd = [
        "npx",
        "-y",
        "@mermaid-js/mermaid-cli",
        "-i",
        str(input_path),
        "-o",
        str(output_path),
        "-b",
        "transparent",
        "-s",
        "1.5",
        "-p",
        str(puppeteer_cfg_path),
    ]
    try:
        subprocess.run(cmd, check=True)
    finally:
        puppeteer_cfg_path.unlink(missing_ok=True)


def _write_index_markdown(path: Path, export_payload: dict) -> None:
    lines = [
        "# RealBench Architecture Artifacts",
        "",
        f"- Generated at: {export_payload['generated_at']}",
        f"- Systems: {', '.join(export_payload['systems'])}",
        "",
        "| System | Requested Tops | Active Tops | Skipped Tops | Parsed Modules | JSON | CSV | Markdown | Mermaid |",
        "|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for system_name, manifest in export_payload["manifests"].items():
        slug = system_name
        lines.append(
            "| {system} | {requested} | {active} | {skipped} | {modules} | `{json}` | `{csv}` | `{md}` | `{mmd}` |".format(
                system=system_name,
                requested=len(manifest.get("requested_top_modules", [])),
                active=len(manifest.get("top_modules", [])),
                skipped=len(manifest.get("skipped_top_modules", [])),
                modules=len(manifest.get("modules", [])),
                json=f"json/{slug}_manifest.json",
                csv=f"tables/{slug}_modules.csv",
                md=f"tables/{slug}_modules.md",
                mmd=f"graphs/{slug}.mmd",
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write artifacts into. Defaults to outputs/analysis/realbench_arch_<timestamp>/",
    )
    parser.add_argument(
        "--systems",
        nargs="*",
        default=["aes", "e203_hbirdv2", "sdc"],
        help="Logical RealBench systems to export.",
    )
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or Path("outputs") / "analysis" / f"realbench_arch_{timestamp}"
    json_dir = output_dir / "json"
    table_dir = output_dir / "tables"
    graph_dir = output_dir / "graphs"
    for directory in (json_dir, table_dir, graph_dir):
        directory.mkdir(parents=True, exist_ok=True)

    dataset = RealBenchDataset("data")
    records = {record["system"]: record for record in dataset.load_system_repo_records()}

    manifests: dict[str, dict] = {}
    for system_name in args.systems:
        if system_name not in records:
            raise ValueError(f"Unknown RealBench system: {system_name}")
        record = records[system_name]
        preprocess_defines = None
        if system_name == "e203_hbirdv2":
            from src.repo_rtl import merge_preprocess_defines

            preprocess_defines = merge_preprocess_defines(["E203_HAS_CSR_NICE"])
        manifest = build_repo_manifest(
            record["repo_root"],
            list(record["top_modules"]),
            source_files=list(record["source_files"]),
            preprocess_defines=preprocess_defines,
        )
        manifests[system_name] = manifest
        _write_json(json_dir / f"{system_name}_manifest.json", manifest)
        _write_csv(table_dir / f"{system_name}_modules.csv", manifest["modules"])
        _write_markdown(table_dir / f"{system_name}_modules.md", system_name, manifest)
        _write_mermaid(graph_dir / f"{system_name}.mmd", system_name, manifest)

    overview_mermaid = graph_dir / "realbench_overview.mmd"
    _write_overview_mermaid(overview_mermaid, manifests)
    try:
        _render_mermaid_pdf(overview_mermaid, output_dir / "realbench_overview.pdf")
        pdf_status = "rendered"
    except Exception as exc:  # pragma: no cover - best effort export
        pdf_status = f"failed: {exc}"

    export_payload = {
        "generated_at": datetime.now().isoformat(),
        "systems": list(args.systems),
        "manifests": manifests,
        "overview_mermaid": str(overview_mermaid.relative_to(output_dir)),
        "overview_pdf": "realbench_overview.pdf",
        "overview_pdf_status": pdf_status,
    }
    _write_json(output_dir / "realbench_system_manifests.json", export_payload)
    _write_index_markdown(output_dir / "README.md", export_payload)

    print(f"Wrote RealBench architecture artifacts to: {output_dir}")
    for system_name, manifest in manifests.items():
        print(
            f"- {system_name}: active_tops={len(manifest['top_modules'])}, "
            f"skipped_tops={len(manifest.get('skipped_top_modules', []))}, "
            f"modules={len(manifest['modules'])}"
        )
    print(f"- overview_pdf_status={pdf_status}")


if __name__ == "__main__":
    main()
