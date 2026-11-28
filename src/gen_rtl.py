"""
Generate Verilog RTL code from natural-language specifications.

Usage
-----
Single-file mode  (convert one spec .txt file):
    python -m src.gen_rtl --mode single --file path/to/spec.txt

Dataset mode  (convert an entire benchmark dataset):
    python -m src.gen_rtl --mode dataset --dataset verilogeval
    python -m src.gen_rtl --mode dataset --dataset rtllm
    python -m src.gen_rtl --mode dataset --dataset verilogeval --output my_output.json

Dataset mode with custom JSON input (instead of a named dataset):
    python -m src.gen_rtl --mode dataset --input my_spec.json --output my_rtl.json

    Input JSON formats accepted:
      {"task_id": "spec_text", ...}                              (dict)
      [{"task_id": "...", "spec": "..."}, ...]                   (list)
      [{"task_id": "...", "generated_spec": "..."}, ...]         (gen_spec.py output)

Optional flags:
    --config  path/to/config.yaml   (default: config/config.yaml)
    --output  path/to/output.json   (dataset mode only; auto-named if omitted)
"""

import argparse
import json
import os
from pathlib import Path


from .backend.factory import BackendFactory
from .dataset.factory import DatasetFactory
from .llm_tokens import print_llm_token_summary, reset_llm_token_totals
from .task.spec2rtl import Spec2RTLTask
from .utils import load_config


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _build_task(config: dict) -> Spec2RTLTask:
    """Construct a Spec2RTLTask from the loaded config."""
    task_cfg = config.get("spec2rtl", {})
    api_cfg  = config.get("api", {})
    backend  = BackendFactory.from_config(task_cfg, api_cfg)
    return Spec2RTLTask(backend, prompt_path=task_cfg.get("prompt"))


def _generate_rtl(spec: str, task: Spec2RTLTask) -> str:
    """Core logic: call the LLM to generate Verilog RTL from a spec."""
    return task.run(spec)


def _load_spec_records_from_json(input_path: str) -> list[dict]:
    """
    Load spec records from a custom JSON file.

    Accepts:
        {"task_id": "spec_text", ...}                            → dict format
        [{"task_id": "...", "spec": "..."}, ...]                 → list format
        [{"task_id": "...", "generated_spec": "..."}, ...]       → gen_spec output
    Returns list of {"task_id": ..., "spec": ...}.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        return [{"task_id": tid, "spec": spec} for tid, spec in raw.items()]
    if isinstance(raw, list):
        records = []
        for entry in raw:
            tid  = entry.get("task_id", "")
            spec = entry.get("spec") or entry.get("generated_spec", "")
            records.append({"task_id": tid, "spec": spec})
        return records
    raise ValueError(f"Unsupported JSON format in {input_path}: expected dict or list")


def _load_spec_records(dataset_name: str, data_dir: str) -> list[dict]:
    """
    Load golden_spec.json for the given dataset.

    Reuses DatasetFactory's registry to resolve the correct folder name
    (e.g. "verilogeval" → "VerilogEval") without duplicating any mappings.

    Returns:
        List of dicts with "task_id" and "spec" keys.
    """
    path = DatasetFactory.golden_path(dataset_name, data_dir, "golden_spec.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"golden_spec.json not found at: {path}\n"
            "Did you run `unzip data.zip`?"
        )

    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, str] = json.load(f)

    return [
        {"task_id": task_id, "spec": spec}
        for task_id, spec in raw.items()
    ]


# --------------------------------------------------------------------------- #
# Mode runners
# --------------------------------------------------------------------------- #

def run_single(file_path: str, config: dict) -> None:
    """
    Single-file mode: read one spec text file and print the generated RTL.

    Args:
        file_path: Path to the specification text file.
        config:    Loaded config dict.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Spec file not found: {file_path}")

    reset_llm_token_totals()
    spec = path.read_text(encoding="utf-8")
    task = _build_task(config)
    rtl  = _generate_rtl(spec, task)

    print("===== Generated Verilog RTL =====")
    print(rtl)
    print_llm_token_summary("gen_rtl single")


def run_dataset(
    config: dict,
    dataset_name: str | None = None,
    input_path: str | None = None,
    output_path: str | None = None,
) -> None:
    """
    Dataset mode: convert spec entries to Verilog RTL and save results as JSON.

    Input  : data/<dataset>/golden_spec.json  (via --dataset)
             OR a custom JSON file            (via --input)
    Output : outputs/rtl/<dataset>_rtl.json  (or --output path)

    Args:
        config:       Loaded config dict.
        dataset_name: Name registered in DatasetFactory (e.g. "verilogeval").
        input_path:   Path to a custom JSON file with spec entries.
        output_path:  Override the default output file path (optional).
    """
    reset_llm_token_totals()
    if input_path:
        records = _load_spec_records_from_json(input_path)
        label   = Path(input_path).stem
    else:
        data_dir = config.get("paths", {}).get("data_dir", "data/")
        records  = _load_spec_records(dataset_name, data_dir)
        label    = dataset_name

    task    = _build_task(config)
    results = []

    print(f"Dataset : {label}")
    print(f"Entries : {len(records)}")
    print("-" * 40)

    for i, record in enumerate(records, 1):
        task_id = record["task_id"]
        spec    = record["spec"]
        print(f"[{i:>4}/{len(records)}] {task_id} ...", end=" ", flush=True)
        rtl = _generate_rtl(spec, task)
        print("done")
        print(rtl)
        print("-" * 40)

        results.append({
            "task_id":       task_id,
            "spec":          spec,
            "generated_rtl": rtl,
        })

    # Resolve output path
    if output_path is None:
        out_dir = os.path.join("outputs", "rtl")
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, f"{label}_rtl.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("-" * 40)
    print(f"Saved {len(results)} results to: {output_path}")
    print_llm_token_summary("gen_rtl dataset")


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Verilog RTL code from natural-language specifications.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["single", "dataset"],
        required=True,
        help="'single' to process one file; 'dataset' to process a full benchmark.",
    )
    parser.add_argument(
        "--file",
        help="[single mode] Path to the specification text file.",
    )
    parser.add_argument(
        "--dataset",
        help="[dataset mode] Dataset name, e.g. 'verilogeval' or 'rtllm'.",
    )
    parser.add_argument(
        "--input",
        help=(
            "[dataset mode] Path to a custom JSON file with spec entries. "
            "Accepts {task_id: spec} dict, [{task_id, spec}] list, "
            "or gen_spec.py output [{task_id, generated_spec}]. "
            "Use instead of --dataset for non-standard inputs."
        ),
    )
    parser.add_argument(
        "--output",
        help="[dataset mode] Output JSON file path (default: outputs/rtl/<name>_rtl.json).",
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config.yaml (default: config/config.yaml).",
    )

    args   = parser.parse_args()
    config = load_config(args.config)

    if args.mode == "single":
        if not args.file:
            parser.error("--file is required when --mode single")
        run_single(args.file, config)

    elif args.mode == "dataset":
        if not args.dataset and not args.input:
            parser.error("--dataset or --input is required when --mode dataset")
        run_dataset(config, args.dataset, args.input, args.output)


if __name__ == "__main__":
    main()
