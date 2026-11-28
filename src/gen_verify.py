"""
Verify generated Verilog RTL against dataset testbenches.

Usage
-----
Single-file mode  (verify one generated RTL file):

  VerilogEval:
    python -m src.gen_verify --mode single --dataset verilogeval \\
        --task-id Prob001_zero --file path/to/generated.sv

  RTLLM:
    python -m src.gen_verify --mode single --dataset rtllm \\
        --task-id accu --file path/to/generated.v

Dataset mode  (verify an entire generated JSON):

    python -m src.gen_verify --mode dataset --dataset verilogeval \\
        --input output/verilogeval_rtl.json

    python -m src.gen_verify --mode dataset --dataset rtllm \\
        --input output/rtllm_rtl.json --output results/rtllm_verify.json

Input JSON format for dataset mode (same as golden_rtl.json):
    { "task_id_1": "module ...", "task_id_2": "module ...", ... }

Optional flags:
    --config  path/to/config.yaml   (default: config/config.yaml)
    --output  path/to/output.json   (dataset mode; auto-named if omitted)
"""

import argparse
import sys
import json
import os
from pathlib import Path

from .dataset.factory import DatasetFactory
from .utils import load_config


def _classify_verify_error(passed: bool, detail: str) -> str:
    """Map simulator output to a stable error_code for downstream analysis."""
    if passed:
        return "PASS"
    text = (detail or "").strip()
    if not text:
        return "FAIL_UNKNOWN"
    if "Verification directory not found" in text:
        return "NO_VERIF_DIR"
    if "TIMEOUT" in text:
        return "MAKE_TIMEOUT"
    if text.startswith("[Syntax]"):
        return "SYNTAX"
    if text.startswith("[Semantic]"):
        return "SEMANTIC"
    if text.startswith("["):
        return "RUNTIME_ERROR"
    return "FAIL_OTHER"


# --------------------------------------------------------------------------- #
# Mode runners
# --------------------------------------------------------------------------- #

def run_single(
    dataset_name: str,
    task_id: str,
    file_path: str,
    config: dict,
) -> None:
    """
    Single-file mode: verify one generated RTL file against its testbench.

    Args:
        dataset_name: e.g. "verilogeval" or "rtllm".
        task_id:      Design identifier used to look up testbench / ref RTL.
        file_path:    Path to the generated Verilog file.
        config:       Loaded config dict.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Generated RTL file not found: {file_path}")

    generated_rtl = path.read_text(encoding="utf-8")
    data_dir      = config.get("paths", {}).get("data_dir", "data/")
    dataset       = DatasetFactory.from_name(dataset_name, data_dir)

    print(f"Dataset : {dataset_name}")
    print(f"Task ID : {task_id}")
    print(f"File    : {file_path}")
    print("-" * 40)

    passed, detail = dataset.verify_single(task_id, generated_rtl)

    print("-" * 40)
    print(f"Result  : {'PASS' if passed else 'FAIL'}")
    if not passed:
        print("\n===== Detail =====")
        print(detail)
        sys.exit(1)


def run_dataset(
    dataset_name: str,
    input_json_path: str,
    config: dict,
    output_path: str | None = None,
) -> None:
    """
    Dataset mode: verify every entry in a generated JSON file.

    Args:
        dataset_name:    e.g. "verilogeval" or "rtllm".
        input_json_path: Path to generated JSON { task_id: rtl_code, ... }.
        config:          Loaded config dict.
        output_path:     Override default output path (optional).
    """
    if not os.path.exists(input_json_path):
        raise FileNotFoundError(f"Input JSON not found: {input_json_path}")

    data_dir = config.get("paths", {}).get("data_dir", "data/")
    dataset  = DatasetFactory.from_name(dataset_name, data_dir)

    results = dataset.verify_dataset(input_json_path)

    # Resolve output path
    if output_path is None:
        out_dir = os.path.join("outputs", "verify")
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, f"{dataset_name}_verify.json")

    json_results = [
        {
            "task_id": r["task_id"],
            "passed": r["passed"],
            "error_code": _classify_verify_error(r["passed"], r.get("detail", "")),
        }
        for r in results
    ]
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to : {output_path}")

    # Write failure details to a .log file
    failures = [r for r in results if not r["passed"] and r["detail"]]
    if failures:
        log_path = output_path.replace(".json", ".log")
        with open(log_path, "w", encoding="utf-8") as f:
            for r in failures:
                f.write(f"{'=' * 60}\n")
                f.write(f"TASK: {r['task_id']}\n")
                f.write(f"{'=' * 60}\n")
                f.write(r["detail"])
                f.write("\n\n")
        print(f"Failure details  : {log_path}  ({len(failures)} failures)")

    # Print pass rate summary
    total  = len(results)
    passed = sum(1 for r in results if r["passed"])
    rate   = passed / total * 100 if total > 0 else 0.0
    print("-" * 40)
    print(f"Pass Rate : {passed}/{total}  ({rate:.2f}%)")


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify generated Verilog RTL against dataset testbenches.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["single", "dataset"],
        required=True,
        help="'single' to verify one file; 'dataset' to verify a full JSON.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name: 'verilogeval' or 'rtllm'.",
    )
    parser.add_argument(
        "--task-id",
        help="[single mode] Task identifier (e.g. 'Prob001_zero', 'accu').",
    )
    parser.add_argument(
        "--file",
        help="[single mode] Path to the generated Verilog file.",
    )
    parser.add_argument(
        "--input",
        help="[dataset mode] Path to generated JSON { task_id: rtl, ... }.",
    )
    parser.add_argument(
        "--output",
        help="[dataset mode] Output JSON path (default: output/<dataset>_verify.json).",
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config.yaml (default: config/config.yaml).",
    )

    args   = parser.parse_args()
    config = load_config(args.config)

    if args.mode == "single":
        if not args.task_id:
            parser.error("--task-id is required when --mode single")
        if not args.file:
            parser.error("--file is required when --mode single")
        run_single(args.dataset, args.task_id, args.file, config)

    elif args.mode == "dataset":
        if not args.input:
            parser.error("--input is required when --mode dataset")
        run_dataset(args.dataset, args.input, config, args.output)


if __name__ == "__main__":
    main()
