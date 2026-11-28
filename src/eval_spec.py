"""
Evaluate generated Verilog specifications against golden references.

Metrics (SpecAssess paper, Sec. 3.3)
------------------------------------
    bleu, rouge-l              text similarity
    bertscore-r, sbcs          semantic similarity (BERTScore recall, SBERT cosine)
    gpt-score                  LLM judge: generated spec vs golden spec (single scalar)
    gpt-rtl-score              LLM judge: five hardware aspects (Fig. 2), averaged
    rr-score                   LLM oracle regenerates RTL from the spec; pass/fail on
                               the benchmark testbench (iverilog / Verilator)

    --metrics all  = every metric above
    --metrics text = bleu,rouge-l,bertscore-r,sbcs (no API calls)
    --metrics llm  = gpt-score,gpt-rtl-score,rr-score

Usage
-----
Dataset mode (gen_spec JSON -> per-task + average scores):
    python -m src.eval_spec --mode dataset --dataset verilogeval \\
        --generated-spec outputs/spec/verilogeval_3_multi_step.json \\
        --metrics all --output outputs/score/verilogeval_3_multi_step.json

    # Score the LLM metrics with a second judge/oracle and keep both
    python -m src.eval_spec --mode dataset --dataset verilogeval \\
        --generated-spec outputs/spec/verilogeval_3_multi_step.json \\
        --metrics llm --config outputs/configs/judge_glm-5.yaml --judge-tag glm-5

Single-file mode (two spec files -> one score per metric):
    python -m src.eval_spec --mode single --golden g.txt --generated h.txt \\
        --metrics bleu,rouge-l

    # RR Score for one task of a benchmark
    python -m src.eval_spec --mode single --generated h.txt --metrics rr-score \\
        --dataset verilogeval --task-id Prob001_zero

Per-task scores are always written to
    <score-dir>/scores_<Metric>[_<judge-tag>]/<generated-spec stem>.json
(default score-dir: outputs/Score), which is the layout read by analysis/*.py.
Reconstructed RTL for rr-score goes to outputs/rr_rtl/ (or next to --output).

Notes
    - gpt-score / gpt-rtl-score use metric.gpt_score / metric.gpt_rtl_score in config.
    - rr-score uses the spec2rtl block in config as the reconstruction oracle.
    - gpt-rtl-score compares against the golden spec by default
      (metric.gpt_rtl_score.reference: golden_spec); set golden_rtl to judge
      against the reference RTL instead.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


from .dataset.factory import DatasetFactory
from .llm_tokens import get_llm_token_totals, print_llm_token_summary, reset_llm_token_totals
from .metric.factory import MetricFactory, LLM_METRICS, TEXT_METRICS
from .utils import load_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_metrics(metrics_arg: str) -> list[str]:
    """Parse --metrics: 'all', 'text', 'llm', or a comma-separated list."""
    groups = {
        "all": list(TEXT_METRICS) + LLM_METRICS,
        "text": list(TEXT_METRICS),
        "llm": list(LLM_METRICS),
    }
    names: list[str] = []
    for item in (m.strip().lower() for m in metrics_arg.split(",")):
        if not item:
            continue
        for name in groups.get(item, [item]):
            if name not in names:
                names.append(name)
    return names


def _gpt_rtl_reference(config: dict) -> str:
    metric_cfg = config.get("metric", {})
    cfg = metric_cfg.get("gpt_rtl_score") or metric_cfg.get("gpt_score") or {}
    return cfg.get("reference", "golden_spec")


def _load_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def _load_json(path: str) -> dict | list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _final_generated_spec(entry: dict) -> str:
    return entry.get("refined_spec") or entry.get("generated_spec") or ""


def _final_design_spec(entry: dict) -> str:
    """
    Spec text used for scoring a repo design entry (RR score / Spec2RTL).

    Prefers ``composite_spec`` (bottom-up submodule sections + top module) when
    ``gen_spec --mode repo`` produced it; falls back to top-only ``refined_spec``,
    ``top_module_spec``, or ``generated_spec``.
    """
    return (
        entry.get("composite_spec")
        or entry.get("refined_spec")
        or entry.get("top_module_spec")
        or entry.get("generated_spec")
        or ""
    )


def _is_repo_generated_entry(entry: dict) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("modules"), list) and "top_module" in entry


def _is_repo_system_entry(entry: dict) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("design_results"), list)


def _normalise_generated(raw: dict | list) -> dict[str, str]:
    """
    Accept two generated-spec formats:
      - dict  { task_id: spec_text, … }           (same shape as golden_spec.json)
      - list  [{ "task_id": …, "generated_spec": … }, …]  (gen_spec output)
            If ``refined_spec`` is present, it is used for scoring instead of ``generated_spec``.
      - repo system list with ``design_results``: ``composite_spec`` when present,
        else top-only ``refined_spec`` / ``top_module_spec`` / ``generated_spec``.
    Returns a plain  { task_id: spec_text }  dict.
    """
    if isinstance(raw, dict):
        if _is_repo_generated_entry(raw) or _is_repo_system_entry(raw):
            raw = [raw]
        else:
            return raw
    if isinstance(raw, list):
        if raw and _is_repo_system_entry(raw[0]):
            out: dict[str, str] = {}
            for system_entry in raw:
                for design_entry in system_entry.get("design_results") or []:
                    task_id = design_entry.get("task_id") or design_entry.get("top_module")
                    spec = _final_design_spec(design_entry)
                    if task_id and spec:
                        out[str(task_id)] = spec
            return out
        if raw and _is_repo_generated_entry(raw[0]):
            out: dict[str, str] = {}
            for repo_entry in raw:
                task_id = repo_entry.get("task_id") or repo_entry.get("top_module")
                top_module = repo_entry.get("top_module")
                modules = repo_entry.get("modules") or []
                top_entry = next(
                    (m for m in modules if m.get("module_name") == top_module),
                    None,
                )
                spec = _final_generated_spec(top_entry or {})
                if task_id and spec:
                    out[str(task_id)] = spec
            return out
        # Prefer refined_spec when present (no-RAG refine or RAG refinement pipeline).
        out: dict[str, str] = {}
        for entry in raw:
            tid = entry["task_id"]
            out[tid] = _final_generated_spec(entry)
        return out
    raise ValueError(
        f"Unsupported generated-spec format: expected dict or list, got {type(raw).__name__}"
    )


def _resolve_dataset_paths(dataset_name: str, data_dir: str) -> tuple[str, str]:
    """Return (golden_spec_path, golden_rtl_path) for a named dataset."""
    try:
        folder = DatasetFactory.data_folder(dataset_name)
    except ValueError as e:
        raise ValueError(
            f"{e}\n"
            "Or use --golden-spec / --golden-rtl for custom paths."
        ) from e
    del folder  # validated above
    return (
        DatasetFactory.golden_path(dataset_name, data_dir, "golden_spec.json"),
        DatasetFactory.golden_path(dataset_name, data_dir, "golden_rtl.json"),
    )


def _print_scores(scores: dict[str, float], prefix: str = "") -> None:
    pairs = " | ".join(f"{k}: {v * 100:.2f}%" for k, v in scores.items())
    if prefix:
        print(f"[{prefix}] {pairs}")
    else:
        print(pairs)


_METRIC_DISPLAY: dict[str, str] = {
    "bleu":          "BLEU",
    "rouge-l":       "ROUGE-L",
    "bertscore-r":   "BERTScore-R",
    "sbcs":          "SBCS",
    "gpt-score":     "GPT-score",
    "gpt-rtl-score": "GPT-Score-RTL",
    "rr-score":      "RRscore",
}


def _save_metric_json(
    base_score_dir: str,
    name: str,
    spec_name: str,
    task_ids: list[str],
    scores: list[float],
    judge_tag: str | None = None,
) -> None:
    display = _METRIC_DISPLAY.get(name, name)
    if judge_tag and name in LLM_METRICS:
        display = f"{display}_{judge_tag}"
    folder  = os.path.join(base_score_dir, f"scores_{display}")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{spec_name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(zip(task_ids, scores)), f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Mode runners
# ---------------------------------------------------------------------------

def run_single(args: argparse.Namespace, config: dict) -> None:
    """
    Single-file mode: compare two SPEC files and print one score per metric.
    RR Score is handled separately (needs testbench via dataset or manual paths).
    """
    generated_spec = _load_text(args.generated)
    golden_spec    = _load_text(args.golden) if args.golden else ""
    golden_rtl     = _load_text(args.golden_rtl) if args.golden_rtl else ""

    metric_names = _resolve_metrics(args.metrics)
    has_rr       = "rr-score" in metric_names
    reg_metrics  = [n for n in metric_names if n != "rr-score"]

    reset_llm_token_totals()

    print(f"Metrics  : {', '.join(metric_names)}")
    print("-" * 40)

    results: dict[str, float] = {}

    # --- Regular text/embedding metrics ---
    for name in reg_metrics:
        metric = MetricFactory.from_name(name)
        score  = metric.compute(golden_spec, generated_spec, golden_rtl)
        results[name] = round(score, 4)

    # --- RR Score ---
    if has_rr:
        from .metric.rr_score import RRScore
        rr = RRScore(config_path=args.config)

        if args.dataset and args.task_id:
            # Use dataset's built-in testbench lookup
            data_dir = config.get("paths", {}).get("data_dir", "data/")
            dataset  = DatasetFactory.from_name(args.dataset, data_dir)
            score, _ = rr.compute_for_dataset(generated_spec, dataset, args.task_id)

        elif args.testbench_dir and args.testbench_files and args.pass_pattern:
            # Manual testbench
            tb_files = [f.strip() for f in args.testbench_files.split(",")]
            score    = rr.compute_single(
                generated_spec,
                testbench_dir   = args.testbench_dir,
                testbench_files = tb_files,
                pass_pattern    = args.pass_pattern,
            )
        else:
            raise ValueError(
                "rr-score in single mode requires either:\n"
                "  --dataset <name> --task-id <id>\n"
                "  --testbench-dir <dir> --testbench-files <files> --pass-pattern <pat>"
            )

        results["rr-score"] = round(score, 4)

    _print_scores(results)
    print_llm_token_summary("eval_spec single")


def run_dataset(args: argparse.Namespace, config: dict) -> None:
    """
    Dataset mode: evaluate every entry in a generated-spec JSON file.

    Regular metrics      : one GPU batch pass per metric.
    GPT Score / RTL Score: sequential LLM API calls (one per entry).
    RR Score             : sequential (LLM call + simulator per entry), printed inline.

    Output:
        stdout             – progress per metric + final AVG scores only.
        output/score/<metric>.json – per-task scores (auto-saved always).
        --output <file>    – combined per-task + averages (optional).
    """
    data_dir   = config.get("paths", {}).get("data_dir",   "data/")
    score_dir  = args.score_dir
    judge_tag  = args.judge_tag
    spec_name  = Path(args.generated_spec).stem

    # --- Resolve golden paths ---
    if args.dataset:
        auto_golden_spec, auto_golden_rtl = _resolve_dataset_paths(args.dataset, data_dir)
        golden_spec_path = args.golden_spec or auto_golden_spec
        golden_rtl_path  = args.golden_rtl  or auto_golden_rtl
    else:
        if not args.golden_spec:
            raise ValueError("--golden-spec is required when --dataset is not specified.")
        golden_spec_path = args.golden_spec
        golden_rtl_path  = args.golden_rtl or ""

    # --- Load data ---
    golden_spec_map: dict[str, str] = _load_json(golden_spec_path)
    golden_rtl_map:  dict[str, str] = (
        _load_json(golden_rtl_path)
        if golden_rtl_path and os.path.exists(golden_rtl_path)
        else {}
    )
    generated_map: dict[str, str] = _normalise_generated(_load_json(args.generated_spec))

    metric_names = _resolve_metrics(args.metrics)
    has_rr       = "rr-score" in metric_names
    reg_metrics  = [n for n in metric_names if n != "rr-score"]

    reset_llm_token_totals()

    if has_rr and not args.dataset:
        raise ValueError(
            "rr-score in dataset mode requires --dataset (for testbench lookup).\n"
            "Example: --dataset verilogeval"
        )

    if (
        "gpt-rtl-score" in metric_names
        and _gpt_rtl_reference(config) == "golden_rtl"
        and not golden_rtl_map
    ):
        raise ValueError(
            "gpt-rtl-score with reference=golden_rtl requires golden RTL data.\n"
            "Use --dataset or --golden-rtl to provide it."
        )

    # --- Align task_ids ---
    task_ids = [tid for tid in generated_map if tid in golden_spec_map]
    skipped  = len(generated_map) - len(task_ids)

    print(f"Dataset  : {args.dataset or '(custom)'}")
    print(f"Entries  : {len(task_ids)}  (skipped {skipped} unmatched)")
    print(f"Metrics  : {', '.join(metric_names)}")
    tag_note = f"[_{judge_tag}]" if judge_tag else ""
    print(f"Score dir: {score_dir}/scores_<metric>{tag_note}/{spec_name}.json")
    print("-" * 60)

    if not task_ids:
        print("No matched entries. Check golden-spec and generated-spec paths.")
        print_llm_token_summary("eval_spec dataset")
        return

    # Aligned data lists
    golden_specs    = [golden_spec_map[tid]        for tid in task_ids]
    generated_specs = [generated_map[tid]          for tid in task_ids]
    golden_rtls     = [golden_rtl_map.get(tid, "") for tid in task_ids]

    per_task: list[dict] = [{"task_id": tid} for tid in task_ids]
    averages: dict[str, float] = {}

    _LLM_SEQUENTIAL = {"gpt-score", "gpt-rtl-score"}

    # --- Regular metrics: one GPU batch pass each ---
    for name in reg_metrics:
        if name in _LLM_SEQUENTIAL:
            print(f"  Computing {name}  (LLM judge, sequential) ...")
        else:
            print(f"  Computing {name} ...", end=" ", flush=True)
        metric = MetricFactory.from_name(name, config_path=args.config) if name in _LLM_SEQUENTIAL else MetricFactory.from_name(name)
        try:
            scores = metric.compute_batch(golden_specs, generated_specs, golden_rtls)
        except Exception as e:
            print(f"ERROR – {e}")
            scores = [0.0] * len(task_ids)
        else:
            print("done" if name not in _LLM_SEQUENTIAL else f"  {name} done.")

        scores = [round(s, 4) for s in scores]
        for i, s in enumerate(scores):
            per_task[i][name] = s
        _save_metric_json(score_dir, name, spec_name, task_ids, scores, judge_tag)
        averages[name] = round(sum(scores) / len(scores), 4)

    # --- RR Score: sequential, printed inline ---
    if has_rr:
        from .metric.rr_score import RRScore

        print(f"  Computing rr-score  (LLM + simulator, sequential) ...")
        dataset  = DatasetFactory.from_name(args.dataset, data_dir)
        rr       = RRScore(config_path=args.config)
        rr_scores, rr_rtls = rr.compute_batch_for_dataset(generated_specs, dataset, task_ids)

        rr_scores = [round(s, 4) for s in rr_scores]
        for i, s in enumerate(rr_scores):
            per_task[i]["rr-score"] = s
        _save_metric_json(score_dir, "rr-score", spec_name, task_ids, rr_scores, judge_tag)
        averages["rr-score"] = round(sum(rr_scores) / len(rr_scores), 4)

        # Save reconstructed RTL JSON
        rr_rtl_dir: str
        if getattr(args, "rr_rtl_dir", None):
            rr_rtl_dir = args.rr_rtl_dir
        elif args.output:
            out_parent = Path(os.path.abspath(args.output)).parent
            # Heuristic: if --output is in a "score/" folder (as in rr_matrix_runs),
            # place rr_rtl as a sibling folder under the same run directory.
            if out_parent.name == "score":
                rr_rtl_dir = str(out_parent.parent / "rr_rtl")
            else:
                rr_rtl_dir = str(out_parent / "rr_rtl")
        else:
            rr_rtl_dir = os.path.join("outputs", "rr_rtl")
        if judge_tag:
            rr_rtl_dir = os.path.join(rr_rtl_dir, judge_tag)
        os.makedirs(rr_rtl_dir, exist_ok=True)
        rr_rtl_path = os.path.join(rr_rtl_dir, f"{spec_name}.json")
        rr_rtl_data = [
            {"task_id": tid, "generated_spec": spec, "reconstructed_rtl": rtl}
            for tid, spec, rtl in zip(task_ids, generated_specs, rr_rtls)
        ]
        with open(rr_rtl_path, "w", encoding="utf-8") as f:
            json.dump(rr_rtl_data, f, indent=2, ensure_ascii=False)
        print(f"  Reconstructed RTL saved to: {rr_rtl_path}")

    # --- Print average only ---
    print("-" * 60)
    _print_scores(averages, prefix="AVG")
    print_llm_token_summary("eval_spec dataset")

    # --- Optional combined output ---
    if args.output:
        output_data: dict = {"per_task": per_task, "average": averages}
        inp_tok, out_tok = get_llm_token_totals()
        output_data["llm_token_totals"] = {
            "input_tokens": inp_tok,
            "output_tokens": out_tok,
            "total_tokens": inp_tok + out_tok,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"Combined results saved to: {args.output}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate generated Verilog specifications against golden references.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--mode",
        choices=["single", "dataset"],
        required=True,
        help="'single': compare two spec files; 'dataset': evaluate a full benchmark.",
    )
    parser.add_argument(
        "--metrics",
        default="all",
        help=(
            "Comma-separated metric names, or a group: 'all', 'text', 'llm'. "
            f"Available: {', '.join(MetricFactory.available())}. "
            "(default: all)"
        ),
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config.yaml (default: config/config.yaml).",
    )

    # --- Single mode args ---
    single = parser.add_argument_group("single mode")
    single.add_argument(
        "--golden",
        help="[single] Path to golden spec file (.txt or .md; not needed for rr-score).",
    )
    single.add_argument(
        "--generated",
        help="[single] Path to generated spec file (.txt or .md).",
    )

    # --- Dataset / shared args ---
    ds_grp = parser.add_argument_group("dataset + rr-score")
    ds_grp.add_argument(
        "--dataset",
        help="Dataset name ('verilogeval', 'rtllm', 'realbench'). "
             "Auto-resolves golden paths; required for rr-score.",
    )
    ds_grp.add_argument(
        "--generated-spec",
        dest="generated_spec",
        help="[dataset] Path to generated spec JSON (output of gen_spec.py).",
    )
    ds_grp.add_argument(
        "--golden-spec",
        dest="golden_spec",
        help="Path to golden_spec.json (overrides --dataset default).",
    )
    ds_grp.add_argument(
        "--golden-rtl",
        dest="golden_rtl",
        help="Path to golden_rtl.json (dataset mode) or golden RTL .txt/.md file (single mode).",
    )
    ds_grp.add_argument(
        "--output",
        help="[dataset] Save combined per-task + averages to this JSON file.",
    )
    ds_grp.add_argument(
        "--score-dir",
        dest="score_dir",
        default=os.path.join("outputs", "Score"),
        help="[dataset] Root for per-task score files (default: outputs/Score).",
    )
    ds_grp.add_argument(
        "--judge-tag",
        dest="judge_tag",
        default=None,
        help=(
            "[dataset] Suffix for LLM-metric score folders, e.g. 'gpt5-codex' -> "
            "scores_GPT-score_gpt5-codex/. Use one tag per judge/oracle model."
        ),
    )
    ds_grp.add_argument(
        "--rr-rtl-dir",
        dest="rr_rtl_dir",
        help=(
            "[dataset + rr-score] Directory to save reconstructed RTL JSON "
            "(default: outputs/rr_rtl; if --output is set, defaults to a rr_rtl folder "
            "next to the run's score directory)."
        ),
    )

    # --- RR Score single-mode args ---
    rr_grp = parser.add_argument_group("rr-score (single mode, manual testbench)")
    rr_grp.add_argument(
        "--task-id",
        dest="task_id",
        help="[single + rr-score] Task ID for dataset testbench lookup.",
    )
    rr_grp.add_argument(
        "--testbench-dir",
        dest="testbench_dir",
        help="[single + rr-score] Directory containing testbench support files.",
    )
    rr_grp.add_argument(
        "--testbench-files",
        dest="testbench_files",
        help=(
            "[single + rr-score] Comma-separated list of source files passed to "
            "iverilog in order (e.g. 'test.sv,ref.sv,generated_code.sv')."
        ),
    )
    rr_grp.add_argument(
        "--pass-pattern",
        dest="pass_pattern",
        help="[single + rr-score] Substring in simulator output that means PASS.",
    )

    args   = parser.parse_args()
    config = load_config(args.config)

    if args.mode == "single":
        if not args.generated:
            parser.error("--generated is required when --mode single")
        run_single(args, config)

    elif args.mode == "dataset":
        if not args.generated_spec:
            parser.error("--generated-spec is required when --mode dataset")
        run_dataset(args, config)


if __name__ == "__main__":
    main()
