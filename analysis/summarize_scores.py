#!/usr/bin/env python3
"""
Average per-task scores into a results table (Tables 1-3 of the paper).

Reads the layout written by ``src.eval_spec``:

    <score-dir>/scores_<Metric>[_<judge>]/<run name>.json   # {task_id: score}

and prints one row per run name and one column per metric folder, each cell
being the mean over tasks, in percent.

Examples
--------
    # Paper results shipped with the repo (Table 2: Multi-Step prompt, v6 / r6)
    python3 analysis/summarize_scores.py --score-dir results/Score --filter '^v6_'
    python3 analysis/summarize_scores.py --score-dir results/Score --filter '^r6_'

    # Table 1 (prompt study): settings 2 = Minimal, 1 = Spec-Aware, 6 = Multi-Step
    python3 analysis/summarize_scores.py --score-dir results/Score \\
        --filter '^v[126]_(gemini25pro|claude_sonnet45|qwen3_coder_480b)$' --judges gpt5-codex

    # Your own runs
    python3 analysis/summarize_scores.py --score-dir outputs/rag_refinement/Score --format csv
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Column order: text, semantic, LLM-based (per judge), RTL.
_METRIC_ORDER = ["BLEU", "ROUGE-L", "BERTScore-R", "SBCS", "GPT-score", "GPT-Score-RTL", "RRscore"]
_SHORT = {
    "BLEU": "BLEU",
    "ROUGE-L": "RGL",
    "BERTScore-R": "BS",
    "SBCS": "SBCS",
    "GPT-score": "GS",
    "GPT-Score-RTL": "GRS",
    "RRscore": "RRS",
}


def _split_metric_dir(name: str) -> tuple[str, str]:
    """'scores_GPT-score_glm-5' -> ('GPT-score', 'glm-5'); 'scores_BLEU' -> ('BLEU', '')."""
    body = name[len("scores_"):]
    for metric in sorted(_METRIC_ORDER, key=len, reverse=True):
        if body == metric:
            return metric, ""
        if body.startswith(metric + "_"):
            return metric, body[len(metric) + 1:]
    return body, ""


def _column_key(metric: str, judge: str) -> tuple[int, str]:
    idx = _METRIC_ORDER.index(metric) if metric in _METRIC_ORDER else len(_METRIC_ORDER)
    return idx, judge


def load_table(score_dir: Path, name_filter: str | None, judges: list[str] | None):
    columns: list[tuple[str, str, Path]] = []
    for d in sorted(score_dir.glob("scores_*")):
        if not d.is_dir():
            continue
        metric, judge = _split_metric_dir(d.name)
        if judges and judge and judge not in judges:
            continue
        columns.append((metric, judge, d))
    columns.sort(key=lambda c: _column_key(c[0], c[1]))

    pattern = re.compile(name_filter) if name_filter else None
    rows: dict[str, dict[tuple[str, str], tuple[float, int]]] = {}
    for metric, judge, d in columns:
        for f in sorted(d.glob("*.json")):
            run = f.stem
            if pattern and not pattern.search(run):
                continue
            scores = json.loads(f.read_text(encoding="utf-8"))
            vals = [float(v) for v in scores.values()]
            if vals:
                rows.setdefault(run, {})[(metric, judge)] = (sum(vals) / len(vals), len(vals))
    return [(m, j) for m, j, _ in columns], rows


def _header(metric: str, judge: str) -> str:
    short = _SHORT.get(metric, metric)
    return f"{short} ({judge})" if judge else short


def render(columns, rows, fmt: str) -> str:
    used = [c for c in columns if any(c in r for r in rows.values())]
    headers = ["run", "n"] + [_header(*c) for c in used]
    body = []
    for run in sorted(rows):
        cells = rows[run]
        n = max((cnt for _, cnt in cells.values()), default=0)
        line = [run, str(n)]
        for c in used:
            line.append(f"{cells[c][0] * 100:.1f}" if c in cells else "-")
        body.append(line)

    if fmt == "csv":
        return "\n".join(",".join(r) for r in [headers] + body)
    if fmt == "latex":
        out = ["\\begin{tabular}{l r " + "c " * len(used) + "}", " & ".join(headers) + " \\\\", "\\hline"]
        out += [" & ".join(r[:2] + [f"{v}\\%" if v != "-" else v for v in r[2:]]) + " \\\\" for r in body]
        out.append("\\end{tabular}")
        return "\n".join(out).replace("_", "\\_")
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score-dir", default="results/Score", help="root containing scores_* folders")
    ap.add_argument("--filter", default=None, help="regex on run names, e.g. '^v6_'")
    ap.add_argument("--judges", nargs="+", default=None, help="keep only these judge tags for LLM metrics")
    ap.add_argument("--format", choices=["markdown", "csv", "latex"], default="markdown")
    args = ap.parse_args()

    score_dir = Path(args.score_dir)
    if not score_dir.is_dir():
        print(f"score dir not found: {score_dir}", file=sys.stderr)
        return 1
    columns, rows = load_table(score_dir, args.filter, args.judges)
    if not rows:
        print("no matching score files", file=sys.stderr)
        return 1
    print(render(columns, rows, args.format))
    return 0


if __name__ == "__main__":
    sys.exit(main())
