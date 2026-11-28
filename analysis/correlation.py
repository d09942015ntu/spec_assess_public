"""Correlation between metrics and between judges (Sec. 4.4, Table 4).

Reads per-task scores from ``--score-dir`` (default: results/Score, the paper's
scores) in the layout written by ``src.eval_spec``.

Each metric is turned into a single vector by concatenating its per-task scores
over the 8 spec-generation models and the two benchmarks used in the full
matrix (v6 = VerilogEval, 156 tasks; r6 = RTLLM, 50 tasks):

    dim = 8 * (156 + 50) = 1648

The concatenation order (model-major, then benchmark, then sorted task_id) is
identical for every metric, so entry i of any two vectors refers to the same
(model, benchmark, task) triple.
"""

import argparse
import json
import os

import numpy as np

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCORE_DIR = os.path.join(REPO_ROOT, "results", "Score")  # overridden by --score-dir

MODELS = [
    "claude_sonnet45",
    "gemini25pro",
    "qwen3_coder_480b",
    "deepseekv3.1",
    "qwen3_coder_30b",
    "llama3.1_405b",
    "llama3.1_70b",
    "llama3.1_8b",
]

SETTINGS = ["v6", "r6"]

# Judge tags as they appear in folder names (scores_<Metric>_<judge>).
JUDGES = ["gpt5-codex", "glm-5"]

_TEXT_DIRS = {
    "BLEU": "scores_BLEU",
    "ROUGE-L": "scores_ROUGE-L",
    "BERTScore-R": "scores_BERTScore-R",
    "SBCS": "scores_SBCS",
}
_LLM_DIRS = {  # display name -> folder prefix; the judge tag is appended
    "GPT-Score": "scores_GPT-score",
    "GPT-RTL-Score": "scores_GPT-Score-RTL",
    "RR-Score": "scores_RRscore",
}


def metric_dirs(judges):
    """Every metric folder, with each LLM-based metric listed once per judge."""
    out = dict(_TEXT_DIRS)
    for judge in judges:
        for name, prefix in _LLM_DIRS.items():
            out[f"{name} ({judge})"] = f"{prefix}_{judge}"
    return out


def judge_pairs(judges):
    """Within-metric pairs (judge 1 vs judge 2) for the inter-judge analysis."""
    j1, j2 = judges[:2]
    return {name: (f"{prefix}_{j1}", f"{prefix}_{j2}") for name, prefix in _LLM_DIRS.items()}


def metrics_judge_avg(judges):
    """Judge-averaged view (paper Table 4a): LLM metrics = mean over judges."""
    out = {name: [d] for name, d in _TEXT_DIRS.items()}
    for name, prefix in _LLM_DIRS.items():
        out[name] = [f"{prefix}_{j}" for j in judges]
    return out


def task_order(settings):
    """Fixed (setting, task_id) order, taken from a metric that covers everything."""
    order = {}
    for setting in settings:
        path = os.path.join(SCORE_DIR, "scores_BLEU", f"{setting}_{MODELS[0]}.json")
        with open(path) as f:
            order[setting] = sorted(json.load(f).keys())
    return order


def build_vector(metric_dir, order, settings):
    """Concatenate scores as model-major, then setting, then sorted task_id."""
    vec = []
    for model in MODELS:
        for setting in settings:
            path = os.path.join(SCORE_DIR, metric_dir, f"{setting}_{model}.json")
            with open(path) as f:
                scores = json.load(f)
            missing = [t for t in order[setting] if t not in scores]
            if missing:
                raise KeyError(f"{path}: missing {len(missing)} tasks, e.g. {missing[:3]}")
            vec.extend(scores[t] for t in order[setting])
    return np.asarray(vec, dtype=float)


def cosine_matrix(vectors, center=False):
    """Cosine similarity between metric vectors.

    center=True subtracts each vector's mean first, which makes the result the
    Pearson correlation. Raw (uncentered) cosine on these non-negative score
    vectors is inflated towards 1 because every vector lies in the positive
    orthant; the centered version is reported alongside as a sanity check.
    """
    mat = np.stack(vectors)
    if center:
        mat = mat - mat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / norms) @ (mat / norms).T


def centered_cosine(x, y):
    """Mean-centered cosine between two vectors (= Pearson correlation)."""
    x = x - x.mean()
    y = y - y.mean()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def judge_agreement(splits):
    """Within-metric agreement between the two judges, per benchmark split.

    splits maps a column label to the list of settings it covers, e.g.
    {"All": ["v6", "r6"], "VerilogEval": ["v6"], "RTLLM": ["r6"]}.
    Returns {metric: {label: centered cosine}} and {label: vector dimension}.
    """
    out, dims = {}, {}
    for label, settings in splits.items():
        order = task_order(settings)
        for metric, (d1, d2) in judge_pairs(JUDGES).items():
            x = build_vector(d1, order, settings)
            y = build_vector(d2, order, settings)
            dims[label] = len(x)
            out.setdefault(metric, {})[label] = centered_cosine(x, y)
    return out, dims


def fmt_latex_judge(agree, labels):
    lines = ["\\begin{tabular}{l %s}" % ("c " * len(labels)),
             "\\multicolumn{%d}{c}{(b) Inter-judge mean-centered cosine similarity} \\\\" % (len(labels) + 1),
             "Metric & " + " & ".join(labels) + " \\\\",
             "\\hline"]
    for metric, row in agree.items():
        cells = " & ".join(
            "%.2f\\cellcolor{gray!%d}" % (row[l], int(100 * round(max(row[l], 0), 2)) + 10)
            for l in labels
        )
        lines.append(f"{metric} & {cells} \\\\")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def fmt_markdown(names, sim):
    lines = ["| | " + " | ".join(f"({i + 1})" for i in range(len(names))) + " |",
             "|---|" + "---|" * len(names)]
    for i, name in enumerate(names):
        cells = " | ".join(f"{sim[i, j]:.3f}" for j in range(len(names)))
        lines.append(f"| **({i + 1})** {name} | {cells} |")
    return "\n".join(lines)


def fmt_latex(names, sim):
    lines = ["\\begin{tabular}{%s}" % ("l " + "c " * len(names)),
             " & " + " & ".join(f"({i + 1})" for i in range(len(names))) + " \\\\",
             "\\hline"]
    for i, name in enumerate(names):
        cells = " & ".join(
            "%.2f\\cellcolor{gray!%d}" % (sim[i, j], int(100 * round(max(sim[i, j], 0), 2)) + 10)
            for j in range(len(names))
        )
        lines.append(f"({i + 1}) {name.replace('_', '-')} & {cells} \\\\")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def pair_ranking(names, sim, k=5):
    """Off-diagonal metric pairs sorted by similarity."""
    pairs = [(sim[i, j], names[i], names[j])
             for i in range(len(names)) for j in range(i + 1, len(names))]
    pairs.sort(reverse=True)
    return pairs[:k], pairs[-k:][::-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score-dir", default=SCORE_DIR,
                        help="root containing scores_* folders (default: results/Score)")
    parser.add_argument("--models", nargs="+", default=MODELS,
                        help="run-name suffixes (generator models) to concatenate")
    parser.add_argument("--settings", nargs="+", default=SETTINGS,
                        help="run-name prefixes to concatenate, e.g. v6 r6 (paper) or "
                             "verilogeval_3_multi_step rtllm_3_multi_step (new runs)")
    parser.add_argument("--judges", nargs="+", default=JUDGES,
                        help="judge tags in folder names (default: gpt5-codex glm-5)")
    parser.add_argument("--out", default="-",
                        help="also write the full markdown report to this path (default: stdout only)")
    parser.add_argument("--latex", action="store_true", help="also print a LaTeX table")
    parser.add_argument("--judge-average", action="store_true",
                        help="average each LLM-based metric over its two judges (7x7 matrix)")
    parser.add_argument("--latex-out", default=None,
                        help="write the LaTeX table to this path instead of stdout")
    parser.add_argument("--centered", action="store_true",
                        help="print the mean-centered matrix (Pearson; paper Table 4a) instead of raw cosine")
    parser.add_argument("--judge-agreement", action="store_true",
                        help="also report the within-metric agreement between the two LLM judges")
    args = parser.parse_args()

    globals().update(SCORE_DIR=args.score_dir, MODELS=list(args.models), JUDGES=list(args.judges))

    if args.judge_agreement:
        splits = {"All": list(args.settings)}
        splits.update({s_: [s_] for s_ in args.settings})
        agree, dims = judge_agreement(splits)
        labels = list(splits)
        print(f"## Inter-judge agreement (mean-centered cosine, {JUDGES[0]} vs {JUDGES[1]})\n")
        print("| metric | " + " | ".join(f"{l} (D={dims[l]})" for l in labels) + " |")
        print("|---|" + "---|" * len(labels))
        for metric, row in agree.items():
            print(f"| {metric} | " + " | ".join(f"{row[l]:.3f}" for l in labels) + " |")
        if args.latex:
            print()
            print(fmt_latex_judge(agree, labels))
        print()

    order = task_order(args.settings)
    if args.judge_average:
        avg = metrics_judge_avg(JUDGES)
        names = list(avg)
        vectors = [np.mean([build_vector(d, order, args.settings) for d in avg[n]], axis=0)
                   for n in names]
    else:
        dirs = metric_dirs(JUDGES)
        names = list(dirs)
        vectors = [build_vector(dirs[n], order, args.settings) for n in names]

    dim = len(vectors[0])
    assert all(len(v) == dim for v in vectors), "metric vectors differ in length"

    sim = cosine_matrix(vectors)
    sim_c = cosine_matrix(vectors, center=True)
    table = fmt_markdown(names, sim_c if args.centered else sim)
    latex_src = sim_c if args.centered else sim

    per_setting = " + ".join(f"{s} ({len(order[s])})" for s in args.settings)
    header = (
        "# Metric cosine-similarity matrix\n\n"
        f"Vector = {len(MODELS)} models x [{per_setting}] tasks = **{dim} entries** per metric.\n\n"
        f"Settings: `{' '.join(args.settings)}` | Models: {', '.join(f'`{m}`' for m in MODELS)}\n\n"
    )
    top, bottom = pair_ranking(names, sim)
    ranking = "\n\n## Most / least similar metric pairs (uncentered cosine)\n\n"
    ranking += "| rank | pair | cosine |\n|---|---|---|\n"
    ranking += "\n".join(f"| top {i + 1} | {a} vs {b} | {v:.3f} |" for i, (v, a, b) in enumerate(top))
    ranking += "\n"
    ranking += "\n".join(f"| bottom {i + 1} | {a} vs {b} | {v:.3f} |" for i, (v, a, b) in enumerate(bottom))

    caveat = (
        "\n\n## Caveat: uncentered cosine is inflated\n\n"
        "All score vectors are non-negative and most have a high mean, so they all lie in "
        "the positive orthant and the angle between any two of them is small by construction. "
        "That is why nearly every off-diagonal cell above sits between 0.85 and 0.99. "
        "The matrix below repeats the computation after subtracting each vector's mean "
        "(i.e. the Pearson correlation), which removes that offset and shows how much the "
        "metrics actually agree on *which task is better than which*.\n\n"
        "### Mean-centered cosine (= Pearson correlation)\n\n"
    )

    stats = "\n\n## Vector statistics\n\n| metric | mean | std | min | max |\n|---|---|---|---|---|\n"
    stats += "\n".join(
        f"| {n} | {v.mean():.4f} | {v.std():.4f} | {v.min():.4f} | {v.max():.4f} |"
        for n, v in zip(names, vectors)
    )

    print(table)
    if args.latex:
        print()
        print(fmt_latex(names, latex_src))
    if args.latex_out:
        with open(args.latex_out, "w") as f:
            f.write(fmt_latex(names, latex_src) + "\n")
        print(f"\nwrote {args.latex_out}")

    if args.out != "-":
        with open(args.out, "w") as f:
            f.write(header + table + ranking + caveat + fmt_markdown(names, sim_c) + stats + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
