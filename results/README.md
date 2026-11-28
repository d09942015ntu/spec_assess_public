# Paper results (Tables 1, 2 and 4)

Generated specifications and per-task scores behind the single-module experiments
of the paper (VerilogEval-V2, 156 tasks; RTLLM-2.0, 50 tasks).

```
results/
├── spec/   generate_spec_<setting>_<model>.json   [{task_id, rtl?, generated_spec}, ...]
└── Score/  scores_<Metric>[_<judge>]/<setting>_<model>.json   {task_id: score}
```

## Naming

`<setting>` = benchmark letter + prompt id:

| setting | benchmark | prompt (Sec. 3.2) |
|---|---|---|
| `v1` / `r1` | VerilogEval / RTLLM | Minimal Prompt (Fig. 1a) |
| `v2` / `r2` | VerilogEval / RTLLM | Specification-Aware Prompt (Fig. 1b) |
| `v6` / `r6` | VerilogEval / RTLLM | Multi-Step Reasoning Prompt (Fig. 1c) |

`<model>`: `claude_sonnet45`, `gemini25pro`, `qwen3_coder_480b` (all settings);
`deepseekv3.1`, `qwen3_coder_30b`, `llama3.1_405b`, `llama3.1_70b`, `llama3.1_8b`
(`v6`/`r6` only).

`<judge>` (LLM-based metrics only): `gpt5-codex` (all settings) and `glm-5`
(`v6`/`r6`). For RR Score the judge is the RTL-reconstruction oracle.

Metric folders: `BLEU`, `ROUGE-L`, `BERTScore-R`, `SBCS`, `GPT-score` (GPT Score),
`GPT-Score-RTL` (GPT-RTL Score), `RRscore` (RTL-Reconstruction Score).

The `rtl` field is present only in some spec files; it is the benchmark's golden
RTL and identical across files (`data/<Benchmark>/golden/golden_rtl.json`).

## Reproducing the tables from these files

```bash
# Table 1 (prompt study), e.g. VerilogEval with the GPT-5-Codex judge
python3 analysis/summarize_scores.py --score-dir results/Score \
    --filter '^v[126]_(gemini25pro|claude_sonnet45|qwen3_coder_480b)$' --judges gpt5-codex

# Table 2 (LLM candidates, Multi-Step prompt)
python3 analysis/summarize_scores.py --score-dir results/Score --filter '^v6_'
python3 analysis/summarize_scores.py --score-dir results/Score --filter '^r6_'

# Table 4(a): metric-metric correlation (judges averaged, mean-centered)
python3 analysis/correlation.py --judge-average --centered

# Table 4(b): inter-judge agreement per LLM-based metric
python3 analysis/correlation.py --judge-agreement
```

## Consistency between `spec/` and `Score/`

`Score/` is the source of the numbers in the paper (the commands above reproduce
Tables 1, 2 and 4). Recomputing BLEU / ROUGE-L from `spec/` with
`src.eval_spec` reproduces the stored per-task scores exactly for 22 of the 28
spec files. Known exceptions:

- `qwen3_coder_480b` settings 1 and 2: the archived spec files were stored under
  swapped names (`v1`<->`v2`, `r1`<->`r2`). They have been renamed here so that
  each file reproduces the scores with the same name.
- `v1_claude_sonnet45`, `v2_claude_sonnet45`, `v1_gemini25pro`, `v2_gemini25pro`,
  `v6_gemini25pro`, `v6_qwen3_coder_30b`: the archived spec files come from a
  different generation run than the scored one. Their recomputed averages differ
  from the stored ones by up to 0.7 BLEU / 2.4 ROUGE-L points.

Reconstructed RTL for RR Score is not included here, because the archived set
is incomplete for the GPT-5-Codex oracle. Re-running `eval_spec` with
`--metrics rr-score` regenerates it under `outputs/.../rr_rtl/`.
