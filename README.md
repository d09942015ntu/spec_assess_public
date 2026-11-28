# SpecAssess

Code for **SpecAssess: Assessing and Enhancing Large Language Models for RTL Design
Specification Generation**, which extends the ICLAD 2026 paper *Assessing Large
Language Models in Generating RTL Design Specifications* (arXiv:2512.00045).

SpecAssess studies **RTL-to-specification** generation: given Verilog RTL, an LLM
writes a functional specification from which an engineer could re-implement
functionally equivalent RTL. The repository contains:

- **Spec generation** with the three prompt designs of the paper (Minimal,
  Specification-Aware, Multi-Step Reasoning), for single modules and for whole
  repositories, generated bottom-up.
- **Evaluation** with seven metrics: BLEU, ROUGE-L, BERTScore-R, SBCS, GPT Score,
  **GPT-RTL Score** and **RTL-Reconstruction (RR) Score**. RR Score regenerates RTL
  from the spec alone and simulates it against the benchmark testbench.
- **RAG refinement**: the draft spec is used to retrieve a reference RTL-spec pair
  from VeriThoughts. An LLM rewrites the draft with that reference, and an arbiter
  keeps the better of the draft and the refined version.
- **Analysis** scripts and the scores behind Tables 1, 2 and 4.

Benchmarks: VerilogEval-V2 (156 tasks), RTLLM-2.0 (50 tasks), and RealBench
(60 modules from the AES, E203 and SD-card systems).

---

## Paper-to-code map

| Paper | What | Code |
|---|---|---|
| Sec. 3.2, Fig. 1a–c | Minimal / Spec-Aware / Multi-Step prompts | `src/prompts/1_minimal.txt`, `2_spec_aware.txt`, `3_multi_step.txt` |
| Sec. 3.3.1 | BLEU, ROUGE-L, BERTScore-R, SBCS | `src/metric/{bleu,rouge_l,bert_score,sbcs}.py` |
| Sec. 3.3.2 | GPT Score | `src/metric/gpt_score.py`, `src/prompts/gpt_score.txt` |
| Sec. 3.3.2, Fig. 2 | GPT-RTL Score | `src/metric/gpt_rtl_score.py`, `src/prompts/gpt_rtl_score.txt` |
| Sec. 3.3.3 | RR Score (oracle Spec→RTL + simulation) | `src/metric/rr_score.py`, `src/task/spec2rtl.py`, `src/dataset/*.py` |
| Sec. 3.4, Fig. 3 | RAG refinement pipeline | `src/gen_spec.py --with-rag-refinement` |
| Sec. 3.4, Sec. 4.1.3 | Retrieval (VeriThoughts, e5-base-v2, FAISS, draft truncated to 4000 chars) | `src/rag/retriever.py` |
| Sec. 3.4, Fig. 4 | Refinement prompt | `src/task/spec_refinement.py`, `src/prompts/spec_refinement.txt` |
| Sec. 3.4, Fig. 5 | Draft-vs-refined arbiter | `src/task/spec_pick_judge.py`, `src/prompts/spec_draft_vs_refined_judge.txt` |
| Sec. 4.1.2 | RealBench bottom-up generation + Verilator check | `src/gen_spec.py --mode repo`, `src/repo_rtl.py`, `src/repo_spec.py`, `src/dataset/realbench.py`, `src/prompts/3_multi_step_repo.txt`, `spec2rtl_repo.txt` |
| Table 1 | Prompt study | `scripts/run_prompt_study.sh` |
| Table 2 | LLM candidates, two judges | `scripts/run_llm_benchmark.sh` |
| Table 3a/b | Plain / Default / RAG on VerilogEval, RTLLM | `scripts/run_rag_refinement.sh` |
| Table 3c | Plain / Default / RAG on RealBench | `scripts/run_realbench.sh` |
| Table 4 | Metric-metric and judge-judge correlation | `analysis/correlation.py` |
| Tables 1–3 | Averaging per-task scores | `analysis/summarize_scores.py` |

---

## Installation

Requirements: Python ≥ 3.10, [Icarus Verilog](https://steveicarus.github.io/iverilog/)
(`iverilog`, `vvp`), and an [OpenRouter](https://openrouter.ai/) API key.
RealBench additionally needs [Verilator](https://www.veripool.org/verilator/).

```bash
git clone https://github.com/d09942015ntu/spec_assess_public.git
cd spec_assess_public
bash setup.sh          # pip install, NLTK data, iverilog, unzip data.zip, create .env
```

Then add your key to `.env`:

```bash
OPENROUTER_API_KEY=sk-or-...
```

The `scripts/*.sh` load `.env` automatically. If you run `python -m src...`
directly, `export OPENROUTER_API_KEY=...` first.

`setup.sh` installs into the active Python environment; create a venv or conda env
first if you want isolation. A GPU is optional. It speeds up BERTScore, SBCS and
building the RAG index, and everything falls back to CPU when CUDA is unavailable.

---

## Quick start

All commands run from the repository root.

```bash
# 1. RTL -> spec for one file (Multi-Step Reasoning prompt)
python -m src.gen_spec --mode single --file examples/adder_16bits.v --prompt 3_multi_step

# 2. RTL -> spec for a whole benchmark
python -m src.gen_spec --mode dataset --dataset rtllm --prompt 3_multi_step \
    --output outputs/spec/rtllm_3_multi_step.json

# 3. Evaluate it: text metrics, GPT Score, GPT-RTL Score and RR Score
python -m src.eval_spec --mode dataset --dataset rtllm \
    --generated-spec outputs/spec/rtllm_3_multi_step.json --metrics all

# 4. Same generation followed by RAG refinement and the arbiter
python -m src.gen_spec --mode dataset --dataset rtllm --prompt 3_multi_step \
    --with-rag-refinement --refinement-input rtl_spec --refinement-llm-pick-best --top-k 1 \
    --output outputs/spec/rtllm_rag.json

# 5. Average the per-task scores into a table
python analysis/summarize_scores.py --score-dir outputs/Score
```

`--metrics` takes a comma-separated list (`bleu,rouge-l,rr-score`) or one of the
groups `all`, `text` (no API calls) and `llm`.

Other entry points:

```bash
python -m src.gen_rtl    --mode dataset --dataset verilogeval   # golden spec -> RTL
python -m src.gen_verify --mode dataset --dataset verilogeval \
    --input data/VerilogEval/golden/golden_rtl.json             # simulate an RTL JSON
python -m src.eval_spec  --mode single --golden a.txt --generated b.txt --metrics bleu,rouge-l
```

Each module documents its full CLI under `--help`.

---

## Reproducing the paper

The experiment scripts run sequentially and are resumable: existing spec files are
reused unless `FORCE=1`. All their parameters are environment variables listed at
the top of each script. For long runs use `nohup bash scripts/... > run.log 2>&1 &`.

| Table | Command | Default models |
|---|---|---|
| 1 | `bash scripts/run_prompt_study.sh` | Gemini-2.5-Pro, Claude-Sonnet-4.5, Qwen3-Coder-480B × 3 prompts; judge GPT-5-Codex |
| 2 | `bash scripts/run_llm_benchmark.sh` | 8 generators; judges GPT-5-Codex and GLM-5 |
| 3a/b | `bash scripts/run_rag_refinement.sh` | DeepSeek-V3.2, Llama-4-Maverick, Qwen3.6-Plus; judges GPT-5.3-Codex and GLM-5 |
| 3c | `bash scripts/run_realbench.sh` | Gemini-3.6-Flash, Claude-Sonnet-5, DeepSeek-V4-Pro, MiniMax-M3, Qwen3.7-Max; judges GPT-5.3-Codex and Grok-4.5 |
| 4 | `python analysis/correlation.py --judge-average --centered --judge-agreement` | uses Table 2 scores |

Examples:

```bash
# One generator, one benchmark, only the RAG setting
SETTINGS=rag MODELS=qwen/qwen3.6-plus DATASETS=rtllm bash scripts/run_rag_refinement.sh

# Only RR Score, with a single oracle
SKIP_TEXT_METRICS=1 LLM_METRICS=rr-score JUDGES=openai/gpt-5-codex bash scripts/run_llm_benchmark.sh
```

For every LLM-based metric, each model in `JUDGES` serves as the GPT Score judge,
the GPT-RTL Score judge and the RR Score reconstruction oracle, and its results are
stored separately (see the output layout below).

> **Model ids.** The default model lists use OpenRouter ids. `qwen/qwen3-coder`,
> `qwen/qwen3.6-plus`, `deepseek/deepseek-v3.2`, `deepseek/deepseek-v4-pro`,
> `openai/gpt-5-codex` and `openai/gpt-5.3-codex` are the ids used for the paper runs.
> The others are best guesses (e.g. `z-ai/glm-5`, `x-ai/grok-4.5`,
> `minimax/minimax-m3`). Check them on <https://openrouter.ai/models> and
> override `MODELS` / `JUDGES` as needed.

### Results without API calls

`results/` contains the generated specs and per-task scores for Tables 1, 2 and 4.
They reproduce the published numbers:

```bash
python analysis/summarize_scores.py --score-dir results/Score --filter '^v6_'   # Table 2, VerilogEval
python analysis/summarize_scores.py --score-dir results/Score --filter '^r6_'   # Table 2, RTLLM
python analysis/correlation.py --judge-average --centered                      # Table 4(a)
python analysis/correlation.py --judge-agreement                               # Table 4(b)
```

See [`results/README.md`](results/README.md) for the file naming (`v1`/`v2`/`v6` =
Minimal / Spec-Aware / Multi-Step) and known caveats.

### Output layout

```
outputs/<experiment>/
├── spec/      <dataset>_<prompt|setting>_<model>.json   generated specs
├── Score/     scores_<Metric>/<run>.json                text/semantic metrics
│              scores_<Metric>_<judge>/<run>.json        GPT Score, GPT-RTL Score, RR Score
├── rr_rtl/    <judge>/<run>.json                        RTL reconstructed by the oracle
└── configs/   per-run configs derived from config/*.yaml
```

Each score file maps `task_id -> score`. `results/Score` uses the same layout,
so the analysis scripts work on both.

---

## Configuration

`config/config.yaml` (VerilogEval / RTLLM) and `config/realbench.yaml` (RealBench)
have one block per LLM role:

| Block | Role |
|---|---|
| `rtl2spec` | spec generator; `prompt` = `1_minimal` \| `2_spec_aware` \| `3_multi_step` |
| `spec2rtl` | RR Score reconstruction oracle |
| `metric.gpt_score`, `metric.gpt_rtl_score` | LLM judges |
| `spec_refinement` | refiner and arbiter prompts; with no `cloud:` block they reuse the generator model (paper setting) |
| `rag` | corpus, embedder, `top_k`, `query_source`, `retrieval_mode` |

Every block supports `mode: cloud` (OpenRouter or any OpenAI-compatible API via
`api.base_url`) or `mode: local` (a HuggingFace model directory). The scripts write
per-run copies with model overrides via `scripts/make_config.py`, so the base files
stay unchanged.

Notable options:

- `metric.gpt_rtl_score.reference`: `golden_spec` (default; Fig. 2) compares with
  the golden spec, and `golden_rtl` compares with the reference RTL instead.
- `rag.query_source`: `generated_spec` (default; the paper embeds the draft spec)
  or `rtl`.
- `rag.retrieval_mode`: `single` (FAISS top-k, the *RAG* setting) or
  `default_single` (fixed pair `src/prompts/<default_example_stem>_{spec.txt,rtl.v}`,
  the *Default* ablation). `src/gen_spec.py` documents further experimental modes
  (`hybrid_*`, `random_*`) that the paper does not use.

The first RAG run downloads `wilyub/VeriThoughtsTrainSet` and `intfloat/e5-base-v2`
from Hugging Face and builds the FAISS index in memory.

---

## Data

`data.zip` unpacks to:

```
data/
├── VerilogEval/
│   ├── golden/golden_rtl.json, golden_spec.json    {task_id: text}
│   └── original/<task_id>/{prompt.txt, ref.sv, test.sv}
└── RTLLM/
    ├── golden/golden_rtl.json, golden_spec.json
    └── original/<task_id>/{design_description.txt, verified_<task_id>.v, testbench.v, ...}
```

Pass criteria: VerilogEval passes when the simulation reports
`Total mismatched samples is 0`; RTLLM passes when it prints `Your Design Passed`.
With Icarus Verilog 12, the golden RTL itself passes 155/156 VerilogEval and 46/50
RTLLM testbenches. The rest fail for benchmark or simulator reasons (e.g.
unsupported `break` statements), which bounds the achievable RR Score. Run the
check yourself with `python -m src.gen_verify --mode dataset --dataset rtllm --input data/RTLLM/golden/golden_rtl.json`.

### RealBench

RealBench is not bundled. Get it from the
[RealBench repository](https://github.com/IPRC-DIP/RealBench) and arrange it as:

```
data/RealBench/
├── golden/golden_rtl.json, golden_spec.json    {design: text}  (or directly under data/RealBench/)
└── <system>/<design>/...                       RTL sources
    └── verification/                            Verilator harness (<design>_top.sv placeholder, Makefile)
```

with systems `aes`, `e203_hbirdv2` and `sdc`. The module DAG is rebuilt from the
RTL at run time (`repo.rebuild_manifest: true`). To inspect it, run
`python scripts/export_realbench_architecture_artifacts.py`, which writes
manifests, tables and Mermaid graphs to `outputs/analysis/`.

---

## Repository layout

```
config/         config.yaml, realbench.yaml, requirements.txt
data.zip        VerilogEval-V2 and RTLLM-2.0 (golden specs/RTL, testbenches)
src/
  gen_spec.py     RTL -> spec (single | dataset | repo), optional RAG refinement + arbiter
  eval_spec.py    all metrics; writes per-task score files
  gen_rtl.py      spec -> RTL
  gen_verify.py   simulate RTL against benchmark testbenches
  backend/        OpenRouter / OpenAI-compatible and local HuggingFace backends
  dataset/        VerilogEval, RTLLM (iverilog) and RealBench (Verilator) loaders/simulators
  metric/         metric implementations + MetricFactory
  task/           RTL2Spec, Spec2RTL, refinement, arbiter (and the experimental RAG judge)
  rag/            VeriThoughts retriever (FAISS)
  prompts/        every prompt used in the paper
  repo_rtl.py, repo_spec.py   RealBench module DAG + bottom-up spec composition
scripts/        experiment drivers (one per table) + helpers
analysis/       summarize_scores.py (Tables 1-3), correlation.py (Table 4)
results/        paper specs + per-task scores (Tables 1, 2, 4)
examples/       small RTL/spec pairs for single-file mode
docs/           ARCHITECTURE.md: layering, JSON contracts, extending datasets/metrics
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for how to add a dataset, a
metric or a backend.

---

## Citation

```bibtex
@inproceedings{chang2026specassess,
  title     = {Assessing Large Language Models in Generating {RTL} Design Specifications},
  author    = {Chang, Fu-Chieh and Huang, Hung-Ming and Yang, Yu-Hsin and Hsu, Yun-Chia and
               Lin, Yin-Yu and Tsai, Ming-Fang and Yang, Chun-Chih and Wu, Pei-Yuan},
  booktitle = {IEEE International Conference on LLM-Aided Design (ICLAD)},
  year      = {2026}
}
```
