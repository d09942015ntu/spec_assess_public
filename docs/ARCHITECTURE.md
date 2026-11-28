# SpecAssess codebase architecture

This document aligns the **SpecAssess** paper (RTL→spec generation, prompting, GPT-RTL Score, RR Score) with this repository’s layering. Use it when adding features so extensions stay consistent.

## Layering

| Layer | Responsibility | Extension point |
|--------|----------------|-----------------|
| **Config** | `paths`, `rtl2spec`, `spec2rtl`, `metric.*`, `api` | [`config/config.yaml`](../config/config.yaml) via [`src/utils.py`](../src/utils.py) `load_config` |
| **Backend** | Cloud (OpenRouter-compatible) or local (`transformers`) | [`BackendFactory`](../src/backend/factory.py) |
| **Tasks** | `Task.run(text) -> str` for RTL2Spec / Spec2RTL | [`src/task/`](../src/task/) |
| **Prompts** | RTL2Spec prompt files; judge prompts for metrics | [`src/prompts/`](../src/prompts/) |
| **Datasets** | Load RTL; simulator verification per benchmark | [`DatasetFactory`](../src/dataset/factory.py), subclasses set `_FOLDER` |
| **Metrics** | `SpecMetric.compute` / `compute_batch` | [`MetricFactory`](../src/metric/factory.py) |

End-to-end flow: `gen_spec` → `eval_spec` (optional LLM metrics + `rr-score`) → optional `gen_rtl` → `gen_verify`.

## SpecAssess mapping

- **Prompting** (`1_minimal`, `2_spec_aware`, `3_multi_step` = Fig. 1a-c; `3_multi_step_repo` for RealBench): files under `src/prompts/`; selected via `gen_spec --prompt` or `rtl2spec.prompt` in config.
- **GPT-RTL Score**: [`src/metric/gpt_rtl_score.py`](../src/metric/gpt_rtl_score.py) + `metric.gpt_rtl_score` in config (`reference: golden_spec` = Fig. 2).
- **RAG refinement**: [`src/rag/retriever.py`](../src/rag/retriever.py) (VeriThoughts + e5-base-v2 + FAISS), [`src/task/spec_refinement.py`](../src/task/spec_refinement.py) (Fig. 4), [`src/task/spec_pick_judge.py`](../src/task/spec_pick_judge.py) (arbiter, Fig. 5); wired in `gen_spec --with-rag-refinement --refinement-llm-pick-best`.
- **Repository mode (RealBench)**: [`src/repo_rtl.py`](../src/repo_rtl.py) builds the module DAG, [`src/repo_spec.py`](../src/repo_spec.py) composes bottom-up specs; `gen_spec --mode repo`.
- **RR Score**: [`src/metric/rr_score.py`](../src/metric/rr_score.py) uses `spec2rtl` config and `Dataset.verify_single`.

## JSON and CLI contracts (do not break without updating all consumers)

### `gen_spec` (dataset mode)

Output: a **JSON list** of objects:

```json
[
  {
    "task_id": "...",
    "rtl": "...",
    "generated_spec": "..."
  }
]
```

See [`src/gen_spec.py`](../src/gen_spec.py).

### `eval_spec` input (`--generated-spec`)

Accepts:

- **dict**: `{ "task_id": "spec text", ... }` (same shape as `data/<Dataset>/golden/golden_spec.json`), or  
- **list**: `[{ "task_id": "...", "generated_spec": "..." }, ...]` (`gen_spec` output).

Normalization: [`_normalise_generated`](../src/eval_spec.py).

### `rr-score` (dataset mode)

Requires **`--dataset`** so testbenches can be resolved. Reconstructed RTL is written to `outputs/rr_rtl/<generated_spec_stem>.json`.

### Dataset registration

1. Implement subclass of `Dataset` with `_FOLDER` set.
2. Register in [`DatasetFactory._registry`](../src/dataset/factory.py).
3. Golden paths for `--dataset` use [`DatasetFactory.data_folder`](../src/dataset/factory.py) — **do not** duplicate folder-name maps elsewhere.

### Metric registration

1. Subclass `SpecMetric` in `src/metric/<name>.py`.
2. Add an entry to [`MetricFactory._REGISTRY`](../src/metric/factory.py).
3. LLM metrics (`gpt-score`, `gpt-rtl-score`): follow existing `eval_spec` wiring — `MetricFactory.from_name(..., config_path=...)`, sequential `compute_batch` where applicable.

## Config split (avoid hard-coding API usage)

| YAML block | Used by |
|------------|---------|
| `rtl2spec` | RTL→spec generation (`gen_spec`, `RTL2SpecTask`) |
| `spec2rtl` | Spec→RTL and RR Score reconstruction |
| `metric.gpt_score` | GPT Score (spec vs golden spec) |
| `metric.gpt_rtl_score` | GPT-RTL Score |
| `api` | Shared `base_url`, defaults, `judge_model` fallback |

Prefer new LLM-backed features through **new keys under `metric.*` or task sections**, not ad-hoc API calls in scripts.
