#!/usr/bin/env bash
# Single-pass RTL->SPEC generation + evaluation on VerilogEval / RTLLM.
#
# For every (dataset, model, prompt):
#   1. src.gen_spec  : generate one spec per task       -> $OUT/spec/<ds>_<prompt>_<model>.json
#   2. src.eval_spec : BLEU / ROUGE-L / BERTScore-R / SBCS, then GPT Score,
#                      GPT-RTL Score and RR Score once per judge in $JUDGES
#                                                       -> $OUT/Score/scores_<Metric>[_<judge>]/
#
# Usually called through scripts/run_prompt_study.sh (Table 1) or
# scripts/run_llm_benchmark.sh (Table 2), which only set different defaults.
#
# Env (space-separated lists):
#   DATASETS   default: "verilogeval rtllm"
#   MODELS     generator models (OpenRouter ids)       default: "qwen/qwen3-coder"
#   PROMPTS    1_minimal | 2_spec_aware | 3_multi_step default: "3_multi_step"
#   JUDGES     judge + RR-oracle models                default: "openai/gpt-5-codex"
#   OUT        output root                             default: outputs/assessment
#   CONFIG     base config                             default: config/config.yaml
#   FORCE=1    regenerate specs that already exist
#   TEXT_METRICS / LLM_METRICS / SKIP_TEXT_METRICS     see scripts/common.sh

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_api_key

DATASETS="${DATASETS:-verilogeval rtllm}"
MODELS="${MODELS:-qwen/qwen3-coder}"
PROMPTS="${PROMPTS:-3_multi_step}"
JUDGES="${JUDGES:-openai/gpt-5-codex}"
OUT="${OUT:-outputs/assessment}"
CONFIG="${CONFIG:-config/config.yaml}"

mkdir -p "$OUT/spec" "$OUT/configs" "$OUT/logs"
log "output root: $OUT"

for model in $MODELS; do
  mtag="$(model_tag "$model")"
  gen_cfg="$OUT/configs/gen_${mtag}.yaml"
  derive_config "$CONFIG" "$gen_cfg" "rtl2spec.cloud.model=$model"

  for ds in $DATASETS; do
    for prompt in $PROMPTS; do
      name="${ds}_${prompt}_${mtag}"
      spec_json="$OUT/spec/${name}.json"
      log "=== $name ==="
      run_unless_exists "$spec_json" \
        "$PY" -m src.gen_spec --mode dataset --dataset "$ds" \
          --prompt "$prompt" --config "$gen_cfg" --output "$spec_json"
      # shellcheck disable=SC2086
      evaluate_spec "$ds" "$spec_json" "$CONFIG" "$OUT" $JUDGES
    done
  done
done

log "done. Summarize with:"
log "  python3 analysis/summarize_scores.py --score-dir $OUT/Score"
