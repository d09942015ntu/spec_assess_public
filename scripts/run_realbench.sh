#!/usr/bin/env bash
# Table 3(c): RealBench (AES, Hummingbird E203, SD-card controller; 60 modules).
#
# Bottom-up repository pipeline (gen_spec --mode repo): every module gets a spec
# from its own RTL plus its direct children's specs, optionally refined
# (default / rag, as in scripts/run_rag_refinement.sh). RR Score regenerates
# only each module's own RTL from the composite spec, reuses the children
# unchanged, and requires RealBench's Verilator harness to elaborate cleanly.
#
# Requires RealBench under data/RealBench (see README) and Verilator on PATH.
#
#   bash scripts/run_realbench.sh
#   SYSTEMS=aes SETTINGS=plain MODELS=deepseek/deepseek-v4-pro bash scripts/run_realbench.sh
#
# Env:
#   MODELS            default: "google/gemini-3.6-flash anthropic/claude-sonnet-5
#                               deepseek/deepseek-v4-pro minimax/minimax-m3 qwen/qwen3.7-max"
#   SETTINGS          default: "plain default rag"
#   SYSTEMS           default: "aes e203_hbirdv2 sdc"
#   JUDGES            default: "openai/gpt-5.3-codex x-ai/grok-4.5"
#   PROMPT            default: 3_multi_step_repo (Multi-Step + Submodule Integration)
#   RAG_QUERY_SOURCE  generated_spec (paper) | rtl          default: generated_spec
#   DEFAULT_EXAMPLE   default: default_refinement_example
#   OUT               default: outputs/realbench
#   CONFIG            default: config/realbench.yaml
#   FORCE=1, TEXT_METRICS, LLM_METRICS, SKIP_TEXT_METRICS (see scripts/common.sh)

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_api_key

MODELS="${MODELS:-google/gemini-3.6-flash anthropic/claude-sonnet-5 deepseek/deepseek-v4-pro minimax/minimax-m3 qwen/qwen3.7-max}"
SETTINGS="${SETTINGS:-plain default rag}"
SYSTEMS="${SYSTEMS:-aes e203_hbirdv2 sdc}"
JUDGES="${JUDGES:-openai/gpt-5.3-codex x-ai/grok-4.5}"
PROMPT="${PROMPT:-3_multi_step_repo}"
RAG_QUERY_SOURCE="${RAG_QUERY_SOURCE:-generated_spec}"
DEFAULT_EXAMPLE="${DEFAULT_EXAMPLE:-default_refinement_example}"
OUT="${OUT:-outputs/realbench}"
CONFIG="${CONFIG:-config/realbench.yaml}"

if [[ ! -d data/RealBench ]]; then
  echo "data/RealBench not found. See the RealBench section of README.md." >&2
  exit 1
fi
command -v verilator >/dev/null || { echo "verilator not found on PATH" >&2; exit 1; }

REFINE_FLAGS=(--with-rag-refinement --refinement-input rtl_spec --refinement-llm-pick-best
              --top-k 1 --rag-query-source "$RAG_QUERY_SOURCE")

mkdir -p "$OUT/spec" "$OUT/configs"
log "output root: $OUT"

for model in $MODELS; do
  mtag="$(model_tag "$model")"
  for setting in $SETTINGS; do
    case "$setting" in
      plain)   mode=single;          flags=() ;;
      default) mode=default_single;  flags=("${REFINE_FLAGS[@]}") ;;
      rag)     mode=single;          flags=("${REFINE_FLAGS[@]}") ;;
      *) echo "unknown setting: $setting (expected plain|default|rag)" >&2; exit 1 ;;
    esac
    cfg="$OUT/configs/gen_${setting}_${mtag}.yaml"
    derive_config "$CONFIG" "$cfg" \
      "rtl2spec.cloud.model=$model" \
      "rtl2spec.prompt=$PROMPT" \
      "rag.retrieval_mode=$mode" \
      "rag.top_k=1" \
      "rag.query_source=$RAG_QUERY_SOURCE" \
      "rag.default_example_stem=$DEFAULT_EXAMPLE"

    name="realbench_${setting}_${mtag}"
    spec_json="$OUT/spec/${name}.json"
    log "=== $name ($SYSTEMS) ==="
    # shellcheck disable=SC2086
    run_unless_exists "$spec_json" \
      "$PY" -m src.gen_spec --mode repo --dataset realbench --config "$cfg" \
        --repo-systems $SYSTEMS --output "$spec_json" ${flags[@]+"${flags[@]}"}
    # shellcheck disable=SC2086
    evaluate_spec realbench "$spec_json" "$CONFIG" "$OUT" $JUDGES
  done
done

log "done. Summarize with:"
log "  python3 analysis/summarize_scores.py --score-dir $OUT/Score"
