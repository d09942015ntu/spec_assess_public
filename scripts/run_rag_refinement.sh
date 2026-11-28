#!/usr/bin/env bash
# Table 3(a)/(b): RAG-based specification refinement (Sec. 3.4 / 4.5) on
# VerilogEval and RTLLM.
#
# Three settings per generator:
#   plain    single-pass RTL->SPEC (Multi-Step prompt), no refinement
#   default  refine the draft with one FIXED reference RTL-spec pair
#            (src/prompts/default_refinement_example_07_*), then the arbiter
#            keeps the draft or the refined spec            -- ablation, no retrieval
#   rag      embed the draft spec (e5-base-v2), retrieve the top-1 RTL-spec pair
#            from VeriThoughts (FAISS), refine, then arbitrate -- full system
#
#   bash scripts/run_rag_refinement.sh
#   SETTINGS="rag" MODELS="qwen/qwen3.6-plus" DATASETS=rtllm bash scripts/run_rag_refinement.sh
#
# Env:
#   DATASETS          default: "verilogeval rtllm"
#   MODELS            default: "deepseek/deepseek-v3.2 meta-llama/llama-4-maverick qwen/qwen3.6-plus"
#   SETTINGS          default: "plain default rag"
#   JUDGES            default: "openai/gpt-5.3-codex z-ai/glm-5"
#   PROMPT            draft prompt, default: 3_multi_step
#   RAG_QUERY_SOURCE  generated_spec (paper) | rtl          default: generated_spec
#   DEFAULT_EXAMPLE   fixed pair stem for "default"         default: default_refinement_example_07
#   OUT               default: outputs/rag_refinement
#   CONFIG            default: config/config.yaml
#   FORCE=1, TEXT_METRICS, LLM_METRICS, SKIP_TEXT_METRICS (see scripts/common.sh)
#
# The first "rag" run downloads VeriThoughts and builds the FAISS index
# (on GPU if available, otherwise CPU).

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_api_key

DATASETS="${DATASETS:-verilogeval rtllm}"
MODELS="${MODELS:-deepseek/deepseek-v3.2 meta-llama/llama-4-maverick qwen/qwen3.6-plus}"
SETTINGS="${SETTINGS:-plain default rag}"
JUDGES="${JUDGES:-openai/gpt-5.3-codex z-ai/glm-5}"
PROMPT="${PROMPT:-3_multi_step}"
RAG_QUERY_SOURCE="${RAG_QUERY_SOURCE:-generated_spec}"
DEFAULT_EXAMPLE="${DEFAULT_EXAMPLE:-default_refinement_example_07}"
OUT="${OUT:-outputs/rag_refinement}"
CONFIG="${CONFIG:-config/config.yaml}"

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

    for ds in $DATASETS; do
      name="${ds}_${setting}_${mtag}"
      spec_json="$OUT/spec/${name}.json"
      log "=== $name ==="
      run_unless_exists "$spec_json" \
        "$PY" -m src.gen_spec --mode dataset --dataset "$ds" --config "$cfg" \
          --output "$spec_json" ${flags[@]+"${flags[@]}"}
      # shellcheck disable=SC2086
      evaluate_spec "$ds" "$spec_json" "$CONFIG" "$OUT" $JUDGES
    done
  done
done

log "done. Summarize with:"
log "  python3 analysis/summarize_scores.py --score-dir $OUT/Score"
