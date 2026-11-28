#!/usr/bin/env bash
# Shared helpers, sourced by scripts/run_*.sh. Not meant to be run directly.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python3}"

# Load OPENROUTER_API_KEY (and anything else) from .env if present.
if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$ROOT/.env"
  set +a
fi

log() { echo "[$(date '+%H:%M:%S')] $*"; }

require_api_key() {
  if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "OPENROUTER_API_KEY is not set. Export it or add it to $ROOT/.env" >&2
    exit 1
  fi
}

# Short, filesystem-safe tag for a model id: "anthropic/claude-sonnet-4.5" -> "claude-sonnet-4.5"
model_tag() {
  local t="${1##*/}"
  t="${t%%:*}"
  echo "${t//[^A-Za-z0-9._-]/_}"
}

# derive_config BASE OUT key=value ...   (see scripts/make_config.py)
derive_config() {
  "$PY" scripts/make_config.py "$@"
}

# evaluate_spec DATASET SPEC_JSON BASE_CFG OUT_DIR JUDGE [JUDGE ...]
#
# Scores one generated-spec JSON:
#   * text/semantic metrics once      -> OUT_DIR/Score/scores_<Metric>/<name>.json
#   * LLM metrics once per judge model -> OUT_DIR/Score/scores_<Metric>_<judge>/<name>.json
# Each judge model is used for GPT Score, GPT-RTL Score *and* as the RR Score
# reconstruction oracle, as in the paper.
#
# Env: TEXT_METRICS (default "text"), LLM_METRICS (default "llm"),
#      SKIP_TEXT_METRICS=1 to skip the first step.
evaluate_spec() {
  local dataset="$1" spec_json="$2" base_cfg="$3" out="$4"
  shift 4
  local name
  name="$(basename "$spec_json" .json)"

  if [[ "${SKIP_TEXT_METRICS:-0}" != 1 ]]; then
    log "eval [${TEXT_METRICS:-text}] $name"
    "$PY" -m src.eval_spec --mode dataset --dataset "$dataset" \
      --generated-spec "$spec_json" --metrics "${TEXT_METRICS:-text}" \
      --config "$base_cfg" --score-dir "$out/Score"
  fi

  local judge jtag jcfg
  for judge in "$@"; do
    jtag="$(model_tag "$judge")"
    jcfg="$out/configs/judge_${jtag}_$(basename "$base_cfg")"
    derive_config "$base_cfg" "$jcfg" \
      "metric.gpt_score.cloud.model=$judge" \
      "metric.gpt_rtl_score.cloud.model=$judge" \
      "spec2rtl.cloud.model=$judge"
    log "eval [${LLM_METRICS:-llm}] judge=$jtag $name"
    "$PY" -m src.eval_spec --mode dataset --dataset "$dataset" \
      --generated-spec "$spec_json" --metrics "${LLM_METRICS:-llm}" \
      --config "$jcfg" --score-dir "$out/Score" --judge-tag "$jtag" \
      --rr-rtl-dir "$out/rr_rtl"
  done
}

# Run a command unless OUTPUT already exists (set FORCE=1 to regenerate).
run_unless_exists() {
  local output="$1"
  shift
  if [[ -s "$output" && "${FORCE:-0}" != 1 ]]; then
    log "skip (exists): $output"
    return 0
  fi
  "$@"
}
