#!/usr/bin/env bash
set -euo pipefail

# ==============================
# Dataset argument
# ==============================
if [[ $# -ne 1 ]]; then
  echo "Usage: $0 {rtllm|verilogeval}"
  exit 1
fi

DATASET="$1"

if [[ "$DATASET" != "rtllm" && "$DATASET" != "verilogeval" ]]; then
  echo "❌ Invalid dataset: $DATASET"
  echo "   Must be one of: rtllm, verilogeval"
  exit 1
fi

# ==============================
# Project root
# ==============================
ROOT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# ==============================
# Scripts
# ==============================
GEN_SCRIPT="$ROOT_DIR/src/generate.py"
VERIFY_SCRIPT="$ROOT_DIR/src/verify.py"
GPT_SCORE_SCRIPT="$ROOT_DIR/src/gpt_score.py"
CONFIG_YAML="$ROOT_DIR/config/paths.yaml"

# ==============================
# Dataset-dependent spec input
# ==============================
if [[ "$DATASET" == "rtllm" ]]; then
  INPUT_BASE="$ROOT_DIR/data/RTLLM/generation"
else
  INPUT_BASE="$ROOT_DIR/data/VerilogEval/generation"
fi

# ==============================
# RTL output base 
# ==============================
if [[ "$DATASET" == "rtllm" ]]; then
  RTL_BASE="$ROOT_DIR/generate_RTLcode/RTLLM"
else
  RTL_BASE="$ROOT_DIR/generate_RTLcode/VerilogEval"
fi

# ==============================
# Logs
# ==============================
LOG_DIR="$ROOT_DIR/log"
mkdir -p "$LOG_DIR"
mkdir -p "$RTL_BASE"

# ==============================
# yq + API key
# ==============================
if ! command -v yq >/dev/null 2>&1; then
  echo "❌ yq not found"
  exit 1
fi

API_KEY="$(yq -r '.api_key' "$CONFIG_YAML")"
if [[ -z "$API_KEY" || "$API_KEY" == "null" ]]; then
  echo "❌ api_key not found in $CONFIG_YAML"
  exit 1
fi

export OPENROUTER_API_KEY="$API_KEY"

echo "📦 Dataset     : $DATASET"
echo "📁 Spec input  : $INPUT_BASE"
echo "📁 RTL output  : $RTL_BASE"

# ==============================
# Loop over all spec folders
# ==============================
for SPEC_DIR in "$INPUT_BASE"/*; do
  [[ -d "$SPEC_DIR" ]] || continue

  SPEC_NAME="$(basename "$SPEC_DIR")"
  RTL_NAME="$(echo "$SPEC_NAME" | sed 's/spec/rtlcode/g')"
  RTL_DIR="$RTL_BASE/$RTL_NAME"


  GEN_LOG="$LOG_DIR/spec2rtl_${DATASET}_${SPEC_NAME}.log"
  VERIFY_LOG="$LOG_DIR/verify_${DATASET}_${SPEC_NAME}.log"
  GPT_LOG="$LOG_DIR/gptscore_${DATASET}_${SPEC_NAME}.log"

  echo ""
  echo "========================================"
  echo "🚀 Processing: $SPEC_NAME"
  echo "   Spec dir : $SPEC_DIR"
  echo "   RTL dir  : $RTL_DIR"
  echo "========================================"

  mkdir -p "$RTL_DIR"

  # ------------------------------
  # Step 1: Spec → RTL
  # ------------------------------
  nohup python3 -u "$GEN_SCRIPT" \
    --task spec-to-rtl \
    --dataset "$DATASET" \
    --backend openrouter \
    --api-model qwen/qwen3-coder \
    --api-key $API_KEY\
    --num-samples 1 \
    --input-folder "$SPEC_DIR" \
    --output-dir "$RTL_DIR" \
    --reasoning \
    > "$GEN_LOG" 2>&1 &

  PID=$!
  sleep 1
  ps -p "$PID" >/dev/null || { tail -n 40 "$GEN_LOG"; exit 1; }
  wait "$PID"

  echo "✅ Spec → RTL finished for $SPEC_NAME"

  # ------------------------------
  # Step 2: Verify
  # ------------------------------
  python3 "$VERIFY_SCRIPT" \
    --dataset "$DATASET" \
    --tests-dir "$RTL_DIR" \
    > "$VERIFY_LOG" 2>&1

  echo "✅ Verification finished for $SPEC_NAME"

  # ------------------------------
  # Step 3: GPT score
  # ------------------------------
  python3 "$GPT_SCORE_SCRIPT" \
    --dataset "$DATASET" \
    --spec-folder "$SPEC_DIR" \
    --api-key $API_KEY\
    --api-model qwen/qwen3-coder\
    > "$GPT_LOG" 2>&1

  echo "✅ GPT score finished for $SPEC_NAME"

done

echo ""
echo "🎉 All folders processed for dataset: $DATASET"
