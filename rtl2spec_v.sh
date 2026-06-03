#!/usr/bin/env bash
set -euo pipefail


ROOT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# === Config ===
CONFIG_YAML="$ROOT_DIR/config/paths.yaml"
GEN_SCRIPT="$ROOT_DIR/src/generate.py"
LOG_DIR="$ROOT_DIR/log"
LOG_FILE="$LOG_DIR/rtl2spec_v6_qwen.log"

mkdir -p "$LOG_DIR"


if ! command -v yq >/dev/null 2>&1; then
  echo "❌ yq not found. Please install it:"
  echo "   sudo apt install yq   or   brew install yq"
  exit 1
fi

API_KEY="$(yq -r '.api_key' "$CONFIG_YAML")"

if [[ -z "$API_KEY" || "$API_KEY" == "null" ]]; then
  echo "❌ api_key not found in $CONFIG_YAML"
  exit 1
fi

echo "🔧 Starting generate.py [rtl-to-spec] using nohup..."
echo "📄 Log file: $LOG_FILE"
echo "📁 Script path: $GEN_SCRIPT"
echo "🔑 API key loaded from config/paths.yaml"

nohup python3 -u "$GEN_SCRIPT" \
  --task rtl-to-spec \
  --dataset verilogeval \
  --backend openrouter \
  --api-model qwen/qwen3-coder \
  --api-key "$API_KEY" \
  --num-samples 1 \
  --output-dir generate_spec_v6_qwen \
  > "$LOG_FILE" 2>&1 &

PID=$!

sleep 1

if ps -p "$PID" > /dev/null 2>&1; then
  echo "✅ generate.py is running in background (PID=$PID)"
  echo "📄 Output: $LOG_FILE"
else
  echo "❌ Process exited early. Showing last 60 lines:"
  tail -n 60 "$LOG_FILE"
  exit 1
fi
