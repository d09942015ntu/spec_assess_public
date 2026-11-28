#!/usr/bin/env bash
# One-shot setup: Python packages, NLTK data, Icarus Verilog, benchmark data, .env.
#
#   bash setup.sh            # install into the current Python environment
#   PYTHON=python3.11 bash setup.sh
#
# Verilator is only needed for RealBench and is not installed here
# (brew install verilator / apt install verilator).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"

step() { echo; echo ">>> $*"; }

step "Python packages (config/requirements.txt)"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r config/requirements.txt

step "NLTK data"
"$PYTHON" - <<'EOF'
import nltk
for pkg in ("punkt", "punkt_tab"):
    nltk.download(pkg, quiet=True)
print("NLTK data ready")
EOF

step "Icarus Verilog (iverilog + vvp) for VerilogEval / RTLLM simulation"
if command -v iverilog >/dev/null 2>&1; then
  echo "found: $(iverilog -V 2>&1 | head -n 1)"
elif [[ "$OSTYPE" == darwin* ]] && command -v brew >/dev/null 2>&1; then
  brew install icarus-verilog
elif command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update && sudo apt-get install -y iverilog
else
  echo "Please install Icarus Verilog manually (iverilog and vvp must be on PATH)." >&2
  exit 1
fi

step "Benchmark data"
if [[ -f data/VerilogEval/golden/golden_rtl.json && -f data/RTLLM/golden/golden_rtl.json ]]; then
  echo "data/ already unpacked"
else
  unzip -q -o data.zip
  echo "unpacked data.zip -> data/VerilogEval, data/RTLLM"
fi

step "API key file"
if [[ -f .env ]]; then
  echo ".env exists"
else
  cp .env.example .env
  echo "created .env - put your OpenRouter key in it"
fi

step "Smoke test"
"$PYTHON" -m src.gen_verify --mode single --dataset verilogeval --task-id Prob001_zero \
  --file data/VerilogEval/original/Prob001_zero/ref.sv >/dev/null \
  && echo "golden RTL of Prob001_zero passes its testbench"
"$PYTHON" -m src.eval_spec --mode single --metrics bleu,rouge-l \
  --golden examples/adder_16bits.txt --generated examples/adder_16bits.txt

echo
echo "Setup complete. Next: edit .env, then see README.md (Quick start)."
