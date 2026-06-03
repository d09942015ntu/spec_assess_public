#!/usr/bin/env bash
set -e

echo "========================================"
echo "   Setup Script: Install + Preprocess"
echo "========================================"

PYTHON=python3

# ----------------------------------------
# Step 0: Resolve ROOT directory
# ----------------------------------------
ROOT_DIR=$(dirname "$(realpath "$0")")   
CONFIG_PATH="$ROOT_DIR/config/paths.yaml"

echo "Using project root: $ROOT_DIR"

# ----------------------------------------
# Step 1: Install Python packages
# ----------------------------------------
echo ""
echo ">>> Step 1: Installing packages from requirements.txt"
echo "----------------------------------------"

if [ ! -f "$ROOT_DIR/config/requirements.txt" ]; then
    echo "ERROR: requirements.txt not found!"
    exit 1
fi

$PYTHON -m pip install --upgrade pip
$PYTHON -m pip install -r "$ROOT_DIR/config/requirements.txt"

# ----------------------------------------
# Step 1.5: Install Icarus Verilog (iverilog + vvp)
# ----------------------------------------
echo ""
echo ">>> Step 1.5: Installing Icarus Verilog (iverilog + vvp)"
echo "----------------------------------------"

if command -v iverilog >/dev/null 2>&1; then
    echo "✔ iverilog already installed: $(iverilog -V | head -n 1)"
else
    echo "iverilog not found, installing..."

    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        sudo apt update
        sudo apt install -y iverilog
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        if ! command -v brew >/dev/null 2>&1; then
            echo "ERROR: Homebrew not found. Please install brew first."
            exit 1
        fi
        brew install icarus-verilog
    else
        echo "ERROR: Unsupported OS. Please install iverilog manually."
        exit 1
    fi
fi


if ! command -v vvp >/dev/null 2>&1; then
    echo "ERROR: vvp not found after installation!"
    exit 1
fi

echo "✔ Icarus Verilog ready:"
iverilog -V | head -n 1
vvp -V | head -n 1


# ----------------------------------------
# Step 2: Run Preprocessing Scripts
# ----------------------------------------
echo ""
echo ">>> Step 2: Generating golden files"
echo "----------------------------------------"

PREP_R="$ROOT_DIR/src/prepData_r.py"
PREP_V="$ROOT_DIR/src/prepData_v.py"

if [ ! -f "$PREP_R" ]; then
    echo "ERROR: prepData_r.py not found at $PREP_R"
    exit 1
fi

if [ ! -f "$PREP_V" ]; then
    echo "ERROR: prepData_v.py not found at $PREP_V"
    exit 1
fi

echo "Running RTLLM preprocessing..."
$PYTHON "$PREP_R"

echo "Running VerilogEval preprocessing..."
$PYTHON "$PREP_V"


echo ""
echo "========================================"
echo " Setup Completed Successfully!"
echo " Golden spec/rtl files are ready."
echo "========================================"

#chmod +x ./setup.sh
#sed -i 's/\r$//' setup.sh
#./setup.sh
