
# ==========================================================
# Dataset: VerilogEval
# Function: Preprocess golden_spec and golden_rtl
# Input: original data folder
# Output: 1. golden_spec.json 2. golden_rtl.json
# ==========================================================

import os
import json
import re

# ==== Load paths.yaml ====
import os
import yaml

# exact config path
CONFIG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "config", "paths.yaml")
)

print(f"{CONFIG_PATH}")

with open(CONFIG_PATH, "r") as f:
    PATHS = yaml.safe_load(f)

ROOT = PATHS["root"]

def P(key: str):
    return PATHS[key].replace("${root}", ROOT)


# === Paths ===
base_dir = P("VerilogEval_original")
output_spec = os.path.join(P("VerilogEval_golden"), "golden_spec.json")
output_rtl = os.path.join(P("VerilogEval_golden"), "golden_rtl.json")



def process_verilogeval():
    golden_spec = {}
    golden_rtl = {}

    # Process each "ProbXXX" folder
    for folder_name in sorted(os.listdir(base_dir)):
        if not folder_name.startswith("Prob"):
            continue

        folder_path = os.path.join(base_dir, folder_name)

        # Get Prob index
        # prob_num = re.findall(r"\d+", folder_name)
        # prob_id = int(prob_num[0]) if prob_num else folder_name
        prob_id = folder_name

        # ---- Golden SPEC: Process prompt.txt to golden spec ----
        prompt_path = os.path.join(folder_path, "prompt.txt")
        if os.path.isfile(prompt_path):
            with open(prompt_path, "r", encoding="utf-8") as f:
                content = f.read().strip()

            # Keep after first '-'
            match = re.search(r"(^|\n)\s*-\s", content)
            if match:
                start_index = match.start()
                spec_text = content[start_index:].strip()
            else:
                spec_text = content.strip()

            # Remove empty row 
            spec_text = re.sub(r"\n{2,}", "\n", spec_text)
            golden_spec[prob_id] = spec_text
        else:
            print(f"Can't find prompt.txt : {prompt_path}")

        # ---- Golden RTL: Copy ref.sv to golden rtl ----
        ref_path = os.path.join(folder_path, "ref.sv")
        if os.path.isfile(ref_path):
            with open(ref_path, "r", encoding="utf-8") as f:
                rtl_text = f.read().strip()
            # Replace RefModule with TopModule
            rtl_text = re.sub(
                r"\bmodule\s+RefModule\b", "module TopModule", rtl_text
            )               
            golden_rtl[prob_id] = rtl_text
        else:
            print(f"Can't find ref.sv : {ref_path}")

    # Output
    golden_spec = dict(sorted(golden_spec.items(), key=lambda x: x[0]))
    golden_rtl = dict(sorted(golden_rtl.items(), key=lambda x: x[0]))

    return golden_spec, golden_rtl



if __name__ == "__main__":
    os.makedirs(os.path.dirname(output_spec), exist_ok=True)

    print("Reading VerilogEval dataset ...")

    golden_spec, golden_rtl = process_verilogeval()

    # Output JSON file
    with open(output_spec, "w", encoding="utf-8") as f:
        json.dump(golden_spec, f, indent=2, ensure_ascii=False)
    print(f"Stored {output_spec}")

    with open(output_rtl, "w", encoding="utf-8") as f:
        json.dump(golden_rtl, f, indent=2, ensure_ascii=False)
    print(f"Stored{output_rtl}")

    print("Done!")
