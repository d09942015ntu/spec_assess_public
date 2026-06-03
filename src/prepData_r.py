# ==========================================================
# Dataset: RTLLM
# Function: Preprocess golden_spec and golden_rtl
# Input: RTLLM original data folder
# Output: 1. golden_spec.json  2. golden_rtl.json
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

with open(CONFIG_PATH, "r") as f:
    PATHS = yaml.safe_load(f)

ROOT = PATHS["root"]

def P(key: str):
    """Shortcut to fetch path from paths.yaml"""
    return PATHS[key].replace("${root}", ROOT)



# === Paths ===
base_dir = P("RTLLM_original")
output_spec = os.path.join(P("RTLLM_golden"), "golden_spec.json")
output_rtl = os.path.join(P("RTLLM_golden"), "golden_rtl.json")



def process_rtllm():
    golden_spec = {}
    golden_rtl = {}

    # Process each subfolder (e.g., adder_16bit, accu, etc.)
    # for folder_name in sorted(os.listdir(base_dir)):
    for folder_name in sorted(os.listdir(base_dir), key=str.lower):
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        # ---- Golden SPEC: Process design_description.txt ----
        desc_path = os.path.join(folder_path, "design_description.txt")
        if os.path.isfile(desc_path):
            with open(desc_path, "r", encoding="utf-8") as f:
                content = f.read().strip()

            # Keep only from "Module name:" onward
            match = re.search(r"Module name:", content)
            if match:
                spec_text = content[match.start():]
            else:
                spec_text = content

            # Remove final "Give me the complete code." line if exists
            spec_text = re.sub(r"Give me the complete code\.\s*$", "", spec_text, flags=re.IGNORECASE)

            # Clean up extra blank lines
            spec_text = re.sub(r"\n{2,}", "\n", spec_text).strip()

            golden_spec[folder_name] = spec_text
        else:
            print(f"?? Can't find design_description.txt : {desc_path}")

        # ---- Golden RTL: Read verified_*.v ----
        rtl_files = [f for f in os.listdir(folder_path) if f.startswith("verified_") and f.endswith(".v")]
        if rtl_files:
            rtl_path = os.path.join(folder_path, rtl_files[0])  # assume only one main verified file
            with open(rtl_path, "r", encoding="utf-8") as f:
                rtl_text = f.read().strip()
            golden_rtl[folder_name] = rtl_text
        else:
            print(f"?? Can't find verified_*.v in : {folder_path}")

    return golden_spec, golden_rtl


if __name__ == "__main__":
    os.makedirs(os.path.dirname(output_spec), exist_ok=True)

    print("Reading RTLLM dataset ...")

    golden_spec, golden_rtl = process_rtllm()

    # Output JSON
    with open(output_spec, "w", encoding="utf-8") as f:
        json.dump(golden_spec, f, indent=2, ensure_ascii=False)
    print(f"Stored {output_spec}")

    with open(output_rtl, "w", encoding="utf-8") as f:
        json.dump(golden_rtl, f, indent=2, ensure_ascii=False)
    print(f"Stored {output_rtl}")

    print("Done!")
