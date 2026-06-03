#!/usr/bin/env python3
import subprocess
import os
import re
import argparse
import json
import yaml
from pathlib import Path


# ===========================================================
#             Load BASE_DIR from config/paths.yaml
# ===========================================================
def load_root_from_yaml():
    config_path = Path(__file__).resolve().parents[1] / "config" / "paths.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"paths.yaml not found at {config_path}")
    data = yaml.safe_load(config_path.read_text())
    root = data.get("root")
    if not root:
        raise ValueError("paths.yaml missing 'root:' field")
    return Path(root)


# ===========================================================
#                        GLOBAL CONFIG
# ===========================================================
BASE_DIR = load_root_from_yaml()
VE_BASE_DIR = BASE_DIR / "data/VerilogEval/original"
RTLLM_ROOT  = BASE_DIR / "data/RTLLM/original"
TEST_DIR    = BASE_DIR / "generate_RTLcode"

OUTPUT_DIR = BASE_DIR / "outputs/Score/scores_RRscore"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PASS_KEYWORD = "Total mismatched samples is 0"
RTLLM_PASS_KEYWORD = "Your Design Passed"


# ===========================================================
#                 JSON OUTPUT FUNCTION
# ===========================================================
def write_results_to_json(results, json_path, accuracy):
    # Convert True/False → 1.0 / 0.0
    flat_dict = {name: 1.0 if passed else 0.0 for name, passed in results.items()}

    # Append accuracy at bottom
    flat_dict["AVERAGE_ACCURACY"] = accuracy

    with open(json_path, "w") as f:
        json.dump(flat_dict, f, indent=2, ensure_ascii=False)

    print(f"\n✅ JSON saved to {json_path}")


# ===========================================================
#                    VERILOGEVAL VERIFY
# ===========================================================
def run_test(testbench, ref_file, generated_file, simv_file, timeout_sec=5):
    compile_cmd = ["iverilog", "-g2012", "-o", simv_file]

    if testbench:
        compile_cmd.append(testbench)
    if ref_file:
        compile_cmd.append(ref_file)

    compile_cmd.append(generated_file)

    comp = subprocess.run(
        compile_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if comp.returncode != 0:
        return False

    try:
        sim = subprocess.run(
            ["vvp", simv_file],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=timeout_sec
        )
    except subprocess.TimeoutExpired:
        return False

    if sim.returncode != 0:
        return False

    return PASS_KEYWORD in sim.stdout


def verify_verilogeval(tests_dir: Path, timeout_sec: int, output_json_path: Path):
    if not VE_BASE_DIR.exists():
        print("❌ VerilogEval dataset missing.")
        return

    try:
        all_files = os.listdir(tests_dir)
    except FileNotFoundError:
        print(f"❌ tests_dir not found: {tests_dir}")
        return

    problem_dirs = sorted([p for p in VE_BASE_DIR.iterdir() if p.is_dir()],
                          key=lambda p: p.name)

    total_designs = 0
    hit_designs = 0
    results = {}

    for pdir in problem_dirs:
        prob_name = pdir.name
        test_file = pdir / "test.sv"
        ref_file  = pdir / "ref.sv"

        sample_files = sorted([
            str(tests_dir / f)
            for f in all_files
            if re.match(fr"{re.escape(prob_name)}_generate_sample_\d+\.sv", f)
        ])

        total_designs += 1

        if not sample_files or not test_file.exists() or not ref_file.exists():
            results[prob_name] = False
            print(f"{prob_name} MISSING -> F")
            continue

        tf_list = []
        simv_file = str(tests_dir / f"simv_{prob_name}.out")

        for gen_file in sample_files:
            passed = run_test(str(test_file), str(ref_file), gen_file, simv_file, timeout_sec)
            tf_list.append("T" if passed else "F")

        hit = 1 if "T" in tf_list else 0
        hit_designs += hit
        results[prob_name] = bool(hit)

        print(f"{prob_name} {''.join(tf_list)} {hit}")

    accuracy = hit_designs / total_designs if total_designs > 0 else 0.0
    print(f"ACCURACY {hit_designs}/{total_designs} = {accuracy:.4f}")

    write_results_to_json(results, output_json_path, accuracy)


# ===========================================================
#                      RTLLM VERIFY
# ===========================================================
def run_rtllm_test(testbench, generated_file, simv_file, timeout_sec=5):
    compile_cmd = ["iverilog", "-g2012", "-o", simv_file, testbench, generated_file]

    comp = subprocess.run(
        compile_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if comp.returncode != 0:
        return False

    try:
        sim = subprocess.run(
            ["vvp", simv_file],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=timeout_sec
        )
    except subprocess.TimeoutExpired:
        return False

    if sim.returncode != 0:
        return False

    return RTLLM_PASS_KEYWORD in sim.stdout


def verify_rtllm(tests_dir: Path, timeout_sec: int, output_json_path: Path):
    if not RTLLM_ROOT.exists():
        print("❌ RTLLM dataset missing.")
        return

    try:
        all_files = os.listdir(tests_dir)
    except FileNotFoundError:
        print(f"❌ tests_dir not found: {tests_dir}")
        return

    design_dirs = sorted([p for p in RTLLM_ROOT.iterdir() if p.is_dir()],
                         key=lambda p: p.name)

    total_designs = 0
    hit_designs = 0
    results = {}

    for d in design_dirs:
        design = d.name
        tb_file = d / "testbench.v"

        sample_files = sorted([
            str(tests_dir / f)
            for f in all_files
            if re.match(fr"{re.escape(design)}_generate_sample_\d+\.sv", f)
        ])

        total_designs += 1

        if not sample_files or not tb_file.exists():
            results[design] = False
            print(f"{design} MISSING -> F")
            continue

        tf_list = []
        simv_file = str(tests_dir / f"simv_{design}.out")

        for gen_file in sample_files:
            passed = run_rtllm_test(str(tb_file), gen_file, simv_file, timeout_sec)
            tf_list.append("T" if passed else "F")

        hit = 1 if "T" in tf_list else 0
        hit_designs += hit
        results[design] = bool(hit)

        print(f"{design} {''.join(tf_list)} {hit}")

    accuracy = hit_designs / total_designs if total_designs > 0 else 0.0
    print(f"ACCURACY {hit_designs}/{total_designs} = {accuracy:.4f}")

    write_results_to_json(results, output_json_path, accuracy)


# ===========================================================
#                            MAIN
# ===========================================================
def main():
    ap = argparse.ArgumentParser(description="Verify generated RTL and output JSON.")
    ap.add_argument("--dataset", choices=["verilogeval", "rtllm"], required=True)
    ap.add_argument("--tests-dir", type=str, default="")
    ap.add_argument("--timeout", type=int, default=5)
    args = ap.parse_args()

    # Resolve test directory
    if args.tests_dir:
        td = Path(args.tests_dir)
        if not td.is_absolute():
            tests_dir = BASE_DIR / "generate_RTLcode" / td
        else:
            tests_dir = td
    else:
        tests_dir = TEST_DIR

    tests_dir = tests_dir.resolve()
    print(f"🔍 Using tests_dir: {tests_dir}")

    # Determine JSON output name
    tests_name = tests_dir.name  # e.g. generate_rtlcode_v6_qwen
    json_suffix = tests_name.replace("generate_rtlcode_", "")
    output_json_path = OUTPUT_DIR / f"{json_suffix}.json"

    print(f"📄 Output JSON will be saved as: {output_json_path}")

    if args.dataset == "verilogeval":
        verify_verilogeval(tests_dir, args.timeout, output_json_path)
    else:
        verify_rtllm(tests_dir, args.timeout, output_json_path)


if __name__ == "__main__":
    main()
