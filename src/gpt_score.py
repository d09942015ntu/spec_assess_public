#!/usr/bin/env python3
import os, re, time, argparse, yaml, json
from pathlib import Path
from openai import OpenAI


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
#                      GLOBAL PATHS
# ===========================================================
BASE_DIR = load_root_from_yaml()

VE_ORIG = BASE_DIR / "data/VerilogEval/original"
RTLLM_ORIG = BASE_DIR / "data/RTLLM/original"

VE_GEN = BASE_DIR / "data/VerilogEval/generation"
RTLLM_GEN = BASE_DIR / "data/RTLLM/generation"

OUTPUT_DIR = BASE_DIR / "outputs" / "Score"/"scores_GPT-score"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ===========================================================
#                      PROMPT TEMPLATE
# ===========================================================
PROMPT_TEMPLATE = """
You are a professional Verilog designer that needs to evaluate the similarity between two textual functional specifications describing Verilog code. 
The first specification is the ground truth specification of the Verilog code, and the second specification is the generated specification of the Verilog code. 
Please read the following specifications and provide a similarity score between 0 and 1 based on how similar the two specifications are in terms of describing the functionality of the Verilog code, where 0 means completely dissimilar and 1 means identical. Note that you should strictly only output the score without any additional information. 
Summary 1: {ground_truth} 
Summary 2: {model_output}
"""


# ===========================================================
#             CALL GPT TO SCORE SIMILARITY
# ===========================================================
def call_gpt_score(client, api_model, ground_truth, generated, retry=5, wait_s=5):
    prompt = PROMPT_TEMPLATE.format(
        ground_truth=ground_truth, model_output=generated
    )

    for attempt in range(1, retry + 1):
        try:
            r = client.chat.completions.create(
                model=api_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=100,
            )
            text = (r.choices[0].message.content or "").strip()
            print(f"\n🧠 Model output (attempt {attempt}): {text}")

            match = re.search(r"([01]?\.\d+|1\.0+|0(?:\.0+)?)", text)
            if match:
                score = float(match.group(1))
                score = max(0.0, min(1.0, score))
                print(f"✅ Parsed score: {score:.3f}")
                return score

            print(f"⚠️  Unrecognized output, retrying in {wait_s}s...")
            time.sleep(wait_s)

        except Exception as e:
            print(f"⏳ API error: {e}, retrying ...")
            time.sleep(wait_s)

    print("❌ Failed to parse score, assigning 0.0")
    return 0.0


# ===========================================================
#                   LOAD GOLDEN SPEC
# ===========================================================
def find_golden_spec(dataset, design_dir):
    if dataset == "verilogeval":
        return (design_dir / "prompt.txt") if (design_dir / "prompt.txt").exists() else None
    else:
        return (design_dir / "design_description.txt") if (design_dir / "design_description.txt").exists() else None


# ===========================================================
#                  MAIN EVALUATION LOGIC
# ===========================================================
def evaluate_specs(dataset, spec_folder, client, api_model, output_json_path):
    if dataset == "verilogeval":
        gt_root = VE_ORIG
    else:
        gt_root = RTLLM_ORIG

    generated_specs = sorted(Path(spec_folder).glob("*.txt"))
    if not generated_specs:
        print(f"❌ No generated spec .txt files in {spec_folder}")
        return

    results = {}
    scores = []

    for f in generated_specs:
        design_name = f.stem.split("_generate_")[0]
        print(f"\n🔍 Evaluating {design_name}")

        gt_dir = gt_root / design_name
        golden_path = find_golden_spec(dataset, gt_dir)

        if not golden_path:
            print(f"⚠️  Golden spec missing for {design_name}")
            continue

        gt_text = golden_path.read_text().strip()
        gen_text = f.read_text().strip()

        score = call_gpt_score(client, api_model, gt_text, gen_text)
        scores.append(score)
        results[design_name] = score

    if not scores:
        print("❌ No scores generated.")
        return

    avg = sum(scores) / len(scores)
    print(f"\n📊 Average similarity: {avg:.4f}")

    results["AVERAGE_SIMILARITY"] = avg

    with open(output_json_path, "w") as jf:
        json.dump(results, jf, indent=2, ensure_ascii=False)

    print(f"✅ Saved JSON → {output_json_path}")


# ===========================================================
#                            MAIN
# ===========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["verilogeval", "rtllm"], required=True)
    parser.add_argument("--spec-folder", required=True)
    parser.add_argument("--api-model", default="openai/gpt-5-chat")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    args = parser.parse_args()

    # ---- Resolve spec-folder root based on dataset ----
    if args.dataset == "verilogeval":
        ROOT_GEN = VE_GEN
    else:
        ROOT_GEN = RTLLM_GEN

    # Allow short folder name
    sf = Path(args.spec_folder)
    if not sf.is_absolute():
        sf = ROOT_GEN / sf

    sf = sf.resolve()
    print(f"📁 Using spec-folder: {sf}")

    # ---- JSON filename from folder name ----
    folder_name = sf.name  # e.g. generate_spec_v6_qwen
    json_suffix = folder_name.replace("generate_spec_", "")
    output_json = OUTPUT_DIR / f"{json_suffix}.json"

    print(f"📄 Output JSON: {output_json}")

    # ---- Init client ----
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=args.api_key)

    evaluate_specs(args.dataset, sf, client, args.api_model, output_json)


if __name__ == "__main__":
    main()
