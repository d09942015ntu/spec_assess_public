#!/usr/bin/env python3
import torch, re, os, time, argparse
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI
import json, yaml

# === Token Counters ===
TOTAL_PROMPT_TOKENS = 0
TOTAL_COMPLETION_TOKENS = 0

def _acc_tokens(p, c):
    global TOTAL_PROMPT_TOKENS, TOTAL_COMPLETION_TOKENS
    if isinstance(p, int):
        TOTAL_PROMPT_TOKENS += p
    if isinstance(c, int):
        TOTAL_COMPLETION_TOKENS += c

def _print_token_summary():
    total = TOTAL_PROMPT_TOKENS + TOTAL_COMPLETION_TOKENS
    print("\n📊 Token Summary (ALL runs)")
    print(f"  Prompt tokens     : {TOTAL_PROMPT_TOKENS}")
    print(f"  Completion tokens : {TOTAL_COMPLETION_TOKENS}")
    print(f"  TOTAL tokens      : {total}")


# === Load BASE_DIR from YAML ===
def load_root_from_yaml():
    """
    Read root path from config/paths.yaml (two levels above this file):
    """
    config_path = Path(__file__).resolve().parents[1] / "config" / "paths.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"paths.yaml not found at {config_path}")
    data = yaml.safe_load(config_path.read_text())
    root = data.get("root")
    if not root:
        raise ValueError("paths.yaml missing 'root:' field")
    return Path(root)


BASE_DIR = load_root_from_yaml()
DEFAULT_MODEL_DIR = BASE_DIR / "Qwen2.5-0.5B"

VE_DATASET_DIR = BASE_DIR / "data/VerilogEval/original"
RTLLM_ROOT      = BASE_DIR / "data/RTLLM/original"


# === Prompts ===
prompt_no_explain_suffix_code = """
Enclose your code with [BEGIN] and [DONE]. Only output the code snippet
and do NOT output anything else.
"""

prompt_no_explain_suffix_text = """
Enclose your answer with [BEGIN] and [DONE]. Only output the specification text
and do NOT output anything else.
"""

system_msg_spec2rtl = """
You are an expert hardware engineer who designs clean and synthesizable Verilog RTL.
Task: Convert the following specification into a Verilog RTL module.
Rules:
- Enclose your code with [BEGIN] and [DONE]
- Output CODE ONLY
"""

system_msg_rtl2spec = """
System prompt:
You are a senior hardware design engineer specializing in RTL design analysis and documentation.

Your task is to interpret a Verilog RTL module and produce a precise, human-readable **functional specification**.

---

### Stage 1 — Internal Analysis (Reasoning)
Internally, analyze the RTL step by step. You may reason through:
- Signal definitions and bit widths
- Data dependencies between inputs, outputs, and internal logic
- Sequential versus combinational behavior
- Control flow, counters, FSM transitions, and enable signals
- Clocking, reset conditions, and timing dependencies
- Special or exceptional signal behaviors

Do NOT output this reasoning explicitly.
Use this reasoning only to construct a correct and complete specification.

---

### Stage 2 — Structured Specification Output
After reasoning, write **only** the final specification using the following format:

1. **Module Name:** <exact name from the RTL>

2. **Inputs:**
   - <signal_name> (<bit-width>): <concise purpose>

3. **Outputs:**
   - <signal_name> (<bit-width>): <concise purpose>

4. **Functional Description:**
   - Describe the module’s overall purpose and how outputs are derived from inputs.
   - Explain internal logic, sequential behavior, and control mechanisms coherently.
   - Highlight any counters, state machines, arithmetic logic, or handshake signals.

5. **Clocking and Reset Behavior:**
   - Specify active clock edge, reset polarity, and initialization sequence.

6. **Notes (if applicable):**
   - Mention parameters, default values, pipeline latency, or exceptional conditions.

---

### Stage 3 — Self-Reflection & Consistency Check
Before finalizing your answer:
- Internally verify that all input/output signals mentioned exist in the RTL.
- Ensure every output is explained in the Functional Description.
- Verify clock and reset behavior are correctly identified.
- If uncertainty remains, make reasonable inferences **explicitly stated** in the Notes section.

---

### Output Rules
- Output **only** the structured specification from Stage 2.
- Do **not** include or mention any reasoning steps, thought processes, or internal analysis.
- Maintain a clear, formal, and technical tone appropriate for RTL design documentation.
"""


# === Regex helpers ===
BEGIN_DONE_REGEX = re.compile(
    r"\[BEGIN\](.*?)[\r\n\t ]*\[(?:DONE|END)\]",
    re.DOTALL | re.IGNORECASE
)

MODULE_BLOCK_REGEX = re.compile(
    r"\bmodule\b[\s\S]*?\bendmodule\b",
    re.IGNORECASE
)


def extract_between_begin_done(text: str) -> str:
    m = BEGIN_DONE_REGEX.search(text)
    return m.group(1).strip() if m else ""


def extract_rtl_code(output_text: str) -> str:
    
    # Step 1: BEGIN/DONE
    code = extract_between_begin_done(output_text)
    if code.strip():
        return code.strip()

    # Step 2: module ... endmodule blocks
    modules = MODULE_BLOCK_REGEX.findall(output_text)
    if modules:
        return "\n\n".join(m.strip() for m in modules)

    # Step 3: nothing found
    return ""


# === Build Prompts ===
def build_full_prompt_spec2rtl(context_description: str, problem_description: str) -> str:
    return (
        system_msg_spec2rtl.strip()
        + "\n\nQuestion:\n"
        + problem_description.strip()
        + "\n"
        + prompt_no_explain_suffix_code.strip()
        + "\nAnswer:\n"
    )


def build_full_prompt_rtl2spec(context_description: str, verilog_code: str) -> str:
    return (
        system_msg_rtl2spec.strip()
        + "\nVerilog code:\n"
        + verilog_code.strip()
        + "\n```\n\nAnswer:\n"
    )


# === Local Model Loader ===
def load_model_and_tokenizer(model_dir: str):
    print(f"🔧 Loading tokenizer/model from {model_dir}")
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype="auto",
        device_map="auto",
        local_files_only=True
    )
    eos_id = tok.eos_token_id or tok.sep_token_id
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.sep_token or tok.unk_token
    return tok, model, eos_id


# === Generation (local) ===
def generate_once(tok, model, eos_id, full_prompt: str,
                  max_new_tokens=1024, temperature=0.8, top_p=0.95):
    inputs = tok(full_prompt, return_tensors="pt").to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_id,
            pad_token_id=tok.pad_token_id,
        )

    completion_tokens = out.shape[1] - prompt_tokens
    text = tok.decode(out[0][prompt_tokens:], skip_special_tokens=True)
    between = extract_between_begin_done(text)
    return text, between, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens


# === Generation (API) ===
def generate_once_api(client, api_model, full_prompt,
                      temperature=0.7, top_p=0.8,
                      max_tokens=1024, max_retries=5, wait_s=10.0,
                      reasoning_enabled=False, seed=746):

    for attempt in range(1, max_retries + 1):
        try:
            if reasoning_enabled:
                r = client.chat.completions.create(
                    model=api_model,
                    messages=[{"role": "user", "content": full_prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    extra_body={"reasoning": {"effort": "medium"}},
                    seed=seed,
                )
            else:
                r = client.chat.completions.create(
                    model=api_model,
                    messages=[{"role": "user", "content": full_prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                )

            if not r.choices:
                seed += 8
                time.sleep(2)
                continue

            output_text = r.choices[0].message.content
            between = extract_between_begin_done(output_text)

            usage = getattr(r, "usage", None)
            if usage is not None:
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            else:
                prompt_tokens = 0
                completion_tokens = 0

            return output_text, between, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens

        except Exception as e:
            if any(x in str(e).lower() for x in ["429", "rate limit", "timeout", "503"]) and attempt < max_retries:
                print(f"⏳ API busy (attempt {attempt}/{max_retries}), retry in {wait_s}s… Reason: {e}")
                time.sleep(wait_s)
                continue
            raise


# === Generation Functions ===
def run_generation_spec2rtl(generate_func, tok, model, eos_id,
                            context_description, num_samples,
                            *, root_dir: Path, desc_filename: str,
                            dataset_label: str, output_dir: Path,
                            warn_files: tuple[str, ...] = ()):

    if not root_dir.exists():
        print(f"❌ Root not found: {root_dir}")
        return

    design_dirs = sorted([p for p in root_dir.iterdir() if p.is_dir()])
    print(f"🗂 {dataset_label} designs found: {len(design_dirs)}")

    for d in design_dirs:
        desc_file = d / desc_filename
        if not desc_file.exists():
            print(f"⚠ Missing {desc_filename} in {d.name}")
            continue

        for fname in warn_files:
            if not (d / fname).exists():
                print(f"⚠ {d.name}: missing {fname}")

        problem_description = desc_file.read_text().strip()
        print(f"\n=== [{dataset_label}] Generating RTL for {d.name} ===")

        for i in range(1, num_samples + 1):
            print(f"--- Sample {i:02d} ---")
            full_prompt = build_full_prompt_spec2rtl(context_description, problem_description)
            out, _between, pt, ct, _ = generate_func(tok, model, eos_id, full_prompt)
            _acc_tokens(pt, ct)

            base = f"{d.name}_generate_sample_{i:02d}"
            raw_path = output_dir / f"{base}.raw.txt"
            raw_path.write_text(out)

            rtl_code = extract_rtl_code(out)

            if rtl_code:
                sv_path = output_dir / f"{base}.sv"
                sv_path.write_text(rtl_code + "\n")
                print(f"✅ Saved RTL: {sv_path}")
            else:
                print(f"⚠ No RTL code found for {base}. Only raw saved: {raw_path}")


def run_generation_spec2rtl_from_txt_folder(generate_func, tok, model, eos_id,
                                            context_description, *,
                                            folder: Path, output_dir: Path):

    if not folder.exists() or not folder.is_dir():
        print(f"❌ Input folder not found or not a directory: {folder}")
        return

    txt_files = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])
    if not txt_files:
        print(f"⚠ No .txt files in: {folder}")
        return

    print(f"🗂 TXT files found: {len(txt_files)} under {folder}")

    for f in txt_files:
        print(f"\n=== [FOLDER] Generating RTL for {f.name} ===")
        try:
            problem_description = f.read_text().strip()
        except Exception as e:
            print(f"⚠ Skipping {f.name} (read error: {e})")
            continue

        full_prompt = build_full_prompt_spec2rtl(context_description, problem_description)
        out, _between, pt, ct, _ = generate_func(tok, model, eos_id, full_prompt)
        _acc_tokens(pt, ct)

        base = f.stem
        raw_path = output_dir / f"{base}.raw.txt"
        raw_path.write_text(out)

        rtl_code = extract_rtl_code(out)

        if rtl_code:
            sv_path = output_dir / f"{base}.sv"
            sv_path.write_text(rtl_code + "\n")
            print(f"✅ Saved RTL: {sv_path}")
        else:
            print(f"⚠ No RTL code found for {base}. Only raw saved: {raw_path}")


def run_generation_rtl2spec(generate_func, tok, model, eos_id,
                            context_description, num_samples,
                            *, dataset: str, root_dir: Path,
                            dataset_label: str, output_dir: Path):

    if not root_dir.exists():
        print(f"❌ Root not found: {root_dir}")
        return

    design_dirs = sorted([p for p in root_dir.iterdir() if p.is_dir()])
    print(f"🗂 {dataset_label} designs found: {len(design_dirs)}")

    for d in design_dirs:
        if dataset == "verilogeval":
            code_file = d / "ref.sv"
            expect_desc = "ref.sv"
        else:
            code_file = d / f"verified_{d.name}.v"
            expect_desc = f"verified_{d.name}.v"

        if not code_file.exists():
            print(f"⚠ Skipping {d.name} (missing {expect_desc})")
            continue

        verilog = code_file.read_text()
        if dataset == "verilogeval":
            verilog = re.sub(r"\bRefModule\b", "TopModule", verilog)

        print(f"\n=== [{dataset_label}] Generating SPEC for {d.name} ===")

        for i in range(1, num_samples + 1):
            print(f"--- Sample {i:02d} ---")
            full_prompt = build_full_prompt_rtl2spec(context_description, verilog)
            out, spec_text, pt, ct, _ = generate_func(tok, model, eos_id, full_prompt)
            _acc_tokens(pt, ct)

            base = f"{d.name}_generate_sample_{i:02d}"
            txt_path = output_dir / f"{base}.txt"
            txt_path.write_text(out + "\n")
            print(f"✅ Saved SPEC: {txt_path}")


# === MAIN ===
def main():
    parser = argparse.ArgumentParser(
        description="Generate Verilog RTL or SPEC from VerilogEval / RTLLM datasets."
    )
    parser.add_argument("--backend", choices=["hf", "openrouter"], required=True,
                        help="")
    parser.add_argument("--dataset", choices=["verilogeval", "rtllm"], required=True)
    parser.add_argument("--task", choices=["spec-to-rtl", "rtl-to-spec"], required=True,
                        help="")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--input-folder", type=str, default="",
                        help="")
    parser.add_argument("--output-dir", type=str, default="",
                        help="")
    parser.add_argument("--api-model", type=str, default="qwen/qwen3-coder")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENROUTER_API_KEY", ""))
    parser.add_argument("--max-new-tokens", type=int, default=20000)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--reasoning", action="store_true",
                        help="Enable reasoning mode for supported models")
    parser.add_argument("--context-path", type=str, default="",
                        help="")
    args = parser.parse_args()

    # === Build Output Directory ===
    dataset_folder = "VerilogEval" if args.dataset == "verilogeval" else "RTLLM"
    default_output_dir = BASE_DIR / f"data/{dataset_folder}/generation"

    if args.output_dir:
        out = Path(args.output_dir)
        if not out.is_absolute() and "/" not in args.output_dir:
            output_dir = default_output_dir / out
        else:
            output_dir = out
    else:
        output_dir = default_output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Output directory: {output_dir}")

    # === Load optional context ===
    if args.context_path:
        ctx_path = Path(args.context_path)
        if ctx_path.exists():
            context_description = ctx_path.read_text().strip()
        else:
            print(f"⚠ context_path not found: {ctx_path}, using empty context.")
            context_description = ""
    else:
        context_description = ""

    # === Backend Selection ===
    if args.backend == "openrouter":
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=args.api_key)

        print(f"🧠 Using OpenRouter model: {args.api_model}")

        def generate_func(_tok, _model, _eos, prompt):
            return generate_once_api(
                client, args.api_model, prompt,
                temperature=args.temperature, top_p=args.top_p,
                max_tokens=args.max_new_tokens, reasoning_enabled=args.reasoning
            )
        tok = model = eos = None

    else:
        tok, model, eos = load_model_and_tokenizer(args.model_dir)

        def generate_func(_tok, _model, _eos, prompt):
            return generate_once(
                tok, model, eos, prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_p=args.top_p
            )

    # === Run Task ===
    t0 = time.time()
    # === Resolve input folder for spec-to-rtl ===
    input_folder = None 
    if args.task == "spec-to-rtl" and args.input_folder:
        user_folder = Path(args.input_folder)


        if args.dataset == "rtllm":
            dataset_root = BASE_DIR / "data/RTLLM/generation"
        else:
            dataset_root = BASE_DIR / "data/VerilogEval/generation"


        if user_folder.is_absolute():
            input_folder = user_folder
        else:
            input_folder = dataset_root / user_folder

        print(f"📁 Resolved input folder: {input_folder}")

    if args.task == "spec-to-rtl":
        if input_folder:
            run_generation_spec2rtl_from_txt_folder(
                generate_func, tok, model, eos, context_description,
                folder=input_folder, output_dir=output_dir
            )
            print(f"\n✅ Done. Backend={args.backend} | Task={args.task} | InputFolder={args.input_folder}")
        elif args.dataset == "verilogeval":
            run_generation_spec2rtl(
                generate_func, tok, model, eos, context_description, args.num_samples,
                root_dir=VE_DATASET_DIR, desc_filename="prompt.txt",
                dataset_label="VE", output_dir=output_dir,
                warn_files=("ref.sv", "test.sv")
            )
        else:
            run_generation_spec2rtl(
                generate_func, tok, model, eos, context_description, args.num_samples,
                root_dir=RTLLM_ROOT, desc_filename="design_description.txt",
                dataset_label="RTLLM", output_dir=output_dir,
                warn_files=("testbench.v",)
            )
    else:  # RTL → SPEC
        if args.dataset == "verilogeval":
            run_generation_rtl2spec(
                generate_func, tok, model, eos, context_description, args.num_samples,
                dataset="verilogeval", root_dir=VE_DATASET_DIR,
                dataset_label="VE", output_dir=output_dir
            )
        else:
            run_generation_rtl2spec(
                generate_func, tok, model, eos, context_description, args.num_samples,
                dataset="rtllm", root_dir=RTLLM_ROOT,
                dataset_label="RTLLM", output_dir=output_dir
            )

    print(f"\n✅ Done. Backend={args.backend}, Dataset={args.dataset}, Task={args.task}")
    _print_token_summary()
    print(f"⏱ Time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
