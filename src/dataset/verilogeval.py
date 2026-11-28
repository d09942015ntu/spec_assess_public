"""
VerilogEval dataset — data loader + simulator.

Expected file layout:
    data/VerilogEval/golden/golden_rtl.json
    data/VerilogEval/original/<task_id>/
        test.sv        — testbench
        ref.sv         — RefModule reference implementation
        (+ any other supporting files the testbench may read)

Verification:
    Working dir: copy of original/<task_id>/ + generated_code.sv
    Compiler   : iverilog -g2012 -o simv.out test.sv ref.sv generated_code.sv
    Simulator  : vvp simv.out
    Pass if    : stdout/stderr matches "Total mismatched samples is 0 ..."
"""

import os
import re
import shutil
import subprocess
import tempfile

from .base import Dataset

_PASS_PATTERN    = re.compile(r"Total mismatched samples is 0")
_MODULE_NAME_RE  = re.compile(r"\bmodule\s+(\w+)\s*(?:#|\(|;)")
_COMPILE_TIMEOUT = 30   # seconds
_SIM_TIMEOUT     = 60   # seconds


class VerilogEvalDataset(Dataset):
    """
    VerilogEval benchmark.

    load()          → RTL records from golden_rtl.json
    verify_single() → iverilog + vvp, runs from a copy of original/<task_id>/
                      so all supporting files (reference data, etc.) are present.
    """

    _FOLDER: str = "VerilogEval"

    # ---------------------------------------------------------------------- #
    # Data loading
    # ---------------------------------------------------------------------- #

    def load(self) -> list[dict]:
        raw: dict[str, str] = self._load_golden("golden_rtl.json")
        return [
            {"task_id": task_id, "rtl": rtl_code}
            for task_id, rtl_code in raw.items()
        ]

    # ---------------------------------------------------------------------- #
    # Verification  (iverilog + vvp)
    # ---------------------------------------------------------------------- #

    def verify_single(self, task_id: str, generated_rtl: str) -> tuple[bool, str]:
        original_dir = self._original_dir(task_id)

        # VerilogEval testbenches always instantiate "TopModule".
        # Rename the first module declaration in the generated RTL so it
        # matches, regardless of what name the LLM chose.
        generated_rtl = _MODULE_NAME_RE.sub(
            lambda m: m.group(0).replace(m.group(1), "TopModule", 1),
            generated_rtl,
            count=1,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Copy the entire original design directory so the testbench has
            # access to all supporting files (ref.sv, reference data, etc.)
            shutil.copytree(original_dir, tmpdir, dirs_exist_ok=True)

            gen_sv = os.path.join(tmpdir, "generated_code.sv")
            simv   = os.path.join(tmpdir, "simv.out")

            with open(gen_sv, "w", encoding="utf-8") as f:
                f.write(generated_rtl)

            # Step 1: Compile
            try:
                compile_proc = subprocess.run(
                    ["iverilog", "-g2012", "-o", simv,
                     "test.sv", "ref.sv", "generated_code.sv"],
                    capture_output=True,
                    text=True,
                    cwd=tmpdir,
                    timeout=_COMPILE_TIMEOUT,
                )
            except subprocess.TimeoutExpired:
                return False, f"[Compile]\nTIMEOUT after {_COMPILE_TIMEOUT}s"

            detail = "[Compile]\n" + (compile_proc.stdout + compile_proc.stderr).strip()

            if compile_proc.returncode != 0:
                return False, detail

            # Step 2: Simulate
            try:
                sim_proc = subprocess.run(
                    ["vvp", simv],
                    capture_output=True,
                    text=True,
                    cwd=tmpdir,
                    timeout=_SIM_TIMEOUT,
                )
            except subprocess.TimeoutExpired:
                detail += f"\n\n[Simulation]\nTIMEOUT after {_SIM_TIMEOUT}s"
                return False, detail

            sim_output = (sim_proc.stdout + sim_proc.stderr).strip()
            detail += "\n\n[Simulation]\n" + sim_output
            passed = bool(_PASS_PATTERN.search(sim_output))
            return passed, detail
