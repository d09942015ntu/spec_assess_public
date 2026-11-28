"""
RTLLM dataset — data loader + simulator.

Expected file layout:
    data/RTLLM/golden/golden_rtl.json
    data/RTLLM/original/<task_id>/
        testbench.v    — testbench
        (+ any other supporting files the testbench may read)

Verification:
    Working dir: copy of original/<task_id>/ + <task_id>.v (generated RTL)
    Compiler   : iverilog -g2012 -o simv.out <task_id>.v testbench.v
    Simulator  : vvp simv.out
    Pass if    : stdout/stderr contains "Your Design Passed"
"""

import os
import shutil
import subprocess
import tempfile

from .base import Dataset

_PASS_KEYWORD    = "Your Design Passed"
_COMPILE_TIMEOUT = 5    # seconds
_SIM_TIMEOUT     = 5    # seconds


class RTLLMDataset(Dataset):
    """
    RTLLM benchmark.

    load()          → RTL records from golden_rtl.json
    verify_single() → iverilog + vvp, runs from a copy of original/<task_id>/
                      so all supporting files (reference data, etc.) are present.
    """

    _FOLDER: str = "RTLLM"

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

        with tempfile.TemporaryDirectory() as tmpdir:
            # Copy the entire original design directory so the testbench has
            # access to all supporting files (reference data, etc.)
            shutil.copytree(original_dir, tmpdir, dirs_exist_ok=True)

            design_v = os.path.join(tmpdir, f"{task_id}.v")
            simv     = os.path.join(tmpdir, "simv.out")

            # Write generated RTL (overwrites any existing file with same name)
            with open(design_v, "w", encoding="utf-8") as f:
                f.write(generated_rtl)

            # Step 1: Compile
            try:
                compile_proc = subprocess.run(
                    ["iverilog", "-g2012", "-o", simv,
                     f"{task_id}.v", "testbench.v"],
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
            passed = _PASS_KEYWORD in sim_output
            return passed, detail
