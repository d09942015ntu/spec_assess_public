"""
RR Score (RTL-Reconstruction Score).

Reference: SpecAssess paper, Sec. 3.3.3.

Process (pass@1):
    1. generated_spec  →  [oracle LLM (Spec2RTL)]  →  reconstructed_rtl
    2. reconstructed_rtl + testbench  →  [iverilog + vvp, or Verilator for RealBench]  →  pass / fail
    3. score = 1.0 if pass, 0.0 if fail

Two usage modes
---------------
A) Dataset mode  (recommended — testbench lookup is automatic):
       rr = RRScore()
       score = rr.compute_for_dataset(generated_spec, dataset, task_id)

B) Single-file mode  (manual testbench):
       rr = RRScore()
       score = rr.compute_single(
           generated_spec,
           testbench_dir  = "data/VerilogEval/original/Prob001_zero/",
           testbench_files = ["test.sv", "ref.sv"],   # compile order matters
           rtl_filename   = "generated_code.sv",      # name used in testbench
           pass_pattern   = "Total mismatched samples is 0",
       )

Why compute() raises NotImplementedError
-----------------------------------------
The SpecMetric base interface is compute(golden_spec, generated_spec, golden_rtl).
RR Score does not compare text — it runs a simulator — so the base method is not
meaningful here.  eval_spec.py handles RR Score separately from the other metrics.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..task.spec2rtl import Spec2RTLTask
    from ..dataset.base import Dataset

from .base import SpecMetric

_COMPILE_TIMEOUT = 30   # seconds
_SIM_TIMEOUT     = 60   # seconds


class RRScore(SpecMetric):
    """
    RTL-Reconstruction Score.

    Args:
        task:        Spec2RTLTask (oracle LLM).  If None, lazy-loaded from
                     config.yaml on first call.
        config_path: Path to config.yaml (used when task is None).
    """

    def __init__(
        self,
        task: "Spec2RTLTask | None" = None,
        config_path: str = "config/config.yaml",
    ) -> None:
        self._task = task
        self._config_path = config_path
        self._repo_spec2rtl = False

    # ---------------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------------- #

    def _get_task(self) -> "Spec2RTLTask":
        if self._task is None:
            from ..task.spec2rtl import Spec2RTLTask, is_repo_spec2rtl_prompt
            from ..backend.factory import BackendFactory
            from ..utils import load_config
            config = load_config(self._config_path)
            spec2rtl_cfg = config.get("spec2rtl", {})
            backend = BackendFactory.from_config(spec2rtl_cfg, config.get("api", {}))
            self._task = Spec2RTLTask(
                backend,
                prompt_path=spec2rtl_cfg.get("prompt"),
            )
            self._repo_spec2rtl = is_repo_spec2rtl_prompt(spec2rtl_cfg.get("prompt"))
        return self._task

    def _spec2rtl_top_module(self, task_id: str) -> str | None:
        """Pass design id as top module name when using spec2rtl_repo prompt."""
        if getattr(self, "_repo_spec2rtl", False):
            return task_id
        return None

    @staticmethod
    def _run_simulator(
        tmpdir: str,
        src_files: list[str],
        pass_pattern: str,
    ) -> bool:
        """Compile and simulate; return True if pass_pattern found in output."""
        simv = os.path.join(tmpdir, "simv.out")

        try:
            cp = subprocess.run(
                ["iverilog", "-g2012", "-o", simv] + src_files,
                capture_output=True, text=True, cwd=tmpdir,
                timeout=_COMPILE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return False
        if cp.returncode != 0:
            return False

        try:
            sp = subprocess.run(
                ["vvp", simv],
                capture_output=True, text=True, cwd=tmpdir,
                timeout=_SIM_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return False

        return pass_pattern in (sp.stdout + sp.stderr)

    # ---------------------------------------------------------------------- #
    # SpecMetric interface  (not applicable for RR Score)
    # ---------------------------------------------------------------------- #

    def compute(self, golden_spec: str, generated_spec: str, golden_rtl: str = "") -> float:
        raise NotImplementedError(
            "RRScore.compute() cannot run without a testbench.\n"
            "Use:\n"
            "  compute_for_dataset(generated_spec, dataset, task_id)   # dataset mode\n"
            "  compute_single(generated_spec, testbench_dir, ...)       # single-file mode"
        )

    # ---------------------------------------------------------------------- #
    # Primary API
    # ---------------------------------------------------------------------- #

    def compute_single(
        self,
        generated_spec: str,
        testbench_dir: str,
        testbench_files: list[str],
        pass_pattern: str,
        rtl_filename: str = "generated_code.sv",
    ) -> float:
        """
        Single-file mode: reconstruct RTL from the spec and verify it against
        a local testbench directory.

        Args:
            generated_spec:  The generated specification to evaluate.
            testbench_dir:   Directory containing all testbench support files.
            testbench_files: Ordered list of filenames to pass to iverilog
                             (e.g. ["test.sv", "ref.sv", "generated_code.sv"]).
                             The reconstructed RTL will be written as rtl_filename.
            pass_pattern:    Substring in simulator stdout/stderr that means PASS.
            rtl_filename:    Filename written for the reconstructed RTL inside
                             testbench_dir (must appear in testbench_files).

        Returns:
            1.0 if the reconstructed RTL passes the testbench, 0.0 otherwise.
        """
        task = self._get_task()
        reconstructed_rtl = task.run(generated_spec)

        with tempfile.TemporaryDirectory() as tmpdir:
            shutil.copytree(testbench_dir, tmpdir, dirs_exist_ok=True)

            rtl_path = os.path.join(tmpdir, rtl_filename)
            with open(rtl_path, "w", encoding="utf-8") as f:
                f.write(reconstructed_rtl)

            passed = self._run_simulator(tmpdir, testbench_files, pass_pattern)

        return 1.0 if passed else 0.0

    def compute_for_dataset(
        self,
        generated_spec: str,
        dataset: "Dataset",
        task_id: str,
    ) -> tuple[float, str]:
        """
        Dataset mode: reconstruct RTL from the spec and verify it using the
        dataset's existing verify_single() method (testbench lookup is automatic).

        Args:
            generated_spec: The generated specification to evaluate.
            dataset:        A Dataset instance (VerilogEvalDataset, RTLLMDataset …).
            task_id:        Task identifier used to locate the testbench.

        Returns:
            (score, reconstructed_rtl)
            score is 1.0 if the reconstructed RTL passes the testbench, 0.0 otherwise.
        """
        task = self._get_task()
        reconstructed_rtl = task.run(
            generated_spec,
            top_module=self._spec2rtl_top_module(task_id),
        )
        passed, _ = dataset.verify_single(task_id, reconstructed_rtl)
        return (1.0 if passed else 0.0), reconstructed_rtl

    def compute_batch_for_dataset(
        self,
        generated_specs: list[str],
        dataset: "Dataset",
        task_ids: list[str],
    ) -> tuple[list[float], list[str]]:
        """
        Evaluate a batch of generated specs against dataset testbenches.
        Runs sequentially (each LLM call + simulation is isolated).

        Prints per-task PASS / FAIL to stdout for progress tracking.

        Args:
            generated_specs: List of generated specifications.
            dataset:         Dataset instance.
            task_ids:        Task identifiers aligned with generated_specs.

        Returns:
            (scores, reconstructed_rtls)
            scores is a list of 1.0 or 0.0, same length as inputs.
            reconstructed_rtls is the RTL generated for each spec.
        """
        scores = []
        rtls   = []
        total  = len(task_ids)
        for i, (spec, tid) in enumerate(zip(generated_specs, task_ids), 1):
            print(f"    [{i:>4}/{total}] {tid} ...", end=" ", flush=True)
            try:
                score, rtl = self.compute_for_dataset(spec, dataset, tid)
                print("PASS" if score == 1.0 else "FAIL")
            except Exception as e:
                print(f"ERROR – {e}")
                score, rtl = 0.0, ""
            scores.append(score)
            rtls.append(rtl)
        return scores, rtls
