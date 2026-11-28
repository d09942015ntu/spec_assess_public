import json
import os
from abc import ABC, abstractmethod
from functools import cached_property


def golden_file_path(data_dir: str, folder: str, filename: str) -> str:
    """
    Locate a golden file (``golden_rtl.json`` / ``golden_spec.json``) for a dataset.

    Looks in ``data/<Folder>/golden/<filename>`` first (layout shipped in
    ``data.zip``), then ``data/<Folder>/<filename>``. Returns the first path that
    exists, or the ``golden/`` path if neither does (so error messages point at
    the preferred location).
    """
    candidates = [
        os.path.join(data_dir, folder, "golden", filename),
        os.path.join(data_dir, folder, filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


class Dataset(ABC):
    """
    Abstract base class for RTL datasets.

    Each subclass is the single source of truth for one benchmark:
      - Where its files live on disk  (_FOLDER)
      - How to load RTL records       (load)
      - How to verify a generated RTL (verify_single)

    Adding a new dataset only requires creating a new subclass here in
    src/dataset/ and registering it in DatasetFactory — no changes needed
    anywhere else in the codebase.

    load() normalises every entry into:
        { "task_id": str, "rtl": str }

    verify_single() runs the dataset-appropriate simulator and returns
    True if the generated RTL passes the testbench.
    """

    # Case-sensitive folder name under data/  (e.g. "VerilogEval", "RTLLM").
    # Must be set by every subclass.
    _FOLDER: str = ""

    def __init__(self, data_dir: str):
        self._data_dir = data_dir

    # ---------------------------------------------------------------------- #
    # Shared helpers (available to all subclasses)
    # ---------------------------------------------------------------------- #

    def _load_golden(self, filename: str) -> dict[str, str]:
        """Load a golden JSON file from this dataset's folder."""
        path = golden_file_path(self._data_dir, self._FOLDER, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{filename} not found at: {path}\n"
                f"Expected data/{self._FOLDER}/golden/{filename} "
                f"(or data/{self._FOLDER}/{filename}). Did you run `unzip data.zip`?"
            )
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @cached_property
    def _golden_rtl(self) -> dict[str, str]:
        """Lazy-loaded golden_rtl.json (loaded once on first access)."""
        return self._load_golden("golden_rtl.json")

    def _original_dir(self, task_id: str) -> str:
        """
        Return the path to the original design directory for a given task.
        e.g. data/VerilogEval/original/Prob001_zero/
        Raises FileNotFoundError if the directory does not exist.
        """
        path = os.path.join(self._data_dir, self._FOLDER, "original", task_id)
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"Original design directory not found: {path}"
            )
        return path

    # ---------------------------------------------------------------------- #
    # Abstract interface
    # ---------------------------------------------------------------------- #

    @abstractmethod
    def load(self) -> list[dict]:
        """
        Load the dataset and return a list of normalised records.

        Returns:
            List of dicts, each containing at least "task_id" and "rtl".
        """

    @abstractmethod
    def verify_single(self, task_id: str, generated_rtl: str) -> tuple[bool, str]:
        """
        Run the dataset-specific simulator and return the result.

        Args:
            task_id:       Unique design identifier used to look up the
                           testbench (and ref RTL if needed) from the
                           golden JSON files.
            generated_rtl: Verilog RTL source code string to verify.

        Returns:
            (passed, detail) where:
              passed — True if the design passes the testbench.
              detail — Full compiler + simulator output string (useful for
                       debugging failures).
        """

    @staticmethod
    def _normalise_generated(raw) -> dict[str, str]:
        """
        Normalise a generated JSON payload to { task_id: rtl_code }.

        Accepts formats:
          - dict  { task_id: rtl_code, ... }           (same as golden_rtl.json)
          - list  [{ "task_id": ..., "generated_rtl": ... }, ...]  (gen_rtl.py)
          - list  [{ "task_id": ..., "reconstructed_rtl": ... }, ...]  (eval_spec rr_rtl)
        """
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, list):
            out: dict[str, str] = {}
            for entry in raw:
                tid = entry["task_id"]
                rtl = entry.get("generated_rtl") or entry.get("reconstructed_rtl") or ""
                out[tid] = rtl
            return out
        raise ValueError(
            f"Unsupported generated JSON format: expected dict or list, got {type(raw).__name__}"
        )

    def verify_dataset(self, generated_json_path: str) -> list[dict]:
        """
        Verify every entry in a generated JSON file.

        This method is dataset-agnostic: it loops over the JSON, calls
        verify_single() for each entry, prints progress, and returns results.

        Accepts two input formats:
          - dict  { task_id: rtl_code, ... }           (same as golden_rtl.json)
          - list  [{ "task_id": ..., "generated_rtl": ... }, ...]
                                                        (output of gen_rtl.py)

        Returns:
            List of dicts: [{"task_id": str, "passed": bool, "detail": str}, ...]
            "detail" is the full compiler+simulator output; empty string on PASS.
        """
        with open(generated_json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        generated = self._normalise_generated(raw)
        results   = []
        total     = len(generated)

        print(f"Dataset : {self._FOLDER}")
        print(f"Entries : {total}")
        print("-" * 40)

        for i, (task_id, rtl) in enumerate(generated.items(), 1):
            print(f"[{i:>4}/{total}] {task_id} ...", end=" ", flush=True)
            try:
                passed, detail = self.verify_single(task_id, rtl)
            except Exception as e:
                print(f"ERROR ({e})")
                passed = False
                detail = str(e)
            else:
                print("PASS" if passed else "FAIL")

            results.append({
                "task_id": task_id,
                "passed":  passed,
                "detail":  "" if passed else detail,
            })

        passed_count = sum(r["passed"] for r in results)
        print("-" * 40)
        print(f"Result  : {passed_count} / {total} passed")
        return results
