"""
RealBench dataset — data loader + simulator.

Expected file layout:
    data/RealBench/golden/golden_rtl.json   (or data/RealBench/golden_rtl.json)
    data/RealBench/golden/golden_spec.json  (or data/RealBench/golden_spec.json)
    data/RealBench/<category>/<design>/verification/
        <design>_top.sv  — placeholder replaced with generated RTL during verify
        Makefile          — verilator-based simulation

Verification:
    Working dir: temp copy of <design>/verification/ with <design>_top.sv replaced
    Command    : make all
    Pass if    : no %Error in stderr AND no "mismatches" in stdout Hint lines
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from functools import cached_property
from pathlib import Path

from .base import Dataset

_MAKE_TIMEOUT = 120  # seconds
_E203_INCLUDE_MARKERS = ('`include "config.v"', '`include "e203_defines.v"')
_SDC_INCLUDE_MARKER = '`include "sd_defines.v"'
# Standalone synopsys case pragmas break Verilator when not on the case line (OpenCores AES).
_AES_SYNOPSYS_PRAGMA_LINE = re.compile(
    r"^[ \t]*//[ \t]*synopsys[ \t]+(?:full_case[ \t]+)?parallel_case[ \t]*\r?\n",
    re.MULTILINE | re.IGNORECASE,
)
_REPO_SOURCE_SKIP_DIRS = {".git", "__pycache__", "figures", "logs", "obj_dir", "verification"}
_REPO_SOURCE_EXCLUDED_SUFFIXES = (
    "_top.sv",
    "_ref.sv",
    "_testbench.sv",
    "_stimulus_gen.sv",
)


class RealBenchDataset(Dataset):
    """
    RealBench benchmark.

    load()          → RTL records from golden_rtl.json
    verify_single() → verilator make all, runs from a temp copy of
                      <design>/verification/ with the generated RTL written as
                      <design>_top.sv (replacing the placeholder file).
    """

    _FOLDER: str = "RealBench"

    # ---------------------------------------------------------------------- #
    # Verification directory lookup
    # ---------------------------------------------------------------------- #

    @cached_property
    def _category_map(self) -> dict[str, Path]:
        """
        Scan data/RealBench/ and build a mapping:
            category_name  →  Path(<category>/)
        """
        base = Path(self._data_dir) / self._FOLDER
        _SKIP_DIRS = {"golden", "original", "realbench_golden_rtl", "realbench_golden_spec", "formal-template"}
        mapping: dict[str, Path] = {}
        for category_dir in sorted(base.iterdir()):
            if (
                not category_dir.is_dir()
                or category_dir.name in _SKIP_DIRS
                or category_dir.name.startswith(".")
            ):
                continue
            mapping[category_dir.name] = category_dir
        return mapping

    @cached_property
    def _design_map(self) -> dict[str, Path]:
        """
        Scan data/RealBench/ and build a mapping:
            design_name  →  Path(<category>/<design>/)
        """
        mapping: dict[str, Path] = {}
        for category_dir in self._category_map.values():
            for design_dir in sorted(category_dir.iterdir()):
                if design_dir.is_dir():
                    mapping.setdefault(design_dir.name, design_dir)
        return mapping

    @cached_property
    def _design_category_map(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for category_name, category_dir in self._category_map.items():
            for design_dir in sorted(category_dir.iterdir()):
                if design_dir.is_dir():
                    mapping.setdefault(design_dir.name, category_name)
        return mapping

    @cached_property
    def _category_designs(self) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {name: [] for name in self._category_map}
        for design_name, category_name in self._design_category_map.items():
            mapping.setdefault(category_name, []).append(design_name)
        for category_name in mapping:
            mapping[category_name] = sorted(mapping[category_name])
        return mapping

    @cached_property
    def _verification_map(self) -> dict[str, Path]:
        """
        Scan data/RealBench/ and build a mapping:
            design_name  →  Path(<category>/<design>/verification/)
        Skips non-design top-level directories (golden files, formal-template, …).
        """
        mapping: dict[str, Path] = {}
        for design_name, design_dir in self._design_map.items():
            verif_dir = design_dir / "verification"
            if verif_dir.is_dir():
                mapping[design_name] = verif_dir
        return mapping

    # ---------------------------------------------------------------------- #
    # Data loading
    # ---------------------------------------------------------------------- #

    def load(self) -> list[dict]:
        raw: dict[str, str] = self._load_golden("golden_rtl.json")
        return [
            {"task_id": task_id, "rtl": rtl_code}
            for task_id, rtl_code in raw.items()
        ]

    @cached_property
    def _golden_design_ids(self) -> list[str]:
        raw: dict[str, str] = self._load_golden("golden_rtl.json")
        return sorted(raw)

    def repo_root(self, task_id: str) -> Path:
        if task_id not in self._design_map:
            raise FileNotFoundError(f"Design directory not found for: {task_id}")
        return self._design_map[task_id]

    def repo_top_module(self, task_id: str) -> str:
        return task_id

    def repo_source_files(self, task_id: str) -> list[Path]:
        design_root = self.repo_root(task_id)
        files: list[Path] = []
        for path in sorted(design_root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in _REPO_SOURCE_SKIP_DIRS for part in path.parts):
                continue
            if path.suffix.lower() not in {".v", ".sv"}:
                continue
            if path.name.endswith(_REPO_SOURCE_EXCLUDED_SUFFIXES):
                continue
            files.append(path.resolve())
        return files

    def load_repo_records(self) -> list[dict[str, str | list[str]]]:
        records = []
        for task_id in sorted(self._verification_map):
            repo_root = self.repo_root(task_id)
            records.append(
                {
                    "task_id": task_id,
                    "repo_root": str(repo_root),
                    "top_module": self.repo_top_module(task_id),
                    "source_files": [str(p) for p in self.repo_source_files(task_id)],
                }
            )
        return records

    def system_root(self, system_name: str) -> Path:
        if system_name not in self._category_map:
            raise FileNotFoundError(f"System directory not found for: {system_name}")
        return self._category_map[system_name]

    def system_designs(self, system_name: str) -> list[str]:
        return list(self._category_designs.get(system_name, []))

    def system_source_files(self, system_name: str) -> list[Path]:
        files: dict[str, Path] = {}
        for design_name in self.system_designs(system_name):
            for path in self.repo_source_files(design_name):
                files[str(path.resolve())] = path.resolve()
        return sorted(files.values())

    def load_system_repo_records(self) -> list[dict[str, str | list[str]]]:
        records = []
        root = Path(self._data_dir) / self._FOLDER
        grouped_designs: dict[str, list[str]] = {"aes": [], "e203_hbirdv2": [], "sdc": []}
        for design_name in self._golden_design_ids:
            system_name = self._logical_system_for_design(design_name)
            grouped_designs.setdefault(system_name, []).append(design_name)

        for system_name in ("aes", "e203_hbirdv2", "sdc"):
            top_modules = grouped_designs.get(system_name, [])
            if not top_modules:
                continue
            files: dict[str, Path] = {}
            for top_module in top_modules:
                for path in self.repo_source_files(top_module):
                    files[str(path.resolve())] = path.resolve()
            records.append(
                {
                    "system": system_name,
                    "repo_root": str(root),
                    "top_modules": top_modules,
                    "source_files": [str(p) for p in sorted(files.values())],
                }
            )
        return records

    @staticmethod
    def _logical_system_for_design(design_name: str) -> str:
        if design_name.startswith("aes_"):
            return "aes"
        if design_name.startswith("e203_"):
            return "e203_hbirdv2"
        if design_name.startswith("sd_") or design_name.startswith("sdc_"):
            return "sdc"
        raise ValueError(f"Cannot infer logical system for RealBench design: {design_name}")

    # ---------------------------------------------------------------------- #
    # Verification  (verilator make all)
    # ---------------------------------------------------------------------- #

    def _system_include_dirs(self, task_id: str) -> list[Path]:
        """
        Absolute -I directories for Verilator when verifying generated RTL.

        RealBench copies only verification/ into a temp dir, so relative
        ../../config paths in Makefiles do not reach the real tree. Golden
        tops often `include config/defines; generated RR tops usually do not.
        """
        system = self._logical_system_for_design(task_id)
        system_root = self.system_root(system)
        if system == "e203_hbirdv2":
            return [
                (system_root / "config").resolve(),
                (system_root / "e203_defines").resolve(),
            ]
        if system == "sdc":
            return [(system_root / "sd_defines").resolve()]
        return []

    @staticmethod
    def _prepend_system_includes(generated_rtl: str, task_id: str) -> str:
        """Prepend standard define headers so RR tops see the same macros as golden RTL."""
        rtl = generated_rtl.lstrip("\n")
        if task_id.startswith("e203_"):
            if any(marker in rtl for marker in _E203_INCLUDE_MARKERS):
                return generated_rtl
            prefix = "\n".join(_E203_INCLUDE_MARKERS) + "\n\n"
            return prefix + rtl
        if task_id.startswith("sd_") or task_id.startswith("sdc_"):
            if _SDC_INCLUDE_MARKER in rtl:
                return generated_rtl
            return f"{_SDC_INCLUDE_MARKER}\n\n{rtl}"
        return generated_rtl

    @staticmethod
    def _sanitize_aes_rtl(generated_rtl: str, task_id: str) -> str:
        """Drop synopsys full_case/parallel_case comment lines (sim-only; Verilator-hostile)."""
        if not task_id.startswith("aes_"):
            return generated_rtl
        return _AES_SYNOPSYS_PRAGMA_LINE.sub("", generated_rtl)

    @classmethod
    def _prepare_rtl_for_verify(cls, generated_rtl: str, task_id: str) -> str:
        rtl = cls._prepend_system_includes(generated_rtl, task_id)
        return cls._sanitize_aes_rtl(rtl, task_id)

    def _patch_verification_makefile(self, makefile_path: Path, task_id: str) -> None:
        """Inject absolute include paths (and E203 warning waivers) into the temp Makefile."""
        include_dirs = self._system_include_dirs(task_id)
        if not include_dirs:
            return

        inc_flags = " ".join(f"-I{path}" for path in include_dirs)
        extra = f"VERILATOR_FLAGS += {inc_flags}"
        if task_id.startswith("e203_"):
            extra += " -Wno-ALWNEVER"

        text = makefile_path.read_text(encoding="utf-8")
        if inc_flags in text:
            return

        anchor = "VERILATOR_INPUT"
        if anchor in text:
            text = text.replace(anchor, f"{extra}\n{anchor}", 1)
        else:
            text = text.rstrip() + f"\n{extra}\n"
        makefile_path.write_text(text, encoding="utf-8")

    def verify_single(self, task_id: str, generated_rtl: str) -> tuple[bool, str]:
        verif_map = self._verification_map
        if task_id not in verif_map:
            return False, f"Verification directory not found for: {task_id}"

        verification_dir = verif_map[task_id]

        # Use /run/user/<uid>/ for the temp dir (same as reference implementation)
        user_tmp_root = Path(f"/run/user/{os.getuid()}")
        user_tmp_root.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=user_tmp_root) as temp_dir:
            temp_path = Path(temp_dir)
            shutil.copytree(verification_dir, temp_path, dirs_exist_ok=True)

            # Replace the placeholder top file with the generated RTL
            top_file = temp_path / f"{task_id}_top.sv"
            if top_file.exists():
                top_file.unlink()
            prepared_rtl = self._prepare_rtl_for_verify(generated_rtl, task_id)
            top_file.write_text(prepared_rtl, encoding="utf-8")

            makefile_path = temp_path / "Makefile"
            if makefile_path.is_file():
                self._patch_verification_makefile(makefile_path, task_id)

            try:
                ret = subprocess.run(
                    ["make", "all"],
                    cwd=temp_path,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=_MAKE_TIMEOUT,
                )
            except subprocess.TimeoutExpired:
                return False, f"[make all]\nTIMEOUT after {_MAKE_TIMEOUT}s"

            # --- Syntax check: %Error / %Warning lines in stderr ---
            syntax_err_msg = ""
            for line in ret.stderr.split("\n"):
                if line.startswith("%Error") or line.startswith("%Warning"):
                    syntax_err_msg += line + "\n"

            if syntax_err_msg:
                return False, "[Syntax]\n" + syntax_err_msg

            # --- Semantic check: mismatch Hint lines in stdout ---
            semantic_err_msg = ""
            for line in ret.stdout.split("\n"):
                if "Hint: Output" in line and "no mismatches" in line:
                    continue
                if "Hint: Output" in line and "mismatches" in line:
                    semantic_err_msg += line[6:] + "\n"

            passed = semantic_err_msg == ""
            detail = "" if passed else "[Semantic]\n" + semantic_err_msg
            return passed, detail
