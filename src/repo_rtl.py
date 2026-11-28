"""Utilities for parsing multi-file Verilog repos into module graphs and DAGs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any


_REALBENCH_EXCLUDED_SUFFIXES = (
    "_top.sv",
    "_ref.sv",
    "_testbench.sv",
    "_stimulus_gen.sv",
)
_SKIP_DIR_NAMES = {".git", "__pycache__", "figures", "logs", "obj_dir"}
_REALBENCH_SKIP_DIR_NAMES = _SKIP_DIR_NAMES | {"verification"}
_MODULE_BLOCK_RE = r"(?ms)\bmodule\s+{name}\b.*?\bendmodule\b"
_DEFAULT_PYVERILOG_PARSE_DEFINES = ("DISABLE_SV_ASSERTION",)


def merge_preprocess_defines(extra: list[str] | None = None) -> list[str]:
    """Default repo parse defines plus optional extras (e.g. E203_HAS_CSR_NICE)."""
    merged: list[str] = []
    seen: set[str] = set()
    for name in (*_DEFAULT_PYVERILOG_PARSE_DEFINES, *(extra or [])):
        key = str(name).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(key)
    return merged
_MACRO_HELPER_FILENAMES = {"config.v"}
_MACRO_HELPER_SUFFIXES = ("_defines.v",)


@dataclass
class RepoModule:
    module_name: str
    source_file: str
    rtl: str
    child_modules: list[str]
    descendant_modules: list[str]
    external_modules: list[str]
    parent_modules: list[str]
    reachable_top_modules: list[str]
    dag_depth: int
    is_leaf: bool
    is_top_module: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "source_file": self.source_file,
            "rtl": self.rtl,
            "child_modules": self.child_modules,
            "descendant_modules": self.descendant_modules,
            "external_modules": self.external_modules,
            "parent_modules": self.parent_modules,
            "reachable_top_modules": self.reachable_top_modules,
            "dag_depth": self.dag_depth,
            "is_leaf": self.is_leaf,
            "is_top_module": self.is_top_module,
        }


def discover_repo_verilog_files(repo_root: str | Path) -> list[Path]:
    """Recursively discover Verilog/SystemVerilog files under a repo root."""
    root = Path(repo_root).resolve()
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIR_NAMES for part in path.parts):
            continue
        if path.suffix.lower() not in {".v", ".sv"}:
            continue
        files.append(path.resolve())
    return files


def discover_realbench_verilog_files(design_root: str | Path) -> list[Path]:
    """Return repo source files for a RealBench design, excluding verification-only helpers."""
    root = Path(design_root).resolve()
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _REALBENCH_SKIP_DIR_NAMES for part in path.parts):
            continue
        if path.suffix.lower() not in {".v", ".sv"}:
            continue
        if path.name.endswith(_REALBENCH_EXCLUDED_SUFFIXES):
            continue
        files.append(path.resolve())
    return files


def build_module_dag(
    repo_root: str | Path,
    top_module: str,
    *,
    source_files: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Parse a Verilog repo and return reachable modules in leaf-to-top order."""
    manifest = build_repo_manifest(repo_root, [top_module], source_files=source_files)
    return {
        "repo_root": manifest["repo_root"],
        "top_module": top_module,
        "source_files": manifest["source_files"],
        "module_order": manifest["design_orders"][top_module],
        "modules": manifest["modules"],
    }


def resolve_module_entries(
    repo_root: str | Path,
    module_names: list[str],
    *,
    source_files: list[str | Path] | None = None,
) -> list[dict[str, str]]:
    """Resolve source file and RTL text for named modules without parsing the full DAG."""
    root = Path(repo_root).resolve()
    source_paths = _normalise_source_paths(
        root,
        source_files or discover_repo_verilog_files(root),
    )
    if not source_paths:
        return []
    macro_helper_paths = _discover_macro_helper_files(root, source_paths)
    all_source_paths = sorted(dict.fromkeys(source_paths + macro_helper_paths))
    source_cache = {
        p.resolve(): p.read_text(encoding="utf-8", errors="ignore")
        for p in all_source_paths
    }
    entries: list[dict[str, str]] = []
    for module_name in sorted(dict.fromkeys(module_names)):
        source_path = _find_module_source_path(module_name, source_cache)
        source_file = _relative_or_absolute(source_path, root)
        entries.append(
            {
                "module_name": module_name,
                "source_file": source_file,
                "rtl": _extract_module_text(
                    source_cache[source_path],
                    module_name,
                    fallback_path=source_file,
                ),
            }
        )
    return entries


def build_repo_manifest(
    repo_root: str | Path,
    top_modules: list[str],
    *,
    source_files: list[str | Path] | None = None,
    preprocess_defines: list[str] | None = None,
) -> dict[str, Any]:
    """Parse a repo once and build a manifest for one or more top modules."""
    root = Path(repo_root).resolve()
    source_paths = _normalise_source_paths(
        root,
        source_files or discover_repo_verilog_files(root),
    )
    if not source_paths:
        raise ValueError(f"No Verilog/SystemVerilog files found under: {root}")
    macro_helper_paths = _discover_macro_helper_files(root, source_paths)
    all_source_paths = sorted(dict.fromkeys(source_paths + macro_helper_paths))

    try:
        from pyverilog.vparser.ast import InstanceList, ModuleDef
        from pyverilog.vparser.parser import ParseError, parse
        from pyverilog.vparser.preprocessor import preprocess
    except ImportError as e:
        raise ImportError(
            "pyverilog is required for --mode repo. "
            "Install dependencies from config/requirements.txt or conda_env.yml."
        ) from e

    include_dirs = _discover_include_dirs(root) | {str(p.parent) for p in all_source_paths}
    source_cache = {
        p.resolve(): p.read_text(encoding="utf-8", errors="ignore")
        for p in all_source_paths
    }
    module_defs, disabled_modules = _parse_module_defs(
        source_paths,
        include_dirs=sorted(include_dirs),
        preprocess_defines=merge_preprocess_defines(preprocess_defines),
        macro_helper_paths=macro_helper_paths,
        module_def_type=ModuleDef,
        instance_list_type=InstanceList,
        source_cache=source_cache,
        root=root,
        parse_fn=parse,
        parse_error_type=ParseError,
        preprocess_fn=preprocess,
    )

    requested_top_modules = sorted(dict.fromkeys(top_modules))
    missing_tops = [name for name in requested_top_modules if name not in module_defs]
    skipped_top_modules = [name for name in missing_tops if name in disabled_modules]
    unresolved_missing_tops = [
        name for name in missing_tops if name not in set(skipped_top_modules)
    ]
    if unresolved_missing_tops:
        available = sorted(module_defs)
        raise ValueError(
            f"Top modules not found in parsed modules: {unresolved_missing_tops}. "
            f"Available modules: {available[:20]}"
        )
    top_modules = [
        name for name in requested_top_modules
        if name not in set(skipped_top_modules)
    ]
    if not top_modules:
        raise ValueError(
            f"All requested top modules were disabled by preprocessing: {requested_top_modules}"
        )
    skipped_module_entries = resolve_module_entries(
        root,
        skipped_top_modules,
        source_files=all_source_paths,
    )

    reachable = _reachable_from_tops(top_modules, module_defs)
    internal_children: dict[str, list[str]] = {}
    external_children: dict[str, list[str]] = {}
    parents: dict[str, set[str]] = defaultdict(set)
    for module_name in reachable:
        instances = module_defs[module_name]["instances"]
        internal = sorted(child for child in instances if child in reachable)
        external = sorted(child for child in instances if child not in reachable)
        internal_children[module_name] = internal
        external_children[module_name] = external
        for child in internal:
            parents[child].add(module_name)

    order = _forest_leaf_to_top_order(top_modules, internal_children)
    depth_cache: dict[str, int] = {}
    desc_cache: dict[str, list[str]] = {}
    reachable_tops = _reachable_top_modules(top_modules, internal_children)
    design_orders = {
        top: _leaf_to_top_order(top, internal_children)
        for top in top_modules
    }
    modules: list[RepoModule] = []
    for module_name in order:
        modules.append(
            RepoModule(
                module_name=module_name,
                source_file=module_defs[module_name]["source_file"],
                rtl=module_defs[module_name]["rtl"],
                child_modules=internal_children[module_name],
                descendant_modules=_descendant_modules(module_name, internal_children, desc_cache),
                external_modules=external_children[module_name],
                parent_modules=sorted(parents.get(module_name, set())),
                reachable_top_modules=reachable_tops.get(module_name, []),
                dag_depth=_dag_depth(module_name, internal_children, depth_cache),
                is_leaf=not internal_children[module_name],
                is_top_module=module_name in top_modules,
            )
        )

    return {
        "repo_root": str(root),
        "requested_top_modules": requested_top_modules,
        "skipped_top_modules": skipped_top_modules,
        "skipped_modules": skipped_module_entries,
        "top_modules": top_modules,
        "source_files": [_relative_or_absolute(p, root) for p in all_source_paths],
        "module_generation_order": [m.module_name for m in modules],
        "design_orders": design_orders,
        "modules": [m.to_dict() for m in modules],
    }


def _parse_module_defs(
    source_paths: list[Path],
    *,
    include_dirs: list[str],
    preprocess_defines: list[str],
    macro_helper_paths: list[Path],
    module_def_type: Any,
    instance_list_type: Any,
    source_cache: dict[Path, str],
    root: Path,
    parse_fn: Any,
    parse_error_type: type[Exception],
    preprocess_fn: Any,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    module_defs: dict[str, dict[str, Any]] = {}
    disabled_modules: set[str] = set()
    for source_path in source_paths:
        parse_inputs = [str(p) for p in macro_helper_paths if p != source_path]
        parse_inputs.append(str(source_path))
        try:
            ast, _ = parse_fn(
                parse_inputs,
                preprocess_include=include_dirs,
                preprocess_define=preprocess_defines,
            )
        except parse_error_type as exc:
            disabled_declared_modules = _disabled_module_names_after_preprocess(
                source_path=source_path,
                source_text=source_cache[source_path],
                preprocess_inputs=parse_inputs,
                include_dirs=include_dirs,
                preprocess_defines=preprocess_defines,
                preprocess_fn=preprocess_fn,
                error=exc,
            )
            if disabled_declared_modules:
                disabled_modules.update(disabled_declared_modules)
                continue
            raise
        for definition in getattr(ast.description, "definitions", []):
            if not isinstance(definition, module_def_type):
                continue
            module_name = definition.name
            source_file = _relative_or_absolute(source_path, root)
            module_defs[module_name] = {
                "module_name": module_name,
                "source_path": source_path,
                "source_file": source_file,
                "rtl": _extract_module_text(
                    source_cache[source_path],
                    module_name,
                    fallback_path=source_file,
                ),
                "instances": sorted(_collect_instance_modules(definition, instance_list_type)),
            }
    return module_defs, disabled_modules


def _normalise_source_paths(root: Path, source_files: list[str | Path]) -> list[Path]:
    source_paths: list[Path] = []
    for entry in source_files:
        path = Path(entry)
        if not path.is_absolute():
            path = root / path
        source_paths.append(path.resolve())
    return source_paths


def _disabled_module_names_after_preprocess(
    *,
    source_path: Path,
    source_text: str,
    preprocess_inputs: list[str],
    include_dirs: list[str],
    preprocess_defines: list[str],
    preprocess_fn: Any,
    error: Exception,
) -> set[str]:
    """Skip files whose only module declarations disappear after preprocessing."""
    if "at end of input" not in str(error):
        return set()
    declared_modules = set(_declared_module_names(source_text))
    if not declared_modules:
        return set()
    try:
        preprocessed = preprocess_fn(
            preprocess_inputs,
            include=include_dirs,
            define=preprocess_defines,
        )
    except Exception:
        return set()
    surviving_modules = set(_declared_module_names(preprocessed))
    disabled_modules = declared_modules - surviving_modules
    if disabled_modules != declared_modules:
        return set()
    return disabled_modules


def _declared_module_names(source_text: str) -> list[str]:
    text = _strip_verilog_comments(source_text)
    return re.findall(r"(?m)^\s*module\s+([A-Za-z_][A-Za-z0-9_$]*)\b", text)


def _discover_macro_helper_files(root: Path, source_paths: list[Path]) -> list[Path]:
    candidate_prefixes = {
        path.relative_to(root).parts[0]
        for path in source_paths
        if path.is_relative_to(root) and path.relative_to(root).parts
    }
    helpers: dict[str, Path] = {}
    for prefix in sorted(candidate_prefixes):
        search_root = root / prefix
        if not search_root.is_dir():
            continue
        for path in sorted(search_root.rglob("*.v")):
            if not path.is_file():
                continue
            if any(part in _REALBENCH_SKIP_DIR_NAMES for part in path.parts):
                continue
            if not (
                path.name in _MACRO_HELPER_FILENAMES
                or path.name.endswith(_MACRO_HELPER_SUFFIXES)
            ):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "`define" not in text:
                continue
            if _declared_module_names(text):
                continue
            helpers[str(path.resolve())] = path.resolve()
    return sorted(helpers.values())


def _strip_verilog_comments(source_text: str) -> str:
    text = re.sub(r"//.*?$", "", source_text, flags=re.MULTILINE)
    return re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)


def _find_module_source_path(module_name: str, source_cache: dict[Path, str]) -> Path:
    matches: list[Path] = []
    pattern = re.compile(_MODULE_BLOCK_RE.format(name=re.escape(module_name)))
    for path, text in source_cache.items():
        if pattern.search(text):
            matches.append(path)
    if not matches:
        raise ValueError(f"Could not resolve source file for module: {module_name}")
    matches.sort(key=lambda p: (len(str(p)), str(p)))
    return matches[0]


def _discover_include_dirs(root: Path) -> set[str]:
    include_dirs = {str(root)}
    for path in root.rglob("*"):
        if not path.is_dir():
            continue
        if any(part in _SKIP_DIR_NAMES for part in path.parts):
            continue
        include_dirs.add(str(path.resolve()))
    return include_dirs


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _extract_module_text(source_text: str, module_name: str, *, fallback_path: str) -> str:
    pattern = re.compile(_MODULE_BLOCK_RE.format(name=re.escape(module_name)))
    match = pattern.search(source_text)
    if match:
        return match.group(0).strip()
    raise ValueError(f"Failed to extract module block for {module_name!r} from {fallback_path}")


def _collect_instance_modules(module_def: Any, instance_list_type: Any) -> set[str]:
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, instance_list_type):
            for instance in getattr(node, "instances", []):
                if getattr(instance, "module", None):
                    found.add(instance.module)
        for child in node.children():
            walk(child)

    walk(module_def)
    return found


def _reachable_from_top(top_module: str, module_defs: dict[str, dict[str, Any]]) -> set[str]:
    seen: set[str] = set()

    def dfs(module_name: str) -> None:
        if module_name in seen or module_name not in module_defs:
            return
        seen.add(module_name)
        for child in module_defs[module_name]["instances"]:
            dfs(child)

    dfs(top_module)
    return seen


def _reachable_from_tops(top_modules: list[str], module_defs: dict[str, dict[str, Any]]) -> set[str]:
    seen: set[str] = set()
    for top_module in top_modules:
        seen |= _reachable_from_top(top_module, module_defs)
    return seen


def _leaf_to_top_order(
    top_module: str,
    internal_children: dict[str, list[str]],
) -> list[str]:
    order: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(module_name: str) -> None:
        if module_name in visited:
            return
        if module_name in visiting:
            raise ValueError(f"Cycle detected in module graph around: {module_name}")
        visiting.add(module_name)
        for child in internal_children.get(module_name, []):
            dfs(child)
        visiting.remove(module_name)
        visited.add(module_name)
        order.append(module_name)

    dfs(top_module)
    return order


def _forest_leaf_to_top_order(
    top_modules: list[str],
    internal_children: dict[str, list[str]],
) -> list[str]:
    order: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(module_name: str) -> None:
        if module_name in visited:
            return
        if module_name in visiting:
            raise ValueError(f"Cycle detected in module graph around: {module_name}")
        visiting.add(module_name)
        for child in internal_children.get(module_name, []):
            dfs(child)
        visiting.remove(module_name)
        visited.add(module_name)
        order.append(module_name)

    for top_module in top_modules:
        dfs(top_module)
    return order


def _reachable_top_modules(
    top_modules: list[str],
    internal_children: dict[str, list[str]],
) -> dict[str, list[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    for top_module in top_modules:
        stack = [top_module]
        seen: set[str] = set()
        while stack:
            module_name = stack.pop()
            if module_name in seen:
                continue
            seen.add(module_name)
            mapping[module_name].add(top_module)
            stack.extend(internal_children.get(module_name, []))
    return {module: sorted(tops) for module, tops in mapping.items()}


def _descendant_modules(
    module_name: str,
    internal_children: dict[str, list[str]],
    cache: dict[str, list[str]],
) -> list[str]:
    if module_name in cache:
        return cache[module_name]
    descendants: set[str] = set()
    for child in internal_children.get(module_name, []):
        descendants.add(child)
        descendants.update(_descendant_modules(child, internal_children, cache))
    cache[module_name] = sorted(descendants)
    return cache[module_name]


def _dag_depth(
    module_name: str,
    internal_children: dict[str, list[str]],
    cache: dict[str, int],
) -> int:
    if module_name in cache:
        return cache[module_name]
    children = internal_children.get(module_name, [])
    if not children:
        cache[module_name] = 0
        return 0
    cache[module_name] = 1 + max(_dag_depth(child, internal_children, cache) for child in children)
    return cache[module_name]
