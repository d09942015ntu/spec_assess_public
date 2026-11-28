#!/usr/bin/env python3
"""
Write a copy of a YAML config with dotted-key overrides.

    python3 scripts/make_config.py BASE.yaml OUT.yaml rtl2spec.cloud.model=qwen/qwen3-coder \
        rag.retrieval_mode=default_single rag.top_k=1

Values are parsed as YAML scalars, so ``1`` becomes an int, ``true`` a bool and
``null`` None. Used by the experiment scripts to derive per-run configs without
editing config/*.yaml.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml


def set_dotted(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        child = node.get(key)
        if not isinstance(child, dict):
            child = {}
            node[key] = child
        node = child
    node[keys[-1]] = value


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    base, out, *overrides = argv
    cfg = yaml.safe_load(Path(base).read_text(encoding="utf-8")) or {}
    for item in overrides:
        if "=" not in item:
            print(f"bad override (expected key=value): {item}", file=sys.stderr)
            return 2
        key, raw = item.split("=", 1)
        set_dotted(cfg, key.strip(), yaml.safe_load(raw) if raw else "")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
