"""
Prompt loading utilities for src/prompts/.

All prompt files live in this directory.  Use load_prompt() to read them.
Files that contain format placeholders (e.g. {golden}) are templates;
call .format(**kwargs) on the returned string before passing to the backend.
"""

from pathlib import Path

_DIR = Path(__file__).parent


def load_prompt(name: str) -> str:
    """
    Load a prompt file from src/prompts/<name>.txt.

    Args:
        name: File stem, e.g. "spec2rtl", "gpt_score", "rtl2spec_default".

    Returns:
        Prompt string (stripped).

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    path = _DIR / f"{name}.txt"
    if not path.exists():
        available = sorted(p.stem for p in _DIR.glob("*.txt"))
        raise FileNotFoundError(
            f"Prompt file not found: {path}\n"
            f"Available prompts: {available}"
        )
    return path.read_text(encoding="utf-8").strip()


def load_default_refinement_example(stem: str = "default_refinement_example") -> dict[str, str | float | int]:
    """
    Load a fixed RTL+spec pair from ``src/prompts/{stem}_spec.txt`` and ``{stem}_rtl.v``.

    Used by RAG ``retrieval_mode: default_single`` (same reference for every refinement).
    """
    spec_path = _DIR / f"{stem}_spec.txt"
    rtl_path = _DIR / f"{stem}_rtl.v"
    if not rtl_path.is_file():
        rtl_path = _DIR / f"{stem}_rtl.txt"
    missing = [p for p in (spec_path, rtl_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Default refinement example not found (stem={stem!r}): "
            + ", ".join(str(p) for p in missing)
        )
    return {
        "spec": spec_path.read_text(encoding="utf-8").strip(),
        "rtl": rtl_path.read_text(encoding="utf-8").strip(),
        "score": 0.0,
        "id": -1,
    }
