import re
from pathlib import Path

from ..backend.factory import BackendFactory
from ..llm_tokens import record_llm_tokens
from ..prompt_markers import extract_rtl_from_response, wrap_spec_for_prompt
from ..prompts import load_prompt
from ..utils import load_config
from .base import Task

_DEFAULT_SPEC2RTL_PROMPT = "spec2rtl"
_MODULE_BLOCK_RE = r"(?ms)\bmodule\s+{name}\b.*?\bendmodule\b"


def is_repo_spec2rtl_prompt(prompt_name: str | None) -> bool:
    """True when the configured spec2rtl prompt is the repo top-module-only template."""
    if not prompt_name:
        return False
    return Path(prompt_name).stem == "spec2rtl_repo"


class Spec2RTLTask(Task):
    def __init__(self, backend, prompt_path: str | None = None):
        self._backend = backend
        stem = prompt_path or _DEFAULT_SPEC2RTL_PROMPT
        self._prompt_stem = stem
        self._template = load_prompt(stem)

    def run(self, spec: str, *, top_module: str | None = None) -> str:
        spec_body = wrap_spec_for_prompt(spec)
        parts = [self._template]
        if top_module:
            parts.extend(
                [
                    "",
                    "[Target Top Module]",
                    top_module.strip(),
                ]
            )
        parts.extend(["", "Question:", spec_body, "Answer:"])
        prompt = "\n".join(parts)
        raw, in_tok, out_tok = self._backend.generate(prompt)
        record_llm_tokens(in_tok, out_tok)
        return self._extract_modules(raw, top_module=top_module)

    @staticmethod
    def _extract_module_block(raw: str, module_name: str) -> str | None:
        pattern = re.compile(_MODULE_BLOCK_RE.format(name=re.escape(module_name)))
        match = pattern.search(raw)
        if match:
            return match.group(0).strip()
        return None

    @classmethod
    def _extract_modules(cls, raw: str, *, top_module: str | None = None) -> str:
        """Extract RTL from markers or module blocks; repo mode keeps one named module."""
        marked = extract_rtl_from_response(raw)
        if marked is not None:
            raw = marked
        if top_module:
            block = cls._extract_module_block(raw, top_module)
            if block:
                return block
        matches = re.findall(r"(module\b.*?endmodule)", raw, re.DOTALL)
        if top_module and matches:
            for block in matches:
                if re.search(rf"(?m)^\s*module\s+{re.escape(top_module)}\b", block):
                    return block.strip()
        if matches:
            return "\n\n".join(m.strip() for m in matches)
        return raw.strip()


# --------------------------------------------------------------------------- #
# Convenience function (preserves original flat API)
# --------------------------------------------------------------------------- #
def spec2rtl(
    spec: str,
    config_path: str = "config/config.yaml",
    mode: str | None = None,
) -> str:
    """
    Convert a natural-language specification to a Verilog RTL module.

    Args:
        spec:         Natural-language specification string.
        config_path:  Path to config.yaml.
        mode:         "cloud" or "local" — overrides config value if provided.

    Returns:
        Verilog RTL code.
    """
    config = load_config(config_path)
    task_cfg = config.get("spec2rtl", {})
    if mode:
        task_cfg = {**task_cfg, "mode": mode}
    backend = BackendFactory.from_config(task_cfg, config.get("api", {}))
    prompt = task_cfg.get("prompt")
    return Spec2RTLTask(backend, prompt_path=prompt).run(spec)
