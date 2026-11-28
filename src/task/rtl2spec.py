"""RTL → natural-language specification (stage 1 of the spec pipeline)."""

from __future__ import annotations

from ..backend.factory import BackendFactory
from ..llm_tokens import record_llm_tokens
from ..prompt_markers import append_rtl_to_prompt, extract_spec_from_response
from ..prompts import load_prompt
from ..utils import load_config


class RTL2SpecTask:
    """Call the LLM to describe Verilog RTL in natural language."""

    def __init__(self, backend, prompt_path: str | None = None):
        self._backend = backend
        self._prompt_stem = prompt_path or "2_spec_aware"
        self._template = load_prompt(self._prompt_stem)

    def _finalize_spec(self, raw: str) -> str:
        return extract_spec_from_response(raw)

    def run(self, rtl_code: str) -> str:
        prompt = append_rtl_to_prompt(self._template, rtl_code)
        raw, in_tok, out_tok = self._backend.generate(prompt)
        record_llm_tokens(in_tok, out_tok)
        return self._finalize_spec(raw)

    @staticmethod
    def _truncate(text: str, max_chars: int = 2200) -> str:
        text = text.strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 15].rstrip() + "\n...[truncated]"

    def build_bottom_up_prompt(
        self,
        rtl_code: str,
        *,
        module_name: str,
        child_specs: list[dict[str, str]] | None = None,
        source_file: str | None = None,
        top_module: str | None = None,
    ) -> str:
        lines = [self._template]
        lines.extend(["", "[Bottom-Up Module Context]"])
        lines.append(f"Module name: {module_name}")
        if top_module:
            lines.append(f"Top module: {top_module}")
        if source_file:
            lines.append(f"Source file: {source_file}")

        child_specs = child_specs or []
        if child_specs:
            lines.extend(
                [
                    "",
                    "[Direct Child Module Specs]",
                    "Use these child-module summaries as implementation context when describing "
                    "the current module's behavior and system role.",
                ]
            )
            for child in child_specs:
                child_name = child.get("module_name", "unknown_child")
                child_spec = self._truncate(child.get("spec", ""))
                lines.append(f"### {child_name}")
                lines.append(child_spec or "(empty)")
        else:
            lines.extend(["", "[Direct Child Module Specs]", "(none)"])

        return append_rtl_to_prompt("\n".join(lines), rtl_code)

    def run_bottom_up_module(
        self,
        rtl_code: str,
        *,
        module_name: str,
        child_specs: list[dict[str, str]] | None = None,
        source_file: str | None = None,
        top_module: str | None = None,
    ) -> str:
        prompt = self.build_bottom_up_prompt(
            rtl_code,
            module_name=module_name,
            child_specs=child_specs,
            source_file=source_file,
            top_module=top_module,
        )
        raw, in_tok, out_tok = self._backend.generate(prompt)
        record_llm_tokens(in_tok, out_tok)
        return self._finalize_spec(raw)

    def build_repo_prompt(
        self,
        rtl_code: str,
        *,
        module_name: str,
        child_specs: list[dict[str, str]] | None = None,
        source_file: str | None = None,
        top_module: str | None = None,
    ) -> str:
        lines = [self._template, "", "[Current Module]"]
        lines.append(f"Module name: {module_name}")
        if top_module:
            lines.append(f"Top module: {top_module}")
        if source_file:
            lines.append(f"Source file: {source_file}")

        child_specs = child_specs or []
        if child_specs:
            lines.extend(["", "[Direct Child Module Specs]"])
            for child in child_specs:
                child_name = child.get("module_name", "unknown_child")
                child_spec = self._truncate(child.get("spec", ""))
                lines.append(f"### {child_name}")
                lines.append(child_spec or "(empty)")
        else:
            lines.extend(["", "[Direct Child Module Specs]", "(none)"])

        return append_rtl_to_prompt("\n".join(lines), rtl_code)

    def run_repo_module(
        self,
        rtl_code: str,
        *,
        module_name: str,
        child_specs: list[dict[str, str]] | None = None,
        source_file: str | None = None,
        top_module: str | None = None,
    ) -> str:
        prompt = self.build_repo_prompt(
            rtl_code,
            module_name=module_name,
            child_specs=child_specs,
            source_file=source_file,
            top_module=top_module,
        )
        raw, in_tok, out_tok = self._backend.generate(prompt)
        record_llm_tokens(in_tok, out_tok)
        return self._finalize_spec(raw)


def rtl2spec(
    verilog_code: str,
    config_path: str = "config/config.yaml",
    prompt: str | None = None,
) -> str:
    config = load_config(config_path)
    task_cfg = config.get("rtl2spec", {})
    api_cfg = config.get("api", {})
    backend = BackendFactory.from_config(task_cfg, api_cfg)
    task = RTL2SpecTask(backend, prompt_path=prompt or task_cfg.get("prompt"))
    return task.run(verilog_code)


def rtl2spec_with_rag(
    verilog_code: str,
    config_path: str = "config/config.yaml",
    prompt: str | None = None,
) -> str:
    """
    Placeholder: full RAG pipeline needs ``src.rag.retriever.RAGRetriever``.
    Use ``python -m src.gen_spec --with-rag-refinement`` when available.
    """
    raise NotImplementedError(
        "rtl2spec_with_rag requires RAGRetriever; use gen_spec --with-rag-refinement "
        "or gen_spec --with-refinement-no-rag for refinement without a corpus."
    )
