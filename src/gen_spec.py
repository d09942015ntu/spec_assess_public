"""
Generate natural-language specifications from Verilog RTL code.

Usage
-----
Single-file mode  (convert one .v file):
    python -m src.gen_spec --mode single --file path/to/module.v

Dataset mode  (convert an entire benchmark dataset):
    python -m src.gen_spec --mode dataset --dataset verilogeval
    python -m src.gen_spec --mode dataset --dataset rtllm
    python -m src.gen_spec --mode dataset --dataset verilogeval --output my_output.json

Dataset mode with custom JSON input (instead of a named dataset):
    python -m src.gen_spec --mode dataset --input my_rtl.json --output my_spec.json

    Input JSON formats accepted:
      {"task_id": "rtl_code", ...}                        (dict)
      [{"task_id": "...", "rtl": "..."}, ...]             (list)

Repo mode  (bottom-up module DAG generation):
    python -m src.gen_spec --mode repo --dataset realbench --output realbench_repo_spec.json
    python -m src.gen_spec --mode repo --repo-root path/to/repo --top-module top_name
    python -m src.gen_spec --mode repo --dataset realbench --manifest-input outputs/analysis/realbench_arch_YYYYMMDD_HHMMSS/json

Optional flags:
    --config  path/to/config.yaml   (default: config/config.yaml)
    --output  path/to/output.json   (dataset/repo mode only; auto-named if omitted)
    --with-rag-decision             After RTL→spec, call LLM judge (RTL + spec) → rag_needed JSON
    --rag-decision-prompt NAME      Judge prompt stem in src/prompts/ or file path (optional)
    --with-refinement-no-rag        No corpus/FAISS: second LLM pass refines spec from RTL + draft only
    --refinement-no-rag-prompt NAME Template stem for that pass (default: spec_refinement_no_rag)
    --with-rag-refinement           RAG: initial spec → FAISS retrieve top-k → LLM refine (corpus-backed)
    --rag-only-if-judge             With --with-rag-refinement + --with-rag-decision: judge the draft first;
                                    run retrieve+refine only when rag_needed is true; else keep generated_spec
    --refinement-prompt NAME        Refiner prompt stem for RAG path (default: spec_refinement)
    --top-k INT                     Retrieved reference specs for RAG refinement (default: 3)
    --refinement-llm-pick-best      After refinement, LLM judge (RTL + draft + refined) picks which to keep
                                    in refined_spec (config: spec_refinement.pick_best_via_llm / pick_best_prompt)

RAG config (config.yaml ``rag``): ``retrieval_mode`` = ``single`` (default),
``hybrid_judge_gaps`` (needs ``rag_decision`` / ``--with-rag-decision`` before retrieve),
``hybrid_rtl_heuristic_gaps`` (regex cues on RTL, no judge), ``hybrid_rtl_llm_gaps``
(one short LLM call for JSON ``queries``; optional fallback to heuristic),
``random_single_per_task`` (sample ``top_k`` distinct corpus examples per task),
``random_single_fixed`` (sample a distinct pool once on first retrieve, capped by corpus size; reuse for the run), or
``default_single`` (always use the fixed RTL+spec pair under ``src/prompts/{default_example_stem}_*``; no FAISS).
Per-entry JSON may include ``retrieval_queries`` (primary / extra / gap_query_source).
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any


from .backend.factory import BackendFactory
from .dataset.factory import DatasetFactory
from .llm_tokens import print_llm_token_summary, record_llm_tokens, reset_llm_token_totals
from .prompts import load_prompt
from .task.rag_decision import (
    RAGDecisionTask,
    adaptive_rag_should_run,
    backend_config_for_rag_judge,
    rag_decision_prompt_from_config,
)
from .task.rtl2spec import RTL2SpecTask
from .task.spec_refinement import (
    SpecRefinementTask,
    backend_config_for_refinement,
    format_judge_context_for_refinement,
    refinement_prompt_from_config,
)
from .repo_spec import build_submodule_specs, compose_design_spec, final_module_spec
from .utils import load_config


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _build_task(config: dict, prompt_path: str | None = None) -> RTL2SpecTask:
    """Construct an RTL2SpecTask from the loaded config.

    prompt resolution: CLI --prompt > config rtl2spec.prompt > built-in default
    """
    task_cfg = config.get("rtl2spec", {})
    api_cfg  = config.get("api", {})
    backend  = BackendFactory.from_config(task_cfg, api_cfg)
    resolved = prompt_path or task_cfg.get("prompt")
    return RTL2SpecTask(backend, prompt_path=resolved)


def _generate_spec(rtl_code: str, task: RTL2SpecTask) -> str:
    """Core logic: call the LLM to generate a spec from RTL code."""
    return task.run(rtl_code)


def _repo_group_id(record: dict[str, Any]) -> str:
    return str(
        record.get("system")
        or record.get("group_id")
        or record.get("task_id")
        or record.get("repo_root")
    )


def _resolved_rtl2spec_prompt_name(config: dict, prompt_path: str | None) -> str:
    task_cfg = config.get("rtl2spec", {})
    return prompt_path or task_cfg.get("prompt") or "2_spec_aware"


def _is_repo_aware_prompt(prompt_name: str) -> bool:
    return Path(prompt_name).stem == "repo_module_spec"


def _preprocess_defines_from_config(config: dict) -> list[str]:
    repo_cfg = config.get("repo") or {}
    extra = repo_cfg.get("preprocess_defines_extra") or repo_cfg.get("preprocess_defines") or []
    if not isinstance(extra, list):
        raise ValueError("config repo.preprocess_defines_extra must be a list of macro names")
    from .repo_rtl import merge_preprocess_defines

    return merge_preprocess_defines([str(name) for name in extra])


def _repo_rebuild_manifest_from_config(config: dict) -> bool:
    return bool((config.get("repo") or {}).get("rebuild_manifest"))


def _filter_repo_groups(
    repo_groups: list[dict[str, Any]],
    repo_systems: list[str] | None,
) -> list[dict[str, Any]]:
    """Keep only repo/system groups whose id is listed in ``repo_systems`` (case-insensitive)."""
    if not repo_systems:
        return repo_groups
    want = {name.strip().lower() for name in repo_systems if str(name).strip()}
    filtered = [record for record in repo_groups if _repo_group_id(record).lower() in want]
    if not filtered:
        available = ", ".join(_repo_group_id(record) for record in repo_groups)
        requested = ", ".join(sorted(want))
        raise ValueError(
            f"No repo groups matched --repo-systems ({requested}). Available: {available}"
        )
    return filtered


def _load_repo_manifest_file(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Repo manifest must be a JSON object: {path}")
    required_keys = {
        "repo_root",
        "top_modules",
        "source_files",
        "module_generation_order",
        "design_orders",
        "modules",
    }
    missing = sorted(required_keys - set(payload))
    if missing:
        raise ValueError(f"Repo manifest missing required keys {missing}: {path}")
    return payload


def _resolve_repo_manifest_map(
    manifest_input: str | None,
    repo_groups: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not manifest_input:
        return {}
    manifest_path = Path(manifest_input).resolve()
    if manifest_path.is_dir():
        manifest_map: dict[str, dict[str, Any]] = {}
        for record in repo_groups:
            group_id = _repo_group_id(record)
            candidates = [
                manifest_path / f"{group_id}_manifest.json",
                manifest_path / f"{group_id}.json",
            ]
            candidate = next((path for path in candidates if path.is_file()), None)
            if candidate is None:
                raise FileNotFoundError(
                    f"Could not find manifest for repo group {group_id!r} under {manifest_path}"
                )
            manifest_map[group_id] = _load_repo_manifest_file(candidate)
        return manifest_map

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest input not found: {manifest_path}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("manifests"), dict):
        return {
            str(group_id): manifest
            for group_id, manifest in payload["manifests"].items()
        }

    if len(repo_groups) != 1:
        raise ValueError(
            "A single manifest JSON file can only be used when repo-mode has one repo group. "
            "Pass a directory of per-group manifests or an aggregate realbench_system_manifests.json instead."
        )
    return {_repo_group_id(repo_groups[0]): _load_repo_manifest_file(manifest_path)}


def _build_rag_decision_task(config: dict, prompt_name: str | None = None) -> RAGDecisionTask:
    """
    LLM judge for whether RAG refinement is needed.

    Backend: ``backend_config_for_rag_judge`` (``metric.rag_decision`` merged over ``rtl2spec``,
    with generation ``prompt`` stripped). Prompt: CLI ``prompt_name``, else config
    ``metric.rag_decision.prompt``, else default ``rag_decision`` template.
    """
    api_cfg = config.get("api", {})
    judge_cfg = backend_config_for_rag_judge(config)
    backend = BackendFactory.from_config(judge_cfg, api_cfg)
    name = prompt_name if prompt_name is not None else rag_decision_prompt_from_config(config)
    return RAGDecisionTask(backend, prompt_name=name)


def _build_rag_retriever(config: dict, *, query_source: str | None = None):
    """Build RAGRetriever from config (lazy import for FAISS / HF)."""
    from .rag import RAGRetriever

    rag_cfg = config.get("rag", {})
    api_cfg = config.get("api", {})
    return RAGRetriever(
        embedder=rag_cfg.get("embedder", "intfloat/e5-base-v2"),
        dataset_split=rag_cfg.get("dataset_split", "train"),
        dataset_limit=rag_cfg.get("dataset_limit"),
        dataset_name=rag_cfg.get("dataset", "wilyub/VeriThoughtsTrainSet"),
        use_llm_rewrite=rag_cfg.get("use_llm_rewrite", False),
        rewrite_model=rag_cfg.get("rewrite_model", "deepseek/deepseek-v3.2"),
        base_url=api_cfg.get("base_url", "https://openrouter.ai/api/v1"),
        api_key=os.environ.get("OPENROUTER_API_KEY") or api_cfg.get("key", ""),
        query_source=(query_source or rag_cfg.get("query_source", "rtl")),
        top_n_pool=rag_cfg.get("top_n_pool", 30),
        mmr_lambda=rag_cfg.get("mmr_lambda", 0.5),
        device=rag_cfg.get("device", "cuda"),
        retrieval_mode=rag_cfg.get("retrieval_mode", "single"),
        random_seed=rag_cfg.get("random_seed"),
        default_example_stem=rag_cfg.get("default_example_stem"),
    )


def _rag_retrieve_with_query_meta(
    retriever: Any,
    rtl_code: str,
    spec: str,
    rag_decision: dict[str, Any] | None,
    config: dict,
    top_k: int,
    rag_cfg: dict,
) -> tuple[list[Any], dict[str, Any]]:
    """
    FAISS retrieve with optional judge-driven extra queries (``rag.retrieval_mode``).

    Returns retrieved list plus metadata for JSON logging (``retrieval_queries``).
    """
    from .rag.gap_queries import resolve_extra_retrieval_queries

    extras, gap_src = resolve_extra_retrieval_queries(
        rtl_code, spec, rag_decision, config
    )
    mode = str(rag_cfg.get("retrieval_mode", "single") or "single").strip()
    retrieved = retriever.retrieve(
        rtl_code,
        generated_spec=spec,
        top_k=top_k,
        return_with_rtl=bool(rag_cfg.get("return_with_rtl", False)),
        top_n_pool=rag_cfg.get("top_n_pool"),
        mmr_lambda=rag_cfg.get("mmr_lambda"),
        extra_retrieval_queries=extras if extras else None,
    )
    retriever_meta = (
        retriever.last_retrieval_meta()
        if hasattr(retriever, "last_retrieval_meta")
        else None
    )
    selected_ids: list[int] = []
    for item in retrieved:
        if isinstance(item, dict) and item.get("id") is not None:
            try:
                selected_ids.append(int(item["id"]))
            except (TypeError, ValueError):
                pass
    primary_query = None
    if mode not in {"default_single"} and not mode.startswith("random_single_"):
        primary_query = retriever.primary_retrieval_query(rtl_code, spec)
    meta = {
        "retrieval_mode": mode,
        "primary_query": primary_query,
        "extra_queries": extras,
        "gap_query_source": None if gap_src == "none" else gap_src,
        "selected_example_ids": selected_ids,
    }
    if retriever_meta:
        meta["retriever_meta"] = retriever_meta
    return retrieved, meta


def _llm_spec_pick_enabled(config: dict, refinement_llm_pick_best: bool) -> bool:
    """True if CLI or config requests draft-vs-refined LLM pick after refinement."""
    from .task.spec_pick_judge import pick_best_via_llm_from_config

    return bool(refinement_llm_pick_best) or pick_best_via_llm_from_config(config)


def _apply_llm_spec_pick(
    rtl_code: str,
    draft_spec: str,
    refined_spec: str,
    config: dict,
    *,
    refinement_llm_pick_best: bool,
) -> tuple[str, dict[str, Any] | None]:
    from .task.spec_pick_judge import pick_final_spec_after_llm_judge

    return pick_final_spec_after_llm_judge(
        rtl_code,
        draft_spec,
        refined_spec,
        config,
        enabled=_llm_spec_pick_enabled(config, refinement_llm_pick_best),
    )


def _build_refinement_task(
    config: dict,
    prompt_name: str | None = None,
) -> SpecRefinementTask:
    api_cfg = config.get("api", {})
    refine_cfg = backend_config_for_refinement(config)
    backend = BackendFactory.from_config(refine_cfg, api_cfg)
    name = prompt_name if prompt_name is not None else refinement_prompt_from_config(config)
    return SpecRefinementTask(backend, prompt_name=name)


def _rag_retrieve_usage_stats(
    results: list[dict[str, Any]],
    *,
    with_rag_refinement: bool,
    rag_only_if_judge: bool,
    retriever: Any | None = None,
) -> dict[str, Any]:
    """
    How many entries actually ran FAISS retrieve + LLM refine (RAG path).

    When ``--rag-only-if-judge`` is on, some entries may skip retrieve; otherwise
    (classic RAG) every entry should have ``retrieved_specs`` after refinement.
    """
    n = len(results)
    if not with_rag_refinement:
        return {
            "total_entries": n,
            "rag_retrieve_used_count": 0,
            "rag_retrieve_used_rate": None,
            "adaptive_rag": rag_only_if_judge,
            "note": "with_rag_refinement was off",
        }
    used = 0
    for e in results:
        rs = e.get("retrieved_specs")
        if (
            isinstance(rs, list)
            and len(rs) > 0
            and e.get("refined_spec") is not None
        ):
            used += 1
    selected_ids: list[int] = []
    for e in results:
        rq = e.get("retrieval_queries")
        if not isinstance(rq, dict):
            continue
        for raw_id in rq.get("selected_example_ids") or []:
            try:
                selected_ids.append(int(raw_id))
            except (TypeError, ValueError):
                continue
    usage = {
        "total_entries": n,
        "rag_retrieve_used_count": used,
        "rag_retrieve_used_rate": (used / n) if n else 0.0,
        "adaptive_rag": rag_only_if_judge,
        "selected_example_ids_unique": sorted(set(selected_ids)),
    }
    if retriever is not None and hasattr(retriever, "run_metadata"):
        usage["retriever"] = retriever.run_metadata()
    return usage


def _refine_no_rag(
    rtl_code: str,
    initial_spec: str,
    config: dict,
    refinement_prompt: str,
    rag_decision: dict | None = None,
) -> str:
    """Second LLM call: RTL + initial spec → refined spec (no retrieval)."""
    tpl = load_prompt(refinement_prompt)
    judge_block = format_judge_context_for_refinement(rag_decision)
    prompt = tpl.format(
        rtl_code=rtl_code.strip(),
        initial_spec=initial_spec.strip(),
        judge_block=judge_block,
    )
    api_cfg = config.get("api", {})
    refine_cfg = backend_config_for_refinement(config)
    backend = BackendFactory.from_config(refine_cfg, api_cfg)
    out, in_tok, out_tok = backend.generate(prompt)
    record_llm_tokens(in_tok, out_tok)
    return out.strip()


def _load_rtl_records_from_json(input_path: str) -> list[dict]:
    """
    Load RTL records from a custom JSON file.

    Accepts:
        {"task_id": "rtl_code", ...}               → dict format
        [{"task_id": "...", "rtl": "..."}, ...]    → list format
    Returns list of {"task_id": ..., "rtl": ...}.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        return [{"task_id": tid, "rtl": rtl} for tid, rtl in raw.items()]
    if isinstance(raw, list):
        records = []
        for entry in raw:
            tid = entry.get("task_id", "")
            rtl = entry.get("rtl", "")
            records.append({"task_id": tid, "rtl": rtl})
        return records
    raise ValueError(f"Unsupported JSON format in {input_path}: expected dict or list")


def _finalise_generated_entry(
    *,
    entry_id: str,
    rtl: str,
    spec: str,
    config: dict,
    judge: RAGDecisionTask | None,
    rag_cfg: dict,
    with_refinement_no_rag: bool,
    refinement_no_rag_prompt: str,
    refine_only_if_judge: bool,
    with_rag_refinement: bool,
    refinement_prompt: str | None,
    refinement_input: str,
    top_k: int,
    rag_only_if_judge: bool,
    rag_query_source: str | None,
    refinement_llm_pick_best: bool,
    retriever: Any | None,
    refiner: Any | None,
    extra_fields: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any | None, Any | None]:
    entry: dict[str, Any] = {
        "task_id": entry_id,
        "rtl": rtl,
        "generated_spec": spec,
    }
    if extra_fields:
        entry.update(extra_fields)

    final_spec = spec
    if with_refinement_no_rag:
        draft_rd = judge.decide(rtl, spec) if judge is not None else None
        if draft_rd is not None:
            entry["rag_decision"] = draft_rd
        if not (
            refine_only_if_judge
            and draft_rd is not None
            and (not adaptive_rag_should_run(draft_rd, config=config))
        ):
            refined = _refine_no_rag(
                rtl, spec, config, refinement_no_rag_prompt, rag_decision=draft_rd
            )
            picked, pick_meta = _apply_llm_spec_pick(
                rtl, spec, refined, config, refinement_llm_pick_best=refinement_llm_pick_best
            )
            entry["refined_spec"] = picked
            if pick_meta is not None:
                entry["spec_pick_meta"] = pick_meta
            final_spec = picked
            if judge is not None:
                entry["rag_decision"] = judge.decide(rtl, final_spec)
    elif with_rag_refinement and rag_only_if_judge and judge is not None:
        entry["rag_decision"] = judge.decide(rtl, spec)
        if adaptive_rag_should_run(entry["rag_decision"], config=config):
            if retriever is None:
                retriever = _build_rag_retriever(config, query_source=rag_query_source)
                rp = refinement_prompt
                if refinement_input == "spec":
                    rp = "spec_refinement_spec_only"
                refiner = _build_refinement_task(config, rp)
            retrieved, rq_meta = _rag_retrieve_with_query_meta(
                retriever,
                rtl,
                spec,
                entry["rag_decision"],
                config,
                top_k,
                rag_cfg,
            )
            refined = refiner.refine(
                rtl, spec, retrieved, rag_decision=entry["rag_decision"]
            )
            picked, pick_meta = _apply_llm_spec_pick(
                rtl, spec, refined, config, refinement_llm_pick_best=refinement_llm_pick_best
            )
            entry["retrieved_specs"] = retrieved
            entry["retrieval_queries"] = rq_meta
            entry["refined_spec"] = picked
            if pick_meta is not None:
                entry["spec_pick_meta"] = pick_meta
            final_spec = picked
    elif refiner is not None and retriever is not None:
        draft_rd = judge.decide(rtl, spec) if judge is not None else None
        retrieved, rq_meta = _rag_retrieve_with_query_meta(
            retriever,
            rtl,
            spec,
            draft_rd,
            config,
            top_k,
            rag_cfg,
        )
        refined = refiner.refine(rtl, spec, retrieved, rag_decision=draft_rd)
        picked, pick_meta = _apply_llm_spec_pick(
            rtl, spec, refined, config, refinement_llm_pick_best=refinement_llm_pick_best
        )
        entry["retrieved_specs"] = retrieved
        entry["retrieval_queries"] = rq_meta
        entry["refined_spec"] = picked
        if pick_meta is not None:
            entry["spec_pick_meta"] = pick_meta
        final_spec = picked
        if judge is not None:
            entry["rag_decision"] = judge.decide(rtl, final_spec)
    elif judge is not None:
        entry["rag_decision"] = judge.decide(rtl, final_spec)

    return entry, retriever, refiner


# --------------------------------------------------------------------------- #
# Mode runners
# --------------------------------------------------------------------------- #

def run_single(
    file_path: str,
    config: dict,
    prompt_path: str | None = None,
    with_rag_decision: bool = False,
    rag_decision_prompt: str | None = None,
    with_refinement_no_rag: bool = False,
    refinement_no_rag_prompt: str = "spec_refinement_no_rag",
    refine_only_if_judge: bool = False,
    with_rag_refinement: bool = False,
    refinement_prompt: str | None = None,
    refinement_input: str = "rtl_spec",
    top_k: int = 3,
    rag_only_if_judge: bool = False,
    rag_query_source: str | None = None,
    refinement_llm_pick_best: bool = False,
) -> None:
    """
    Single-file mode: read one Verilog file and print the generated spec.

    Args:
        file_path:   Path to the Verilog (.v) source file.
        config:      Loaded config dict.
        prompt_path: Prompt name or path (optional).
        with_rag_decision: If True, run LLM judge on RTL + generated spec.
        rag_decision_prompt: Judge prompt stem (src/prompts/) or path; optional.
        with_refinement_no_rag: If True, refine draft spec with a second LLM call (no RAG).
        refinement_no_rag_prompt: Prompt stem for the refinement pass.
        with_rag_refinement: If True, RAG pipeline (retrieve + refine with corpus).
        refinement_prompt: Refiner prompt stem for RAG path.
        top_k: Retrieved specs for RAG refinement.
        refinement_llm_pick_best: After refinement, run LLM draft-vs-refined pick (CLI or config).
    """
    if with_refinement_no_rag and with_rag_refinement:
        raise ValueError("Use only one of --with-refinement-no-rag or --with-rag-refinement.")
    if rag_only_if_judge and (not with_rag_refinement or not with_rag_decision):
        raise ValueError("--rag-only-if-judge requires --with-rag-refinement and --with-rag-decision.")
    if rag_only_if_judge and with_refinement_no_rag:
        raise ValueError("Use only one of --with-refinement-no-rag or --rag-only-if-judge.")
    if refine_only_if_judge and (not with_refinement_no_rag or not with_rag_decision):
        raise ValueError("--refine-only-if-judge requires --with-refinement-no-rag and --with-rag-decision.")

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Verilog file not found: {file_path}")

    reset_llm_token_totals()
    rtl_code = path.read_text(encoding="utf-8")
    task = _build_task(config, prompt_path)
    spec = _generate_spec(rtl_code, task)
    rag_cfg = config.get("rag", {})

    print("===== Generated Specification =====")
    print(spec)

    judge = _build_rag_decision_task(config, rag_decision_prompt) if with_rag_decision else None
    judge_on_draft = bool(
        with_rag_refinement and rag_only_if_judge and judge is not None
    )

    final_spec = spec
    if with_refinement_no_rag:
        draft_rd = judge.decide(rtl_code, spec) if judge is not None else None
        if draft_rd is not None:
            print()
            print("===== RAG decision on draft (for refinement context) =====")
            print(json.dumps(draft_rd, indent=2, ensure_ascii=False))
        if refine_only_if_judge and draft_rd is not None and (
            not adaptive_rag_should_run(draft_rd, config=config)
        ):
            print()
            print(
                "===== Skipping refinement (judge: rag_needed=false); output is generated spec ====="
            )
        else:
            refined = _refine_no_rag(
                rtl_code, spec, config, refinement_no_rag_prompt, rag_decision=draft_rd
            )
            print()
            print("===== Refined specification (no RAG) =====")
            print(refined)
            final_spec, pick_meta = _apply_llm_spec_pick(
                rtl_code, spec, refined, config, refinement_llm_pick_best=refinement_llm_pick_best
            )
            if pick_meta:
                print()
                print("===== Draft vs refined LLM judge =====")
                print(json.dumps(pick_meta, indent=2, ensure_ascii=False))
            if final_spec != refined:
                print()
                print("===== Final specification (after judge; draft retained) =====")
                print(final_spec)
    elif judge_on_draft:
        decision = judge.decide(rtl_code, spec)
        print()
        print("===== RAG decision (LLM judge on draft) =====")
        print(json.dumps(decision, indent=2, ensure_ascii=False))
        if adaptive_rag_should_run(decision, config=config):
            print()
            print("===== Loading RAG corpus / FAISS index =====")
            retriever = _build_rag_retriever(config, query_source=rag_query_source)
            retrieved_specs, rq_meta = _rag_retrieve_with_query_meta(
                retriever,
                rtl_code,
                spec,
                decision,
                config,
                top_k,
                rag_cfg,
            )
            print()
            print("===== Retrieval query meta =====")
            print(json.dumps(rq_meta, indent=2, ensure_ascii=False))
            rp = refinement_prompt
            if refinement_input == "spec":
                rp = "spec_refinement_spec_only"
            refiner = _build_refinement_task(config, rp)
            refined = refiner.refine(
                rtl_code, spec, retrieved_specs, rag_decision=decision
            )
            print()
            print(f"===== Retrieved Reference Specs (top-{top_k}) =====")
            for i, r in enumerate(retrieved_specs, 1):
                print(f"--- Example {i} ---")
                if isinstance(r, dict):
                    print(r.get("spec", ""))
                    if r.get("rtl"):
                        print()
                        print("[Reference RTL]")
                        print(r.get("rtl", ""))
                else:
                    print(r)
                print()
            print("===== Refined Specification (after RAG refine pass) =====")
            print(refined)
            final_spec, pick_meta = _apply_llm_spec_pick(
                rtl_code, spec, refined, config, refinement_llm_pick_best=refinement_llm_pick_best
            )
            if pick_meta:
                print()
                print("===== Draft vs refined LLM judge =====")
                print(json.dumps(pick_meta, indent=2, ensure_ascii=False))
            if final_spec != refined:
                print()
                print("===== Final specification (after judge; draft retained) =====")
                print(final_spec)
        else:
            print()
            print("===== Skipping RAG (judge: rag_needed=false); output is generated spec =====")
    elif with_rag_refinement:
        draft_rd = None
        if judge is not None:
            draft_rd = judge.decide(rtl_code, spec)
            print()
            print("===== RAG decision on draft (for refinement context) =====")
            print(json.dumps(draft_rd, indent=2, ensure_ascii=False))
        print()
        print("===== Loading RAG corpus / FAISS index =====")
        retriever = _build_rag_retriever(config, query_source=rag_query_source)
        retrieved_specs, rq_meta = _rag_retrieve_with_query_meta(
            retriever,
            rtl_code,
            spec,
            draft_rd,
            config,
            top_k,
            rag_cfg,
        )
        print()
        print("===== Retrieval query meta =====")
        print(json.dumps(rq_meta, indent=2, ensure_ascii=False))
        rp = refinement_prompt
        if refinement_input == "spec":
            rp = "spec_refinement_spec_only"
        refiner = _build_refinement_task(config, rp)
        refined = refiner.refine(
            rtl_code, spec, retrieved_specs, rag_decision=draft_rd
        )
        print()
        print(f"===== Retrieved Reference Specs (top-{top_k}) =====")
        for i, r in enumerate(retrieved_specs, 1):
            print(f"--- Example {i} ---")
            if isinstance(r, dict):
                print(r.get("spec", ""))
                if r.get("rtl"):
                    print()
                    print("[Reference RTL]")
                    print(r.get("rtl", ""))
            else:
                print(r)
            print()
        print("===== Refined Specification (after RAG refine pass) =====")
        print(refined)
        final_spec, pick_meta = _apply_llm_spec_pick(
            rtl_code, spec, refined, config, refinement_llm_pick_best=refinement_llm_pick_best
        )
        if pick_meta:
            print()
            print("===== Draft vs refined LLM judge =====")
            print(json.dumps(pick_meta, indent=2, ensure_ascii=False))
        if final_spec != refined:
            print()
            print("===== Final specification (after judge; draft retained) =====")
            print(final_spec)

    if with_rag_decision and not judge_on_draft:
        assert judge is not None
        decision = judge.decide(rtl_code, final_spec)
        print()
        print("===== RAG decision (LLM judge) =====")
        print(json.dumps(decision, indent=2, ensure_ascii=False))

    print_llm_token_summary("gen_spec single")


def run_dataset(
    config: dict,
    dataset_name: str | None = None,
    input_path: str | None = None,
    output_path: str | None = None,
    prompt_path: str | None = None,
    with_rag_decision: bool = False,
    rag_decision_prompt: str | None = None,
    with_refinement_no_rag: bool = False,
    refinement_no_rag_prompt: str = "spec_refinement_no_rag",
    refine_only_if_judge: bool = False,
    with_rag_refinement: bool = False,
    refinement_prompt: str | None = None,
    refinement_input: str = "rtl_spec",
    top_k: int = 3,
    rag_only_if_judge: bool = False,
    rag_query_source: str | None = None,
    refinement_llm_pick_best: bool = False,
) -> None:
    """
    Dataset mode: convert RTL entries to specs and save results as JSON.

    Input  : data/<dataset>/golden_rtl.json  (via --dataset)
             OR a custom JSON file           (via --input)
    Output : outputs/spec/<dataset>_spec.json  (or --output path)

    Args:
        config:       Loaded config dict.
        dataset_name: Name registered in DatasetFactory (e.g. "verilogeval").
        input_path:   Path to a custom JSON file with RTL entries.
        output_path:  Override the default output file path (optional).
        prompt_path:  Prompt name or path (optional).
        with_rag_decision: If True, each entry includes ``rag_decision`` from LLM judge.
        rag_decision_prompt: Judge prompt stem or path; optional.
        with_refinement_no_rag: If True, add ``refined_spec`` per entry (no RAG retrieval).
        refinement_no_rag_prompt: Prompt stem for that pass.
        with_rag_refinement: If True, RAG retrieve + refine per entry.
        refinement_prompt: Refiner prompt stem for RAG path.
        top_k: Number of retrieved reference specs.
        refinement_llm_pick_best: After each refinement, optional LLM draft-vs-refined pick.
    """
    if with_refinement_no_rag and with_rag_refinement:
        raise ValueError("Use only one of --with-refinement-no-rag or --with-rag-refinement.")
    if rag_only_if_judge and (not with_rag_refinement or not with_rag_decision):
        raise ValueError("--rag-only-if-judge requires --with-rag-refinement and --with-rag-decision.")
    if rag_only_if_judge and with_refinement_no_rag:
        raise ValueError("Use only one of --with-refinement-no-rag or --rag-only-if-judge.")
    if refine_only_if_judge and (not with_refinement_no_rag or not with_rag_decision):
        raise ValueError("--refine-only-if-judge requires --with-refinement-no-rag and --with-rag-decision.")

    reset_llm_token_totals()
    rag_cfg = config.get("rag", {})
    if input_path:
        records = _load_rtl_records_from_json(input_path)
        label   = Path(input_path).stem
    else:
        data_dir = config.get("paths", {}).get("data_dir", "data/")
        dataset  = DatasetFactory.from_name(dataset_name, data_dir)
        records  = dataset.load()
        label    = dataset_name

    task    = _build_task(config, prompt_path)
    judge   = _build_rag_decision_task(config, rag_decision_prompt) if with_rag_decision else None

    retriever = None
    refiner = None
    if with_rag_refinement and not rag_only_if_judge:
        print("Loading RAG corpus / FAISS index ...", flush=True)
        retriever = _build_rag_retriever(config, query_source=rag_query_source)
        rp = refinement_prompt
        if refinement_input == "spec":
            rp = "spec_refinement_spec_only"
        refiner = _build_refinement_task(config, rp)

    results = []

    print(f"Dataset : {label}")
    print(f"Entries : {len(records)}")
    if with_refinement_no_rag:
        if refine_only_if_judge:
            print("Refinement (no RAG): adaptive — judge draft first; refine only when rag_needed=true")
        else:
            print("Refinement (no RAG): on")
    if with_rag_refinement:
        if rag_only_if_judge:
            print(
                f"RAG refinement: adaptive — judge draft first; retrieve+refine when "
                f"rag_benefit_score > threshold or rag_needed (top-{top_k})",
                flush=True,
            )
        else:
            print(f"RAG refinement: on (top-{top_k} retrieved refs per entry)")
    if with_rag_decision:
        if rag_only_if_judge:
            print("RAG judge: on (draft first; RAG when score/threshold passes)")
        elif with_refinement_no_rag or with_rag_refinement:
            print("RAG judge: on (scoring refined_spec)")
        else:
            print("RAG judge: on (scoring generated_spec)")
    if _llm_spec_pick_enabled(config, refinement_llm_pick_best) and (
        with_refinement_no_rag or with_rag_refinement
    ):
        print("Draft vs refined LLM pick: on (after each refinement)")
    print("-" * 40)

    for i, record in enumerate(records, 1):
        task_id = record["task_id"]
        rtl     = record["rtl"]
        print(f"[{i:>4}/{len(records)}] {task_id} ...", end=" ", flush=True)
        spec = _generate_spec(rtl, task)
        entry, retriever, refiner = _finalise_generated_entry(
            entry_id=task_id,
            rtl=rtl,
            spec=spec,
            config=config,
            judge=judge,
            rag_cfg=rag_cfg,
            with_refinement_no_rag=with_refinement_no_rag,
            refinement_no_rag_prompt=refinement_no_rag_prompt,
            refine_only_if_judge=refine_only_if_judge,
            with_rag_refinement=with_rag_refinement,
            refinement_prompt=refinement_prompt,
            refinement_input=refinement_input,
            top_k=top_k,
            rag_only_if_judge=rag_only_if_judge,
            rag_query_source=rag_query_source,
            refinement_llm_pick_best=refinement_llm_pick_best,
            retriever=retriever,
            refiner=refiner,
        )
        print("done")

        results.append(entry)

    # Resolve output path
    if output_path is None:
        out_dir = os.path.join("outputs", "spec")
        os.makedirs(out_dir, exist_ok=True)
        suffix = "_refine_norag" if with_refinement_no_rag else ""
        output_path = os.path.join(out_dir, f"{label}_spec{suffix}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    usage = _rag_retrieve_usage_stats(
        results,
        with_rag_refinement=with_rag_refinement,
        rag_only_if_judge=rag_only_if_judge,
        retriever=retriever,
    )
    out_p = Path(output_path)
    usage_path = out_p.parent / f"{out_p.stem}_rag_usage.json"
    with open(usage_path, "w", encoding="utf-8") as uf:
        json.dump(usage, uf, indent=2, ensure_ascii=False)

    print("-" * 40)
    print(f"Saved {len(results)} results to: {output_path}")
    if with_rag_refinement and usage.get("rag_retrieve_used_rate") is not None:
        u, n = usage["rag_retrieve_used_count"], usage["total_entries"]
        r = usage["rag_retrieve_used_rate"]
        print(
            f"[RAG retrieve+refine usage] {u}/{n} ({100.0 * r:.2f}%)  "
            f"(adaptive={usage.get('adaptive_rag')})  →  {usage_path}"
        )
    else:
        print(f"[RAG usage summary] {usage_path}")
    print_llm_token_summary("gen_spec dataset")


def run_repo(
    config: dict,
    dataset_name: str | None = None,
    repo_root: str | None = None,
    top_module: str | None = None,
    output_path: str | None = None,
    manifest_input: str | None = None,
    rebuild_manifest: bool = False,
    repo_systems: list[str] | None = None,
    prompt_path: str | None = None,
    with_rag_decision: bool = False,
    rag_decision_prompt: str | None = None,
    with_refinement_no_rag: bool = False,
    refinement_no_rag_prompt: str = "spec_refinement_no_rag",
    refine_only_if_judge: bool = False,
    with_rag_refinement: bool = False,
    refinement_prompt: str | None = None,
    refinement_input: str = "rtl_spec",
    top_k: int = 3,
    rag_only_if_judge: bool = False,
    rag_query_source: str | None = None,
    refinement_llm_pick_best: bool = False,
) -> None:
    """Repo mode: generate one spec per module using repo/category-level bottom-up order."""
    if with_refinement_no_rag and with_rag_refinement:
        raise ValueError("Use only one of --with-refinement-no-rag or --with-rag-refinement.")
    if rag_only_if_judge and (not with_rag_refinement or not with_rag_decision):
        raise ValueError("--rag-only-if-judge requires --with-rag-refinement and --with-rag-decision.")
    if rag_only_if_judge and with_refinement_no_rag:
        raise ValueError("Use only one of --with-refinement-no-rag or --rag-only-if-judge.")
    if refine_only_if_judge and (not with_refinement_no_rag or not with_rag_decision):
        raise ValueError("--refine-only-if-judge requires --with-refinement-no-rag and --with-rag-decision.")

    from .repo_rtl import build_repo_manifest, merge_preprocess_defines, resolve_module_entries

    reset_llm_token_totals()
    rag_cfg = config.get("rag", {})
    grouping_label = "Repo groups"
    if dataset_name:
        data_dir = config.get("paths", {}).get("data_dir", "data/")
        dataset = DatasetFactory.from_name(dataset_name, data_dir)
        if dataset_name.lower() == "realbench" and hasattr(dataset, "load_system_repo_records"):
            repo_groups = dataset.load_system_repo_records()
            grouping_label = "Systems"
        elif hasattr(dataset, "load_repo_records"):
            repo_groups = []
            for record in dataset.load_repo_records():
                repo_groups.append(
                    {
                        "group_id": str(record["task_id"]),
                        "repo_root": str(record["repo_root"]),
                        "top_modules": [str(record["top_module"])],
                        "source_files": record.get("source_files"),
                    }
                )
        else:
            raise ValueError(f"Dataset {dataset_name!r} does not support --mode repo.")
        label = f"{dataset_name}_repo"
    else:
        if not repo_root or not top_module:
            raise ValueError("--repo-root and --top-module are required when --mode repo without --dataset.")
        repo_groups = [{
            "group_id": str(top_module),
            "repo_root": repo_root,
            "top_modules": [str(top_module)],
            "source_files": None,
        }]
        label = f"{top_module}_repo"

    repo_groups = _filter_repo_groups(repo_groups, repo_systems)
    if repo_systems:
        label = f"{label}_{'_'.join(s.strip().lower() for s in repo_systems)}"

    prompt_name = _resolved_rtl2spec_prompt_name(config, prompt_path)
    use_repo_aware_prompt = _is_repo_aware_prompt(prompt_name)
    task = _build_task(config, prompt_path)
    judge = _build_rag_decision_task(config, rag_decision_prompt) if with_rag_decision else None
    manifest_map = _resolve_repo_manifest_map(manifest_input, repo_groups)
    preprocess_defines = _preprocess_defines_from_config(config)
    rebuild_manifest = rebuild_manifest or _repo_rebuild_manifest_from_config(config)

    retriever = None
    refiner = None
    if with_rag_refinement and not rag_only_if_judge:
        print("Loading RAG corpus / FAISS index ...", flush=True)
        retriever = _build_rag_retriever(config, query_source=rag_query_source)
        rp = refinement_prompt
        if refinement_input == "spec":
            rp = "spec_refinement_spec_only"
        refiner = _build_refinement_task(config, rp)

    results: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    usage_entries: list[dict[str, Any]] = []

    print(f"Repo dataset : {dataset_name or '(custom repo)'}")
    print(f"{grouping_label}: {len(repo_groups)}")
    print(
        "Generation prompt: repo-aware bottom-up context"
        if use_repo_aware_prompt else
        f"Generation prompt: standard rtl2spec + child context ({prompt_name})"
    )
    if manifest_input:
        print(f"Manifest input: {manifest_input}")
    if rebuild_manifest:
        print(
            f"Manifest rebuild: on (preprocess defines: {', '.join(preprocess_defines)})",
            flush=True,
        )
    elif preprocess_defines != merge_preprocess_defines():
        print(
            f"Preprocess defines (for on-the-fly rebuild only): "
            f"{', '.join(preprocess_defines)}",
            flush=True,
        )
    if with_refinement_no_rag:
        print(
            "Refinement (no RAG): adaptive — judge draft first; refine only when rag_needed=true"
            if refine_only_if_judge else
            "Refinement (no RAG): on"
        )
    if with_rag_refinement:
        if rag_only_if_judge:
            print(
                f"RAG refinement: adaptive — judge draft first; retrieve+refine when "
                f"rag_benefit_score > threshold or rag_needed (top-{top_k})",
                flush=True,
            )
        else:
            print(f"RAG refinement: on (top-{top_k} retrieved refs per module)")
    if with_rag_decision:
        if rag_only_if_judge:
            print("RAG judge: on (draft first; RAG when score/threshold passes)")
        elif with_refinement_no_rag or with_rag_refinement:
            print("RAG judge: on (scoring refined_spec)")
        else:
            print("RAG judge: on (scoring generated_spec)")
    if _llm_spec_pick_enabled(config, refinement_llm_pick_best) and (
        with_refinement_no_rag or with_rag_refinement
    ):
        print("Draft vs refined LLM pick: on (after each refinement)")
    print("-" * 40)

    for i, record in enumerate(repo_groups, 1):
        group_id = _repo_group_id(record)
        root = str(record["repo_root"])
        top_modules = [str(name) for name in (record.get("top_modules") or [])]
        print(
            f"[{i:>4}/{len(repo_groups)}] {group_id} "
            f"({len(top_modules)} top modules) ...",
            end=" ",
            flush=True,
        )
        manifest = manifest_map.get(group_id)
        if manifest is None or rebuild_manifest:
            manifest = build_repo_manifest(
                root,
                top_modules,
                source_files=record.get("source_files"),
                preprocess_defines=preprocess_defines,
            )
            if rebuild_manifest and manifest_map.get(group_id) is not None:
                print("rebuilt manifest", end=" ", flush=True)
        else:
            print("using prebuilt manifest", end=" ", flush=True)
        skipped_top_modules = [str(name) for name in manifest.get("skipped_top_modules", [])]
        skipped_modules = list(manifest.get("skipped_modules") or [])
        if skipped_top_modules and not skipped_modules:
            skipped_modules = resolve_module_entries(
                manifest["repo_root"],
                skipped_top_modules,
                source_files=manifest.get("source_files"),
            )
        if skipped_top_modules:
            print(
                f"\n      skipping {len(skipped_top_modules)} disabled top modules: "
                f"{', '.join(skipped_top_modules)}",
                flush=True,
            )
        module_by_name = {m["module_name"]: m for m in manifest["modules"]}
        final_specs_by_module: dict[str, str] = {}
        module_results: list[dict[str, Any]] = []
        module_results_by_name: dict[str, dict[str, Any]] = {}
        supplemental_skipped_module_results: list[dict[str, Any]] = []

        for module_name in manifest["module_generation_order"]:
            module = module_by_name[module_name]
            child_specs = [
                {"module_name": child, "spec": final_specs_by_module[child]}
                for child in module.get("child_modules", [])
                if child in final_specs_by_module
            ]
            if use_repo_aware_prompt:
                spec = task.run_repo_module(
                    module["rtl"],
                    module_name=module_name,
                    child_specs=child_specs,
                    source_file=module.get("source_file"),
                    top_module=(
                        module.get("reachable_top_modules", [manifest["top_modules"][0]])[0]
                        if manifest["top_modules"] else None
                    ),
                )
            else:
                spec = task.run_bottom_up_module(
                    module["rtl"],
                    module_name=module_name,
                    child_specs=child_specs,
                    source_file=module.get("source_file"),
                    top_module=(
                        module.get("reachable_top_modules", [manifest["top_modules"][0]])[0]
                        if manifest["top_modules"] else None
                    ),
                )
            module_entry, retriever, refiner = _finalise_generated_entry(
                entry_id=f"{group_id}:{module_name}",
                rtl=module["rtl"],
                spec=spec,
                config=config,
                judge=judge,
                rag_cfg=rag_cfg,
                with_refinement_no_rag=with_refinement_no_rag,
                refinement_no_rag_prompt=refinement_no_rag_prompt,
                refine_only_if_judge=refine_only_if_judge,
                with_rag_refinement=with_rag_refinement,
                refinement_prompt=refinement_prompt,
                refinement_input=refinement_input,
                top_k=top_k,
                rag_only_if_judge=rag_only_if_judge,
                rag_query_source=rag_query_source,
                refinement_llm_pick_best=refinement_llm_pick_best,
                retriever=retriever,
                refiner=refiner,
                extra_fields={
                    "system": group_id,
                    "module_name": module_name,
                    "source_file": module.get("source_file"),
                    "child_modules": module.get("child_modules", []),
                    "descendant_modules": module.get("descendant_modules", []),
                    "external_modules": module.get("external_modules", []),
                    "parent_modules": module.get("parent_modules", []),
                    "reachable_top_modules": module.get("reachable_top_modules", []),
                    "dag_depth": module.get("dag_depth", 0),
                    "is_top_module": module.get("is_top_module", False),
                    "is_leaf": module.get("is_leaf", False),
                },
            )
            final_specs_by_module[module_name] = (
                module_entry.get("refined_spec") or module_entry["generated_spec"]
            )
            module_results.append(module_entry)
            module_results_by_name[module_name] = module_entry

        for skipped_module in skipped_modules:
            module_name = str(skipped_module["module_name"])
            if use_repo_aware_prompt:
                spec = task.run_repo_module(
                    skipped_module["rtl"],
                    module_name=module_name,
                    child_specs=[],
                    source_file=skipped_module.get("source_file"),
                    top_module=module_name,
                )
            else:
                spec = task.run_bottom_up_module(
                    skipped_module["rtl"],
                    module_name=module_name,
                    child_specs=[],
                    source_file=skipped_module.get("source_file"),
                    top_module=module_name,
                )
            module_entry, retriever, refiner = _finalise_generated_entry(
                entry_id=f"{group_id}:{module_name}:skipped",
                rtl=skipped_module["rtl"],
                spec=spec,
                config=config,
                judge=judge,
                rag_cfg=rag_cfg,
                with_refinement_no_rag=with_refinement_no_rag,
                refinement_no_rag_prompt=refinement_no_rag_prompt,
                refine_only_if_judge=refine_only_if_judge,
                with_rag_refinement=with_rag_refinement,
                refinement_prompt=refinement_prompt,
                refinement_input=refinement_input,
                top_k=top_k,
                rag_only_if_judge=rag_only_if_judge,
                rag_query_source=rag_query_source,
                refinement_llm_pick_best=refinement_llm_pick_best,
                retriever=retriever,
                refiner=refiner,
                extra_fields={
                    "system": group_id,
                    "module_name": module_name,
                    "source_file": skipped_module.get("source_file"),
                    "child_modules": [],
                    "descendant_modules": [],
                    "external_modules": [],
                    "parent_modules": [],
                    "reachable_top_modules": [],
                    "dag_depth": 0,
                    "is_top_module": False,
                    "is_leaf": True,
                    "is_supplemental_skipped_module": True,
                    "supplemental_reason": "disabled_by_preprocess",
                },
            )
            supplemental_skipped_module_results.append(module_entry)

        design_results: list[dict[str, Any]] = []
        for top in manifest["top_modules"]:
            top_entry = module_results_by_name[top]
            module_order = manifest["design_orders"][top]
            submodule_specs = build_submodule_specs(
                module_order, top, module_results_by_name
            )
            composite_spec = compose_design_spec(
                top, module_order, module_results_by_name
            )
            design_entry = {
                "task_id": top,
                "system": group_id,
                "top_module": top,
                "module_order": module_order,
                "reachable_modules": module_order,
                "generated_spec": top_entry["generated_spec"],
                "top_module_spec": final_module_spec(top_entry),
                "submodule_specs": submodule_specs,
                "composite_spec": composite_spec,
            }
            for key in (
                "refined_spec",
                "rag_decision",
                "retrieved_specs",
                "retrieval_queries",
                "spec_pick_meta",
            ):
                if key in top_entry:
                    design_entry[key] = top_entry[key]
            design_results.append(design_entry)

        usage_entries.extend(module_results)
        usage_entries.extend(supplemental_skipped_module_results)
        manifest_entries.append({
            "system": group_id,
            "repo_root": manifest["repo_root"],
            "requested_top_modules": manifest.get("requested_top_modules", manifest["top_modules"]),
            "skipped_top_modules": skipped_top_modules,
            "skipped_modules": skipped_modules,
            "top_modules": manifest["top_modules"],
            "source_files": manifest["source_files"],
            "module_generation_order": manifest["module_generation_order"],
            "design_orders": manifest["design_orders"],
            "modules": manifest["modules"],
        })
        results.append({
            "system": group_id,
            "repo_root": manifest["repo_root"],
            "requested_top_modules": manifest.get("requested_top_modules", manifest["top_modules"]),
            "skipped_top_modules": skipped_top_modules,
            "supplemental_skipped_modules": supplemental_skipped_module_results,
            "top_modules": manifest["top_modules"],
            "source_files": manifest["source_files"],
            "module_generation_order": manifest["module_generation_order"],
            "module_manifest": manifest["modules"],
            "generated_modules": module_results,
            "design_results": design_results,
        })
        print(
            f"{len(module_results)} modules done; "
            f"{len(design_results)} design specs ready"
            + (
                f"; {len(supplemental_skipped_module_results)} supplemental skipped-module specs"
                if supplemental_skipped_module_results else
                ""
            )
        )

    if output_path is None:
        out_dir = os.path.join("outputs", "spec")
        os.makedirs(out_dir, exist_ok=True)
        suffix = "_refine_norag" if with_refinement_no_rag else ""
        output_path = os.path.join(out_dir, f"{label}_spec{suffix}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    out_p = Path(output_path)
    manifest_path = out_p.parent / f"{out_p.stem}_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest_entries, mf, indent=2, ensure_ascii=False)

    usage = _rag_retrieve_usage_stats(
        usage_entries,
        with_rag_refinement=with_rag_refinement,
        rag_only_if_judge=rag_only_if_judge,
        retriever=retriever,
    )
    usage_path = out_p.parent / f"{out_p.stem}_rag_usage.json"
    with open(usage_path, "w", encoding="utf-8") as uf:
        json.dump(usage, uf, indent=2, ensure_ascii=False)

    print("-" * 40)
    print(f"Saved {len(results)} repo results to: {output_path}")
    print(f"Saved repo manifest to: {manifest_path}")
    if with_rag_refinement and usage.get("rag_retrieve_used_rate") is not None:
        u, n = usage["rag_retrieve_used_count"], usage["total_entries"]
        r = usage["rag_retrieve_used_rate"]
        print(
            f"[RAG retrieve+refine usage] {u}/{n} ({100.0 * r:.2f}%)  "
            f"(adaptive={usage.get('adaptive_rag')})  →  {usage_path}"
        )
    else:
        print(f"[RAG usage summary] {usage_path}")
    print_llm_token_summary("gen_spec repo")


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate natural-language specs from Verilog RTL code.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["single", "dataset", "repo"],
        required=True,
        help="'single' to process one file; 'dataset' to process a benchmark; 'repo' for bottom-up module DAG generation.",
    )
    parser.add_argument(
        "--file",
        help="[single mode] Path to the Verilog source file.",
    )
    parser.add_argument(
        "--dataset",
        help="[dataset mode] Dataset name, e.g. 'verilogeval' or 'rtllm'.",
    )
    parser.add_argument(
        "--input",
        help=(
            "[dataset mode] Path to a custom JSON file with RTL entries. "
            "Accepts {task_id: rtl} dict or [{task_id, rtl}] list. "
            "Use instead of --dataset for non-standard inputs."
        ),
    )
    parser.add_argument(
        "--output",
        help="[dataset/repo mode] Output JSON file path (default: outputs/spec/<name>_spec.json).",
    )
    parser.add_argument(
        "--repo-root",
        help="[repo mode] Root directory of a multi-file RTL repository.",
    )
    parser.add_argument(
        "--top-module",
        help="[repo mode] Top module name used to select the reachable module DAG.",
    )
    parser.add_argument(
        "--manifest-input",
        default=None,
        help=(
            "[repo mode] Optional prebuilt manifest input. Accepts either a single manifest JSON, "
            "an aggregate realbench_system_manifests.json, or a directory containing per-group files "
            "like aes_manifest.json / e203_hbirdv2_manifest.json / sdc_manifest.json."
        ),
    )
    parser.add_argument(
        "--rebuild-manifest",
        action="store_true",
        help=(
            "[repo mode] Rebuild module DAG from RTL instead of using a frozen manifest JSON. "
            "Honors config repo.preprocess_defines_extra (e.g. E203_HAS_CSR_NICE for e203_extend_csr)."
        ),
    )
    parser.add_argument(
        "--repo-systems",
        nargs="+",
        default=None,
        metavar="NAME",
        help=(
            "[repo mode] Process only these repo/system groups (e.g. realbench: aes, e203_hbirdv2, sdc). "
            "When one group is selected, --manifest-input may point to that group's *_manifest.json file."
        ),
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config.yaml (default: config/config.yaml).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help=(
            "Prompt to use for RTL→Spec generation. "
            "Accepts a bare name (e.g. '1_minimal', '2_spec_aware', '3_multi_step') "
            "to load from src/prompts/, or a full file path. "
            "Overrides the 'prompt' key in config.yaml if set. "
            "Omit to use the built-in default prompt."
        ),
    )
    parser.add_argument(
        "--with-rag-decision",
        action="store_true",
        help=(
            "After generating each spec, run an LLM judge on (RTL, generated spec) "
            "to score quality and set rag_needed (see src/prompts/rag_decision.txt). "
            "Backend: metric.rag_decision in config, or rtl2spec if unset."
        ),
    )
    parser.add_argument(
        "--rag-decision-prompt",
        default=None,
        help=(
            "Judge prompt: bare name under src/prompts/ (default: rag_decision) "
            "or path to a .txt file. Overrides metric.rag_decision.prompt in config."
        ),
    )
    ref_ex = parser.add_mutually_exclusive_group()
    ref_ex.add_argument(
        "--with-refinement-no-rag",
        action="store_true",
        help=(
            "After the initial RTL→spec, run a second LLM pass to refine the spec "
            "using only RTL + draft (no FAISS / no corpus). Adds refined_spec; "
            "uses config spec_refinement backend and prompt src/prompts/<name>.txt "
            "(see --refinement-no-rag-prompt)."
        ),
    )
    ref_ex.add_argument(
        "--with-rag-refinement",
        action="store_true",
        help=(
            "Three-stage pipeline: initial spec → FAISS retrieve top-k from VeriThoughts → "
            "LLM refine. Adds retrieved_specs and refined_spec. Config: rag.* and spec_refinement."
        ),
    )
    parser.add_argument(
        "--refinement-no-rag-prompt",
        default="spec_refinement_no_rag",
        help=(
            "Refinement template stem under src/prompts/ when --with-refinement-no-rag "
            "(default: spec_refinement_no_rag)."
        ),
    )
    parser.add_argument(
        "--refinement-prompt",
        default=None,
        help=(
            "Refiner prompt for --with-rag-refinement: stem under src/prompts/ "
            "(default: spec_refinement from config)."
        ),
    )
    parser.add_argument(
        "--refinement-input",
        default="rtl_spec",
        choices=["rtl_spec", "spec"],
        help=(
            "[--with-rag-refinement] Refinement input mode. "
            "'rtl_spec' uses RTL+SPEC (default prompt from config, usually spec_refinement). "
            "'spec' uses SPEC-only refinement (prompt: spec_refinement_spec_only; no RTL provided)."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="[--with-rag-refinement] Number of retrieved reference specs (default: 3).",
    )
    parser.add_argument(
        "--rag-query-source",
        default=None,
        choices=["rtl", "generated_spec"],
        help=(
            "[--with-rag-refinement] Override retrieval query source for this run "
            "(rtl or generated_spec). If unset, uses rag.query_source from config."
        ),
    )
    parser.add_argument(
        "--rag-only-if-judge",
        action="store_true",
        help=(
            "Requires --with-rag-refinement and --with-rag-decision. "
            "Judge the draft spec first; run FAISS retrieve + refine only when rag_needed is true; "
            "otherwise keep generated_spec as the scored output (omit refined_spec)."
        ),
    )
    parser.add_argument(
        "--refine-only-if-judge",
        action="store_true",
        help=(
            "Requires --with-refinement-no-rag and --with-rag-decision. "
            "Judge the draft spec first; run no-RAG refinement only when rag_needed is true; "
            "otherwise keep generated_spec as the output (omit refined_spec)."
        ),
    )
    parser.add_argument(
        "--refinement-llm-pick-best",
        action="store_true",
        help=(
            "After no-RAG or RAG refinement, call an LLM (RTL + draft + refined) to choose which "
            "spec to store in refined_spec and use for any follow-on RAG judge. "
            "Also enable via config spec_refinement.pick_best_via_llm and pick_best_prompt."
        ),
    )

    args = parser.parse_args()
    if args.rag_only_if_judge:
        if not args.with_rag_refinement or not args.with_rag_decision:
            parser.error("--rag-only-if-judge requires --with-rag-refinement and --with-rag-decision")
        if args.with_refinement_no_rag:
            parser.error("--rag-only-if-judge cannot be used with --with-refinement-no-rag")
    if args.refine_only_if_judge:
        if not args.with_refinement_no_rag or not args.with_rag_decision:
            parser.error("--refine-only-if-judge requires --with-refinement-no-rag and --with-rag-decision")
        if args.rag_only_if_judge:
            parser.error("--refine-only-if-judge cannot be used with --rag-only-if-judge")
    if args.refinement_llm_pick_best and not (
        args.with_refinement_no_rag or args.with_rag_refinement
    ):
        parser.error("--refinement-llm-pick-best requires --with-refinement-no-rag or --with-rag-refinement")
    config = load_config(args.config)

    if args.mode == "single":
        if not args.file:
            parser.error("--file is required when --mode single")
        run_single(
            args.file,
            config,
            args.prompt,
            with_rag_decision=args.with_rag_decision,
            rag_decision_prompt=args.rag_decision_prompt,
            with_refinement_no_rag=args.with_refinement_no_rag,
            refinement_no_rag_prompt=args.refinement_no_rag_prompt,
            refine_only_if_judge=args.refine_only_if_judge,
            with_rag_refinement=args.with_rag_refinement,
            refinement_prompt=args.refinement_prompt,
            refinement_input=args.refinement_input,
            top_k=args.top_k,
            rag_only_if_judge=args.rag_only_if_judge,
            rag_query_source=args.rag_query_source,
            refinement_llm_pick_best=args.refinement_llm_pick_best,
        )

    elif args.mode == "dataset":
        if not args.dataset and not args.input:
            parser.error("--dataset or --input is required when --mode dataset")
        run_dataset(
            config,
            args.dataset,
            args.input,
            args.output,
            args.prompt,
            with_rag_decision=args.with_rag_decision,
            rag_decision_prompt=args.rag_decision_prompt,
            with_refinement_no_rag=args.with_refinement_no_rag,
            refinement_no_rag_prompt=args.refinement_no_rag_prompt,
            refine_only_if_judge=args.refine_only_if_judge,
            with_rag_refinement=args.with_rag_refinement,
            refinement_prompt=args.refinement_prompt,
            refinement_input=args.refinement_input,
            top_k=args.top_k,
            rag_only_if_judge=args.rag_only_if_judge,
            rag_query_source=args.rag_query_source,
            refinement_llm_pick_best=args.refinement_llm_pick_best,
        )
    elif args.mode == "repo":
        if not args.dataset and not (args.repo_root and args.top_module):
            parser.error("--dataset or both --repo-root and --top-module are required when --mode repo")
        run_repo(
            config,
            args.dataset,
            args.repo_root,
            args.top_module,
            args.output,
            args.manifest_input,
            args.rebuild_manifest,
            args.repo_systems,
            args.prompt,
            with_rag_decision=args.with_rag_decision,
            rag_decision_prompt=args.rag_decision_prompt,
            with_refinement_no_rag=args.with_refinement_no_rag,
            refinement_no_rag_prompt=args.refinement_no_rag_prompt,
            refine_only_if_judge=args.refine_only_if_judge,
            with_rag_refinement=args.with_rag_refinement,
            refinement_prompt=args.refinement_prompt,
            refinement_input=args.refinement_input,
            top_k=args.top_k,
            rag_only_if_judge=args.rag_only_if_judge,
            rag_query_source=args.rag_query_source,
            refinement_llm_pick_best=args.refinement_llm_pick_best,
        )


if __name__ == "__main__":
    main()
