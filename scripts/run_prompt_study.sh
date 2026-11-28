#!/usr/bin/env bash
# Table 1: compare the three prompt designs of Sec. 3.2 (Fig. 1a-c).
#
#   3 generators x 3 prompts x {VerilogEval, RTLLM}, judged by GPT-5-Codex.
#
#   bash scripts/run_prompt_study.sh
#   MODELS="qwen/qwen3-coder" bash scripts/run_prompt_study.sh   # one generator only
#
# All env variables of scripts/run_assessment.sh can be overridden.

export MODELS="${MODELS:-google/gemini-2.5-pro anthropic/claude-sonnet-4.5 qwen/qwen3-coder}"
export PROMPTS="${PROMPTS:-1_minimal 2_spec_aware 3_multi_step}"
export JUDGES="${JUDGES:-openai/gpt-5-codex}"
export OUT="${OUT:-outputs/prompt_study}"

exec bash "$(dirname "${BASH_SOURCE[0]}")/run_assessment.sh"
