#!/usr/bin/env bash
# Table 2: benchmark LLM generators with the Multi-Step Reasoning Prompt (Fig. 1c).
#
#   8 generators x {VerilogEval, RTLLM}, each LLM metric judged by two models
#   (GPT-5-Codex and GLM-5). Table 4 (correlation) is computed from these scores.
#
#   bash scripts/run_llm_benchmark.sh
#   MODELS="meta-llama/llama-3.1-8b-instruct" bash scripts/run_llm_benchmark.sh
#
# All env variables of scripts/run_assessment.sh can be overridden.
# Check the model ids against https://openrouter.ai/models before a long run.

export MODELS="${MODELS:-google/gemini-2.5-pro anthropic/claude-sonnet-4.5 qwen/qwen3-coder qwen/qwen3-coder-30b-a3b-instruct meta-llama/llama-3.1-405b-instruct meta-llama/llama-3.1-70b-instruct meta-llama/llama-3.1-8b-instruct deepseek/deepseek-chat-v3.1}"
export PROMPTS="${PROMPTS:-3_multi_step}"
export JUDGES="${JUDGES:-openai/gpt-5-codex z-ai/glm-5}"
export OUT="${OUT:-outputs/llm_benchmark}"

exec bash "$(dirname "${BASH_SOURCE[0]}")/run_assessment.sh"
