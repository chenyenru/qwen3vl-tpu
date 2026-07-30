#!/bin/bash
# ============================================================================
# UNSUPPORTED: the in-process TPU vLLM rollout is known-buggy. This wrapper is
# retained for provenance and is excluded from correctness and release gates.
# Use scripts/run_rl_vanilla.sh.
# ============================================================================
set -euo pipefail
export QWEN3VL_ROLLOUT_ENGINE=vllm
# grpo_launch.sh always fans out to the full TPU pod. Independent host-local
# vLLM engines cannot safely alternate with the actor's global collectives, so
# make the verified global DP/TP mesh the wrapper default. An explicit caller
# value still wins for single-host diagnostics.
export QWEN3VL_VLLM_GLOBAL_MESH="${QWEN3VL_VLLM_GLOBAL_MESH:-1}"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/grpo_launch.sh" "$@"
