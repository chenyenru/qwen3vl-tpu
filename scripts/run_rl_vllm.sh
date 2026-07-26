#!/bin/bash
# ============================================================================
# run_rl_vllm.sh — pipeline C: Qwen3-VL GRPO with the IN-PROCESS vLLM rollout.
# For multi-host GRPO, set QWEN3VL_VLLM_GLOBAL_MESH=1 so vLLM and the actor
# advance one shared JAX launch sequence. Independent host-local vLLM engines
# cannot safely alternate with the actor's global FSDP collectives.
#
#   bash scripts/run_rl_vllm.sh                          # 4-step smoke (defaults)
#   QWEN3VL_OVERFIT=1 QWEN3VL_LR=3e-6 QWEN3VL_GRAD_CLIP=1.0 \
#     QWEN3VL_MAX_STEPS=30 bash scripts/run_rl_vllm.sh      # overfit reward-climb demo
#
# vLLM-specific knobs:
#   QWEN3VL_VLLM_HBM=0.3                 (HBM fraction for vLLM's paged KV; lower if OOM)
#   QWEN3VL_VLLM_MAX_BATCHED_TOKENS=16384 (must exceed the per-image mm token budget)
# Other knobs documented in scripts/grpo_launch.sh / docs/04-rl-vllm.md.
# ============================================================================
set -euo pipefail
export QWEN3VL_ROLLOUT_ENGINE=vllm
# grpo_launch.sh always fans out to the full TPU pod. Independent host-local
# vLLM engines cannot safely alternate with the actor's global collectives, so
# make the verified global DP/TP mesh the wrapper default. An explicit caller
# value still wins for single-host diagnostics.
export QWEN3VL_VLLM_GLOBAL_MESH="${QWEN3VL_VLLM_GLOBAL_MESH:-1}"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/grpo_launch.sh" "$@"
