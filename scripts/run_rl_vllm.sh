#!/bin/bash
# ============================================================================
# run_rl_vllm.sh — pipeline C: Qwen3-VL GRPO with the IN-PROCESS vLLM rollout.
# Each host runs an independent TP=CHIPS_PER_HOST vLLM engine on its local
# chips; data-parallelism across hosts is the NUM_WORKERS separate JAX
# processes (NOT vLLM DP). The actor's weights are synced into vLLM each step
# via the tunix `vllm_jax` mapping. ~2.7x faster rollouts than vanilla and
# fits larger group sizes (see docs/results/timing_vanilla_vs_vllm.md).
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
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/grpo_launch.sh" "$@"
