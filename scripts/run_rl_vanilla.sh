#!/bin/bash
# ============================================================================
# run_rl_vanilla.sh — pipeline B: Qwen3-VL GRPO with the VANILLA (pure-JAX)
# rollout. This is the simplest, most-portable path: no vLLM in the loop, the
# rollout is a replicated per-host model copy generating completions in JAX.
#
#   bash scripts/run_rl_vanilla.sh                       # 4-step smoke (defaults)
#   QWEN3VL_OVERFIT=1 QWEN3VL_LR=3e-6 QWEN3VL_GRAD_CLIP=1.0 \
#     QWEN3VL_MAX_STEPS=30 bash scripts/run_rl_vanilla.sh   # overfit reward-climb demo
#
# All knobs are documented in scripts/grpo_launch.sh / docs/03-rl-vanilla.md.
# ============================================================================
set -euo pipefail
export QWEN3VL_ROLLOUT_ENGINE=vanilla
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/grpo_launch.sh" "$@"
