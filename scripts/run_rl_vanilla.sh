#!/bin/bash
# ============================================================================
# Supported Qwen3-VL GRPO entry point using the pure-JAX vanilla rollout.
#
#   bash scripts/run_rl_vanilla.sh --config config/grpo/base.yaml
#
# See docs/CONFIGURATION.md for trainer configuration.
# ============================================================================
set -euo pipefail
export QWEN3VL_ROLLOUT_ENGINE=vanilla
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/grpo_launch.sh" "$@"
