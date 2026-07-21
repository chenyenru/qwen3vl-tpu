#!/bin/bash
# Qwen3-VL-8B-Instruct bucket-backed tunix-v1 integration gate.
#
# This wrapper intentionally uses the shared multi-host launcher. Use it when a
# genuinely standalone TPU host is unavailable; do not run only worker 0 of a
# multi-host pod. The launcher verifies the bucket config and weight index on
# every worker before initializing JAX.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

export QWEN3VL_MODEL_DIR="${QWEN3VL_MODEL_DIR:-$BUCKET_MOUNT/models/Qwen3-VL-8B-Instruct}"
export QWEN3VL_MODEL_SIZE="${QWEN3VL_MODEL_SIZE:-8b}"
export QWEN3VL_NUM_PROMPTS="${QWEN3VL_NUM_PROMPTS:-1}"
export QWEN3VL_NUM_GENERATIONS="${QWEN3VL_NUM_GENERATIONS:-2}"
export QWEN3VL_NUM_ITERATIONS="${QWEN3VL_NUM_ITERATIONS:-1}"
# Pin this gate to Tunix's global prompt-count contract: one prompt per
# process, all eight processes, with every G=2 group kept intact.
export QWEN3VL_TRAIN_MICRO_BATCH_SIZE="${QWEN3VL_TRAIN_MICRO_BATCH_SIZE:-$((QWEN3VL_NUM_PROMPTS * NUM_WORKERS))}"
export QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE="${QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE:-1}"
export QWEN3VL_LOSS_AGG_MODE="${QWEN3VL_LOSS_AGG_MODE:-sequence-mean-token-mean}"
export QWEN3VL_KL_COEFF="${QWEN3VL_KL_COEFF:-0.04}"
export QWEN3VL_CLIP_EPS_LOW="${QWEN3VL_CLIP_EPS_LOW:-0.2}"
export QWEN3VL_CLIP_EPS_HIGH="${QWEN3VL_CLIP_EPS_HIGH:-0.2}"
export QWEN3VL_MAX_STEPS="${QWEN3VL_MAX_STEPS:-2}"
# Smoke tests validate execution, not resumability. Never write the ~82 GiB
# model/optimizer checkpoints from this wrapper; keep only the small manifest.
export QWEN3VL_DISABLE_CHECKPOINTS=1
export QWEN3VL_ROLLOUT_ENGINE="${QWEN3VL_ROLLOUT_ENGINE:-vanilla}"
export QWEN3VL_ROLLOUT_FSDP="${QWEN3VL_ROLLOUT_FSDP:-1}"
export RUN_NAME="${RUN_NAME:-qwen3vl8b_bucket_tunix_v1_parity_smoke}"

if [ ! -r "$QWEN3VL_MODEL_DIR/config.json" ] || \
   [ ! -r "$QWEN3VL_MODEL_DIR/model.safetensors.index.json" ]; then
  echo "Bucket model is not readable at $QWEN3VL_MODEL_DIR" >&2
  exit 2
fi

exec bash "$SCRIPT_DIR/run_rl_vanilla.sh"
