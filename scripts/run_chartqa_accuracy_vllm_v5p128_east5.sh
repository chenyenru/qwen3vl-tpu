#!/usr/bin/env bash
# Full one-pass ChartQA accuracy-only GRPO recipe for a 16-worker v5p-128 in
# us-east5. The optimizer-level recipe matches the stopped u222 run; local
# prompt and rollout chunk sizes are scaled for 16 workers so the global
# prompt/rollout batches remain unchanged.
set -euo pipefail

: "${TPU_NAME:?Set TPU_NAME to the Jobman-allocated v5p-128 name.}"

export ZONE=us-east5-a
export NUM_WORKERS=16
export CHIPS_PER_HOST=4
export GCS_BUCKET=gs://rebecca_east5
export BUCKET_MOUNT=/home/rebecca/bucket
export JAX_COMPILATION_CACHE_DIR=gs://rebecca_east5/jax_caches/qwen3vl_grpo

export QWEN3VL_LOCAL_CACHE_ROOT="${QWEN3VL_LOCAL_CACHE_ROOT:-/home/rebecca/local_cache}"
export MODEL_DIR="$QWEN3VL_LOCAL_CACHE_ROOT/models/Qwen3-VL-8B-Instruct"
export HF_DATASETS_CACHE="$QWEN3VL_LOCAL_CACHE_ROOT/hf_datasets_cache"
export QWEN3VL_DATASET="$QWEN3VL_LOCAL_CACHE_ROOT/datasets/chartqa_train_full_v5p8_20260721"
export QWEN3VL_DATASET_SPLIT=train

# These are paths on every remote TPU worker. The manual all-worker preflight
# validates them before this controller-side launcher is invoked.

export QWEN3VL_MODEL_SIZE=8b
export QWEN3VL_MESH_SHAPE=16,4
export QWEN3VL_VLLM_GLOBAL_MESH=1
# DP16 jit_run_model aborts at the TPU launch-group boundary on v5p-128 even
# with one request/rank. Use all 64 chips as DP8 x TP8, matching the verified
# stable DP degree while leaving the actor mesh at FSDP16 x TP4.
export QWEN3VL_VLLM_DP=8
export QWEN3VL_VLLM_HBM=0.15
export QWEN3VL_VLLM_MAX_BATCHED_TOKENS=16384

# 16 prompts/host * 16 hosts = 256 global prompts. G=8 gives 2,048
# completions per outer rollout, matching the stopped 8-host recipe.
export QWEN3VL_NUM_PROMPTS=16
export QWEN3VL_NUM_GENERATIONS=8
export QWEN3VL_NUM_ITERATIONS=1
export QWEN3VL_TRAIN_MICRO_BATCH_SIZE=128
export QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE=1
# Keep the first full-scale DP16 rollout at one request per DP rank. The
# two-request/rank shape triggers a TPU launch-ID divergence in jit_run_model
# on v5p-128 before the first sampled token despite balanced DP assignment.
# This changes only memory/performance chunking; the outer rollout still
# contains the same 2,048 completions.
export QWEN3VL_ROLLOUT_BATCH_SIZE=1

export QWEN3VL_MAX_NEW_TOKENS=16384
export QWEN3VL_ROLLOUT_PROMPT_LEN=768
export QWEN3VL_MAX_SEQ_LEN=17152
export QWEN3VL_ROLLOUT_CACHE_SIZE=17152
export QWEN3VL_TRAIN_SEQ_LEN_BUCKETS=auto
export QWEN3VL_MAX_IMAGE_SIZE=512

export QWEN3VL_LR=1e-6
export QWEN3VL_LR_WARMUP_STEPS=40
export QWEN3VL_GRAD_CLIP=0
export QWEN3VL_KL_COEFF=0
export QWEN3VL_CLIP_EPS_LOW=0.0003
export QWEN3VL_CLIP_EPS_HIGH=0.0004
export QWEN3VL_LOSS_AGG_MODE=sequence-mean-token-mean
export QWEN3VL_FORMAT_REWARD=0
export QWEN3VL_TEMPERATURE=1.0
export QWEN3VL_TOP_P=0.95
export QWEN3VL_TOP_K=-1

# There are two optimizer updates per outer rollout, so 222 updates cover
# one ChartQA pass. Checkpoints are evaluated only at rollout boundaries.
export QWEN3VL_MAX_STEPS=222
export QWEN3VL_DISABLE_CHECKPOINTS=0
export QWEN3VL_CKPT_EVERY_N_STEPS=20
export QWEN3VL_CKPT_MAX_TO_KEEP=3

run_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
export RUN_NAME="${RUN_NAME:-qwen3vl8b_chartqa_accuracy_vllm_v5p128_east5_16k_${run_stamp}}"
export QWEN3VL_RUN_ID="${QWEN3VL_RUN_ID:-$RUN_NAME}"
export QWEN3VL_WANDB=1
export QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS=10
export WANDB_PROJECT="${WANDB_PROJECT:-qwen3vl-grpo-verify}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-$RUN_NAME}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"

echo "[chartqa-v5p128] topology=16x4 global_prompts=256 G=8 global_completions=2048"
echo "[chartqa-v5p128] train_micro_global=128 updates_per_rollout=2 rollout_chunk_global=16"
echo "[chartqa-v5p128] reward=accuracy-only max_new_tokens=16384 image=512 buckets=auto"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_rl_vllm.sh"
