#!/bin/bash
# qwen3vl-tpu configuration.
#
# Copy this file to `config.sh` and replace every CHANGE_ME value:
#
#     cp config.example.sh config.sh
#     $EDITOR config.sh
#
# `config.sh` is gitignored. Keep credentials out of this file.

# --- Cloud / TPU slice -------------------------------------------------------
# These values must exactly match the allocated slice and supported mesh.
export TPU_NAME="${TPU_NAME:-CHANGE_ME}"
export ZONE="${ZONE:-CHANGE_ME}"
export NUM_WORKERS="${NUM_WORKERS:-8}"
export CHIPS_PER_HOST="${CHIPS_PER_HOST:-4}"

# Legacy only: worker-0 internal IP for the unsupported Ray/vLLM path.
#   gcloud compute tpus tpu-vm describe "$TPU_NAME" --zone "$ZONE" \
#     --format='value(networkEndpoints[0].ipAddress)'
export RAY_HEAD_IP="${RAY_HEAD_IP:-CHANGE_ME}"

# --- Storage -----------------------------------------------------------------
# This bucket must be in the TPU's region.
export GCS_BUCKET="${GCS_BUCKET:-gs://CHANGE_ME}"

# Paths used on each worker. Override REMOTE_HOME if the remote user differs.
export REMOTE_HOME="${REMOTE_HOME:-/home/$USER}"
export LOCAL_MODEL_ROOT="${LOCAL_MODEL_ROOT:-$REMOTE_HOME/models}"
# gcsfuse mount used for checkpoints and other durable run artifacts:
#   gcsfuse <bucket-name-without-gs://> $REMOTE_HOME/bucket
export BUCKET_MOUNT="${BUCKET_MOUNT:-$REMOTE_HOME/bucket}"
# Keep an identical Hugging Face dataset cache on each worker's local disk.
# Dataset file locks are not safe on gcsfuse.
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$REMOTE_HOME/hf_datasets_cache}"
# Use a native gs:// URL; do not put the JAX cache on gcsfuse.
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$GCS_BUCKET/jax_caches/qwen3vl_grpo}"

# --- Model -------------------------------------------------------------------
export HF_MODEL_ID="${HF_MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"   # HuggingFace repo id
export MODEL_NAME="${MODEL_NAME:-Qwen3-VL-8B-Instruct}"          # bucket subdir + local dir name
export MODEL_SIZE="${MODEL_SIZE:-8b}"                            # 4b | 8b (selects the tunix ModelConfig)
# Where the staged weights end up on every worker (set by 01_stage_model.sh).
export MODEL_DIR="${MODEL_DIR:-$LOCAL_MODEL_ROOT/$MODEL_NAME}"

# --- This repo ----------------------------------------------------------------
# setup_env.sh clones this exact commit and initializes pinned submodules.
export REPO_URL="${REPO_URL:-git@github.com:chenyenru/qwen3vl-tpu.git}"
export REPO_REF="${REPO_REF:-CHANGE_ME_COMMIT_SHA}"
export REPO_ROOT="${REPO_ROOT:-$REMOTE_HOME/repo}"

# --- Environment -------------------------------------------------------------
# The supported vanilla workflows share this environment. Its name is
# historical and does not imply vLLM support.
export VENV="${VENV:-$REMOTE_HOME/.venvs/qwen3vl-grpo-vllm}"
export VENV_PYTHON="${VENV_PYTHON:-$VENV/bin/python}"
