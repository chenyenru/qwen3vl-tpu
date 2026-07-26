#!/bin/bash
# ============================================================================
# qwen3vl-tpu — central configuration.
#
# Copy this file to `config.sh` and edit the values for YOUR environment:
#
#     cp config.example.sh config.sh
#     $EDITOR config.sh
#
# Every script under scripts/ sources config.sh, so this is the ONE place you
# point the project at your TPU slice, GCS bucket, model, and venv. `config.sh`
# is gitignored — your private paths never get committed.
#
# The example values below are the original author's setup (a Google Cloud TPU
# v5p-64 in us-central1-a). Replace them; nothing else hard-codes a path.
# ============================================================================

# --- Cloud / TPU slice -------------------------------------------------------
# A multi-host TPU VM slice. All scripts fan out to every worker with
# `--worker=all`, so NUM_WORKERS / CHIPS_PER_HOST are informational + used only
# to compute the default training mesh (fsdp=NUM_WORKERS, tp=CHIPS_PER_HOST).
export TPU_NAME="${TPU_NAME:-zhuangl-v5p-64}"          # `gcloud compute tpus tpu-vm list`
export ZONE="${ZONE:-us-central1-a}"
export NUM_WORKERS="${NUM_WORKERS:-8}"                  # hosts in the slice
export CHIPS_PER_HOST="${CHIPS_PER_HOST:-4}"            # chips per host

# Worker-0 INTERNAL IP — only needed for the inference pipeline's Ray cluster.
# Find it with:
#   gcloud compute tpus tpu-vm describe "$TPU_NAME" --zone "$ZONE" \
#     --format='value(networkEndpoints[0].ipAddress)'
export RAY_HEAD_IP="${RAY_HEAD_IP:-10.128.0.23}"

# --- Storage -----------------------------------------------------------------
# A region-matched GCS bucket for durable checkpoints and optional staging /
# shared JAX compilation cache. Training reads models and datasets locally.
export GCS_BUCKET="${GCS_BUCKET:-gs://linrong-vlm-tpu-us-central1-a}"

# Paths ON EACH WORKER (the remote TPU hosts). $USER is expanded on the worker.
export REMOTE_HOME="${REMOTE_HOME:-/home/$USER}"
export LOCAL_MODEL_ROOT="${LOCAL_MODEL_ROOT:-$REMOTE_HOME/models}"   # staged weights live here
# gcsfuse mount of $GCS_BUCKET on each worker. GRPO checkpoints + the HF dataset
# cache live under here so all workers share one copy. Mount it before training:
#   gcsfuse <bucket-name-without-gs://> $REMOTE_HOME/bucket
# (see docs/00-prerequisites.md). NOTE: the JAX compile cache deliberately uses
# the native gs:// URL above, NOT this mount (gcsfuse + JAX locking is unsafe).
export BUCKET_MOUNT="${BUCKET_MOUNT:-$REMOTE_HOME/bucket}"
# HuggingFace datasets cache (shared across workers via the mount).
# Keep the Hugging Face cache on each worker's local disk. Dataset loading
# takes file locks even on cache hits; gcsfuse does not provide reliable
# concurrent POSIX locking, and local reads are faster. Stage/prime the same
# cache on every worker before a run.
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$REMOTE_HOME/hf_datasets_cache}"
# Persistent, cross-host JAX compile cache. MUST be a native gs:// URL (JAX uses
# etils.epath for paths containing "://" and locks correctly; a gcsfuse path is
# treated as local and skips locking — unsafe for multi-host writes).
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$GCS_BUCKET/jax_caches/qwen3vl_grpo}"

# --- Model -------------------------------------------------------------------
export HF_MODEL_ID="${HF_MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"   # HuggingFace repo id
export MODEL_NAME="${MODEL_NAME:-Qwen3-VL-8B-Instruct}"          # bucket subdir + local dir name
export MODEL_SIZE="${MODEL_SIZE:-8b}"                            # 4b | 8b (selects the tunix ModelConfig)
# Where the staged weights end up on every worker (set by 01_stage_model.sh).
export MODEL_DIR="${MODEL_DIR:-$LOCAL_MODEL_ROOT/$MODEL_NAME}"

# --- This repo ----------------------------------------------------------------
# setup_env.sh clones THIS repo onto each worker, then pulls its pinned
# submodules (vendor/{vllm,tpu-inference,tunix,tpu-vero-eval}) — the fork
# pins now live in .gitmodules / the submodule commits, not env vars here.
# To bump a pin: `cd vendor/<name> && git checkout <ref> && cd ../.. && \
# git add vendor/<name> && git commit`.
export REPO_URL="${REPO_URL:-git@github.com:chenyenru/qwen3vl-tpu.git}"
export REPO_REF="${REPO_REF:-main}"
export REPO_ROOT="${REPO_ROOT:-$REMOTE_HOME/repo}"            # where this repo gets cloned on workers

# --- The ONE environment -----------------------------------------------------
# A single uv venv (CPython 3.12, jax 0.9.2) runs ALL FOUR pipelines:
# inference, vanilla-rollout GRPO, vLLM-rollout GRPO, and eval. Built by
# setup_env.sh.
export VENV="${VENV:-$REMOTE_HOME/.venvs/qwen3vl-grpo-vllm}"
export VENV_PYTHON="${VENV_PYTHON:-$VENV/bin/python}"
