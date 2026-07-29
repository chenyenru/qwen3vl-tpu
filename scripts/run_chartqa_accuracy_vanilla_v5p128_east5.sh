#!/usr/bin/env bash
# Full one-pass ChartQA accuracy-only GRPO recipe for a 16-worker v5p-128 in
# us-east5 using the pure-JAX vanilla rollout. The optimizer/data recipe matches
# the stopped u222 run and the vLLM east5 recipe; only the rollout backend and
# its local four-device FSDP mesh differ.
#
# Run the one-shot 6,144/17,152-token HBM gate with:
#   bash scripts/run_chartqa_accuracy_vanilla_v5p128_east5.sh \
#     --completion-grad-memory-probe
set -euo pipefail

case "${1:-}" in
  "")
    chartqa_run_mode=train
    ;;
  --completion-grad-memory-probe)
    chartqa_run_mode=completion-grad-memory-probe
    shift
    ;;
  *)
    echo "Usage: $0 [--completion-grad-memory-probe]" >&2
    exit 2
    ;;
esac
if [ "$#" -ne 0 ]; then
  echo "Usage: $0 [--completion-grad-memory-probe]" >&2
  exit 2
fi

: "${TPU_NAME:?Set TPU_NAME to the Jobman-allocated v5p-128 name.}"

# Every invocation starts from production defaults. Clear opt-in state that
# may be left in an interactive controller shell; the one-shot flag above
# re-enables only the completion-gradient memory probe explicitly.
unset \
  QWEN3VL_RESUME_FROM \
  QWEN3VL_RESUME_FROM_STEP \
  QWEN3VL_CKPT_DIR \
  QWEN3VL_FORCED_VISION_LENGTH \
  QWEN3VL_FORCED_VISION_WINDOWS \
  QWEN3VL_FORCED_VISION_HW \
  QWEN3VL_GRADIENT_DIAGNOSTICS_DIR \
  QWEN3VL_LOGPROB_PARITY_DIR \
  QWEN3VL_TEXT_LOGPROB_DIAGNOSTIC \
  QWEN3VL_VISION_BATCH_DIAGNOSTIC_ONLY \
  QWEN3VL_LONG_DECODE_DIAGNOSTIC_ONLY \
  QWEN3VL_LONG_DECODE_TOKENS \
  QWEN3VL_INPUT_OWNERSHIP_DIAGNOSTIC_ONLY \
  QWEN3VL_INPUT_OWNERSHIP_B4_ONLY \
  QWEN3VL_VISION_LAYER_DIAGNOSTIC_ONLY \
  QWEN3VL_DECODER_LAYER_DIAGNOSTIC_ONLY \
  QWEN3VL_DECODER_LAYER0_SUBDIAGNOSTIC_ONLY \
  QWEN3VL_DECODER_LOCAL_B8_CONTROL \
  QWEN3VL_DECODER_LOCAL_TP_CONTROL \
  QWEN3VL_STABLE_PARITY_MATH \
  QWEN3VL_DUMP_ROLLOUT_INPUTS \
  QWEN3VL_DISABLE_CHUNKED_PREFILL \
  QWEN3VL_PREFILL_CHUNK_SIZE \
  QWEN3VL_VLLM_GLOBAL_MESH \
  QWEN3VL_VLLM_INIT_WAVE_SIZE \
  QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE \
  SKIP_JAX_PRECOMPILE

export ZONE=us-east5-a
export NUM_WORKERS=16
export CHIPS_PER_HOST=4
export GCS_BUCKET=gs://rebecca_east5
export BUCKET_MOUNT=/home/rebecca/bucket
export JAX_COMPILATION_CACHE_DIR=gs://rebecca_east5/jax_caches/qwen3vl_grpo
# JAX issue #38004 documents this exact TPU sequencer failure when a warm
# persistent-cache executable is loaded on a non-zero-base local device mesh:
# https://github.com/jax-ml/jax/issues/38004. Fifteen of this run's sixteen
# host-local rollout meshes have a non-zero global device base. Disable warm
# executable reads until upstream includes device coordinates in the cache key.
export JAX_ENABLE_COMPILATION_CACHE=false

export QWEN3VL_LOCAL_CACHE_ROOT="${QWEN3VL_LOCAL_CACHE_ROOT:-/home/rebecca/local_cache}"
export MODEL_DIR="$QWEN3VL_LOCAL_CACHE_ROOT/models/Qwen3-VL-8B-Instruct"
export HF_DATASETS_CACHE="$QWEN3VL_LOCAL_CACHE_ROOT/hf_datasets_cache"
export QWEN3VL_DATASET="$QWEN3VL_LOCAL_CACHE_ROOT/datasets/chartqa_train_full_v5p8_20260721"
export QWEN3VL_DATASET_SPLIT=train

export QWEN3VL_MODEL_SIZE=8b
export QWEN3VL_MESH_SHAPE=16,4
# The vanilla rollout copy is fully addressable on each host. FSDP it over all
# four local chips to keep the 8B rollout weights and KV cache comfortably
# below per-chip HBM limits.
export QWEN3VL_ROLLOUT_FSDP=1

# 16 prompts/host * 16 hosts = 256 global prompts. G=8 gives 2,048
# completions per outer rollout, matching the stopped 8-host recipe.
export QWEN3VL_NUM_PROMPTS=16
export QWEN3VL_NUM_GENERATIONS=8
export QWEN3VL_NUM_ITERATIONS=1
export QWEN3VL_REPLICATE_PROMPTS=0
export QWEN3VL_OVERFIT=0
export QWEN3VL_TRAIN_MICRO_BATCH_SIZE=128
export QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE=1
# Keep the proven one-request local rollout chunk. For 512x512 inputs this also
# resolves fixed vanilla vision padding to 1,024 patches and two windows.
export QWEN3VL_ROLLOUT_BATCH_SIZE=1

export QWEN3VL_ROLLOUT_PROMPT_LEN=768
export QWEN3VL_MAX_IMAGE_SIZE=512
if [ "$chartqa_run_mode" = completion-grad-memory-probe ]; then
  # Preserve the explicit long-sequence diagnostic. Production training below
  # uses the selected 2,048-token completion cap.
  export QWEN3VL_MAX_NEW_TOKENS=16384
  export QWEN3VL_MAX_SEQ_LEN=17152
  export QWEN3VL_ROLLOUT_CACHE_SIZE=17152
  export QWEN3VL_TRAIN_SEQ_LEN_BUCKETS=auto
  export QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE=6144,17152
else
  export QWEN3VL_MAX_NEW_TOKENS=2048
  export QWEN3VL_MAX_SEQ_LEN=2816
  export QWEN3VL_ROLLOUT_CACHE_SIZE=2816
  export QWEN3VL_TRAIN_SEQ_LEN_BUCKETS=auto
fi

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

# There are two optimizer updates per outer rollout, so 222 updates cover one
# ChartQA pass. MAX_STEPS remains caller-overridable for the mandatory
# one-update gate; the runner force-saves a final checkpoint at that step.
export QWEN3VL_MAX_STEPS="${QWEN3VL_MAX_STEPS:-222}"
if [ "$chartqa_run_mode" = completion-grad-memory-probe ]; then
  export QWEN3VL_DISABLE_CHECKPOINTS=1
else
  export QWEN3VL_DISABLE_CHECKPOINTS=0
fi
export QWEN3VL_CKPT_EVERY_N_STEPS=20
export QWEN3VL_CKPT_MAX_TO_KEEP=3

run_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
if [ "$chartqa_run_mode" = completion-grad-memory-probe ]; then
  default_run_name="qwen3vl8b_chartqa_accuracy_vanilla_v5p128_east5_16k_memory_probe_${run_stamp}"
  # The runner writes a small semantic manifest before entering the probe.
  # Keep it local; the probe never writes a model or optimizer checkpoint.
  export QWEN3VL_CKPT_DIR="/tmp/qwen3vl_completion_grad_memory_probe_${run_stamp}"
else
  default_run_name="qwen3vl8b_chartqa_accuracy_vanilla_v5p128_east5_2048tok_${run_stamp}"
fi
export RUN_NAME="${RUN_NAME:-$default_run_name}"
export QWEN3VL_RUN_ID="${QWEN3VL_RUN_ID:-$RUN_NAME}"
if [ "$chartqa_run_mode" = completion-grad-memory-probe ]; then
  export QWEN3VL_WANDB=0
else
  export QWEN3VL_WANDB=1
fi
export QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS=10
export WANDB_PROJECT="${WANDB_PROJECT:-qwen3vl-grpo-verify}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-$RUN_NAME}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"

echo "[chartqa-v5p128] mode=$chartqa_run_mode engine=vanilla topology=16x4 global_prompts=256 G=8 global_completions=2048"
echo "[chartqa-v5p128] train_micro_global=128 updates_per_rollout=2 rollout_chunk_local=1"
echo "[chartqa-v5p128] reward=accuracy-only max_new_tokens=$QWEN3VL_MAX_NEW_TOKENS image=512 buckets=auto"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_rl_vanilla.sh"
