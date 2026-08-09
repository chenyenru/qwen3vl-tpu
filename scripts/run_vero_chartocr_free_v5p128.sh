#!/usr/bin/env bash
# Production recipe for Qwen3-VL-8B GRPO on Vero-600k Chart/OCR free response.
set -Eeuo pipefail

mode="${1:-train}"
case "$mode" in
  probe|gate|train) ;;
  *) echo "usage: $0 [probe|gate|train]" >&2; exit 2 ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$script_dir/.." && pwd)"
prompt_file="$repo_dir/qwen3vl/prompts/vero_system_prompt_chatting.txt"
test -s "$prompt_file"

# Audited immutable population and exact distributed accounting.
readonly source_rows=100000
readonly selected_rows=87670
readonly train_epochs=3
readonly process_count=16
readonly local_prompts=16
readonly global_prompt_batch=$((process_count * local_prompts))
readonly train_micro_batch=128
readonly real_prompt_visits=$((selected_rows * train_epochs))
readonly rollout_steps=$(((real_prompt_visits + global_prompt_batch - 1) / global_prompt_batch))
readonly optimizer_updates=$((rollout_steps * global_prompt_batch / train_micro_batch))
readonly padded_prompt_slots=$((rollout_steps * global_prompt_batch - real_prompt_visits))

test "$source_rows" -eq 100000
test "$real_prompt_visits" -eq 263010
test "$rollout_steps" -eq 1028
test "$optimizer_updates" -eq 2056
test "$padded_prompt_slots" -eq 158

: "${VERO_RUN_NAME:=qwen3vl8b_vero600k_chartocr_free_grpo_e3_18432tok_ob2048_v5p128_20260809_r1}"
: "${VERO_DATASET_DIR:=/home/rebecca/local_cache/datasets/Vero-600k}"
: "${VERO_MODEL_DIR:=/home/rebecca/local_cache/models/Qwen3-VL-8B-Instruct}"

export RUN_NAME="$VERO_RUN_NAME"
export QWEN3VL_RUN_ID="$VERO_RUN_NAME"
export QWEN3VL_MODEL_DIR="$VERO_MODEL_DIR"
export QWEN3VL_MODEL_SIZE=8b
export QWEN3VL_ROLLOUT_ENGINE=vanilla
export QWEN3VL_ROLLOUT_FSDP=1
export QWEN3VL_MESH_SHAPE=16,4
export QWEN3VL_DECODER_ATTENTION_BACKEND=splash-position-gqa-v1

export QWEN3VL_DATASET="$VERO_DATASET_DIR"
export QWEN3VL_DATASET_SPLIT=train
export QWEN3VL_DATASET_TASK=vero_chart_ocr
export QWEN3VL_TRAIN_EPOCHS="$train_epochs"
export QWEN3VL_DATA_SHUFFLE_SEED=18
export QWEN3VL_REPLICATE_PROMPTS=0
export QWEN3VL_OVERFIT=0
export QWEN3VL_SYSTEM_PROMPT="$(<"$prompt_file")"

export QWEN3VL_NUM_PROMPTS="$local_prompts"
export QWEN3VL_NUM_GENERATIONS=8
export QWEN3VL_NUM_ITERATIONS=1
export QWEN3VL_TRAIN_MICRO_BATCH_SIZE="$train_micro_batch"
export QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE=1
export QWEN3VL_ROLLOUT_BATCH_SIZE=1

export QWEN3VL_MAX_NEW_TOKENS=18432
export QWEN3VL_ROLLOUT_PROMPT_LEN=18432
export QWEN3VL_MAX_SEQ_LEN=36864
export QWEN3VL_ROLLOUT_CACHE_SIZE=36864
export QWEN3VL_TRAIN_SEQ_LEN_BUCKETS=18560,20480,24576,28672,32768,36864
export QWEN3VL_MAX_IMAGE_SIZE=4096
export QWEN3VL_MAX_IMAGE_PIXELS=16777216
export QWEN3VL_FORCED_VISION_LENGTH=65536
export QWEN3VL_FORCED_VISION_WINDOWS=2
export QWEN3VL_FORCED_VISION_HW=65536

export QWEN3VL_LR=1e-6
export QWEN3VL_WEIGHT_DECAY=0.01
# Vero performs both mini-batch Adam updates at one LR, then advances its
# scheduler once. Grouping two optimizer counters per scheduler step exactly
# reproduces its literal 40-outer-rollout linear warmup.
export QWEN3VL_LR_WARMUP_STEPS=40
export QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP=2
export QWEN3VL_GRAD_CLIP=1.0
export QWEN3VL_CLIP_EPS_LOW=0.0003
export QWEN3VL_CLIP_EPS_HIGH=0.0004
export QWEN3VL_CLIP_RATIO_C=10.0
export QWEN3VL_ADVANTAGE_EPSILON=1e-6
export QWEN3VL_KL_COEFF=0
# The user requested GRPO. Vero's published Qwen recipe uses GSPO; all other
# compatible optimizer, rollout, sampling, and reward settings are retained.
export QWEN3VL_LOSS_AGG_MODE=sequence-mean-token-mean
export QWEN3VL_REWARD_ALPHA=0.2
export QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH=2048
export QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY=1.0
# Preserve Vero's literal reward-manager max_resp_len. Its Qwen3-VL rollout
# cap is 18,432 while this reward reference remains 16,384, so the linear
# penalty starts above 14,336, reaches -1 at 16,384, and reaches -2 at cap.
export QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH=16384
export QWEN3VL_TEMPERATURE=1.0
export QWEN3VL_TOP_P=1.0
export QWEN3VL_TOP_K=-1

export QWEN3VL_MAX_STEPS="$optimizer_updates"
# Vero saves every 40 outer trainer iterations.  This runtime performs two
# optimizer updates per outer rollout, so the equivalent cadence is 80.
export QWEN3VL_CKPT_EVERY_N_STEPS=80
export QWEN3VL_CKPT_MAX_TO_KEEP=5
export QWEN3VL_SAMPLE_DUMP_DIR=0
export QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS=0
export QWEN3VL_ROLLOUT_HEARTBEAT_SEC=60
export QWEN3VL_START_GRPOMON=1
export QWEN3VL_RESTART_GRPOMON=1
export QWEN3VL_STALL_WATCHDOG_SECS="${QWEN3VL_STALL_WATCHDOG_SECS:-2700}"
export QWEN3VL_PYSPY_SILENT_SECS="${QWEN3VL_PYSPY_SILENT_SECS:-720}"
export JAX_ENABLE_COMPILATION_CACHE=false

echo "[vero] mode=$mode source_rows=$source_rows selected_rows=$selected_rows epochs=$train_epochs real_prompt_visits=$real_prompt_visits"
echo "[vero] global_prompt_batch=$global_prompt_batch train_micro_batch=$train_micro_batch rollouts=$rollout_steps optimizer_updates=$optimizer_updates final_padding=$padded_prompt_slots"
echo "[vero] response_cap=18432 overlong_reward_max=16384 overlong_buffer=2048 overlong_starts_after=14336 penalty_at_cap=-2 prompt_cap=18432 total_context=36864 max_pixels=16777216"

case "$mode" in
  probe)
    export RUN_NAME="${VERO_PROBE_RUN_NAME:-${VERO_RUN_NAME}_memprobe}"
    export QWEN3VL_RUN_ID="$RUN_NAME"
    export QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE=36864
    export QWEN3VL_MEMORY_PROBE_MAX_IMAGE=1
    export QWEN3VL_DISABLE_CHECKPOINTS=1
    export QWEN3VL_WANDB=0
    export WANDB_MODE=disabled
    ;;
  gate)
    export RUN_NAME="${VERO_GATE_RUN_NAME:-${VERO_RUN_NAME}_gate}"
    export QWEN3VL_RUN_ID="$RUN_NAME"
    export QWEN3VL_MAX_STEPS=2
    export QWEN3VL_DISABLE_CHECKPOINTS=1
    export QWEN3VL_WANDB=0
    export WANDB_MODE=disabled
    ;;
  train)
    export QWEN3VL_DISABLE_CHECKPOINTS=0
    export QWEN3VL_WANDB=1
    export WANDB_PROJECT="${WANDB_PROJECT:-qwen3vl-grpo-vero600k}"
    export WANDB_MODE="${WANDB_MODE:-online}"
    ;;
esac

exec bash "$repo_dir/scripts/run_rl_vanilla.sh"
