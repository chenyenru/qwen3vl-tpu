#!/bin/bash
# Run scripts/sample_chartqa_checkpoint.py on every TPU worker with explicit
# JAX process ids. This mirrors scripts/grpo_launch.sh but does not train.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

REPO_DIR="${REPO_DIR:-$REPO_ROOT/qwen3vl-tpu}"
QWEN3VL_MODEL_SIZE="${QWEN3VL_MODEL_SIZE:-$MODEL_SIZE}"
QWEN3VL_DATASET="${QWEN3VL_DATASET:-HuggingFaceM4/ChartQA}"
QWEN3VL_DATASET_SPLIT="${QWEN3VL_DATASET_SPLIT:-train}"
QWEN3VL_MESH_SHAPE="${QWEN3VL_MESH_SHAPE:-${NUM_WORKERS},${CHIPS_PER_HOST}}"
QWEN3VL_MAX_NEW_TOKENS="${QWEN3VL_MAX_NEW_TOKENS:-128}"
QWEN3VL_ROLLOUT_CACHE_SIZE="${QWEN3VL_ROLLOUT_CACHE_SIZE:-1536}"
QWEN3VL_ROLLOUT_PROMPT_LEN="${QWEN3VL_ROLLOUT_PROMPT_LEN:-768}"
QWEN3VL_MAX_IMAGE_SIZE="${QWEN3VL_MAX_IMAGE_SIZE:-512}"
QWEN3VL_SAMPLE_INDEX="${QWEN3VL_SAMPLE_INDEX:-0}"
QWEN3VL_SAMPLE_SEED="${QWEN3VL_SAMPLE_SEED:-0}"
QWEN3VL_TEMPERATURE="${QWEN3VL_TEMPERATURE:-1.0}"
QWEN3VL_TOP_P="${QWEN3VL_TOP_P:-0.95}"
QWEN3VL_RESUME_FROM="${QWEN3VL_RESUME_FROM:-$BUCKET_MOUNT/tunix_runs/qwen3vl8b_chartqa_filtered_grpo_lr3e6_g16_v5p64_mb32_20260714T084932Z/20260714T084932Z/checkpoints}"
QWEN3VL_RESUME_FROM_STEP="${QWEN3VL_RESUME_FROM_STEP:-150}"
QWEN3VL_RUN_ID="${QWEN3VL_RUN_ID:-sample_chartqa_checkpoint_$(date -u +%Y%m%dT%H%M%SZ)}"
JAX_COORDINATOR_ADDRESS="${JAX_COORDINATOR_ADDRESS:-${RAY_HEAD_IP}:12355}"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-$(pwd)/logs/${QWEN3VL_RUN_ID}}"
REMOTE_LOG_BASE="/tmp/qwen3vl_sample_chartqa_checkpoint"

mkdir -p "$LOCAL_LOG_DIR"

echo "[sample] TPU=$TPU_NAME zone=$ZONE venv=$VENV_PYTHON"
echo "[sample] ckpt=$QWEN3VL_RESUME_FROM step=$QWEN3VL_RESUME_FROM_STEP"
echo "[sample] dataset=$QWEN3VL_DATASET split=$QWEN3VL_DATASET_SPLIT index=$QWEN3VL_SAMPLE_INDEX"
echo "[sample] run_id=$QWEN3VL_RUN_ID logs=$LOCAL_LOG_DIR"

REMOTE_CMD="set -euo pipefail; \
  export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1; \
  export JAX_COORDINATOR_ADDRESS='${JAX_COORDINATOR_ADDRESS}'; \
  export JAX_PROCESS_COUNT='${NUM_WORKERS}'; \
  export JAX_PROCESS_ID='__WORKER_ID__'; \
  export QWEN3VL_RUN_ID='${QWEN3VL_RUN_ID}'; \
  export QWEN3VL_MODEL_DIR='${MODEL_DIR}'; \
  export QWEN3VL_MODEL_SIZE='${QWEN3VL_MODEL_SIZE}'; \
  export QWEN3VL_DATASET='${QWEN3VL_DATASET}'; \
  export QWEN3VL_DATASET_SPLIT='${QWEN3VL_DATASET_SPLIT}'; \
  export QWEN3VL_MESH_SHAPE='${QWEN3VL_MESH_SHAPE}'; \
  export QWEN3VL_RESUME_FROM='${QWEN3VL_RESUME_FROM}'; \
  export QWEN3VL_RESUME_FROM_STEP='${QWEN3VL_RESUME_FROM_STEP}'; \
  export QWEN3VL_ROLLOUT_CACHE_SIZE='${QWEN3VL_ROLLOUT_CACHE_SIZE}'; \
  export QWEN3VL_ROLLOUT_PROMPT_LEN='${QWEN3VL_ROLLOUT_PROMPT_LEN}'; \
  export QWEN3VL_MAX_NEW_TOKENS='${QWEN3VL_MAX_NEW_TOKENS}'; \
  export QWEN3VL_MAX_IMAGE_SIZE='${QWEN3VL_MAX_IMAGE_SIZE}'; \
  export QWEN3VL_SAMPLE_INDEX='${QWEN3VL_SAMPLE_INDEX}'; \
  export QWEN3VL_SAMPLE_SEED='${QWEN3VL_SAMPLE_SEED}'; \
  export QWEN3VL_TEMPERATURE='${QWEN3VL_TEMPERATURE}'; \
  export QWEN3VL_TOP_P='${QWEN3VL_TOP_P}'; \
  export HF_DATASETS_CACHE='${HF_DATASETS_CACHE}'; \
  export JAX_COMPILATION_CACHE_DIR='${JAX_COMPILATION_CACHE_DIR}'; \
  if [ -d '${REPO_DIR}' ]; then cd '${REPO_DIR}'; fi; \
  REMOTE_LOG='${REMOTE_LOG_BASE}_worker__WORKER_ID__.log'; \
  set +e; \
  '${VENV_PYTHON}' scripts/sample_chartqa_checkpoint.py > \${REMOTE_LOG} 2>&1; \
  exit_code=\$?; \
  set -e; \
  echo \\\"[\$(hostname)] worker=__WORKER_ID__ exit=\${exit_code}; log=\${REMOTE_LOG}\\\"; \
  tail -80 \${REMOTE_LOG}; \
  exit \${exit_code}"

: > "$LOCAL_LOG_DIR/launcher.log"
pids=()
for worker in $(seq 0 $((NUM_WORKERS - 1))); do
  worker_cmd="${REMOTE_CMD//__WORKER_ID__/$worker}"
  (
    gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
      --worker="$worker" --command="$worker_cmd"
  ) 2>&1 | sed -u "s/^/[worker $worker] /" | tee -a "$LOCAL_LOG_DIR/launcher.log" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

exit "$status"
