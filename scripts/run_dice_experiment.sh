#!/bin/bash
# Run scripts/dice_experiment.py on every TPU worker.
#
# Example:
#   QWEN3VL_RESUME_FROM=/home/rebecca/bucket/tunix_runs/.../checkpoints \
#   QWEN3VL_RESUME_FROM_STEP=150 \
#   QWEN3VL_DICE_SAMPLES=96 \
#   QWEN3VL_DICE_BATCH_SIZE=4 \
#   bash scripts/run_dice_experiment.sh
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

REPO_DIR="${REPO_DIR:-$REPO_ROOT/qwen3vl-tpu}"
QWEN3VL_MODEL_DIR="${QWEN3VL_MODEL_DIR:-$MODEL_DIR}"
QWEN3VL_MODEL_SIZE="${QWEN3VL_MODEL_SIZE:-$MODEL_SIZE}"
QWEN3VL_WORKERS="${QWEN3VL_WORKERS:-$(seq -s ' ' 0 $((NUM_WORKERS - 1)))}"
read -r -a WORKERS <<< "$QWEN3VL_WORKERS"
QWEN3VL_PROCESS_COUNT="${QWEN3VL_PROCESS_COUNT:-${#WORKERS[@]}}"
QWEN3VL_MESH_SHAPE="${QWEN3VL_MESH_SHAPE:-${QWEN3VL_PROCESS_COUNT},${CHIPS_PER_HOST}}"
QWEN3VL_RUN_ID="${QWEN3VL_RUN_ID:-dice_experiment_$(date -u +%Y%m%dT%H%M%SZ)}"
QWEN3VL_DICE_SAMPLES="${QWEN3VL_DICE_SAMPLES:-96}"
QWEN3VL_DICE_BATCH_SIZE="${QWEN3VL_DICE_BATCH_SIZE:-4}"
QWEN3VL_DICE_MAX_NEW_TOKENS="${QWEN3VL_DICE_MAX_NEW_TOKENS:-16}"
QWEN3VL_ROLLOUT_CACHE_SIZE="${QWEN3VL_ROLLOUT_CACHE_SIZE:-512}"
QWEN3VL_ROLLOUT_PROMPT_LEN="${QWEN3VL_ROLLOUT_PROMPT_LEN:-384}"
QWEN3VL_TEMPERATURE="${QWEN3VL_TEMPERATURE:-1.0}"
QWEN3VL_TOP_P="${QWEN3VL_TOP_P:-1.0}"
QWEN3VL_DICE_SEED="${QWEN3VL_DICE_SEED:-0}"
QWEN3VL_ROLLOUT_FSDP="${QWEN3VL_ROLLOUT_FSDP:-1}"
QWEN3VL_DICE_OUTPUT="${QWEN3VL_DICE_OUTPUT:-/tmp/qwen3vl_dice_experiment_${QWEN3VL_RUN_ID}_proc__PROC__.jsonl}"
QWEN3VL_DICE_RSS_LIMIT_KB="${QWEN3VL_DICE_RSS_LIMIT_KB:-90000000}"
QWEN3VL_DICE_STALL_SECS="${QWEN3VL_DICE_STALL_SECS:-1800}"
QWEN3VL_DICE_MONITOR_INTERVAL_SECS="${QWEN3VL_DICE_MONITOR_INTERVAL_SECS:-15}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HOME/hf_datasets_cache}"
JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-gs://rebecca_central1/jax_caches/qwen3vl_grpo}"
JAX_COORDINATOR_ADDRESS="${JAX_COORDINATOR_ADDRESS:-${RAY_HEAD_IP}:12355}"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-$(pwd)/logs/${QWEN3VL_RUN_ID}}"
REMOTE_LOG_BASE="/tmp/qwen3vl_dice_experiment_${QWEN3VL_RUN_ID}"

mkdir -p "$LOCAL_LOG_DIR"

echo "[dice] TPU=$TPU_NAME zone=$ZONE venv=$VENV_PYTHON"
echo "[dice] model=$QWEN3VL_MODEL_DIR size=$QWEN3VL_MODEL_SIZE mesh=$QWEN3VL_MESH_SHAPE"
echo "[dice] ckpt=${QWEN3VL_RESUME_FROM:-<base model>} step=${QWEN3VL_RESUME_FROM_STEP:-}"
echo "[dice] samples_per_proc=$QWEN3VL_DICE_SAMPLES batch=$QWEN3VL_DICE_BATCH_SIZE temp=$QWEN3VL_TEMPERATURE top_p=$QWEN3VL_TOP_P"
echo "[dice] workers=$QWEN3VL_WORKERS process_count=$QWEN3VL_PROCESS_COUNT coordinator=$JAX_COORDINATOR_ADDRESS"
echo "[dice] monitor=rss_limit_kb=$QWEN3VL_DICE_RSS_LIMIT_KB stall_secs=$QWEN3VL_DICE_STALL_SECS interval=$QWEN3VL_DICE_MONITOR_INTERVAL_SECS"
echo "[dice] run_id=$QWEN3VL_RUN_ID logs=$LOCAL_LOG_DIR"

RESUME_EXPORTS=""
if [ -n "${QWEN3VL_RESUME_FROM:-}" ]; then
  RESUME_EXPORTS="export QWEN3VL_RESUME_FROM='${QWEN3VL_RESUME_FROM}'; export QWEN3VL_RESUME_FROM_STEP='${QWEN3VL_RESUME_FROM_STEP:-0}';"
fi

REMOTE_CMD="set -euo pipefail; \
  export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1; \
  export JAX_COORDINATOR_ADDRESS='${JAX_COORDINATOR_ADDRESS}'; \
  export JAX_PROCESS_COUNT='${QWEN3VL_PROCESS_COUNT}'; \
  export JAX_PROCESS_ID='__PROCESS_ID__'; \
  export QWEN3VL_RUN_ID='${QWEN3VL_RUN_ID}'; \
  export QWEN3VL_MODEL_DIR='${QWEN3VL_MODEL_DIR}'; \
  export QWEN3VL_MODEL_SIZE='${QWEN3VL_MODEL_SIZE}'; \
  export QWEN3VL_MESH_SHAPE='${QWEN3VL_MESH_SHAPE}'; \
  export QWEN3VL_DICE_SAMPLES='${QWEN3VL_DICE_SAMPLES}'; \
  export QWEN3VL_DICE_BATCH_SIZE='${QWEN3VL_DICE_BATCH_SIZE}'; \
  export QWEN3VL_DICE_MAX_NEW_TOKENS='${QWEN3VL_DICE_MAX_NEW_TOKENS}'; \
  export QWEN3VL_DICE_SEED='${QWEN3VL_DICE_SEED}'; \
  export QWEN3VL_DICE_OUTPUT='${QWEN3VL_DICE_OUTPUT}'; \
  export QWEN3VL_ROLLOUT_CACHE_SIZE='${QWEN3VL_ROLLOUT_CACHE_SIZE}'; \
  export QWEN3VL_ROLLOUT_PROMPT_LEN='${QWEN3VL_ROLLOUT_PROMPT_LEN}'; \
  export QWEN3VL_ROLLOUT_FSDP='${QWEN3VL_ROLLOUT_FSDP}'; \
  export QWEN3VL_TEMPERATURE='${QWEN3VL_TEMPERATURE}'; \
  export QWEN3VL_TOP_P='${QWEN3VL_TOP_P}'; \
  export HF_DATASETS_CACHE='${HF_DATASETS_CACHE}'; \
  export JAX_COMPILATION_CACHE_DIR='${JAX_COMPILATION_CACHE_DIR}'; \
  ${RESUME_EXPORTS} \
  if [ -d '${REPO_DIR}' ]; then cd '${REPO_DIR}'; fi; \
  REMOTE_LOG='${REMOTE_LOG_BASE}_worker__WORKER_ID__.log'; \
  MONITOR_LOG='${REMOTE_LOG_BASE}_worker__WORKER_ID__.monitor.log'; \
  : > \${REMOTE_LOG}; \
  : > \${MONITOR_LOG}; \
  ( \
    seen=0; \
    while true; do \
      pid=\$(pgrep -f '^${VENV_PYTHON} scripts/dice_experiment[.]py' | head -1 || true); \
      now=\$(date +%s); \
      if [ -n \"\${pid}\" ]; then \
        seen=1; \
        rss=\$(ps -o rss= -p \"\${pid}\" | awk '{print \$1+0}'); \
        mtime=\$(stat -c %Y \${REMOTE_LOG} 2>/dev/null || echo \"\${now}\"); \
        age=\$((now - mtime)); \
        echo \"\$(date -u +%FT%TZ) pid=\${pid} rss_kb=\${rss} log_silence_sec=\${age}\" >> \${MONITOR_LOG}; \
        if [ \"\${rss}\" -gt '${QWEN3VL_DICE_RSS_LIMIT_KB}' ]; then \
          echo \"\$(date -u +%FT%TZ) killing pid=\${pid} rss_kb=\${rss} limit=${QWEN3VL_DICE_RSS_LIMIT_KB}\" >> \${MONITOR_LOG}; \
          kill -TERM \"\${pid}\" || true; sleep 5; kill -KILL \"\${pid}\" || true; exit 0; \
        fi; \
        if [ \"\${age}\" -gt '${QWEN3VL_DICE_STALL_SECS}' ]; then \
          echo \"\$(date -u +%FT%TZ) killing pid=\${pid} silent_sec=\${age} limit=${QWEN3VL_DICE_STALL_SECS}\" >> \${MONITOR_LOG}; \
          kill -TERM \"\${pid}\" || true; sleep 5; kill -KILL \"\${pid}\" || true; exit 0; \
        fi; \
      elif [ \"\${seen}\" = 1 ]; then \
        exit 0; \
      fi; \
      sleep '${QWEN3VL_DICE_MONITOR_INTERVAL_SECS}'; \
    done \
  ) & monitor_pid=\$!; \
  set +e; \
  '${VENV_PYTHON}' scripts/dice_experiment.py > \${REMOTE_LOG} 2>&1; \
  exit_code=\$?; \
  set -e; \
  kill \${monitor_pid} 2>/dev/null || true; \
  wait \${monitor_pid} 2>/dev/null || true; \
  echo \\\"[\$(hostname)] worker=__WORKER_ID__ exit=\${exit_code}; log=\${REMOTE_LOG}\\\"; \
  tail -120 \${REMOTE_LOG}; \
  echo \\\"[\$(hostname)] worker=__WORKER_ID__ monitor=\${MONITOR_LOG}\\\"; \
  tail -40 \${MONITOR_LOG}; \
  exit \${exit_code}"

: > "$LOCAL_LOG_DIR/launcher.log"
pids=()
for index in "${!WORKERS[@]}"; do
  worker="${WORKERS[$index]}"
  worker_cmd="${REMOTE_CMD//__WORKER_ID__/$worker}"
  worker_cmd="${worker_cmd//__PROCESS_ID__/$index}"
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
