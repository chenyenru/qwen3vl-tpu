#!/bin/bash
# Launch resumable Qwen3-VL ChartQA or DocVQA pass@k on TPU workers.
set -euo pipefail

REPO_TOP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -r "$REPO_TOP/config.sh" ]]; then
  source "$REPO_TOP/config.sh"
else
  # Fresh jobman clones intentionally do not contain the gitignored local
  # config. The example supplies portable defaults; task environment values
  # (TPU_NAME, paths, worker count, and venv) remain authoritative.
  source "$REPO_TOP/config.example.sh"
fi

REPO_DIR="${REPO_DIR:-$REPO_ROOT/qwen3vl-tpu}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$BUCKET_MOUNT/tunix_runs/qwen3vl8b_vero_gpu256_tunix_v1_metrics_v3_u1760_20260718/20260718T080416Z/checkpoints}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-224,448,672,896,1120}"
EVALUATE_BASE_MODEL="${EVALUATE_BASE_MODEL:-0}"
MODEL_PATH="${MODEL_PATH:-$BUCKET_MOUNT/models/Qwen3-VL-8B-Instruct}"
EVAL_TASK="${EVAL_TASK:-chartqa}"
if [[ "$EVAL_TASK" == 'docvqa' ]]; then
  DATASET_ID="${DATASET_ID:-lmms-lab/DocVQA}"
  DATASET_CONFIG="${DATASET_CONFIG:-DocVQA}"
  DATASET_SPLIT="${DATASET_SPLIT:-validation}"
  DATASET_FILES="${DATASET_FILES:-$BUCKET_MOUNT/hf_cache/hub/datasets--lmms-lab--DocVQA/snapshots/*/DocVQA/validation-*.parquet}"
  IMAGE_SIZE="${IMAGE_SIZE:-512}"
  IMAGE_LONG_EDGE="${IMAGE_LONG_EDGE:-1280}"
  PROMPT_LENGTH="${PROMPT_LENGTH:-2048}"
  CACHE_SIZE="${CACHE_SIZE:-2304}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
  VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-16384}"
else
  DATASET_ID="${DATASET_ID:-HuggingFaceM4/ChartQA}"
  DATASET_CONFIG="${DATASET_CONFIG:-}"
  DATASET_SPLIT="${DATASET_SPLIT:-test}"
  DATASET_FILES="${DATASET_FILES:-}"
  IMAGE_SIZE="${IMAGE_SIZE:-512}"
  IMAGE_LONG_EDGE="${IMAGE_LONG_EDGE:-0}"
  PROMPT_LENGTH="${PROMPT_LENGTH:-768}"
  CACHE_SIZE="${CACHE_SIZE:-1536}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
fi
TOTAL_SHARDS="${TOTAL_SHARDS:-256}"
SHARD_STOP="${SHARD_STOP:-$TOTAL_SHARDS}"
NUM_CANDIDATES="${NUM_CANDIDATES:-64}"
CANDIDATE_BATCH_SIZE="${CANDIDATE_BATCH_SIZE:-1}"
SCALAR_ROLLOUT_LANES="${SCALAR_ROLLOUT_LANES:-4}"
ROLLOUT_ENGINE="${ROLLOUT_ENGINE:-vanilla}"
VLLM_HBM_UTILIZATION="${VLLM_HBM_UTILIZATION:-0.5}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-16}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-16384}"
RUN_NAME="${RUN_NAME:-qwen3vl8b_grpo_${EVAL_TASK}_pass64_$(date -u +%Y%m%dT%H%M%SZ)}"
GCS_OUTPUT="${GCS_OUTPUT:-gs://rebecca_central1/lmms_eval/$RUN_NAME}"
LOCAL_OUTPUT="${LOCAL_OUTPUT:-/home/rebecca/lmms_eval/$RUN_NAME}"
CHIPS_PER_PROCESS_BOUNDS="${CHIPS_PER_PROCESS_BOUNDS:-2,2,1}"
MERGE_ON_WORKER_ZERO="${MERGE_ON_WORKER_ZERO:-1}"
EVAL_MONITOR_ENABLED="${EVAL_MONITOR_ENABLED:-1}"
EVAL_MONITOR_INTERVAL="${EVAL_MONITOR_INTERVAL:-12}"
EVAL_HBM_KILL_PCT="${EVAL_HBM_KILL_PCT:-96}"
EVAL_RAM_KILL_PCT="${EVAL_RAM_KILL_PCT:-93}"
EVAL_CPU_KILL_PCT="${EVAL_CPU_KILL_PCT:-95}"
EVAL_STALL_SECS="${EVAL_STALL_SECS:-1800}"
EVAL_LAUNCH_VALIDATE_ONLY="${EVAL_LAUNCH_VALIDATE_ONLY:-0}"
EVAL_WORKER_TARGET="${EVAL_WORKER_TARGET:-all}"
EVAL_WORKER_COUNT="${EVAL_WORKER_COUNT:-$NUM_WORKERS}"
EVAL_WORKER_INDEX_OFFSET="${EVAL_WORKER_INDEX_OFFSET:-0}"
HF_HOME="${HF_HOME:-$BUCKET_MOUNT/hf_cache}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$REMOTE_HOME/hf_datasets_cache}"
TPU_SSH_TARGET="${TPU_SSH_USER:-rebecca}@${TPU_NAME}"
EVAL_ATTEMPT_ID="${EVAL_ATTEMPT_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}"

mkdir -p "$LOCAL_OUTPUT"
LAUNCHER_LOG="$LOCAL_OUTPUT/launcher.log"
REMOTE_ROOT="/tmp/qwen3vl_vanilla_eval_${RUN_NAME//[^A-Za-z0-9_]/_}"
REMOTE_TARBALL="${REMOTE_ROOT}.tar.gz"
REMOTE_SCRIPT="${REMOTE_ROOT}_run.sh"
LOCAL_TARBALL="$(mktemp /tmp/qwen3vl_vanilla_eval.XXXXXX.tar.gz)"
LOCAL_REMOTE_SCRIPT="$(mktemp /tmp/qwen3vl_vanilla_eval_run.XXXXXX.sh)"
EVAL_GUARD_DIR="${EVAL_GUARD_DIR:-$BUCKET_MOUNT/lmms_eval_guards/$RUN_NAME/$EVAL_ATTEMPT_ID}"
SHARED_STOP_MARKER="$EVAL_GUARD_DIR/STOP"
trap 'rm -f "$LOCAL_TARBALL" "$LOCAL_REMOTE_SCRIPT"' EXIT

echo "[vanilla-eval] task=$EVAL_TASK dataset=$DATASET_ID/$DATASET_CONFIG:$DATASET_SPLIT TPU=$TPU_NAME workers=$NUM_WORKERS target=$EVAL_WORKER_TARGET logical_workers=$EVAL_WORKER_COUNT index_offset=$EVAL_WORKER_INDEX_OFFSET steps=$CHECKPOINT_STEPS base_model=$EVALUATE_BASE_MODEL"
echo "[vanilla-eval] checkpoints=$CHECKPOINT_DIR"
echo "[vanilla-eval] engine=$ROLLOUT_ENGINE shards=$SHARD_STOP/$TOTAL_SHARDS candidates=$NUM_CANDIDATES candidate_batch_size=$CANDIDATE_BATCH_SIZE scalar_rollout_lanes=$SCALAR_ROLLOUT_LANES image_long_edge=$IMAGE_LONG_EDGE prompt=$PROMPT_LENGTH response=$MAX_NEW_TOKENS cache=$CACHE_SIZE"
echo "[vanilla-eval] GCS=$GCS_OUTPUT"
echo "[vanilla-eval] monitor=$EVAL_MONITOR_ENABLED interval=${EVAL_MONITOR_INTERVAL}s HBM_KILL=${EVAL_HBM_KILL_PCT}% RAM_KILL=${EVAL_RAM_KILL_PCT}% CPU_KILL=${EVAL_CPU_KILL_PCT}% stall=${EVAL_STALL_SECS}s"
echo "[vanilla-eval] guard_attempt=$EVAL_ATTEMPT_ID guard_dir=$EVAL_GUARD_DIR"

# Every retry gets a distinct guard directory. Reusing a STOP path can make a
# fresh attempt observe a stale gcsfuse stat-cache entry even after worker 0
# removes the old file. A breach during this invocation still causes all
# per-worker watchdogs to stop their local evaluator within one interval.
mkdir -p "$EVAL_GUARD_DIR"

# Package only the source needed by the evaluator. This prevents stale worker
# homes from silently running a different sampler implementation.
tar czf "$LOCAL_TARBALL" -C "$REPO_DIR" \
  qwen3vl \
  scripts/eval_chartqa_vanilla_passk.py \
  scripts/eval_resource_watchdog.sh \
  vendor/tunix/tunix

cat >"$LOCAL_REMOTE_SCRIPT" <<EOF
#!/bin/bash
set -euo pipefail
HN="\${QWEN3VL_EVAL_TEST_HOSTNAME:-\$(hostname)}"
WID="\${HN##*-w-}"
if [[ "\$HN" == "\$WID" || ! "\$WID" =~ ^[0-9]+\$ ]]; then
  echo "[vanilla-eval] cannot parse worker id from \$HN" >&2
  exit 3
fi
LOGICAL_WID=\$((WID + ${EVAL_WORKER_INDEX_OFFSET}))
if (( LOGICAL_WID < 0 || LOGICAL_WID >= ${EVAL_WORKER_COUNT} )); then
  echo "[vanilla-eval] physical worker \$WID maps outside logical range: logical=\$LOGICAL_WID count=${EVAL_WORKER_COUNT}" >&2
  exit 3
fi
if [[ "\${QWEN3VL_EVAL_VALIDATE_WORKER_ID_ONLY:-0}" == '1' ]]; then
  echo "[vanilla-eval] worker-id validation host=\$HN worker=\$WID logical_worker=\$LOGICAL_WID"
  exit 0
fi
exec 9>/tmp/qwen3vl_vanilla_eval.lock
if ! flock -n 9; then
  echo "[vanilla-eval] duplicate invocation on \$HN; existing evaluator wins"
  exit 0
fi
# libtpu can leave this sentinel behind after a clean evaluator exit. Remove
# only a stale, unowned sentinel; never disturb a live TPU process.
if [[ -e /tmp/libtpu_lockfile ]] && ! sudo fuser /tmp/libtpu_lockfile >/dev/null 2>&1; then
  sudo rm -f /tmp/libtpu_lockfile
  echo "[vanilla-eval] removed stale unowned libtpu lockfile on \$HN"
fi
rm -rf '${REMOTE_ROOT}'
mkdir -p '${REMOTE_ROOT}' '/home/rebecca/lmms_eval/${RUN_NAME}/worker-'"\$WID"
tar xzf '${REMOTE_TARBALL}' -C '${REMOTE_ROOT}'
export PYTHONPATH='${REMOTE_ROOT}:${REMOTE_ROOT}/vendor/tunix'
unset JAX_PLATFORMS
export TPU_PROCESS_BOUNDS=1,1,1
export TPU_CHIPS_PER_PROCESS_BOUNDS='${CHIPS_PER_PROCESS_BOUNDS}'
export WORLD_SIZE=1
export HF_HOME='${HF_HOME}'
export HF_HUB_CACHE='${HF_HUB_CACHE}'
export HF_DATASETS_CACHE='${HF_DATASETS_CACHE}'
export HF_HUB_DISABLE_TELEMETRY=1
export JAX_COMPILATION_CACHE_DIR='gs://rebecca_central1/jax_caches/qwen3vl_${EVAL_TASK}_eval'
export TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1
MERGE_ARG=''
if [[ '${MERGE_ON_WORKER_ZERO}' == '1' && "\$LOGICAL_WID" == '0' ]]; then
  MERGE_ARG='--merge-on-worker-zero'
fi
BASE_MODEL_ARG=''
if [[ '${EVALUATE_BASE_MODEL}' == '1' ]]; then
  BASE_MODEL_ARG='--base-model-only'
fi
LOG='/home/rebecca/lmms_eval/${RUN_NAME}/worker-'"\$WID"'/run.log'
WD_LOG='/home/rebecca/lmms_eval/${RUN_NAME}/worker-'"\$WID"'/resource_watchdog.log'
echo "[vanilla-eval] host=\$HN physical_worker=\$WID logical_worker=\$LOGICAL_WID log=\$LOG"
set +e
'${VENV_PYTHON}' -u '${REMOTE_ROOT}/scripts/eval_chartqa_vanilla_passk.py' \
  --task '${EVAL_TASK}' \
  --checkpoint-dir '${CHECKPOINT_DIR}' \
  --checkpoint-steps '${CHECKPOINT_STEPS}' \
  \$BASE_MODEL_ARG \
  --model-dir '${MODEL_PATH}' \
  --model-size 8b \
  --dataset '${DATASET_ID}' \
  --dataset-config '${DATASET_CONFIG}' \
  --dataset-files '${DATASET_FILES}' \
  --dataset-split '${DATASET_SPLIT}' \
  --gcs-output '${GCS_OUTPUT}' \
  --local-output '/home/rebecca/lmms_eval/${RUN_NAME}/worker-'"\$WID" \
  --worker-index "\$LOGICAL_WID" \
  --worker-count '${EVAL_WORKER_COUNT}' \
  --total-shards '${TOTAL_SHARDS}' \
  --shard-stop '${SHARD_STOP}' \
  --num-candidates '${NUM_CANDIDATES}' \
  --candidate-batch-size '${CANDIDATE_BATCH_SIZE}' \
  --scalar-rollout-lanes '${SCALAR_ROLLOUT_LANES}' \
  --rollout-engine '${ROLLOUT_ENGINE}' \
  --vllm-hbm-utilization '${VLLM_HBM_UTILIZATION}' \
  --vllm-max-num-seqs '${VLLM_MAX_NUM_SEQS}' \
  --vllm-max-num-batched-tokens '${VLLM_MAX_NUM_BATCHED_TOKENS}' \
  --max-new-tokens '${MAX_NEW_TOKENS}' \
  --prompt-length '${PROMPT_LENGTH}' \
  --cache-size '${CACHE_SIZE}' \
  --image-size '${IMAGE_SIZE}' \
  --image-long-edge '${IMAGE_LONG_EDGE}' \
  \$MERGE_ARG \
  >"\$LOG" 2>&1 &
EVAL_PID=\$!

if [[ '${EVAL_MONITOR_ENABLED}' == '1' ]]; then
  env \
    EVAL_PID="\$EVAL_PID" \
    EVAL_LOG="\$LOG" \
    WD_LOG="\$WD_LOG" \
    SHARED_STOP_MARKER='${SHARED_STOP_MARKER}' \
    WORKER_INDEX="\$WID" \
    VENV_PYTHON='${VENV_PYTHON}' \
    EVAL_MONITOR_INTERVAL='${EVAL_MONITOR_INTERVAL}' \
    EVAL_HBM_KILL_PCT='${EVAL_HBM_KILL_PCT}' \
    EVAL_RAM_KILL_PCT='${EVAL_RAM_KILL_PCT}' \
    EVAL_CPU_KILL_PCT='${EVAL_CPU_KILL_PCT}' \
    EVAL_STALL_SECS='${EVAL_STALL_SECS}' \
    bash '${REMOTE_ROOT}/scripts/eval_resource_watchdog.sh' &
  WD_PID=\$!
else
  WD_PID=''
fi

wait "\$EVAL_PID"
EVAL_STATUS=\$?
if [[ "\$EVAL_STATUS" -ne 0 && ! -f '${SHARED_STOP_MARKER}' ]]; then
  mkdir -p '${EVAL_GUARD_DIR}'
  printf 'worker=%s time=%s reason=evaluator exited status=%s\n' \
    "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" "\$EVAL_STATUS" \
    >'${SHARED_STOP_MARKER}'
fi
if [[ -n "\$WD_PID" ]]; then
  wait "\$WD_PID"
  WD_STATUS=\$?
else
  WD_STATUS=0
fi
set -e
if [[ "\$EVAL_STATUS" -ne 0 ]]; then
  exit "\$EVAL_STATUS"
fi
if [[ "\$WD_STATUS" -ne 0 ]]; then
  exit "\$WD_STATUS"
fi
EOF
chmod +x "$LOCAL_REMOTE_SCRIPT"
bash -n "$LOCAL_REMOTE_SCRIPT"

# Exercise the generated script's worker-id parser. A syntax-only check did
# not catch a previous heredoc escaping bug that passed literal quote
# characters to grep and made every worker exit before starting evaluation.
expected_logical_worker="$((7 + EVAL_WORKER_INDEX_OFFSET))"
expected_parser_output="[vanilla-eval] worker-id validation host=t1v-n-test-w-7 worker=7 logical_worker=$expected_logical_worker"
parser_output="$({
  QWEN3VL_EVAL_TEST_HOSTNAME='t1v-n-test-w-7' \
    QWEN3VL_EVAL_VALIDATE_WORKER_ID_ONLY=1 \
    bash "$LOCAL_REMOTE_SCRIPT"
})"
if [[ "$parser_output" != "$expected_parser_output" ]]; then
  echo "[vanilla-eval] generated worker-id parser returned: $parser_output" >&2
  exit 5
fi
if QWEN3VL_EVAL_TEST_HOSTNAME='invalid-hostname' \
    QWEN3VL_EVAL_VALIDATE_WORKER_ID_ONLY=1 \
    bash "$LOCAL_REMOTE_SCRIPT" >/dev/null 2>&1; then
  echo '[vanilla-eval] generated worker-id parser accepted an invalid hostname' >&2
  exit 5
fi
if [[ "$EVAL_LAUNCH_VALIDATE_ONLY" == "1" ]]; then
  echo "[vanilla-eval] generated remote launcher passed syntax and worker-id checks"
  exit 0
fi

echo "[vanilla-eval] syncing code and launcher to worker target $EVAL_WORKER_TARGET"
gcloud alpha compute tpus tpu-vm scp "$LOCAL_TARBALL" \
  "$TPU_SSH_TARGET:$REMOTE_TARBALL" --worker="$EVAL_WORKER_TARGET" --zone="$ZONE"
gcloud alpha compute tpus tpu-vm scp "$LOCAL_REMOTE_SCRIPT" \
  "$TPU_SSH_TARGET:$REMOTE_SCRIPT" --worker="$EVAL_WORKER_TARGET" --zone="$ZONE"

set +e
gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
  --worker="$EVAL_WORKER_TARGET" --batch-size="$NUM_WORKERS" \
  --command="bash '$REMOTE_SCRIPT'" 2>&1 | tee -a "$LAUNCHER_LOG"
status="${PIPESTATUS[0]}"
set -e

if [[ "$status" -ne 0 ]]; then
  # The shared marker normally coordinates this already. This final scoped
  # teardown catches SSH failures that prevent one worker from seeing it.
  mkdir -p "$EVAL_GUARD_DIR"
  printf 'worker=launcher time=%s reason=all-worker launcher status=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$status" >"$SHARED_STOP_MARKER"
  gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
    --worker="$EVAL_WORKER_TARGET" --batch-size="$NUM_WORKERS" \
    --command="pkill -TERM -f '[e]val_chartqa_vanilla_passk.py' >/dev/null 2>&1 || true" \
    >/dev/null 2>&1 || true
  echo "[vanilla-eval] one or more workers failed (exit=$status)" >&2
  exit "$status"
fi

if [[ "$MERGE_ON_WORKER_ZERO" == "1" ]]; then
  for step in ${CHECKPOINT_STEPS//,/ }; do
    marker="$GCS_OUTPUT/step_$(printf '%04d' "$step")/_SUCCESS"
    if ! gcloud storage ls "$marker" >/dev/null 2>&1; then
      echo "[vanilla-eval] missing merged marker: $marker" >&2
      exit 4
    fi
  done
fi
echo "[vanilla-eval] complete: $GCS_OUTPUT"
