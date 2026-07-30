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
else
  DATASET_ID="${DATASET_ID:-HuggingFaceM4/ChartQA}"
  DATASET_CONFIG="${DATASET_CONFIG:-}"
  DATASET_SPLIT="${DATASET_SPLIT:-test}"
  DATASET_FILES="${DATASET_FILES:-$BUCKET_MOUNT/hf_cache/hub/datasets--HuggingFaceM4--ChartQA/snapshots/*/data/test-*.parquet}"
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
CANDIDATE_SEED_STEP="${CANDIDATE_SEED_STEP:-0}"
ROLLOUT_ENGINE="${ROLLOUT_ENGINE:-vanilla}"
RUN_NAME="${RUN_NAME:-qwen3vl8b_grpo_${EVAL_TASK}_pass64_$(date -u +%Y%m%dT%H%M%SZ)}"
GCS_OUTPUT="${GCS_OUTPUT:-gs://rebecca_central1/lmms_eval/$RUN_NAME}"
LOCAL_OUTPUT="${LOCAL_OUTPUT:-/home/rebecca/lmms_eval/$RUN_NAME}"
CHIPS_PER_PROCESS_BOUNDS="${CHIPS_PER_PROCESS_BOUNDS:-2,2,1}"
MERGE_ON_WORKER_ZERO="${MERGE_ON_WORKER_ZERO:-1}"
EVAL_MONITOR_ENABLED="${EVAL_MONITOR_ENABLED:-0}"
EVAL_MONITOR_INTERVAL="${EVAL_MONITOR_INTERVAL:-12}"
EVAL_COORDINATION_INTERVAL="${EVAL_COORDINATION_INTERVAL:-10}"
EVAL_HEARTBEAT_TIMEOUT="${EVAL_HEARTBEAT_TIMEOUT:-120}"
EVAL_STARTUP_TIMEOUT="${EVAL_STARTUP_TIMEOUT:-300}"
EVAL_COORDINATOR_WORKERS="${EVAL_COORDINATOR_WORKERS:-$NUM_WORKERS}"
EVAL_HBM_KILL_PCT="${EVAL_HBM_KILL_PCT:-96}"
EVAL_RAM_KILL_PCT="${EVAL_RAM_KILL_PCT:-93}"
EVAL_CPU_KILL_PCT="${EVAL_CPU_KILL_PCT:-95}"
EVAL_STALL_SECS="${EVAL_STALL_SECS:-1800}"
EVAL_LAUNCH_VALIDATE_ONLY="${EVAL_LAUNCH_VALIDATE_ONLY:-0}"
EVAL_WORKER_TARGET="${EVAL_WORKER_TARGET:-all}"
EVAL_WORKER_COUNT="${EVAL_WORKER_COUNT:-$NUM_WORKERS}"
EVAL_WORKER_INDEX_OFFSET="${EVAL_WORKER_INDEX_OFFSET:-0}"
if [[ ! "$EVAL_WORKER_INDEX_OFFSET" =~ ^-?[0-9]+$ ]]; then
  echo '[vanilla-eval] EVAL_WORKER_INDEX_OFFSET must be an integer' >&2
  exit 2
fi
if (( EVAL_WORKER_INDEX_OFFSET < 0 )); then
  default_validation_leader=0
else
  default_validation_leader="$EVAL_WORKER_INDEX_OFFSET"
fi
EVAL_INPUT_VALIDATION_LEADER_INDEX="${EVAL_INPUT_VALIDATION_LEADER_INDEX:-$default_validation_leader}"
if [[ ! "$EVAL_INPUT_VALIDATION_LEADER_INDEX" =~ ^[0-9]+$ ]]; then
  echo '[vanilla-eval] EVAL_INPUT_VALIDATION_LEADER_INDEX must be non-negative' >&2
  exit 2
fi
HF_HOME="${HF_HOME:-$BUCKET_MOUNT/hf_cache}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$REMOTE_HOME/hf_datasets_cache}"
TPU_SSH_TARGET="${TPU_SSH_USER:-rebecca}@${TPU_NAME}"
EVAL_ATTEMPT_ID="${EVAL_ATTEMPT_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
EVAL_JAX_CACHE_URI="${EVAL_JAX_CACHE_URI:-${GCS_OUTPUT%%/lmms_eval/*}/jax_caches/qwen3vl_${EVAL_TASK}_eval}"
TPU_REGION="${TPU_REGION:-${ZONE%-*}}"
SOURCE_REVISION="${SOURCE_REVISION:-$(git -C "$REPO_DIR" rev-parse HEAD)}"

if [[ "$ROLLOUT_ENGINE" != 'vanilla' ]]; then
  echo '[vanilla-eval] vLLM is unsupported; set ROLLOUT_ENGINE=vanilla' >&2
  exit 2
fi
if [[ ! "$CANDIDATE_SEED_STEP" =~ ^[0-9]+$ ]]; then
  echo '[vanilla-eval] CANDIDATE_SEED_STEP must be a non-negative integer' >&2
  exit 2
fi
if [[ "$EVAL_JAX_CACHE_URI" != gs://* ]]; then
  echo '[vanilla-eval] EVAL_JAX_CACHE_URI must be a gs:// URI' >&2
  exit 2
fi
if [[ "$EVAL_LAUNCH_VALIDATE_ONLY" != '1' ]] && \
   [[ -n "$(git -C "$REPO_DIR" status --porcelain --untracked-files=normal)" ]]; then
  echo '[vanilla-eval] tracked source is dirty; commit it before evaluation' >&2
  exit 2
fi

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
echo "[vanilla-eval] candidate_seed_step=$CANDIDATE_SEED_STEP source=$SOURCE_REVISION jax_cache=$EVAL_JAX_CACHE_URI"
echo "[vanilla-eval] GCS=$GCS_OUTPUT"
echo "[vanilla-eval] monitor=$EVAL_MONITOR_ENABLED interval=${EVAL_MONITOR_INTERVAL}s HBM_KILL=${EVAL_HBM_KILL_PCT}% RAM_KILL=${EVAL_RAM_KILL_PCT}% CPU_KILL=${EVAL_CPU_KILL_PCT}% stall=${EVAL_STALL_SECS}s"
echo "[vanilla-eval] guard_attempt=$EVAL_ATTEMPT_ID guard_dir=$EVAL_GUARD_DIR"

# The guard directory is created on TPU workers. The launch host may have a
# different-region bucket mounted at the same local path.

# Package only the source needed by the evaluator. This prevents stale worker
# homes from silently running a different sampler implementation.
tar czf "$LOCAL_TARBALL" -C "$REPO_DIR" \
  qwen3vl \
  scripts/eval_chartqa_vanilla_passk.py \
  scripts/eval_resource_watchdog.sh \
  scripts/run_eval_after_grpo.sh \
  scripts/run_eval_chartqa_vanilla_passk.sh \
  scripts/validate_passk_output.py \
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
read -r MOUNT_FSTYPE MOUNT_SOURCE MOUNT_TARGET < <(
  findmnt -T '${BUCKET_MOUNT}' -n -o FSTYPE,SOURCE,TARGET
)
if [[ "\$MOUNT_FSTYPE" != 'fuse.gcsfuse' ]] || \
   [[ "\$MOUNT_SOURCE" != '${GCS_BUCKET#gs://}' ]] || \
   [[ "\$(realpath -m "\$MOUNT_TARGET")" != "\$(realpath -m '${BUCKET_MOUNT}')" ]]; then
  echo "[vanilla-eval] ${BUCKET_MOUNT} is not ${GCS_BUCKET} gcsfuse on \$HN" >&2
  exit 8
fi
MOUNT_REAL="\$(realpath -m '${BUCKET_MOUNT}')"
for input_path in '${MODEL_PATH}' '${CHECKPOINT_DIR}'; do
  input_real="\$(realpath -m "\$input_path")"
  if [[ ! -e "\$input_path" ]] || [[ "\$input_real" != "\$MOUNT_REAL/"* ]]; then
    echo "[vanilla-eval] ambiguous input outside declared mount: \$input_path" >&2
    exit 8
  fi
done
if [[ -n '${DATASET_FILES}' ]]; then
  dataset_prefix='${DATASET_FILES%%\**}'
  dataset_real="\$(realpath -m "\$dataset_prefix")"
  if [[ "\$dataset_real" != "\$MOUNT_REAL/"* ]]; then
    echo "[vanilla-eval] dataset files are outside declared mount" >&2
    exit 8
  fi
  if ! compgen -G '${DATASET_FILES}' >/dev/null; then
    echo "[vanilla-eval] dataset glob matched no files: ${DATASET_FILES}" >&2
    exit 8
  fi
fi
mkdir -p '${EVAL_GUARD_DIR}'
PROBE='${EVAL_GUARD_DIR}/.mount-probe-'"\$WID"
printf '%s\n' '${EVAL_ATTEMPT_ID}' >"\$PROBE"
[[ "\$(cat "\$PROBE")" == '${EVAL_ATTEMPT_ID}' ]]
rm -f "\$PROBE"
if [[ "\${QWEN3VL_EVAL_PREFLIGHT_ONLY:-0}" == '1' ]]; then
  echo "[vanilla-eval] storage preflight passed on \$HN"
  exit 0
fi
FAILURE_MARKER='${EVAL_GUARD_DIR}/FAILURE-'"\$WID"
report_wrapper_failure() {
  local status=\$?
  if [[ "\$status" -ne 0 && ! -f "\$FAILURE_MARKER" ]]; then
    printf 'worker=%s time=%s reason=wrapper exited status=%s\n' \
      "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" "\$status" \
      >"\$FAILURE_MARKER"
    printf 'worker=%s time=%s reason=peer failure\n' \
      "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      >'${SHARED_STOP_MARKER}'
  fi
}
trap report_wrapper_failure EXIT
exec 9>/tmp/qwen3vl_vanilla_eval.lock
if ! flock -n 9; then
  expected_lock='attempt=${EVAL_ATTEMPT_ID} run=${RUN_NAME} source=${SOURCE_REVISION}'
  existing_lock="\$(cat /tmp/qwen3vl_vanilla_eval.lock.meta 2>/dev/null || true)"
  existing_pid="\$(sed -n 's/.* pid=\\([0-9][0-9]*\\).*/\\1/p' \
    /tmp/qwen3vl_vanilla_eval.lock.meta 2>/dev/null)"
  if [[ "\$existing_lock" == "\$expected_lock pid=\$existing_pid" ]] && \
     [[ -n "\$existing_pid" ]] && kill -0 "\$existing_pid" 2>/dev/null; then
    echo "[vanilla-eval] exact duplicate invocation already running on \$HN"
    exit 0
  fi
  echo "[vanilla-eval] conflicting evaluator lock on \$HN: \$existing_lock" >&2
  exit 9
fi
printf 'attempt=%s run=%s source=%s pid=%s\n' \
  '${EVAL_ATTEMPT_ID}' '${RUN_NAME}' '${SOURCE_REVISION}' "\$\$" \
  >/tmp/qwen3vl_vanilla_eval.lock.meta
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
export JAX_COMPILATION_CACHE_DIR='${EVAL_JAX_CACHE_URI}'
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
  --candidate-seed-step '${CANDIDATE_SEED_STEP}' \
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
  --input-validation-leader-index '${EVAL_INPUT_VALIDATION_LEADER_INDEX}' \
  --total-shards '${TOTAL_SHARDS}' \
  --shard-stop '${SHARD_STOP}' \
  --num-candidates '${NUM_CANDIDATES}' \
  --candidate-batch-size '${CANDIDATE_BATCH_SIZE}' \
  --scalar-rollout-lanes '${SCALAR_ROLLOUT_LANES}' \
  --rollout-engine '${ROLLOUT_ENGINE}' \
  --source-revision '${SOURCE_REVISION}' \
  --tpu-region '${TPU_REGION}' \
  --input-bucket-uri '${GCS_BUCKET}' \
  --input-mount '${BUCKET_MOUNT}' \
  --jax-cache-uri '${EVAL_JAX_CACHE_URI}' \
  --max-new-tokens '${MAX_NEW_TOKENS}' \
  --prompt-length '${PROMPT_LENGTH}' \
  --cache-size '${CACHE_SIZE}' \
  --image-size '${IMAGE_SIZE}' \
  --image-long-edge '${IMAGE_LONG_EDGE}' \
  \$MERGE_ARG \
  >"\$LOG" 2>&1 &
EVAL_PID=\$!

# Failure propagation is mandatory even when resource watchdogs are disabled.
coordination_loop() {
  local heartbeat='${EVAL_GUARD_DIR}/HEARTBEAT-'\$WID
  local all_seen=0
  local startup_deadline=\$((\$(date +%s) + ${EVAL_STARTUP_TIMEOUT}))
  while kill -0 "\$EVAL_PID" >/dev/null 2>&1; do
    printf 'worker=%s time=%s\n' "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      >"\$heartbeat"
    if [[ -f '${SHARED_STOP_MARKER}' ]] || \
       compgen -G '${EVAL_GUARD_DIR}/FAILURE-*' >/dev/null; then
      kill -TERM "\$EVAL_PID" >/dev/null 2>&1 || true
      return
    fi
    heartbeat_count="\$(find '${EVAL_GUARD_DIR}' -maxdepth 1 \
      -name 'HEARTBEAT-*' -type f | wc -l)"
    if (( all_seen == 0 && heartbeat_count >= ${EVAL_COORDINATOR_WORKERS} )); then
      all_seen=1
    elif (( all_seen == 0 && \$(date +%s) >= startup_deadline )); then
      printf 'worker=%s time=%s reason=only %s/%s peer heartbeats arrived\n' \
        "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "\$heartbeat_count" '${EVAL_COORDINATOR_WORKERS}' >"\$FAILURE_MARKER"
      cp "\$FAILURE_MARKER" '${SHARED_STOP_MARKER}'
      kill -TERM "\$EVAL_PID" >/dev/null 2>&1 || true
      return
    fi
    if (( all_seen == 1 )); then
      now="\$(date +%s)"
      for peer in '${EVAL_GUARD_DIR}'/HEARTBEAT-*; do
        [[ -f "\$peer" ]] || continue
        peer_id="\${peer##*-}"
        [[ -f '${EVAL_GUARD_DIR}/DONE-'"\$peer_id" ]] && continue
        mtime="\$(stat -c %Y "\$peer")"
        if (( now - mtime > ${EVAL_HEARTBEAT_TIMEOUT} )); then
          printf 'worker=%s time=%s reason=stale peer heartbeat peer=%s age=%s\n' \
            "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
            "\$peer_id" "\$((now - mtime))" >"\$FAILURE_MARKER"
          cp "\$FAILURE_MARKER" '${SHARED_STOP_MARKER}'
          kill -TERM "\$EVAL_PID" >/dev/null 2>&1 || true
          return
        fi
      done
    fi
    sleep '${EVAL_COORDINATION_INTERVAL}'
  done
}
coordination_loop &
COORD_PID=\$!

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
wait "\$COORD_PID" >/dev/null 2>&1 || true
if [[ "\$EVAL_STATUS" -ne 0 ]]; then
  printf 'worker=%s time=%s reason=evaluator exited status=%s\n' \
    "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" "\$EVAL_STATUS" \
    >'${EVAL_GUARD_DIR}/FAILURE-'"\$WID"
  printf 'worker=%s time=%s reason=peer failure\n' \
    "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >'${SHARED_STOP_MARKER}'
else
  printf 'worker=%s time=%s status=complete\n' \
    "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >'${EVAL_GUARD_DIR}/DONE-'"\$WID"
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
rm -f /tmp/qwen3vl_vanilla_eval.lock.meta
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

tarball_sha256="$(sha256sum "$LOCAL_TARBALL" | awk '{print $1}')"
launcher_sha256="$(sha256sum "$LOCAL_REMOTE_SCRIPT" | awk '{print $1}')"
echo "[vanilla-eval] verifying source closure on every worker"
gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
  --worker="$EVAL_WORKER_TARGET" --batch-size="$NUM_WORKERS" \
  --command="printf '%s  %s\n%s  %s\n' '$tarball_sha256' '$REMOTE_TARBALL' '$launcher_sha256' '$REMOTE_SCRIPT' | sha256sum --check --strict"
echo "[vanilla-eval] verifying same-region gcsfuse inputs and guard writes"
gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
  --worker="$EVAL_WORKER_TARGET" --batch-size="$NUM_WORKERS" \
  --command="QWEN3VL_EVAL_PREFLIGHT_ONLY=1 bash '$REMOTE_SCRIPT'"

set +e
gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
  --worker="$EVAL_WORKER_TARGET" --batch-size="$NUM_WORKERS" \
  --command="bash '$REMOTE_SCRIPT'" 2>&1 | tee -a "$LAUNCHER_LOG"
status="${PIPESTATUS[0]}"
set -e

if [[ "$status" -ne 0 ]]; then
  # The shared marker normally coordinates this already. This final scoped
  # teardown catches SSH failures that prevent one worker from seeing it.
  gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
    --worker="$EVAL_WORKER_TARGET" --batch-size="$NUM_WORKERS" \
    --command="pkill -TERM -f '[e]val_chartqa_vanilla_passk.py' >/dev/null 2>&1 || true" \
    >/dev/null 2>&1 || true
  echo "[vanilla-eval] one or more workers failed (exit=$status)" >&2
  exit "$status"
fi

if [[ "$MERGE_ON_WORKER_ZERO" == "1" ]]; then
  for step in ${CHECKPOINT_STEPS//,/ }; do
    "$VENV_PYTHON" "$REPO_TOP/scripts/validate_passk_output.py" \
      --gcs-output "$GCS_OUTPUT" \
      --step "$step" \
      --task "$EVAL_TASK" \
      --source-revision "$SOURCE_REVISION"
  done
fi
echo "[vanilla-eval] complete: $GCS_OUTPUT"
