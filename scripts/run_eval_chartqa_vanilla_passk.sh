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

REPO_DIR="${REPO_DIR:-$REPO_TOP}"
EVALUATE_BASE_MODEL="${EVALUATE_BASE_MODEL:-0}"
MODEL_PATH="${MODEL_PATH:-$BUCKET_MOUNT/models/Qwen3-VL-8B-Instruct}"
if [[ "$EVALUATE_BASE_MODEL" == '1' ]]; then
  CHECKPOINT_DIR="${CHECKPOINT_DIR:-$MODEL_PATH}"
  CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-0}"
elif [[ "$EVALUATE_BASE_MODEL" == '0' ]]; then
  CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
  CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-}"
  if [[ -z "$CHECKPOINT_DIR" || -z "$CHECKPOINT_STEPS" ]]; then
    echo '[vanilla-eval] trained evaluation requires explicit CHECKPOINT_DIR and CHECKPOINT_STEPS' >&2
    exit 2
  fi
else
  echo '[vanilla-eval] EVALUATE_BASE_MODEL must be 0 or 1' >&2
  exit 2
fi
if [[ "$EVALUATE_BASE_MODEL" == '1' && "$CHECKPOINT_STEPS" != '0' ]]; then
  echo '[vanilla-eval] base-model evaluation requires CHECKPOINT_STEPS=0' >&2
  exit 2
fi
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
elif [[ "$EVAL_TASK" == 'chartqa_reasoning' ]]; then
  DATASET_ID="${DATASET_ID:-lmms-lab/ChartQA}"
  DATASET_CONFIG="${DATASET_CONFIG:-}"
  DATASET_SPLIT="${DATASET_SPLIT:-test}"
  DATASET_FILES="${DATASET_FILES:-$BUCKET_MOUNT/hf_datasets_cache/ChartQA/data/test-*.parquet}"
  IMAGE_SIZE="${IMAGE_SIZE:-0}"
  IMAGE_LONG_EDGE="${IMAGE_LONG_EDGE:-0}"
  PROMPT_LENGTH="${PROMPT_LENGTH:-17408}"
  CACHE_SIZE="${CACHE_SIZE:-33792}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}"
elif [[ "$EVAL_TASK" == 'chartqa_pro_reasoning' ]]; then
  DATASET_ID="${DATASET_ID:-ahmed-masry/ChartQAPro}"
  DATASET_CONFIG="${DATASET_CONFIG:-}"
  DATASET_SPLIT="${DATASET_SPLIT:-test}"
  DATASET_FILES="${DATASET_FILES:-$BUCKET_MOUNT/hf_datasets_cache/ChartQAPro/data/test-*.parquet}"
  IMAGE_SIZE="${IMAGE_SIZE:-0}"
  IMAGE_LONG_EDGE="${IMAGE_LONG_EDGE:-0}"
  PROMPT_LENGTH="${PROMPT_LENGTH:-17408}"
  CACHE_SIZE="${CACHE_SIZE:-33792}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}"
elif [[ "$EVAL_TASK" == 'mathvision_test_reasoning' ]]; then
  DATASET_ID="${DATASET_ID:-MathLLMs/MathVision}"
  DATASET_CONFIG="${DATASET_CONFIG:-}"
  DATASET_SPLIT="${DATASET_SPLIT:-test}"
  DATASET_FILES="${DATASET_FILES:-$BUCKET_MOUNT/hf_datasets_cache/MathVision/data/test-*.parquet}"
  IMAGE_SIZE="${IMAGE_SIZE:-0}"
  IMAGE_LONG_EDGE="${IMAGE_LONG_EDGE:-0}"
  PROCESSOR_MAX_PIXELS="${PROCESSOR_MAX_PIXELS:-22000000}"
  PROMPT_LENGTH="${PROMPT_LENGTH:-22528}"
  CACHE_SIZE="${CACHE_SIZE:-38912}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}"
elif [[ "$EVAL_TASK" == 'visual_probe_hard_reasoning' ]]; then
  DATASET_ID="${DATASET_ID:-Mini-o3/VisualProbe_Hard}"
  DATASET_CONFIG="${DATASET_CONFIG:-}"
  DATASET_SPLIT="${DATASET_SPLIT:-test}"
  DATASET_FILES="${DATASET_FILES:-$BUCKET_MOUNT/lmms_eval_inputs/VisualProbe_Hard/test-*.parquet}"
  IMAGE_SIZE="${IMAGE_SIZE:-0}"
  IMAGE_LONG_EDGE="${IMAGE_LONG_EDGE:-0}"
  # The largest VisualProbe Hard parquet image is 9,102 x 6,028. The Qwen3-VL
  # processor rounds that native input to a 9,088 x 6,016 patch grid (53,392
  # visual tokens), so retain the full image and leave room for prompt text.
  PROCESSOR_MAX_PIXELS="${PROCESSOR_MAX_PIXELS:-56000000}"
  PROMPT_LENGTH="${PROMPT_LENGTH:-55296}"
  CACHE_SIZE="${CACHE_SIZE:-71680}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}"
elif [[ "$EVAL_TASK" == 'chartqa' ]]; then
  DATASET_ID="${DATASET_ID:-HuggingFaceM4/ChartQA}"
  DATASET_CONFIG="${DATASET_CONFIG:-}"
  DATASET_SPLIT="${DATASET_SPLIT:-test}"
  DATASET_FILES="${DATASET_FILES:-$BUCKET_MOUNT/hf_cache/hub/datasets--HuggingFaceM4--ChartQA/snapshots/*/data/test-*.parquet}"
  IMAGE_SIZE="${IMAGE_SIZE:-512}"
  IMAGE_LONG_EDGE="${IMAGE_LONG_EDGE:-0}"
  PROMPT_LENGTH="${PROMPT_LENGTH:-768}"
  CACHE_SIZE="${CACHE_SIZE:-1536}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
else
  echo "[vanilla-eval] unsupported EVAL_TASK=$EVAL_TASK" >&2
  exit 2
fi
TOTAL_SHARDS="${TOTAL_SHARDS:-256}"
SHARD_STOP="${SHARD_STOP:-$TOTAL_SHARDS}"
NUM_CANDIDATES="${NUM_CANDIDATES:-64}"
CANDIDATE_BATCH_SIZE="${CANDIDATE_BATCH_SIZE:-1}"
SCALAR_ROLLOUT_LANES="${SCALAR_ROLLOUT_LANES:-4}"
if [[ "$EVAL_TASK" == *_reasoning ]]; then
  TEMPERATURE="${TEMPERATURE:-0.6}"
  DECODER_ATTENTION_BACKEND="${DECODER_ATTENTION_BACKEND:-splash}"
else
  TEMPERATURE="${TEMPERATURE:-1.0}"
  DECODER_ATTENTION_BACKEND="${DECODER_ATTENTION_BACKEND:-xla}"
fi
TOP_P="${TOP_P:-0.95}"
PROCESSOR_MAX_PIXELS="${PROCESSOR_MAX_PIXELS:-0}"
CANDIDATE_SEED_STEP="${CANDIDATE_SEED_STEP:-0}"
ROLLOUT_ENGINE="${ROLLOUT_ENGINE:-vanilla}"
RUN_NAME="${RUN_NAME:-qwen3vl8b_grpo_${EVAL_TASK}_pass64_$(date -u +%Y%m%dT%H%M%SZ)}"
GCS_OUTPUT="${GCS_OUTPUT:-${GCS_BUCKET%/}/lmms_eval/$RUN_NAME}"
LOCAL_OUTPUT="${LOCAL_OUTPUT:-/home/rebecca/lmms_eval/$RUN_NAME}"
CHIPS_PER_PROCESS_BOUNDS="${CHIPS_PER_PROCESS_BOUNDS:-2,2,1}"
MERGE_ON_WORKER_ZERO="${MERGE_ON_WORKER_ZERO:-1}"
EVAL_MONITOR_ENABLED="${EVAL_MONITOR_ENABLED:-0}"
EVAL_MONITOR_INTERVAL="${EVAL_MONITOR_INTERVAL:-12}"
EVAL_COORDINATION_INTERVAL="${EVAL_COORDINATION_INTERVAL:-10}"
EVAL_HEARTBEAT_TIMEOUT="${EVAL_HEARTBEAT_TIMEOUT:-120}"
EVAL_STARTUP_TIMEOUT="${EVAL_STARTUP_TIMEOUT:-300}"
EVAL_HBM_KILL_PCT="${EVAL_HBM_KILL_PCT:-96}"
EVAL_RAM_KILL_PCT="${EVAL_RAM_KILL_PCT:-93}"
EVAL_CPU_KILL_PCT="${EVAL_CPU_KILL_PCT:-95}"
EVAL_STALL_SECS="${EVAL_STALL_SECS:-1800}"
EVAL_LAUNCH_VALIDATE_ONLY="${EVAL_LAUNCH_VALIDATE_ONLY:-0}"
EVAL_WORKER_TARGET="${EVAL_WORKER_TARGET:-all}"
if [[ "$EVAL_WORKER_TARGET" == 'all' ]]; then
  default_eval_worker_count="$NUM_WORKERS"
  default_eval_worker_offset=0
elif [[ "$EVAL_WORKER_TARGET" =~ ^[0-9]+$ ]] && \
     (( EVAL_WORKER_TARGET < NUM_WORKERS )); then
  default_eval_worker_count=1
  default_eval_worker_offset=$((-EVAL_WORKER_TARGET))
else
  echo '[vanilla-eval] EVAL_WORKER_TARGET must be all or one valid worker index' >&2
  exit 2
fi
EVAL_WORKER_COUNT="${EVAL_WORKER_COUNT:-$default_eval_worker_count}"
EVAL_WORKER_INDEX_OFFSET="${EVAL_WORKER_INDEX_OFFSET:-$default_eval_worker_offset}"
EVAL_COORDINATOR_WORKERS="${EVAL_COORDINATOR_WORKERS:-$EVAL_WORKER_COUNT}"
if [[ ! "$EVAL_WORKER_COUNT" =~ ^[1-9][0-9]*$ ]] || \
   [[ ! "$EVAL_COORDINATOR_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
  echo '[vanilla-eval] evaluation worker counts must be positive' >&2
  exit 2
fi
if [[ "$EVAL_WORKER_COUNT" -ne "$default_eval_worker_count" ]] || \
   [[ "$EVAL_COORDINATOR_WORKERS" -ne "$EVAL_WORKER_COUNT" ]]; then
  echo '[vanilla-eval] worker target/count/coordinator settings are incoherent' >&2
  exit 2
fi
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
EVAL_FINAL_VALIDATION_WORKER="${EVAL_FINAL_VALIDATION_WORKER:-$((EVAL_INPUT_VALIDATION_LEADER_INDEX - EVAL_WORKER_INDEX_OFFSET))}"
if [[ ! "$EVAL_FINAL_VALIDATION_WORKER" =~ ^[0-9]+$ ]] || \
   (( EVAL_FINAL_VALIDATION_WORKER >= NUM_WORKERS )); then
  echo '[vanilla-eval] EVAL_FINAL_VALIDATION_WORKER must select a TPU worker' >&2
  exit 2
fi
if [[ "$EVAL_WORKER_TARGET" != 'all' ]]; then
  if (( EVAL_FINAL_VALIDATION_WORKER != EVAL_WORKER_TARGET )); then
    echo '[vanilla-eval] final validation worker is outside EVAL_WORKER_TARGET' >&2
    exit 2
  fi
fi
HF_HOME="${HF_HOME:-$BUCKET_MOUNT/hf_cache}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$REMOTE_HOME/hf_datasets_cache}"
TPU_SSH_TARGET="${TPU_SSH_USER:-rebecca}@${TPU_NAME}"
EVAL_ATTEMPT_ID="${EVAL_ATTEMPT_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
EVAL_JAX_CACHE_URI="${EVAL_JAX_CACHE_URI:-${GCS_BUCKET%/}/jax_caches/qwen3vl_${EVAL_TASK}_eval}"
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
echo "[vanilla-eval] engine=$ROLLOUT_ENGINE attention=$DECODER_ATTENTION_BACKEND shards=$SHARD_STOP/$TOTAL_SHARDS candidates=$NUM_CANDIDATES candidate_batch_size=$CANDIDATE_BATCH_SIZE scalar_rollout_lanes=$SCALAR_ROLLOUT_LANES image_long_edge=$IMAGE_LONG_EDGE prompt=$PROMPT_LENGTH response=$MAX_NEW_TOKENS cache=$CACHE_SIZE"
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
  vendor/tpu-vero-eval/lmms_eval/tasks/chartqa_pro/chartqa_pro_prompts_alt \
  vendor/tpu-vero-eval/lmms_eval/tasks/mathvision \
  vendor/tpu-vero-eval/lmms_eval/tasks/_task_utils/answer_extraction.py \
  vendor/tpu-vero-eval/lmms_eval/tasks/_task_utils/response_truncation.py \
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
# Region validation is read-only and deliberately precedes the first
# gcsfuse write (guard creation/probe).
declare -A SEEN_REGION_BUCKETS=()
for uri in '${GCS_BUCKET}' '${GCS_OUTPUT}' '${EVAL_JAX_CACHE_URI}'; do
  if [[ "\$uri" != gs://* ]]; then
    echo "[vanilla-eval] expected gs:// URI for region validation: \$uri" >&2
    exit 8
  fi
  bucket_name="\${uri#gs://}"
  bucket="gs://\${bucket_name%%/*}"
  [[ -n "\${SEEN_REGION_BUCKETS[\$bucket]:-}" ]] && continue
  SEEN_REGION_BUCKETS["\$bucket"]=1
  if ! location="\$(gcloud storage buckets describe "\$bucket" \
      --format='value(location)')"; then
    echo "[vanilla-eval] cannot determine location of \$bucket" >&2
    exit 8
  fi
  if [[ "\${location,,}" != '${TPU_REGION,,}' ]]; then
    echo "[vanilla-eval] \$bucket is in \$location, expected ${TPU_REGION}" >&2
    exit 8
  fi
done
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
GUARD_REAL="\$(realpath -m '${EVAL_GUARD_DIR}')"
if [[ "\$GUARD_REAL" != "\$MOUNT_REAL/"* ]]; then
  echo "[vanilla-eval] guard directory must be under ${BUCKET_MOUNT}: \$GUARD_REAL" >&2
  exit 8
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
    echo "[vanilla-eval] exact duplicate waiting for owner on \$HN"
    flock 9
    if [[ -f '${EVAL_GUARD_DIR}/DONE-'"\$WID" ]] && \
       [[ ! -f "\$FAILURE_MARKER" ]] && \
       [[ ! -f '${SHARED_STOP_MARKER}' ]]; then
      echo "[vanilla-eval] exact duplicate owner completed on \$HN"
      exit 0
    fi
    echo "[vanilla-eval] exact duplicate owner did not complete on \$HN" >&2
    exit 10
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
  --processor-max-pixels '${PROCESSOR_MAX_PIXELS}' \
  --temperature '${TEMPERATURE}' \
  --top-p '${TOP_P}' \
  --decoder-attention-backend '${DECODER_ATTENTION_BACKEND}' \
  \$MERGE_ARG \
  >"\$LOG" 2>&1 &
EVAL_PID=\$!
printf 'attempt=%s run=%s source=%s pid=%s command=%s\n' \
  '${EVAL_ATTEMPT_ID}' '${RUN_NAME}' '${SOURCE_REVISION}' "\$EVAL_PID" \
  '${REMOTE_ROOT}/scripts/eval_chartqa_vanilla_passk.py' \
  >'${EVAL_GUARD_DIR}/PID-'"\$WID"

# Failure propagation is mandatory even when resource watchdogs are disabled.
evaluator_pid_matches() {
  local pid_file='${EVAL_GUARD_DIR}/PID-'"\$WID"
  local command='${REMOTE_ROOT}/scripts/eval_chartqa_vanilla_passk.py'
  local expected
  expected="attempt=${EVAL_ATTEMPT_ID} run=${RUN_NAME} source=${SOURCE_REVISION} pid=\$EVAL_PID command=\$command"
  [[ "\$(cat "\$pid_file" 2>/dev/null || true)" == "\$expected" ]] && \
    [[ -r "/proc/\$EVAL_PID/cmdline" ]] && \
    tr '\0' '\n' <"/proc/\$EVAL_PID/cmdline" | grep -Fxq "\$command"
}
terminate_evaluator() {
  evaluator_pid_matches || return 0
  kill -TERM "\$EVAL_PID" >/dev/null 2>&1 || true
  for _ in {1..10}; do
    kill -0 "\$EVAL_PID" >/dev/null 2>&1 || return 0
    sleep 1
  done
  if evaluator_pid_matches; then
    kill -KILL "\$EVAL_PID" >/dev/null 2>&1 || true
  fi
}
coordination_loop() {
  local heartbeat='${EVAL_GUARD_DIR}/HEARTBEAT-'\$WID
  local all_seen=0
  local startup_deadline=\$((\$(date +%s) + ${EVAL_STARTUP_TIMEOUT}))
  while kill -0 "\$EVAL_PID" >/dev/null 2>&1; do
    printf 'worker=%s time=%s\n' "\$WID" "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      >"\$heartbeat"
    if [[ -f '${SHARED_STOP_MARKER}' ]] || \
       compgen -G '${EVAL_GUARD_DIR}/FAILURE-*' >/dev/null; then
      terminate_evaluator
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
      terminate_evaluator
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
          terminate_evaluator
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
if [[ "$EVAL_WORKER_TARGET" == 'all' ]]; then
  parser_test_worker=7
else
  parser_test_worker="$EVAL_WORKER_TARGET"
fi
expected_logical_worker="$((parser_test_worker + EVAL_WORKER_INDEX_OFFSET))"
expected_parser_output="[vanilla-eval] worker-id validation host=t1v-n-test-w-$parser_test_worker worker=$parser_test_worker logical_worker=$expected_logical_worker"
parser_output="$({
  QWEN3VL_EVAL_TEST_HOSTNAME="t1v-n-test-w-$parser_test_worker" \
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
  # teardown catches SSH failures without touching another run under the
  # worker-global lock.
  gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
    --worker="$EVAL_WORKER_TARGET" --batch-size="$NUM_WORKERS" \
    --command="bash -lc 'wid=\${HOSTNAME##*-w-}; file=\"${EVAL_GUARD_DIR}/PID-\$wid\"; line=\$(cat \"\$file\" 2>/dev/null || true); pid=\$(sed -n \"s/.* pid=\\([0-9][0-9]*\\) command=.*/\\1/p\" \"\$file\" 2>/dev/null); command=\"${REMOTE_ROOT}/scripts/eval_chartqa_vanilla_passk.py\"; expected=\"attempt=${EVAL_ATTEMPT_ID} run=${RUN_NAME} source=${SOURCE_REVISION} pid=\$pid command=\$command\"; matches() { [[ -n \"\$pid\" && \"\$line\" == \"\$expected\" && -r \"/proc/\$pid/cmdline\" ]] && tr \"\\0\" \"\\n\" <\"/proc/\$pid/cmdline\" | grep -Fxq \"\$command\"; }; if matches; then kill -TERM \"\$pid\"; for _ in {1..10}; do kill -0 \"\$pid\" 2>/dev/null || exit 0; sleep 1; done; matches && kill -KILL \"\$pid\"; fi'" \
    >/dev/null 2>&1 || true
  echo "[vanilla-eval] one or more workers failed (exit=$status)" >&2
  exit "$status"
fi

for step in ${CHECKPOINT_STEPS//,/ }; do
  printf -v step_padded '%04d' "$step"
  expected_shards_arg=''
  if [[ "$MERGE_ON_WORKER_ZERO" != "1" ]]; then
    expected_shards_arg="--expected-shards '$SHARD_STOP'"
  fi
  validation_root="/home/rebecca/lmms_eval/$RUN_NAME/worker-$EVAL_FINAL_VALIDATION_WORKER"
  gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
    --worker="$EVAL_FINAL_VALIDATION_WORKER" \
    --command="'$VENV_PYTHON' '$REMOTE_ROOT/scripts/validate_passk_output.py' \
      --gcs-output '$GCS_OUTPUT' \
      --step '$step' \
      --task '$EVAL_TASK' \
      --source-revision '$SOURCE_REVISION' \
      --expected-run-manifest '$validation_root/eval_manifest.json' \
      --expected-step-manifest '$validation_root/step_$step_padded/eval_manifest.json' \
      --dataset '$DATASET_ID' \
      --dataset-config '$DATASET_CONFIG' \
      --dataset-split '$DATASET_SPLIT' \
      --dataset-files '$DATASET_FILES' \
      --model-dir '$MODEL_PATH' \
      --checkpoint-dir '$CHECKPOINT_DIR' \
      --candidate-seed-step '$CANDIDATE_SEED_STEP' \
      --num-candidates '$NUM_CANDIDATES' \
      --candidate-batch-size '$CANDIDATE_BATCH_SIZE' \
      --scalar-rollout-lanes '$SCALAR_ROLLOUT_LANES' \
      --max-new-tokens '$MAX_NEW_TOKENS' \
      --prompt-length '$PROMPT_LENGTH' \
      --cache-size '$CACHE_SIZE' \
      --image-size '$IMAGE_SIZE' \
      --image-long-edge '$IMAGE_LONG_EDGE' \
      --processor-max-pixels '$PROCESSOR_MAX_PIXELS' \
      --decoder-attention-backend '$DECODER_ATTENTION_BACKEND' \
      --total-shards '$TOTAL_SHARDS' \
      --shard-stop '$SHARD_STOP' \
      --worker-count '$EVAL_WORKER_COUNT' \
      --tpu-region '$TPU_REGION' \
      $expected_shards_arg"
done
echo "[vanilla-eval] complete: $GCS_OUTPUT"
