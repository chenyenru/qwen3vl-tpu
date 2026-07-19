#!/bin/bash
# Launch resumable pure-JAX vanilla ChartQA pass@k on all TPU workers.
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
MODEL_PATH="${MODEL_PATH:-$BUCKET_MOUNT/models/Qwen3-VL-8B-Instruct}"
TOTAL_SHARDS="${TOTAL_SHARDS:-256}"
SHARD_STOP="${SHARD_STOP:-$TOTAL_SHARDS}"
NUM_CANDIDATES="${NUM_CANDIDATES:-64}"
RUN_NAME="${RUN_NAME:-qwen3vl8b_grpo_vanilla_chartqa_pass64_$(date -u +%Y%m%dT%H%M%SZ)}"
GCS_OUTPUT="${GCS_OUTPUT:-gs://rebecca_central1/lmms_eval/$RUN_NAME}"
LOCAL_OUTPUT="${LOCAL_OUTPUT:-/home/rebecca/lmms_eval/$RUN_NAME}"
CHIPS_PER_PROCESS_BOUNDS="${CHIPS_PER_PROCESS_BOUNDS:-2,2,1}"
MERGE_ON_WORKER_ZERO="${MERGE_ON_WORKER_ZERO:-1}"
TPU_SSH_TARGET="${TPU_SSH_USER:-rebecca}@${TPU_NAME}"

mkdir -p "$LOCAL_OUTPUT"
LAUNCHER_LOG="$LOCAL_OUTPUT/launcher.log"
REMOTE_ROOT="/tmp/qwen3vl_vanilla_eval_${RUN_NAME//[^A-Za-z0-9_]/_}"
REMOTE_TARBALL="${REMOTE_ROOT}.tar.gz"
REMOTE_SCRIPT="${REMOTE_ROOT}_run.sh"
LOCAL_TARBALL="$(mktemp /tmp/qwen3vl_vanilla_eval.XXXXXX.tar.gz)"
LOCAL_REMOTE_SCRIPT="$(mktemp /tmp/qwen3vl_vanilla_eval_run.XXXXXX.sh)"
trap 'rm -f "$LOCAL_TARBALL" "$LOCAL_REMOTE_SCRIPT"' EXIT

echo "[vanilla-eval] TPU=$TPU_NAME workers=$NUM_WORKERS steps=$CHECKPOINT_STEPS"
echo "[vanilla-eval] checkpoints=$CHECKPOINT_DIR"
echo "[vanilla-eval] shards=$SHARD_STOP/$TOTAL_SHARDS candidates=$NUM_CANDIDATES"
echo "[vanilla-eval] GCS=$GCS_OUTPUT"

# Package only the source needed by the evaluator. This prevents stale worker
# homes from silently running a different sampler implementation.
tar czf "$LOCAL_TARBALL" -C "$REPO_DIR" \
  qwen3vl \
  scripts/eval_chartqa_vanilla_passk.py \
  vendor/tunix/tunix

cat >"$LOCAL_REMOTE_SCRIPT" <<EOF
#!/bin/bash
set -euo pipefail
HN="\$(hostname)"
WID="\$(echo \"\$HN\" | grep -oE 'w-[0-9]+$' | grep -oE '[0-9]+$')"
if [[ -z "\$WID" ]]; then
  echo "[vanilla-eval] cannot parse worker id from \$HN" >&2
  exit 3
fi
exec 9>/tmp/qwen3vl_vanilla_eval.lock
if ! flock -n 9; then
  echo "[vanilla-eval] duplicate invocation on \$HN; existing evaluator wins"
  exit 0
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
export JAX_COMPILATION_CACHE_DIR='gs://rebecca_central1/jax_caches/qwen3vl_vanilla_chartqa_eval'
MERGE_ARG=''
if [[ '${MERGE_ON_WORKER_ZERO}' == '1' && "\$WID" == '0' ]]; then
  MERGE_ARG='--merge-on-worker-zero'
fi
LOG='/home/rebecca/lmms_eval/${RUN_NAME}/worker-'"\$WID"'/run.log'
echo "[vanilla-eval] host=\$HN worker=\$WID log=\$LOG"
'${VENV_PYTHON}' -u '${REMOTE_ROOT}/scripts/eval_chartqa_vanilla_passk.py' \
  --checkpoint-dir '${CHECKPOINT_DIR}' \
  --checkpoint-steps '${CHECKPOINT_STEPS}' \
  --model-dir '${MODEL_PATH}' \
  --model-size 8b \
  --dataset 'HuggingFaceM4/ChartQA' \
  --dataset-split test \
  --gcs-output '${GCS_OUTPUT}' \
  --local-output '/home/rebecca/lmms_eval/${RUN_NAME}/worker-'"\$WID" \
  --worker-index "\$WID" \
  --worker-count '${NUM_WORKERS}' \
  --total-shards '${TOTAL_SHARDS}' \
  --shard-stop '${SHARD_STOP}' \
  --num-candidates '${NUM_CANDIDATES}' \
  \$MERGE_ARG \
  >"\$LOG" 2>&1
EOF
chmod +x "$LOCAL_REMOTE_SCRIPT"

echo "[vanilla-eval] syncing code and launcher to all workers"
gcloud alpha compute tpus tpu-vm scp "$LOCAL_TARBALL" \
  "$TPU_SSH_TARGET:$REMOTE_TARBALL" --worker=all --zone="$ZONE"
gcloud alpha compute tpus tpu-vm scp "$LOCAL_REMOTE_SCRIPT" \
  "$TPU_SSH_TARGET:$REMOTE_SCRIPT" --worker=all --zone="$ZONE"

set +e
set +o pipefail
gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
  --worker=all --batch-size="$NUM_WORKERS" \
  --command="bash '$REMOTE_SCRIPT'" 2>&1 | tee -a "$LAUNCHER_LOG"
status=$?
set -e
set -o pipefail

if [[ "$status" -ne 0 ]]; then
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
