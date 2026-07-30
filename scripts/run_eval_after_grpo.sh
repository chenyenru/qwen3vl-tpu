#!/bin/bash
# Wait for a multi-host GRPO run to finish successfully, then reuse the same
# TPU pod for a retry-safe vanilla ChartQA pass@k evaluation of its final
# checkpoint. This is intended to be launched detached from worker 0 while
# training is still active.
set -euo pipefail

REPO_TOP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -r "$REPO_TOP/config.sh" ]]; then
  source "$REPO_TOP/config.sh"
else
  source "$REPO_TOP/config.example.sh"
fi

TRAIN_RUN_NAME="${TRAIN_RUN_NAME:?set TRAIN_RUN_NAME}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?set CHECKPOINT_DIR}"
FINAL_CHECKPOINT_STEP="${FINAL_CHECKPOINT_STEP:?set FINAL_CHECKPOINT_STEP}"
MODEL_PATH="${MODEL_PATH:-$BUCKET_MOUNT/models/Qwen3-VL-8B-Instruct}"
TRAIN_LOG="${TRAIN_LOG:-/tmp/qwen3vl_grpo_run_rebecca.log}"
POLL_SECONDS="${POLL_SECONDS:-60}"
TOTAL_SHARDS="${TOTAL_SHARDS:-256}"
NUM_CANDIDATES="${NUM_CANDIDATES:-64}"
SMOKE_SHARDS="${SMOKE_SHARDS:-8}"
SMOKE_CANDIDATES="${SMOKE_CANDIDATES:-2}"
EVAL_RUN_NAME="${EVAL_RUN_NAME:-${TRAIN_RUN_NAME}_final_u${FINAL_CHECKPOINT_STEP}_chartqa_pass${NUM_CANDIDATES}}"
GCS_OUTPUT="${GCS_OUTPUT:-gs://rebecca_central1/lmms_eval/$EVAL_RUN_NAME}"
LOCAL_OUTPUT="${LOCAL_OUTPUT:-/home/rebecca/lmms_eval/$EVAL_RUN_NAME}"
HF_HOME="${HF_HOME:-$BUCKET_MOUNT/hf_cache}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$REMOTE_HOME/hf_datasets_cache}"
TPU_SSH_TARGET="${TPU_SSH_USER:-rebecca}@${TPU_NAME}"
SOURCE_REVISION="${SOURCE_REVISION:-$(git -C "$REPO_TOP" rev-parse HEAD)}"

FINAL_CHECKPOINT_DIR="$CHECKPOINT_DIR/$FINAL_CHECKPOINT_STEP"
FINAL_CHECKPOINT_MARKER="$FINAL_CHECKPOINT_DIR/_CHECKPOINT_METADATA"
SMOKE_RUN_NAME="${EVAL_RUN_NAME}_smoke"
SMOKE_GCS_OUTPUT="${GCS_OUTPUT}_smoke"

mkdir -p "$LOCAL_OUTPUT"
WATCH_LOG="$LOCAL_OUTPUT/post_training_watcher.log"
LOCK_FILE="/tmp/qwen3vl_post_training_eval_${TRAIN_RUN_NAME//[^A-Za-z0-9_]/_}.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[post-eval] another watcher already owns $LOCK_FILE"
  exit 0
fi
exec > >(tee -a "$WATCH_LOG") 2>&1

echo "[post-eval] watcher started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[post-eval] training=$TRAIN_RUN_NAME"
echo "[post-eval] TPU=$TPU_NAME zone=$ZONE workers=$NUM_WORKERS"
echo "[post-eval] final checkpoint=$FINAL_CHECKPOINT_DIR"
echo "[post-eval] output=$GCS_OUTPUT"

set +e
"$VENV_PYTHON" "$REPO_TOP/scripts/validate_passk_output.py" \
  --gcs-output "$GCS_OUTPUT" \
  --step "$FINAL_CHECKPOINT_STEP" \
  --task chartqa \
  --source-revision "$SOURCE_REVISION"
existing_status=$?
set -e
if [[ "$existing_status" -eq 0 ]]; then
  echo "[post-eval] final evaluation already complete: $GCS_OUTPUT"
  exit 0
fi
if [[ "$existing_status" -ne 3 ]]; then
  echo '[post-eval] existing evaluation output is invalid' >&2
  exit "$existing_status"
fi

# Query every worker in one fan-out. Exact one-word status lines make the
# aggregate output countable even though gcloud interleaves worker output.
remote_complete="GRPO smoke complete. Checkpoints in $CHECKPOINT_DIR"
remote_status_cmd="if pgrep -af '^/home/rebecca/\\.venvs/qwen3vl-grpo-vllm/bin/python -m qwen3vl[.]grpo$' >/dev/null; then echo TRAINING; elif grep -Fq '$remote_complete' '$TRAIN_LOG'; then echo COMPLETE; else echo FAILED; fi"

while true; do
  set +e
  status_output="$(
    gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" \
      --zone="$ZONE" --worker=all --batch-size="$NUM_WORKERS" \
      --command="$remote_status_cmd" 2>&1
  )"
  query_status=$?
  set -e

  training_count="$(grep -c '^TRAINING$' <<<"$status_output" || true)"
  complete_count="$(grep -c '^COMPLETE$' <<<"$status_output" || true)"
  failed_count="$(grep -c '^FAILED$' <<<"$status_output" || true)"
  reported_count=$((training_count + complete_count + failed_count))

  if [[ "$query_status" -ne 0 || "$reported_count" -ne "$NUM_WORKERS" ]]; then
    echo "[post-eval] worker status query incomplete status=$query_status reported=$reported_count/$NUM_WORKERS; retrying in ${POLL_SECONDS}s"
    sleep "$POLL_SECONDS"
    continue
  fi

  echo "[post-eval] status training=$training_count complete=$complete_count failed=$failed_count at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ "$training_count" -gt 0 ]]; then
    sleep "$POLL_SECONDS"
    continue
  fi

  if [[ "$failed_count" -ne 0 || "$complete_count" -ne "$NUM_WORKERS" ]]; then
    echo "[post-eval] refusing evaluation: training did not complete successfully on every worker" >&2
    exit 5
  fi
  if [[ ! -f "$FINAL_CHECKPOINT_MARKER" ]]; then
    echo "[post-eval] refusing evaluation: finalized checkpoint marker is missing: $FINAL_CHECKPOINT_MARKER" >&2
    exit 6
  fi
  break
done

echo "[post-eval] training complete and checkpoint finalized; starting evaluation"

# The evaluator itself performs exact retry validation, so rerunning a
# completed smoke is cheap and avoids unsafe marker counting.
echo "[post-eval] running all-worker smoke: shards=$SMOKE_SHARDS candidates=$SMOKE_CANDIDATES"
env \
  TPU_NAME="$TPU_NAME" \
  ZONE="$ZONE" \
  TPU_SSH_USER="${TPU_SSH_USER:-rebecca}" \
  NUM_WORKERS="$NUM_WORKERS" \
  VENV_PYTHON="$VENV_PYTHON" \
  HF_HOME="$HF_HOME" \
  HF_HUB_CACHE="$HF_HUB_CACHE" \
  HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
  CHECKPOINT_DIR="$CHECKPOINT_DIR" \
  CHECKPOINT_STEPS="$FINAL_CHECKPOINT_STEP" \
  MODEL_PATH="$MODEL_PATH" \
  TOTAL_SHARDS="$TOTAL_SHARDS" \
  SHARD_STOP="$SMOKE_SHARDS" \
  NUM_CANDIDATES="$SMOKE_CANDIDATES" \
  ROLLOUT_ENGINE=vanilla \
  CANDIDATE_SEED_STEP=0 \
  MERGE_ON_WORKER_ZERO=0 \
  RUN_NAME="$SMOKE_RUN_NAME" \
  GCS_OUTPUT="$SMOKE_GCS_OUTPUT" \
  LOCAL_OUTPUT="${LOCAL_OUTPUT}_smoke" \
  bash "$REPO_TOP/scripts/run_eval_chartqa_vanilla_passk.sh"

"$VENV_PYTHON" "$REPO_TOP/scripts/validate_passk_output.py" \
  --gcs-output "$SMOKE_GCS_OUTPUT" \
  --step "$FINAL_CHECKPOINT_STEP" \
  --task chartqa \
  --source-revision "$SOURCE_REVISION" \
  --expected-shards "$SMOKE_SHARDS"
echo "[post-eval] smoke passed: $SMOKE_SHARDS/$SMOKE_SHARDS shards"

echo "[post-eval] running full ChartQA pass@${NUM_CANDIDATES}: shards=$TOTAL_SHARDS"
env \
  TPU_NAME="$TPU_NAME" \
  ZONE="$ZONE" \
  TPU_SSH_USER="${TPU_SSH_USER:-rebecca}" \
  NUM_WORKERS="$NUM_WORKERS" \
  VENV_PYTHON="$VENV_PYTHON" \
  HF_HOME="$HF_HOME" \
  HF_HUB_CACHE="$HF_HUB_CACHE" \
  HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
  CHECKPOINT_DIR="$CHECKPOINT_DIR" \
  CHECKPOINT_STEPS="$FINAL_CHECKPOINT_STEP" \
  MODEL_PATH="$MODEL_PATH" \
  TOTAL_SHARDS="$TOTAL_SHARDS" \
  SHARD_STOP="$TOTAL_SHARDS" \
  NUM_CANDIDATES="$NUM_CANDIDATES" \
  ROLLOUT_ENGINE=vanilla \
  CANDIDATE_SEED_STEP=0 \
  MERGE_ON_WORKER_ZERO=1 \
  RUN_NAME="$EVAL_RUN_NAME" \
  GCS_OUTPUT="$GCS_OUTPUT" \
  LOCAL_OUTPUT="$LOCAL_OUTPUT" \
  bash "$REPO_TOP/scripts/run_eval_chartqa_vanilla_passk.sh"

"$VENV_PYTHON" "$REPO_TOP/scripts/validate_passk_output.py" \
  --gcs-output "$GCS_OUTPUT" \
  --step "$FINAL_CHECKPOINT_STEP" \
  --task chartqa \
  --source-revision "$SOURCE_REVISION"
echo "[post-eval] complete at $(date -u +%Y-%m-%dT%H:%M:%SZ): $GCS_OUTPUT"
