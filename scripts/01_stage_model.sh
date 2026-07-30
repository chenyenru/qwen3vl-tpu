#!/bin/bash
# ============================================================================
# 01_stage_model.sh — copy the model from your GCS bucket onto the LOCAL disk
# of every TPU worker. Training and evaluation read the weights from local disk
# (fast, and avoids gcsfuse latency during sharded load), so each of the
# NUM_WORKERS hosts needs its own copy.
#
#   bash scripts/01_stage_model.sh
#
# Run from the controller. Fans out to all workers with `--worker=all`.
# Idempotent: re-running is cheap if the dir already exists (skips by default;
# set FORCE=1 to re-copy).
# ============================================================================
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

SRC="$GCS_BUCKET/models/$MODEL_NAME"
DST="$LOCAL_MODEL_ROOT/$MODEL_NAME"
FORCE="${FORCE:-0}"

echo "[stage] $SRC  ->  (every worker) $DST"

REMOTE_CMD="set -e; \
  if [ \"${FORCE}\" != \"1\" ] && [ -f '${DST}/config.json' ]; then \
    echo \"[\$(hostname)] already staged: ${DST}\"; \
  else \
    mkdir -p '${LOCAL_MODEL_ROOT}'; \
    rm -rf '${DST}'; \
    gcloud storage cp -r '${SRC}' '${LOCAL_MODEL_ROOT}/'; \
    echo \"[\$(hostname)] staged \$(ls '${DST}' | wc -l) files to ${DST}\"; \
  fi"

REMOTE_SHELL_CMD=$(printf 'bash -lc %q' "$REMOTE_CMD")
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
  --worker=all --batch-size="$NUM_WORKERS" \
  --command="$REMOTE_SHELL_CMD"

echo "[done] model staged on all $NUM_WORKERS workers at $DST"
