#!/bin/bash
# ============================================================================
# 00_download_model.sh — get the Qwen3-VL weights from HuggingFace into your
# GCS bucket. Run this ONCE, from any machine that has `hf`,
# `gcloud`, and enough local disk (~20 GB for the 8B model) — typically the
# TPU controller (worker 0).
#
#   bash scripts/00_download_model.sh
#
# Flow:  HuggingFace  --hf download-->  local dir
#                     --gcloud storage cp -r------->  $GCS_BUCKET/models/$MODEL_NAME
#
# There is NO "convert to JAX" step — the trainer and the inference server both
# load these HuggingFace .safetensors DIRECTLY at runtime (see docs/01-download-model.md).
# ============================================================================
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"
export PATH="$HOME/.local/bin:$PATH"

DL_DIR="${DL_DIR:-$LOCAL_MODEL_ROOT/$MODEL_NAME}"
BUCKET_DST="$GCS_BUCKET/models/$MODEL_NAME"

echo "[download] HF model     : $HF_MODEL_ID"
echo "[download] local dir    : $DL_DIR"
echo "[download] bucket target : $BUCKET_DST"

# 1. Download from HuggingFace. `hf` ships with `huggingface_hub`
#    (pip install -U huggingface_hub). For gated repos, run `hf login` first.
if ! command -v hf >/dev/null 2>&1; then
  echo "[error] hf not found. Install with: pip install -U huggingface_hub" >&2
  exit 1
fi

mkdir -p "$DL_DIR"
echo "[download] fetching weights + processor + tokenizer ..."
hf download "$HF_MODEL_ID" \
  --local-dir "$DL_DIR" \
  --exclude "*.pth" \
  --exclude "original/*"                   # skip non-safetensors duplicates if present

echo "[download] local contents:"
ls -lh "$DL_DIR" | head -20

rm -rf "$DL_DIR/.cache"

# 2. Push to the bucket so every TPU worker can pull it (01_stage_model.sh).
#    Use `gcloud storage cp -r` (NOT `gsutil -m`) — it is the supported path and
#    handles the large shards reliably.
echo "[upload] gcloud storage cp -r -> $BUCKET_DST"
gcloud storage cp -r "$DL_DIR" "$GCS_BUCKET/models/"

echo "[done] $HF_MODEL_ID is in $BUCKET_DST"
echo "[next] stage it to every worker:  bash scripts/01_stage_model.sh"
