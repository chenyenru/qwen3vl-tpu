#!/usr/bin/env bash
# Idempotently stage the regional model and ChartQA dataset onto one TPU
# worker. Run this on all 16 workers before the launcher. Valid local copies
# are reused without reading Cloud Storage.
set -euo pipefail

east_bucket="${GCS_BUCKET:-gs://rebecca_east5}"
model_name="Qwen3-VL-8B-Instruct"
model_source="$east_bucket/models/$model_name"
dataset_source="$east_bucket/hf_datasets_cache/chartqa_train_full_v5p8_20260721"

if [ -n "${QWEN3VL_LOCAL_CACHE_ROOT:-}" ]; then
  local_root="$QWEN3VL_LOCAL_CACHE_ROOT"
elif [ -d /mnt/disks/localssd ] && [ -w /mnt/disks/localssd ]; then
  local_root=/mnt/disks/localssd
else
  local_root=/home/rebecca/local_cache
fi
model_root="$local_root/models"
dataset_root="$local_root/datasets"
model_destination="$model_root/$model_name"
dataset_destination="$dataset_root/chartqa_train_full_v5p8_20260721"

if [ "$east_bucket" != "gs://rebecca_east5" ]; then
  echo "[prepare] refusing non-east bucket: $east_bucket" >&2
  exit 2
fi
echo "[prepare] worker-local cache root: $local_root"

model_valid() {
  [ -f "$model_destination/config.json" ] &&
    [ "$(find "$model_destination" -maxdepth 1 -type f \
      -name 'model-*-of-00004.safetensors' | wc -l)" -eq 4 ]
}

dataset_valid() {
  [ -f "$dataset_destination/_JOBMAN_UPLOAD_SUCCESS.json" ] &&
    [ -f "$dataset_destination/dataset_info.json" ] &&
    [ -f "$dataset_destination/state.json" ]
}

stage_directory() {
  local source="$1"
  local destination="$2"
  local parent
  local temporary
  parent="$(dirname "$destination")"
  temporary="$parent/.jobman-stage-$(basename "$destination")-$$"
  mkdir -p "$parent" "$temporary"
  gcloud storage rsync --recursive "$source" "$temporary"
  if [ -e "$destination" ]; then
    echo "[prepare] refusing to replace incomplete cache: $destination" >&2
    exit 3
  fi
  mv "$temporary" "$destination"
}

if model_valid; then
  echo "[prepare] reusing local model cache: $model_destination"
else
  echo "[prepare] staging model from same-region bucket: $model_source"
  stage_directory "$model_source" "$model_destination"
  model_valid
fi

if dataset_valid; then
  echo "[prepare] reusing local dataset cache: $dataset_destination"
else
  echo "[prepare] staging ChartQA from same-region bucket: $dataset_source"
  stage_directory "$dataset_source" "$dataset_destination"
  dataset_valid
fi

echo "[prepare] READY host=$(hostname) model=$model_destination dataset=$dataset_destination"
