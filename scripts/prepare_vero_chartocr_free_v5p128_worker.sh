#!/usr/bin/env bash
set -Eeuo pipefail

readonly east_bucket="${GCS_BUCKET:-gs://rebecca_east5}"
readonly bucket_mount="${BUCKET_MOUNT:-/home/rebecca/bucket}"
if [ -n "${QWEN3VL_LOCAL_CACHE_ROOT:-}" ]; then
  readonly local_root="$QWEN3VL_LOCAL_CACHE_ROOT"
elif mountpoint -q /mnt/disks/localssd && [ -w /mnt/disks/localssd ]; then
  readonly local_root=/mnt/disks/localssd/qwen3vl_cache
else
  readonly local_root=/home/rebecca/local_cache
fi
readonly model_name=Qwen3-VL-8B-Instruct
readonly model_source="$east_bucket/models/$model_name"
readonly model_destination="$local_root/models/$model_name"
readonly dataset_destination="$bucket_mount/datasets/Vero-600k"
readonly dataset_cache="${HF_DATASETS_CACHE:-$local_root/hf_datasets_cache}"
# Exact observed model size, plus a conservative allowance for the local Arrow
# cache materialized by datasets.load_dataset(). The 82 source Parquet shards
# remain on the same-region gcsfuse mount, avoiding a redundant 24.7 GB copy on
# each 100 GiB TPU boot disk.
readonly model_stage_bytes=17545915883
readonly arrow_cache_allowance_bytes=27000000000
readonly arrow_cache_floor_bytes=23000000000
readonly residual_free_bytes=12000000000
readonly -a dataset_sources=(
  chart_ocr-CoSyn_400k_chart
  chart_ocr-CoSyn_400k_diagram
  chart_ocr-CoSyn_400k_table
  chart_ocr-arxivqa_formatted
  chart_ocr-chartqa_difficulty
  chart_ocr-ecd_vqa
  chart_ocr-evochart
  chart_ocr-infographic_vqa
  chart_ocr-reachqa
)
readonly -a dataset_shards=(6 4 5 21 2 2 3 28 11)

if [ "$east_bucket" != gs://rebecca_east5 ]; then
  echo "[prepare-vero] refusing non-East5 bucket: $east_bucket" >&2
  exit 2
fi
if ! mountpoint -q "$bucket_mount"; then
  echo "[prepare-vero] regional bucket mount is absent: $bucket_mount" >&2
  exit 2
fi

model_valid() {
  [ -f "$model_destination/config.json" ] &&
    [ -f "$model_destination/model.safetensors.index.json" ] &&
    [ "$(find "$model_destination" -maxdepth 1 -type f -name 'model-*-of-00004.safetensors' | wc -l)" -eq 4 ]
}

dataset_valid() {
  [ -d "$dataset_destination" ] || return 1
  [ "$(find "$dataset_destination" -mindepth 1 -maxdepth 1 -type d | wc -l)" -eq 9 ] || return 1
  local index name count
  for index in "${!dataset_sources[@]}"; do
    name="${dataset_sources[$index]}"
    count="$(find "$dataset_destination/$name" -maxdepth 1 -type f -name 'train-*.parquet' | wc -l)"
    [ "$count" -eq "${dataset_shards[$index]}" ] || return 1
  done
  # The published dataset also contains six validation Parquet shards. The
  # trainer deliberately discovers only train-*.parquet, so permit those
  # ignored val shards while still rejecting unrelated files.
  [ "$(find "$dataset_destination" -type f \
      ! -name 'train-*.parquet' ! -name 'val-*.parquet' | wc -l)" -eq 0 ]
}

free_bytes() {
  df -B1 --output=avail "$local_root" | tail -1 | tr -d ' '
}

arrow_cache_valid() {
  [ -d "$dataset_cache" ] || return 1
  python3 - "$dataset_cache" "$arrow_cache_floor_bytes" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
floor = int(sys.argv[2])
for info_path in root.rglob('dataset_info.json'):
  try:
    info = json.loads(info_path.read_text(encoding='utf-8'))
    train = info.get('splits', {}).get('train', {})
    dataset_size = int(info.get('dataset_size', 0))
    arrow_size = sum(
        path.stat().st_size for path in info_path.parent.glob('*.arrow')
    )
  except (OSError, TypeError, ValueError, json.JSONDecodeError):
    continue
  if (
      int(train.get('num_examples', -1)) == 100_000
      and dataset_size >= floor
      and arrow_size >= dataset_size
  ):
    raise SystemExit(0)
raise SystemExit(1)
PY
}

active_stage_temp=""

cleanup_stage_temp() {
  [ -n "$active_stage_temp" ] || return 0
  case "$active_stage_temp" in
    "$local_root"/models/.vero-stage-*) ;;
    *)
      echo "[prepare-vero] refusing unsafe staging cleanup target: $active_stage_temp" >&2
      return 1
      ;;
  esac
  if [ -e "$active_stage_temp" ]; then
    echo "[prepare-vero] cleaning incomplete current staging path: $active_stage_temp" >&2
    rm -rf -- "$active_stage_temp"
  fi
  active_stage_temp=""
}

trap cleanup_stage_temp EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

stage_directory() {
  local source="$1"
  local destination="$2"
  local parent temporary
  parent="$(dirname "$destination")"
  temporary="$parent/.vero-stage-$(basename "$destination")-$$"
  active_stage_temp="$temporary"
  mkdir -p "$parent"
  if [ -e "$temporary" ]; then
    echo "[prepare-vero] refusing existing staging path: $temporary" >&2
    exit 3
  fi
  mkdir "$temporary"
  gcloud storage rsync --recursive "$source" "$temporary"
  if [ -e "$destination" ]; then
    echo "[prepare-vero] refusing incomplete destination: $destination" >&2
    exit 3
  fi
  mv "$temporary" "$destination"
  active_stage_temp=""
}

mkdir -p "$local_root"
available="$(free_bytes)"
required="$residual_free_bytes"
missing=()
if ! model_valid; then
  required=$((required + model_stage_bytes))
  missing+=(model)
fi
if ! dataset_valid; then
  echo "[prepare-vero] exact 82-shard dataset is missing from regional mount: $dataset_destination" >&2
  exit 3
fi
if ! arrow_cache_valid; then
  required=$((required + arrow_cache_allowance_bytes))
  missing+=(arrow_cache)
fi
if [ "$available" -lt "$required" ]; then
  echo "[prepare-vero] insufficient pre-stage space: available=$available required=$required missing=${missing[*]:-none} root=$local_root" >&2
  exit 4
fi

if model_valid; then
  echo "[prepare-vero] reusing model=$model_destination"
else
  echo "[prepare-vero] staging model from $model_source"
  stage_directory "$model_source" "$model_destination"
  model_valid
fi

echo "[prepare-vero] reading dataset directly from regional mount=$dataset_destination"

available="$(free_bytes)"
post_stage_required="$residual_free_bytes"
arrow_state=ready
if ! arrow_cache_valid; then
  post_stage_required=$((post_stage_required + arrow_cache_allowance_bytes))
  arrow_state=reserved
fi
if [ "$available" -lt "$post_stage_required" ]; then
  echo "[prepare-vero] insufficient post-stage headroom: available=$available required=$post_stage_required arrow_cache=$arrow_state root=$local_root" >&2
  exit 4
fi

echo "[prepare-vero] READY host=$(hostname) model=$model_destination dataset=$dataset_destination dataset_mode=regional-gcsfuse train_shards=82 free_bytes=$available required_bytes=$post_stage_required arrow_cache=$arrow_state"
