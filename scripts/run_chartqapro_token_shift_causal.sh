#!/usr/bin/env bash
set -Eeuo pipefail

# Hold-safe, East5-only launcher for ChartQAPro causal reference sampling and
# cross-sampling.  The persistent Jobman task remains the capacity owner.

: "${TPU_NAME:?Set TPU_NAME to the acquired East5 v5p-128 hold}"
: "${JOBMAN_ID:?Set JOBMAN_ID for the persistent hold}"
: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed/pushed revision}"

mode=${MODE:-references}
zone=${ZONE:-us-east5-a}
workers=${NUM_WORKERS:-16}
pod_index=${POD_INDEX:-0}
pod_count=${POD_COUNT:-1}
merge_owner_pod_index=${MERGE_OWNER_POD_INDEX:-0}
merge_wait_timeout_seconds=${MERGE_WAIT_TIMEOUT_SECONDS:-604800}
repo_dir=${REPO_DIR:-/home/rebecca/worktrees/qwen3vl-chartqapro-sweep}
gcs_bucket=${GCS_BUCKET:-gs://rebecca_east5}
run_id=${RUN_ID:-chartqapro_token_shift_causal_${mode}_$(date -u +%Y%m%dT%H%M%SZ)}
gcs_root=${GCS_OUTPUT:-$gcs_bucket/token_shift/$run_id}
mount_root=${MOUNT_OUTPUT:-/home/rebecca/bucket/token_shift/$run_id}
reference_root=${REFERENCE_ROOT:-}
samples_per_document=${SAMPLES_PER_DOCUMENT:-4}
seed_namespace=${SEED_NAMESPACE:-chartqapro-lr3e5-step40-causal-v1}
budget_mode=${BUDGET_MODE:-sparse}
dense_max_budget=${DENSE_MAX_BUDGET:-100}
checkpoint_samples=${CHECKPOINT_SAMPLES:-4}
compatible_resume_source_revisions=${COMPATIBLE_RESUME_SOURCE_REVISIONS-e82f253e54d7c1cc4fdfbe57d3db9c8e7498c0d8}
forward_threshold=${FORWARD_THRESHOLD:-}
reverse_threshold=${REVERSE_THRESHOLD:-}
local_staging_root=${LOCAL_STAGING_ROOT:-/tmp/qwen3vl_token_shift_causal_staging_${SOURCE_REVISION}_${run_id}}
quick_root=${QUICK_ROOT:-/home/rebecca/bucket/token_shift/chartqapro_token_shift_quick_lr3e5_step40_3f5a842_20260805}
archive=/tmp/qwen3vl_token_shift_causal_${SOURCE_REVISION}_${run_id}_pod${pod_index}.tar.gz
runtime=/tmp/qwen3vl_token_shift_causal_${SOURCE_REVISION}
remote_archive=/tmp/qwen3vl_token_shift_causal_${SOURCE_REVISION}_${run_id}_pod${pod_index}.tar.gz
venv=/home/rebecca/.venvs/qwen3vl-grpo-vllm
vendor=/home/rebecca/repo/qwen3vl-tpu/vendor
model=/home/rebecca/local_cache/models/Qwen3-VL-8B-Instruct
heldout=/home/rebecca/local_cache/datasets/chartqapro_heldout_seed42_v1
checkpoint=/home/rebecca/bucket/tunix_runs/chartqapro_lr3e5_alpha02_8192tok_dapo4096_u40_f7f7860_20260804/checkpoints
expected_vero=6de6554bf96b0b12563338c093694c63f78a246b
expected_tunix=1e56a38f8ce748dee4da749df328239d1c9eb9e0
expected_ids=3feaefd1437454c381630f6d98928c58cc8cd4703455efb75742de19cc1d7ebb

case "$mode" in
  references) ;;
  crosssample)
    : "${REFERENCE_ROOT:?Set REFERENCE_ROOT to the mounted completed reference root}"
    ;;
  *) echo "MODE must be references or crosssample" >&2; exit 2 ;;
esac
if [[ "$zone" != us-east5-a || "$gcs_bucket" != gs://rebecca_east5 ]]; then
  echo "causal evaluation is pinned to us-east5-a/rebecca_east5" >&2
  exit 2
fi
if [[ "$workers" -ne 16 ]]; then
  echo "expected 16 hosts for v5p-128, got $workers" >&2
  exit 2
fi
if [[ "$pod_count" -le 0 || "$pod_index" -lt 0 || "$pod_index" -ge "$pod_count" ]]; then
  echo "POD_INDEX must be in [0, POD_COUNT)" >&2
  exit 2
fi
if [[ "$merge_owner_pod_index" -lt 0 || "$merge_owner_pod_index" -ge "$pod_count" ]]; then
  echo "MERGE_OWNER_POD_INDEX must be in [0, POD_COUNT)" >&2
  exit 2
fi
if [[ "$merge_wait_timeout_seconds" -le 0 ]]; then
  echo "MERGE_WAIT_TIMEOUT_SECONDS must be positive" >&2
  exit 2
fi
logical_workers=$((workers * pod_count))
if [[ "$samples_per_document" -le 0 ]]; then
  echo "SAMPLES_PER_DOCUMENT must be positive" >&2
  exit 2
fi
if [[ "$checkpoint_samples" -le 0 ]]; then
  echo "CHECKPOINT_SAMPLES must be positive" >&2
  exit 2
fi
case "$budget_mode" in
  sparse|dense) ;;
  *) echo "BUDGET_MODE must be sparse or dense" >&2; exit 2 ;;
esac
if [[ "$dense_max_budget" -lt 0 ]]; then
  echo "DENSE_MAX_BUDGET must be non-negative" >&2
  exit 2
fi
case "$local_staging_root" in
  /tmp/*) ;;
  *) echo "LOCAL_STAGING_ROOT must be under /tmp" >&2; exit 2 ;;
esac
case "$mount_root" in
  /home/rebecca/bucket/token_shift/*) ;;
  *) echo "MOUNT_OUTPUT must be inside the East5 token_shift mount" >&2; exit 2 ;;
esac
expected_mount=/home/rebecca/bucket/${gcs_root#gs://rebecca_east5/}
if [[ "$mount_root" != "$expected_mount" ]]; then
  echo "MOUNT_OUTPUT $mount_root does not map to GCS_OUTPUT $gcs_root" >&2
  exit 2
fi
if [[ "$mode" == crosssample ]]; then
  case "$reference_root" in
    /home/rebecca/bucket/token_shift/*) ;;
    *) echo "REFERENCE_ROOT must be inside the East5 token_shift mount" >&2; exit 2 ;;
  esac
  if [[ -n "$forward_threshold" && -z "$reverse_threshold" ]] \
      || [[ -z "$forward_threshold" && -n "$reverse_threshold" ]]; then
    echo "FORWARD_THRESHOLD and REVERSE_THRESHOLD must be set together" >&2
    exit 2
  fi
  threshold_pattern='^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$'
  if [[ -n "$forward_threshold" ]] \
      && { [[ ! "$forward_threshold" =~ $threshold_pattern ]] \
        || [[ ! "$reverse_threshold" =~ $threshold_pattern ]]; }; then
    echo "directional thresholds must be non-negative finite numbers" >&2
    exit 2
  fi
fi
if [[ "$(git -C "$repo_dir" rev-parse "$SOURCE_REVISION^{commit}")" != "$SOURCE_REVISION" ]]; then
  echo "SOURCE_REVISION must be the full local commit ID" >&2
  exit 2
fi
if [[ -n "$(git -C "$repo_dir" status --porcelain --untracked-files=all)" ]]; then
  echo "refusing deployment from a dirty integration worktree" >&2
  exit 2
fi
if ! git -C "$repo_dir" branch -r --contains "$SOURCE_REVISION" | grep -q .; then
  echo "SOURCE_REVISION is not present on a fetched remote branch" >&2
  exit 2
fi

job_state=$(jobman status "$JOBMAN_ID" 2>/dev/null | awk -v id="$JOBMAN_ID" '$1 == id {print $4}')
if [[ "$job_state" != RUNNING ]]; then
  echo "persistent hold $JOBMAN_ID is $job_state, expected RUNNING" >&2
  exit 2
fi
tpu_state=$(gcloud alpha compute tpus tpu-vm describe "$TPU_NAME" \
  --zone="$zone" --format='value(state,health,acceleratorType)')
if [[ "$tpu_state" != $'READY\tHEALTHY\tv5p-128' ]]; then
  echo "TPU is not READY/HEALTHY v5p-128: $tpu_state" >&2
  exit 2
fi
bucket_location=$(gcloud storage buckets describe "$gcs_bucket" --format='value(location)')
if [[ "${bucket_location^^}" != US-EAST5 ]]; then
  echo "$gcs_bucket is in $bucket_location, expected US-EAST5" >&2
  exit 2
fi
if gcloud storage ls "$gcs_root/_SUCCESS" >/dev/null 2>&1; then
  echo "causal phase already complete: $gcs_root/_SUCCESS"
  exit 0
fi

idle_command="set -euo pipefail
hostname
pgrep -af 'qwen3vl[.]grpo|[e]val_token_shifts.py|[e]val_token_shift_causal.py' || true
pgrep -f '^/home/rebecca/[.]venvs/.*/bin/python -m qwen3vl[.]grpo$' >/dev/null && exit 2 || true
pgrep -af '[e]val_token_shifts.py|[e]val_token_shift_causal.py' >/dev/null && exit 2 || true"
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$zone" \
  --worker=all --batch-size="$workers" \
  --command="bash -lc $(printf %q "$idle_command")"

git -C "$repo_dir" archive --format=tar.gz --output="$archive" "$SOURCE_REVISION"
archive_sha=$(sha256sum "$archive" | awk '{print $1}')
gcloud alpha compute tpus tpu-vm scp "$archive" \
  "rebecca@$TPU_NAME:$remote_archive" --zone="$zone" --worker=all

prepare_command="set -euo pipefail
test \"\$(sha256sum '$remote_archive' | awk '{print \$1}')\" = '$archive_sha'
mkdir -p '$runtime'
tar -xzf '$remote_archive' -C '$runtime'
test -x '$venv/bin/python'
test \"\$(git -C '$vendor/tpu-vero-eval' rev-parse HEAD)\" = '$expected_vero'
test \"\$(git -C '$vendor/tunix' rev-parse HEAD)\" = '$expected_tunix'
mount_identity=\$(findmnt -rn -o SOURCE,FSTYPE --mountpoint /home/rebecca/bucket)
case \"\$mount_identity\" in
  'rebecca_east5 fuse.gcsfuse'|'rebecca_east5 fuse'|'gcsfuse#rebecca_east5 fuse.gcsfuse'|'gcsfuse#rebecca_east5 fuse') ;;
  *) echo \"unexpected bucket mount: \$mount_identity\" >&2; exit 2 ;;
esac
test -f '$model/config.json'
test -f '$heldout/split_metadata.json'
test -f '$checkpoint/40/_CHECKPOINT_METADATA'
test -f '$quick_root/import/trajectories.jsonl'
test \"\$('$venv/bin/python' -c 'import json; print(json.load(open(\"$heldout/split_metadata.json\"))[\"heldout_source_ids_sha256\"])')\" = '$expected_ids'
if [[ '$mode' == crosssample ]]; then
  test -f '$reference_root/_SUCCESS'
  test -f '$reference_root/merged/reference_trajectories.jsonl'
  test -f '$reference_root/merged/threshold_manifest.json'
fi
closure=\$(cd '$runtime' && find qwen3vl scripts -type f \( -name '*.py' -o -name '*.sh' \) -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print \$1}')
mkdir -p '$mount_root/shards'
echo \"RUNTIME_READY host=\$(hostname) archive=$archive_sha closure=\$closure ids=$expected_ids\""
prepare_log=/tmp/${run_id}_pod${pod_index}_runtime_closure.log
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$zone" \
  --worker=all --batch-size="$workers" \
  --command="bash -lc $(printf %q "$prepare_command")" | tee "$prepare_log"
if [[ "$(grep -c '^RUNTIME_READY ' "$prepare_log")" -ne "$workers" ]]; then
  echo "runtime closure did not pass on all workers" >&2
  exit 2
fi
if [[ "$(grep '^RUNTIME_READY ' "$prepare_log" | sed -E 's/.*closure=([^ ]+).*/\1/' | sort -u | wc -l)" -ne 1 ]]; then
  echo "runtime source closure differs across workers" >&2
  exit 2
fi

phase=sample-references
extra_args=""
if [[ "$mode" == crosssample ]]; then
  phase=cross-sample
  extra_args="--reference-trajectories '$reference_root/merged/reference_trajectories.jsonl' --threshold-manifest '$reference_root/merged/threshold_manifest.json' --budget-mode '$budget_mode' --dense-max-budget '$dense_max_budget' --local-staging-root '$local_staging_root' --checkpoint-samples '$checkpoint_samples'"
  if [[ -n "$forward_threshold" ]]; then
    extra_args+=" --forward-threshold '$forward_threshold' --reverse-threshold '$reverse_threshold'"
  fi
  IFS=',' read -r -a compatible_revisions <<< "$compatible_resume_source_revisions"
  for revision in "${compatible_revisions[@]}"; do
    [[ -z "$revision" ]] && continue
    if [[ ! "$revision" =~ ^[0-9a-f]{40}$ ]]; then
      echo "COMPATIBLE_RESUME_SOURCE_REVISIONS contains an invalid Git SHA" >&2
      exit 2
    fi
    extra_args+=" --compatible-resume-source-revision '$revision'"
  done
fi
distributed_command="set -euo pipefail
worker=\${HOSTNAME##*-w-}
case \"\$worker\" in ''|*[!0-9]*) echo \"cannot parse worker from \$HOSTNAME\" >&2; exit 2;; esac
export PYTHONPATH='$runtime:$vendor/tpu-vero-eval:$vendor/tunix'
export TOKEN_SHIFT_SOURCE_REVISION='$SOURCE_REVISION'
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export JAX_COMPILATION_CACHE_DIR='/tmp/jax_cache_token_shift_causal_$SOURCE_REVISION'
'$venv/bin/python' '$runtime/scripts/eval_token_shift_causal.py' '$phase' \
  --trajectories '$quick_root/import/trajectories.jsonl' \
  --heldout-dir '$heldout' \
  --model-dir '$model' \
  --checkpoint-dir '$checkpoint' \
  --checkpoint-step 40 \
  --samples-per-document '$samples_per_document' \
  --seed-namespace '$seed_namespace' \
  --worker-index \"\$worker\" \
  --worker-count '$workers' \
  --pod-index '$pod_index' \
  --pod-count '$pod_count' \
  --output-dir '$mount_root/shards' \
  --finalization-barrier-key '${run_id}_${mode}_pod${pod_index}_artifacts_written' \
  $extra_args
echo \"CAUSAL_SHARD_COMPLETE mode=$mode vm_worker=\$worker\""
phase_log=/tmp/${run_id}_${mode}_pod${pod_index}.log
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$zone" \
  --worker=all --batch-size="$workers" \
  --command="bash -lc $(printf %q "$distributed_command")" | tee "$phase_log"
if [[ "$(grep -c '^CAUSAL_SHARD_COMPLETE ' "$phase_log")" -ne "$workers" ]]; then
  echo "not all causal shards completed" >&2
  exit 2
fi

if [[ "$pod_index" -ne "$merge_owner_pod_index" ]]; then
  echo "ChartQAPro causal $mode pod $pod_index/$pod_count complete; merge owned by pod $merge_owner_pod_index"
  exit 0
fi

deadline=$((SECONDS + merge_wait_timeout_seconds))
while true; do
  completed_shards=$(
    { gcloud storage ls "$gcs_root/shards/shard_*/_SUCCESS" 2>/dev/null || true; } |
      wc -l
  )
  if [[ "$completed_shards" -eq "$logical_workers" ]]; then
    break
  fi
  if [[ "$completed_shards" -gt "$logical_workers" ]]; then
    echo "found $completed_shards shard markers, expected $logical_workers" >&2
    exit 2
  fi
  if [[ "$SECONDS" -ge "$deadline" ]]; then
    echo "timed out waiting for $logical_workers shard markers; found $completed_shards" >&2
    exit 2
  fi
  echo "[merge-wait] mode=$mode shards=$completed_shards/$logical_workers"
  sleep 30
done

merge_command="set -euo pipefail
export PYTHONPATH='$runtime:$vendor/tpu-vero-eval:$vendor/tunix'
export TOKEN_SHIFT_SOURCE_REVISION='$SOURCE_REVISION'
mkdir -p '$mount_root/merged'
if [[ '$mode' == references ]]; then
  '$venv/bin/python' '$runtime/scripts/eval_token_shift_causal.py' merge-references \
    --shard-glob '$mount_root/shards/shard_*' \
    --expected-shards '$logical_workers' \
    --samples-per-document '$samples_per_document' \
    --percentile 95 \
    --output-dir '$mount_root/merged'
  cp '$mount_root/merged/threshold_manifest.json' '$mount_root/_SUCCESS'
  echo \"REFERENCE_PHASE_COMPLETE output=$gcs_root\"
else
  if ! '$venv/bin/python' -c 'import matplotlib; assert matplotlib.__version__ == \"3.11.0\"'; then
    /home/rebecca/.local/bin/uv pip install --python '$venv/bin/python' 'matplotlib==3.11.0'
  fi
  mkdir -p '$mount_root/report' '$mount_root/report_audit'
  '$venv/bin/python' '$runtime/scripts/eval_token_shift_causal.py' merge-causal \
    --shard-glob '$mount_root/shards/shard_*' \
    --expected-shards '$logical_workers' \
    --output-dir '$mount_root/merged'
  '$venv/bin/python' '$runtime/scripts/eval_token_shift_causal.py' report-causal \
    --causal-parquet '$mount_root/merged/causal_metrics.parquet' \
    --merge-manifest '$mount_root/merged/causal_merge_manifest.json' \
    --threshold-manifest '$reference_root/merged/threshold_manifest.json' \
    --output-dir '$mount_root/report' \
    --bootstrap-resamples 100000 --bootstrap-seed 42
  '$venv/bin/python' '$runtime/scripts/eval_token_shift_causal.py' report-causal \
    --causal-parquet '$mount_root/merged/causal_metrics.parquet' \
    --merge-manifest '$mount_root/merged/causal_merge_manifest.json' \
    --threshold-manifest '$reference_root/merged/threshold_manifest.json' \
    --output-dir '$mount_root/report_audit' \
    --bootstrap-resamples 100000 --bootstrap-seed 42
  first=\$(find '$mount_root/report' -maxdepth 1 -type f \( -name '*.csv' -o -name '*.md' \) -printf '%f\n' | sort | while read -r name; do sha256sum '$mount_root/report/'\"\$name\"; done | sed 's#'$mount_root'/report/##' | sha256sum | awk '{print \$1}')
  second=\$(find '$mount_root/report_audit' -maxdepth 1 -type f \( -name '*.csv' -o -name '*.md' \) -printf '%f\n' | sort | while read -r name; do sha256sum '$mount_root/report_audit/'\"\$name\"; done | sed 's#'$mount_root'/report_audit/##' | sha256sum | awk '{print \$1}')
  test \"\$first\" = \"\$second\"
  cp '$mount_root/report/causal_audit_manifest.json' '$mount_root/_SUCCESS'
  echo \"CROSS_SAMPLE_PHASE_COMPLETE output=$gcs_root report_audit_sha=\$first\"
fi"
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$zone" --worker=0 \
  --command="bash -lc $(printf %q "$merge_command")"

gcloud storage ls "$gcs_root/_SUCCESS" >/dev/null
echo "ChartQAPro causal $mode phase complete: $gcs_root"
