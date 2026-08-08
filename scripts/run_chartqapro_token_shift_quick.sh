#!/usr/bin/env bash
set -Eeuo pipefail

# Manual, hold-safe ChartQAPro/ChartQA base-vs-GRPO token-shift evaluation.
# The persistent Jobman task owns capacity; this script only launches a
# separate command and never changes the hold lifecycle.

: "${TPU_NAME:?Set TPU_NAME to an acquired East5 v5p-128 hold}"
: "${JOBMAN_ID:?Set JOBMAN_ID for the persistent hold}"
: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed and pushed revision}"

zone=${ZONE:-us-east5-a}
workers=${NUM_WORKERS:-16}
repo_dir=${REPO_DIR:-/home/rebecca/worktrees/qwen3vl-chartqapro-sweep}
gcs_bucket=${GCS_BUCKET:-gs://rebecca_east5}
task=${TASK:-chartqapro}
case "$task" in
  chartqapro) default_checkpoint_step=40 ;;
  chartqa) default_checkpoint_step=222 ;;
  *) echo "TASK must be chartqapro or chartqa" >&2; exit 2 ;;
esac
checkpoint_step=${CHECKPOINT_STEP:-$default_checkpoint_step}
report_mode=${REPORT_MODE:-quick}
run_id=${RUN_ID:-${task}_token_shift_step${checkpoint_step}_$(date -u +%Y%m%dT%H%M%SZ)}
gcs_root=${GCS_OUTPUT:-$gcs_bucket/token_shift/$run_id}
archive=/tmp/qwen3vl_token_shift_${SOURCE_REVISION}_${run_id}.tar.gz
runtime=/tmp/qwen3vl_token_shift_${SOURCE_REVISION}
remote_archive=/tmp/qwen3vl_token_shift_${SOURCE_REVISION}_${run_id}.tar.gz
remote_root=/tmp/${task}_token_shift_quick_${run_id}
venv=/home/rebecca/.venvs/qwen3vl-grpo-vllm
vendor=/home/rebecca/repo/qwen3vl-tpu/vendor
model=/home/rebecca/local_cache/models/Qwen3-VL-8B-Instruct
dataset_cache=/home/rebecca/local_cache/hf_datasets_cache
expected_vero=6de6554bf96b0b12563338c093694c63f78a246b
expected_tunix=1e56a38f8ce748dee4da749df328239d1c9eb9e0
if [[ "$task" == chartqapro ]]; then
  heldout=/home/rebecca/local_cache/datasets/chartqapro_heldout_seed42_v1
  checkpoint=/home/rebecca/bucket/tunix_runs/chartqapro_lr3e5_alpha02_8192tok_dapo4096_u40_f7f7860_20260804/checkpoints
  raw_results=/home/rebecca/bucket/lmms_eval/chartqapro_lr_sweep_heldout_20260804/lr3e5/results/step_0040
  expected_ids=3feaefd1437454c381630f6d98928c58cc8cd4703455efb75742de19cc1d7ebb
  expected_result_shards=16
  cache_size=8960
else
  heldout=/home/rebecca/bucket/lmms_eval/hold1_fixed_eval_20260729/dataset/chartqa_test_b605b6e_2500.parquet
  checkpoint=/home/rebecca/bucket/tunix_runs/qwen3vl8b_chartqa_accuracy_vanilla_v5p128_east5_1024tok_full_u222_d41dbfb_20260729T063239Z_resume120_20260730T002932Z/20260730T002932Z/checkpoints
  raw_results=/home/rebecca/bucket/lmms_eval/hold1_fixed_eval_20260729/results/step_0222
  expected_ids=e838131a56dd6ff6dc46d326240ae80577e21def546e39f19e00c699b95d59e8
  expected_result_shards=256
  cache_size=1792
fi

if [[ "$task" == chartqapro ]]; then
  case "$checkpoint_step" in 10|20|30|40) ;; *)
    echo "ChartQAPro checkpoint must be one of 10,20,30,40" >&2; exit 2;;
  esac
elif [[ "$checkpoint_step" -ne 222 ]]; then
  echo "the initial ChartQA quick report is pinned to checkpoint 222" >&2
  exit 2
fi
case "$report_mode" in quick|merge-only) ;; *)
  echo "REPORT_MODE must be quick or merge-only" >&2; exit 2;;
esac
if [[ "$report_mode" == quick && "$checkpoint_step" -ne "$default_checkpoint_step" ]]; then
  echo "the accuracy-context quick report requires the task reference checkpoint" >&2
  exit 2
fi

if [[ "$zone" != us-east5-a || "$gcs_bucket" != gs://rebecca_east5 ]]; then
  echo "token-shift quick evaluation is pinned to us-east5-a/rebecca_east5" >&2
  exit 2
fi
if [[ "$workers" -ne 16 ]]; then
  echo "expected 16 hosts for v5p-128, got $workers" >&2
  exit 2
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
  echo "evaluation already complete: $gcs_root/_SUCCESS"
  exit 0
fi

idle_command="set -euo pipefail
hostname
pgrep -af 'qwen3vl[.]grpo|[e]val_chartqa_vanilla_passk.py|[e]val_token_shifts.py' || true
pgrep -f '^/home/rebecca/[.]venvs/.*/bin/python -m qwen3vl[.]grpo$' >/dev/null && exit 2 || true
pgrep -af '[e]val_chartqa_vanilla_passk.py|[e]val_token_shifts.py' >/dev/null && exit 2 || true"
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
test \"\$('$venv/bin/python' -c 'import importlib.metadata; print(importlib.metadata.version(\"orbax-checkpoint\"))')\" = 0.12.2
mount_identity=\$(findmnt -rn -o SOURCE,FSTYPE --mountpoint /home/rebecca/bucket)
case \"\$mount_identity\" in
  'rebecca_east5 fuse.gcsfuse'|'rebecca_east5 fuse'|'gcsfuse#rebecca_east5 fuse.gcsfuse'|'gcsfuse#rebecca_east5 fuse') ;;
  *) echo \"unexpected bucket mount: \$mount_identity\" >&2; exit 2 ;;
esac
test -f '$model/config.json'
test -f '$checkpoint/$checkpoint_step/_CHECKPOINT_METADATA'
if [[ '$task' == chartqapro ]]; then
  test -d '$dataset_cache'
  test -f '$heldout/split_metadata.json'
else
  test -f '$heldout'
  test \"\$(sha256sum '$heldout' | awk '{print \$1}')\" = f271494734290071f8cbedc8f495127dde3924c15110c90d1f1122ae24910559
fi
test \"\$(find '$raw_results' -path '*/results.jsonl' -type f | wc -l)\" -eq '$expected_result_shards'
closure=\$(cd '$runtime' && find qwen3vl scripts -type f \( -name '*.py' -o -name '*.sh' \) -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print \$1}')
mkdir -p '$remote_root'
echo \"RUNTIME_READY host=\$(hostname) archive=$archive_sha closure=\$closure ids=$expected_ids\""
prepare_log=/tmp/${run_id}_runtime_closure.log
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

if [[ "$task" == chartqapro ]]; then
materialize_command="set -euo pipefail
export PYTHONPATH='$runtime:$vendor/tpu-vero-eval:$vendor/tunix'
export TOKEN_SHIFT_SOURCE_REVISION='$SOURCE_REVISION'
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
'$venv/bin/python' '$runtime/scripts/eval_token_shifts.py' materialize-heldout \\
  --dataset-cache '$dataset_cache' \\
  --output-dir '$heldout'"
materialize_log=/tmp/${run_id}_materialize.log
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$zone" \
  --worker=all --batch-size="$workers" \
  --command="bash -lc $(printf %q "$materialize_command")" | tee "$materialize_log"
if [[ "$(grep -c 'HELDOUT_READY' "$materialize_log")" -ne "$workers" ]]; then
  echo "held-out split did not materialize and verify on every worker" >&2
  exit 2
fi
if [[ "$(grep 'HELDOUT_READY' "$materialize_log" | sed -E 's/.*"source_ids_sha256": "([^"]+)".*/\1/' | sort -u)" != "$expected_ids" ]]; then
  echo "held-out source-ID hash differs across workers" >&2
  exit 2
fi
fi

import_audit_args=
if [[ "$task" == chartqapro ]]; then
  import_audit_args="--audit-source-dataset"
fi
import_command="set -euo pipefail
export PYTHONPATH='$runtime:$vendor/tpu-vero-eval:$vendor/tunix'
export TOKEN_SHIFT_SOURCE_REVISION='$SOURCE_REVISION'
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
'$venv/bin/python' '$runtime/scripts/eval_token_shifts.py' import \\
  --task '$task' \\
  --results '$raw_results/shard_*/results.jsonl' \\
  --heldout-dir '$heldout' \\
  --model-dir '$model' \\
  --output-dir '$remote_root/import' \\
  --checkpoint-step '$checkpoint_step' \\
  --dataset-cache '$dataset_cache' \\
  $import_audit_args
gcloud storage cp '$remote_root/import/trajectories.jsonl' '$gcs_root/import/trajectories.jsonl'
gcloud storage cp '$remote_root/import/import_manifest.json' '$gcs_root/import/import_manifest.json'"
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$zone" --worker=0 \
  --command="bash -lc $(printf %q "$import_command")"

score_command="set -euo pipefail
worker=\${HOSTNAME##*-w-}
case \"\$worker\" in ''|*[!0-9]*) echo \"cannot parse worker from \$HOSTNAME\" >&2; exit 2;; esac
export PYTHONPATH='$runtime:$vendor/tpu-vero-eval:$vendor/tunix'
export TOKEN_SHIFT_SOURCE_REVISION='$SOURCE_REVISION'
export JAX_COMPILATION_CACHE_DIR='/tmp/jax_cache_token_shift_$SOURCE_REVISION'
mkdir -p '$remote_root/input' '$remote_root/score'
gcloud storage cp '$gcs_root/import/trajectories.jsonl' '$remote_root/input/trajectories.jsonl'
'$venv/bin/python' '$runtime/scripts/eval_token_shifts.py' score-forced \\
  --task '$task' \\
  --trajectories '$remote_root/input/trajectories.jsonl' \\
  --heldout-dir '$heldout' \\
  --model-dir '$model' \\
  --checkpoint-dir '$checkpoint' \\
  --checkpoint-step '$checkpoint_step' \\
  --worker-index \"\$worker\" \\
  --worker-count '$workers' \\
  --cache-size '$cache_size' \\
  --output-dir '$remote_root/score' \\
  --finalization-barrier-key '${run_id}_score_artifacts_written' \\
  --finalization-timeout-seconds 7200
test \"\$(find '$remote_root/score' -mindepth 1 -maxdepth 1 -type d -name 'shard_*' | wc -l)\" -eq 1
shard=\$(basename \"\$(find '$remote_root/score' -mindepth 1 -maxdepth 1 -type d -name 'shard_*')\")
for name in token_metrics.parquet trajectory_summary.jsonl shard_manifest.json _SUCCESS; do
  gcloud storage cp '$remote_root/score/'\"\$shard/\$name\" '$gcs_root/shards/'\"\$shard/\$name\"
done
echo \"SHARD_UPLOADED vm_worker=\$worker tpu_process=\${shard#shard_} shard=\$shard\""
score_log=/tmp/${run_id}_score.log
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$zone" \
  --worker=all --batch-size="$workers" \
  --command="bash -lc $(printf %q "$score_command")" | tee "$score_log"
if [[ "$(grep -c '^SHARD_UPLOADED ' "$score_log")" -ne "$workers" ]]; then
  echo "not all token-shift shards uploaded" >&2
  exit 2
fi

merge_command="set -euo pipefail
export PYTHONPATH='$runtime:$vendor/tpu-vero-eval:$vendor/tunix'
export TOKEN_SHIFT_SOURCE_REVISION='$SOURCE_REVISION'
if ! '$venv/bin/python' -c 'import matplotlib; assert matplotlib.__version__ == \"3.11.0\"'; then
  /home/rebecca/.local/bin/uv pip install --python '$venv/bin/python' 'matplotlib==3.11.0'
fi
'$venv/bin/python' -c 'import matplotlib, pandas, pyarrow; assert matplotlib.__version__ == \"3.11.0\"; print(\"REPORT_RUNTIME_READY\", matplotlib.__version__, pandas.__version__, pyarrow.__version__)'
mkdir -p '$remote_root/download/shards' '$remote_root/merged' '$remote_root/report' '$remote_root/report_audit'
for worker in \$(seq 0 15); do
  shard=\$(printf 'shard_%05d' \"\$worker\")
  mkdir -p '$remote_root/download/shards/'\"\$shard\"
  for name in token_metrics.parquet trajectory_summary.jsonl shard_manifest.json _SUCCESS; do
    gcloud storage cp '$gcs_root/shards/'\"\$shard/\$name\" '$remote_root/download/shards/'\"\$shard/\$name\"
  done
done
cd '$remote_root'
'$venv/bin/python' '$runtime/scripts/eval_token_shifts.py' merge \\
  --task '$task' \\
  --shard-glob 'download/shards/shard_*' \\
  --expected-shards 16 \\
  --output-dir merged
if [[ '$report_mode' == quick ]]; then
'$venv/bin/python' '$runtime/scripts/eval_token_shifts.py' report \\
  --token-parquet merged/per_token_metrics.parquet \\
  --merge-manifest merged/merge_manifest.json \\
  --output-dir report
'$venv/bin/python' '$runtime/scripts/eval_token_shifts.py' report \\
  --token-parquet merged/per_token_metrics.parquet \\
  --merge-manifest merged/merge_manifest.json \\
  --output-dir report_audit
first=\$(find report -maxdepth 1 -type f \( -name '*.csv' -o -name '*.md' \) -printf '%f\n' | sort | while read -r name; do sha256sum \"report/\$name\"; done | sed 's#report/##' | sha256sum | awk '{print \$1}')
second=\$(find report_audit -maxdepth 1 -type f \( -name '*.csv' -o -name '*.md' \) -printf '%f\n' | sort | while read -r name; do sha256sum \"report_audit/\$name\"; done | sed 's#report_audit/##' | sha256sum | awk '{print \$1}')
test \"\$first\" = \"\$second\"
gcloud storage cp --recursive merged '$gcs_root/'
gcloud storage cp --recursive report '$gcs_root/'
gcloud storage cp report/audit_manifest.json '$gcs_root/_SUCCESS'
echo \"QUICK_REPORT_COMPLETE task=$task output=$gcs_root report_audit_sha=\$first\"
else
  gcloud storage cp --recursive merged '$gcs_root/'
  gcloud storage cp merged/merge_manifest.json '$gcs_root/_SUCCESS'
  echo \"FORCED_SCORE_COMPLETE checkpoint=$checkpoint_step output=$gcs_root\"
fi"
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$zone" --worker=0 \
  --command="bash -lc $(printf %q "$merge_command")"

gcloud storage ls "$gcs_root/_SUCCESS" >/dev/null
if [[ "$report_mode" == quick ]]; then
  echo "$task token-shift quick report complete: $gcs_root/report/quick_report.md"
else
  echo "$task checkpoint $checkpoint_step forced scoring complete: $gcs_root/merged/per_token_metrics.parquet"
fi
