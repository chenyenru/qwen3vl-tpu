# Prerequisites and multihost safety

## Required

- A healthy multi-host TPU VM slice.
- `gcloud` authentication and SSH access to every worker.
- A GCS bucket in the same region as the TPU.
- The bucket mounted with gcsfuse on every worker.
- A clean, exact repository SHA with the Tunix submodule initialized.
- Model and dataset files staged on every worker.
- For online W&B, an owner-only W&B credential file on every worker
  (`~/.netrc` by default). JAX process 0 is not tied to TPU VM worker 0.

```bash
cp config.example.sh config.sh
$EDITOR config.sh
source ./config.sh
export REPO_REF="$(git rev-parse HEAD)"
git submodule update --init vendor/tunix vendor/tpu-vero-eval
bash scripts/setup_env.sh
bash scripts/00_download_model.sh
bash scripts/01_stage_model.sh
```

There is no generic dataset uploader in this repository. Before launch, put the
same worker-local `datasets.save_to_disk` artifact on every worker and point
`QWEN3VL_DATASET` to it, or populate the same Hugging Face cache under
`HF_DATASETS_CACHE` on every worker. The GRPO preflight loads the selected
dataset and rejects missing or mismatched caches.

## Capacity

Request TPU capacity with a persistent Jobman hold. Keep the hold running while
training or evaluation is launched manually. Do not make the training command
the Jobman task that owns the TPU.

## Region check

The TPU and all model, dataset, checkpoint, cache, and output buckets must be
in the same region.

```bash
gcloud compute tpus tpu-vm describe "$TPU_NAME" --zone "$ZONE" \
  --format='value(zone)'
gcloud storage buckets describe "$GCS_BUCKET" \
  --format='value(location)'
```

Do not copy run data between regions.

## Worker check

Worker homes are not shared. Verify all workers explicitly:

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
  --zone "$ZONE" --worker=all --batch-size="$NUM_WORKERS" \
  --command="hostname; test -x '$VENV/bin/python'; mountpoint '$BUCKET_MOUNT'"
```

After any source change, deploy the full runtime closure and compare its
manifest on every worker. A missing file, dirty checkout, import mismatch, or
checksum mismatch blocks launch.

The checked-in launcher runs the repository preflight before training.
It checks W&B authentication without printing or forwarding the API key.
Environment API keys and identity-token files are not forwarded.

## Expected result

- TPU reports `READY`.
- Every worker has a distinct hostname and the expected process index.
- Source, submodule, environment, model, dataset, and checkpoint manifests
  match.
- A small distributed collective succeeds.

## Common failures

| Failure | Action |
| --- | --- |
| Bucket region differs from TPU | Use a same-region bucket; do not mirror data |
| gcsfuse path is empty after reboot | Remount it on that worker |
| Source hashes differ | Redeploy the exact committed SHA to every worker |
| Tunix submodule is empty | Run `git submodule update --init vendor/tunix` |
| One worker fails the collective probe | Do not launch; repair or replace it |

Next: [vanilla GRPO](03-rl-vanilla.md) or
[vanilla pass@k](05-passk-eval.md).
