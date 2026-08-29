# Prerequisites and multihost safety

## Required

- A healthy multi-host TPU VM slice.
- `gcloud` authentication and SSH access to every worker.
- A GCS bucket in the same region as the TPU.
- The bucket mounted with gcsfuse on every worker.
- One repository SHA with both runtime submodules initialized on every worker.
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
`HF_DATASETS_CACHE` on every worker.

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

The launcher checks the checkout and submodule revisions, required imports,
model and dataset paths, same-region gcsfuse mount, mesh shape, and a real JAX
collective before training. Environment W&B secrets are not forwarded.

## Expected result

- TPU reports `READY`.
- Every worker has a distinct hostname and the expected process index.
- Checkout, imports, paths, storage, and topology match on every worker.
- A small distributed collective succeeds.

## Common failures

| Failure | Action |
| --- | --- |
| Bucket region differs from TPU | Use a same-region bucket; do not mirror data |
| gcsfuse path is empty after reboot | Remount it on that worker |
| Worker prerequisites differ | Redeploy the same commit and environment |
| Tunix submodule is empty | Run `git submodule update --init vendor/tunix` |
| One worker fails the collective probe | Do not launch; repair or replace it |

Next: [vanilla GRPO](03-rl-vanilla.md) or
[vanilla pass@k](05-passk-eval.md).
