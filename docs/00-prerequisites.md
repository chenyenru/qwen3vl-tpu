# Prerequisites and TPU setup

You will run everything from a machine that
can `gcloud ... ssh` into every TPU worker.
The scripts fan out to all workers via `--worker=all`.

## Pre-requisites

- A Google Cloud project with TPU quota and the `gcloud` CLI, logged in.
- On the controller machine: `git` and Python 3 with PyYAML
  (`pip install pyyaml`). JAX and the training environment live only on the
  workers.
- A multi-host TPU VM slice.
- A GCS bucket in the same region as the TPU, mounted with gcsfuse on every
  worker. Checkpoints and evaluation results are saved there.
- An SSH key the workers can use to clone this repository (`setup_env.sh`
  uses agent forwarding with `~/.ssh/id_ed25519`).
- Optional: a Hugging Face token for gated models, and a W&B account.

## 1. Create the TPU slice

```bash
export PROJECT=my-project ZONE=us-central1-a TPU_NAME=qwen3vl-v5p64
gcloud compute tpus tpu-vm create "$TPU_NAME" \
  --project="$PROJECT" --zone="$ZONE" \
  --accelerator-type=v5p-64 --version=v2-alpha-tpuv5
```

For other generations use the matching runtime, for example
`--accelerator-type=v6e-32 --version=v2-alpha-tpuv6e`. If capacity is
scarce, request the slice with `gcloud compute tpus queued-resources create`
and wait for it to become `ACTIVE`.

Check that it is ready:

```bash
gcloud compute tpus tpu-vm describe "$TPU_NAME" --zone="$ZONE" \
  --format='value(state)'
```

## 2. Create a same-region bucket and mount it on every worker

```bash
export GCS_BUCKET=gs://my-qwen3vl-bucket
gcloud storage buckets create "$GCS_BUCKET" --location="${ZONE%-*}"

gcloud compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" --worker=all \
  --command="mkdir -p ~/bucket && gcsfuse --implicit-dirs ${GCS_BUCKET#gs://} ~/bucket"
```

If `gcsfuse --version` fails on the workers, install Cloud Storage FUSE first
(see its [installation guide](https://cloud.google.com/storage/docs/cloud-storage-fuse/install)).

## 3. Configure the controller

```bash
git clone git@github.com:chenyenru/qwen3vl-tpu.git
cd qwen3vl-tpu
git submodule update --init vendor/tunix
cp config.example.sh config.sh
$EDITOR config.sh
source ./config.sh
export REPO_REF="$(git rev-parse HEAD)"
```

In `config.sh`, set:
- `TPU_NAME`, `ZONE`, `NUM_WORKERS` (hosts) and `CHIPS_PER_HOST`;
- `GCS_BUCKET` and `BUCKET_MOUNT` (the gcsfuse path above);
- the model (`HF_MODEL_ID`, `MODEL_NAME`, `MODEL_SIZE`);
- `REPO_URL`, if you use a fork.

## 4. Build the environment and stage the model

Read [ENVIRONMENTS.md](ENVIRONMENTS.md) and [01-download-model.md](01-download-model.md) first.

```bash
bash scripts/setup_env.sh          # see ENVIRONMENTS.md
bash scripts/00_download_model.sh  # see 01-download-model.md
bash scripts/01_stage_model.sh
```

## Worker check

Check bucket is mounted to every workers.

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
  --zone "$ZONE" --worker=all --batch-size="$NUM_WORKERS" \
  --command="hostname; test -x '$VENV/bin/python'; mountpoint '$BUCKET_MOUNT'"
```

## Common failure cases

| Failure | Action |
| --- | --- |
| Bucket region differs from TPU | Use a same-region bucket; don't copy data across regions |
| gcsfuse path is empty after a reboot | Remount it on that worker |
| Workers differ in checkout or environment | Rerun `setup_env.sh` with one `REPO_REF` |
| Tunix submodule is empty | `git submodule update --init vendor/tunix` |
| One worker fails the collective probe | Don't launch; repair or replace that worker |

Next: [environment](ENVIRONMENTS.md).
