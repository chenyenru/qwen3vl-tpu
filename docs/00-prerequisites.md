# 00 — Prerequisites

What you need before running anything. One-time setup of the slice + tooling.

## 1. A multi-host TPU VM slice

These pipelines were built and verified on a **TPU v5p-64** (8 hosts × 4 chips ×
95 GiB HBM). Anything with the same shape works; the scripts are parameterized by
`NUM_WORKERS` and `CHIPS_PER_HOST`, and the default training mesh is
`(fsdp=NUM_WORKERS, tp=CHIPS_PER_HOST)`.

> **Why multi-host matters:** a v5p-64 is a single SPMD slice — `libtpu`'s
> SliceBuilder needs a quorum from **all** hosts to initialize, so you cannot run
> "just one host." Every pipeline fans out to all workers.

Confirm the slice is up:

```bash
gcloud compute tpus tpu-vm list --zone "$ZONE"
gcloud compute tpus tpu-vm describe "$TPU_NAME" --zone "$ZONE" \
  --format='value(state)'   # -> READY
```

## 2. gcloud + SSH to every worker

- `gcloud` CLI authenticated (`gcloud auth login`, `gcloud config set project …`).
- SSH access to the workers. The first `gcloud compute tpus tpu-vm ssh … --worker=all`
  provisions keys; after that, fan-out commands work. Tip: load your key into an
  agent so batched SSH doesn't re-prompt:
  ```bash
  eval "$(ssh-agent -s)"; ssh-add ~/.ssh/google_compute_engine
  ```
- The scripts use `gcloud alpha compute tpus tpu-vm ssh … --worker=all`. Ensure
  the `alpha` component is installed (`gcloud components install alpha`).


Check it works with:
```bash
gcloud alpha compute tpus tpu-vm ssh "linrong-v5p-32-2" \
  --zone "us-central1-a" \
  --worker=all \
  --ssh-key-file ~/.ssh/zlab_tpu \
  --ssh-flag="-l rebecca" \
  --command 'echo "connected to $(hostname) as $(whoami), HOME=$HOME"'
```

## 3. A writable GCS bucket

Set `GCS_BUCKET` in `config.sh`. It holds the model weights, training
checkpoints, and the shared JAX compile cache. The TPU service account needs
read/write.

## 4. A gcsfuse mount on each worker (`$BUCKET_MOUNT`)

GRPO checkpoints and the HuggingFace dataset cache are written to a gcsfuse mount
of the bucket so all workers share one copy. Mount it on every worker:

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone "$ZONE" --worker=all \
  --command "mkdir -p \$HOME/bucket && \
    gcsfuse $(echo "$GCS_BUCKET" | sed 's#^gs://##') \$HOME/bucket && \
    echo mounted on \$(hostname)"
```

```bash
cat <<EOF
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone "$ZONE" --worker=all \\
  --ssh-key-file ~/.ssh/zlab_tpu \\
  --ssh-flag="-l rebecca" \\
  --command "mkdir -p \\\$HOME/bucket && \\
    gcsfuse $(echo "$GCS_BUCKET" | sed 's#^gs://##') \\\$HOME/bucket && \\
    echo mounted on \\\$(hostname)"
EOF
```

> The JAX **compile cache** deliberately uses the *native* `gs://` URL
> (`$JAX_COMPILATION_CACHE_DIR`), **not** the gcsfuse mount: JAX only locks
> correctly for paths containing `://`. Checkpoints use the mount because Orbax
> writes there fine.


How I installed `gcsfuse` on all workers:

```bash
gcloud alpha compute tpus tpu-vm ssh "linrong-v5p-32-2" \
  --zone "us-central1-a" \
  --worker=all \
  --ssh-key-file ~/.ssh/zlab_tpu \
  --ssh-flag="-l rebecca" \
  --command '
    set -e
    sudo apt-get update
    sudo apt-get install -y curl lsb-release gnupg

    export GCSFUSE_REPO=gcsfuse-$(lsb_release -c -s)

    curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg |
      sudo gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg

    echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt $GCSFUSE_REPO main" |
      sudo tee /etc/apt/sources.list.d/gcsfuse.list

    sudo apt-get update
    sudo apt-get install -y gcsfuse

    which gcsfuse
    gcsfuse --version
  '
```

## 5. The model weights

Download from HuggingFace → bucket → workers. See
[`01-download-model.md`](01-download-model.md). (For gated repos run
`huggingface-cli login` first.)

## 6. Fill in `config.sh`

```bash
cp config.example.sh config.sh
$EDITOR config.sh         # TPU_NAME, ZONE, GCS_BUCKET, RAY_HEAD_IP, HF_MODEL_ID, …
```

Find the Ray head IP (worker-0 internal IP, only needed for inference):

```bash
gcloud compute tpus tpu-vm describe "$TPU_NAME" --zone "$ZONE" \
  --format='value(networkEndpoints[0].ipAddress)'
```

## 7. Clone this repo (with submodules) and build the environment

`vendor/{vllm,tpu-inference,tunix,tpu-vero-eval}` are git submodules — clone
with `--recurse-submodules`, or run `git submodule update --init --recursive`
after a plain clone:

```bash
git clone --recurse-submodules "$REPO_URL" qwen3vl-tpu && cd qwen3vl-tpu
```

One venv runs all four pipelines:

```bash
bash scripts/setup_env.sh     # clones this repo + submodules, builds $VENV on every worker
```

See [`ENVIRONMENTS.md`](ENVIRONMENTS.md) for what it installs and why.

---

Next: [`01-download-model.md`](01-download-model.md), then pick a pipeline —
[`02-inference.md`](02-inference.md), [`03-rl-vanilla.md`](03-rl-vanilla.md),
[`04-rl-vllm.md`](04-rl-vllm.md), or eval (`scripts/run_eval.sh`).
