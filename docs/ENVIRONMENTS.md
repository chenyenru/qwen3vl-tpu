# Environment

The supported vanilla workflows use the existing unified environment:

```text
$VENV
default: ~/.venvs/qwen3vl-grpo
Python: 3.12
JAX: 0.9.2
```


## Build

```bash
git submodule update --init vendor/tunix vendor/tpu-vero-eval
bash scripts/setup_env.sh
```

`setup_env.sh` is the source of truth for package installation. Exact
submodule revisions come from the superproject Git commit.

## Verify

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
  --zone "$ZONE" --worker=all --batch-size="$NUM_WORKERS" \
  --command "$VENV/bin/python -c 'import jax,tunix,qwen3vl; print(jax.__version__)'"
```

The production preflight also records the interpreter, import paths, package
versions, and source hashes on every worker.

Do not upgrade or repair a proven environment in place. Build a fresh
environment and rerun the multihost smoke gate.

Legacy freezes under `env/` are provenance only.
