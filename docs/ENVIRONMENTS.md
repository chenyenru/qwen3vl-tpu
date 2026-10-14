# Environment

Every worker gets the same virtual environment:

```text
$VENV          default: ~/.venvs/qwen3vl-grpo
Python         3.12 (installed with uv)
JAX / jaxlib   0.9.2, libtpu 0.0.39
Flax           0.12.4
Tunix          vendor/tunix (pinned fork, editable install)
```

## Build

From the controller, with `config.sh` sourced and `REPO_REF` set to the
commit every worker should run:

```bash
git submodule update --init vendor/tunix
export REPO_REF="$(git rev-parse HEAD)"
bash scripts/setup_env.sh
```

On each worker, `setup_env.sh`:

1. installs `uv` and Python 3.12;
2. clones this repository at `REPO_REF` into `$REPO_ROOT/qwen3vl-tpu` and
   initializes `vendor/tunix`;
3. creates `$VENV` and installs Tunix and this package (editable) with the
   pinned JAX stack, then `libtpu` from the JAX release index and
   `datasets==4.8.5`;
4. verifies the imports.

It takes about 15–25 minutes per worker on a fresh host. The script is the
source of truth for package versions; exact submodule revisions come from the
superproject commit.

## Verify

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
  --zone "$ZONE" --worker=all --batch-size="$NUM_WORKERS" \
  --command "$VENV/bin/python -c 'import jax, tunix, qwen3vl; print(jax.__version__)'"
```

Every launch's preflight also compares interpreter versions and import paths
across workers.

## Updating

To move to a new commit, set `REPO_REF` and rerun `setup_env.sh`; it checks
out the commit on every worker. Don't upgrade packages inside a working
environment by hand. Build a fresh `$VENV` (set `VENV` to a new path) and
run a short smoke run before a long one.

## CPU tests

The tests in `tests/` run on CPU in the same environment, after adding
pytest (`setup_env.sh` doesn't install it):

```bash
uv pip install --python "$VENV/bin/python" pytest
JAX_PLATFORMS=cpu $VENV/bin/python -m pytest -q tests/
```

`tests/paged_decode_test.py` exercises the optional paged-decode kernel and
is very slow on CPU; skip it with `--deselect tests/paged_decode_test.py`.
