#!/bin/bash
# ============================================================================
# setup_env.sh — build the environment for supported vanilla GRPO and pass@k.
#
#   bash scripts/setup_env.sh            # from the controller; fans out to all workers
#
# It clones this repo onto each worker, initializes the pinned Tunix runtime
# and lmms-eval scorer reference, then builds a uv venv at $VENV with the
# vanilla JAX stack. vLLM and tpu-inference remain as uninitialized gitlinks
# for provenance and are intentionally absent from this environment.
#
# See docs/ENVIRONMENTS.md. libtpu is installed explicitly from the JAX
# release index. Submodules resolve inside this repo's own .git tree, so the
# per-worker step clones the superproject before initializing the two
# vanilla-relevant pins.
#
# Takes ~15-25 min per worker on a cold host (compiles nothing — all wheels).
# ============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSH_KEY_FILE="${SSH_KEY_FILE:-$HOME/.ssh/google_compute_engine}"
GITHUB_SSH_KEY_FILE="${GITHUB_SSH_KEY_FILE:-$HOME/.ssh/id_ed25519}"

ensure_agent_keys() {
  if [ -z "${SSH_AUTH_SOCK:-}" ]; then
    eval "$(ssh-agent -s)" >/dev/null
  fi

  if [ ! -r "$GITHUB_SSH_KEY_FILE" ]; then
    echo "[setup_env] GitHub SSH key not found: $GITHUB_SSH_KEY_FILE"
    exit 1
  fi
  if [ ! -r "$SSH_KEY_FILE" ]; then
    echo "[setup_env] gcloud SSH key not found: $SSH_KEY_FILE"
    exit 1
  fi
  for key_file in "$GITHUB_SSH_KEY_FILE" "$SSH_KEY_FILE"; do
    if ! ssh-add "$key_file" >/dev/null 2>&1; then
      echo "[setup_env] unable to add SSH key $key_file"
      echo "[setup_env] run: ssh-add $key_file"
      exit 1
    fi
  done
}

ensure_os_login_ssh_key() {
  local public_key_file="${SSH_KEY_FILE}.pub"
  if [ -r "$public_key_file" ]; then
    gcloud compute os-login ssh-keys add --key-file "$public_key_file" --quiet >/dev/null 2>&1 || true
  fi
}

# ----------------------------------------------------------------------------
# ORCHESTRATOR (runs on the controller): copy this script to every worker and
# run it there with the config vars exported.
# ----------------------------------------------------------------------------
if [ "${TPU_VLM_ON_WORKER:-0}" != "1" ]; then
  # shellcheck disable=SC1091
  source "${QWEN3VL_CONFIG_FILE:-$HERE/config.sh}"
  REMOTE_USER="${REMOTE_USER:-rebecca}"
  ensure_agent_keys
  ensure_os_login_ssh_key
  echo "[setup_env] fanning out to all $NUM_WORKERS workers of $TPU_NAME ($ZONE)"

  gcloud compute tpus tpu-vm scp "${BASH_SOURCE[0]}" "$REMOTE_USER@$TPU_NAME:$REMOTE_HOME/tpuvlm_setup_env.sh" --zone="$ZONE" --worker=all --ssh-key-file="$SSH_KEY_FILE"

  EXPORTS="export TPU_VLM_ON_WORKER=1; \
    export REPO_ROOT='${REPO_ROOT}'; export VENV='${VENV}'; \
    export REPO_URL='${REPO_URL}'; export REPO_REF='${REPO_REF}';"

  gcloud alpha compute tpus tpu-vm ssh "$REMOTE_USER@$TPU_NAME" --zone="$ZONE" \
    --worker=all --batch-size="$NUM_WORKERS" \
    --ssh-key-file="$SSH_KEY_FILE" \
    --ssh-flag=-A \
    --command="bash -lc \"${EXPORTS} bash $REMOTE_HOME/tpuvlm_setup_env.sh\""

  echo "[setup_env] done on all $NUM_WORKERS workers. venv=$VENV"
  exit 0
fi

# ----------------------------------------------------------------------------
# PER-WORKER BUILD (runs on each TPU host; TPU_VLM_ON_WORKER=1).
# ----------------------------------------------------------------------------
echo "=== $(hostname) ==="
REPO_DIR="$REPO_ROOT/qwen3vl-tpu"
TUNIX_DIR="$REPO_DIR/vendor/tunix"
VERO_DIR="$REPO_DIR/vendor/tpu-vero-eval"
echo "[config] repo=$REPO_URL@$REPO_REF"
echo "[config] venv=$VENV  repos=$REPO_ROOT"

# 1. uv + Python 3.12.
if ! [ -x "$HOME/.local/bin/uv" ]; then
  echo "[uv] installing"
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
fi
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12 >/dev/null 2>&1 || true

mkdir -p "$REPO_ROOT"

# 2. Clone/refresh the main repo, then pull its pinned submodules.
if [ ! -d "$REPO_DIR/.git" ]; then
  echo "[clone] $REPO_URL -> $REPO_DIR"
  git clone --quiet --filter=blob:none "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"
git remote set-url origin "$REPO_URL" 2>/dev/null || true
git fetch --quiet origin "$REPO_REF" 2>/dev/null || git fetch --quiet origin 2>/dev/null || true
git checkout --quiet "$REPO_REF"
git pull --quiet origin "$REPO_REF" 2>/dev/null || true   # no-op for a detached commit
git submodule sync -- vendor/tunix vendor/tpu-vero-eval
git submodule update --init --force vendor/tunix vendor/tpu-vero-eval
echo "[config] vanilla submodules:"
git submodule status -- vendor/tunix vendor/tpu-vero-eval
cd - >/dev/null

# 3. venv.
if [ ! -x "$VENV/bin/python" ]; then
  echo "[venv] creating $VENV"
  uv venv --python 3.12 "$VENV"
fi

# Hard-lock the proven vanilla core. Tunix constrains transformers <=4.57.1.
CONSTRAINT=/tmp/qwen3vl_vanilla_constraints.txt
printf 'jax==0.9.2\njaxlib==0.9.2\nlibtpu==0.0.39\nflax==0.12.4\n' > "$CONSTRAINT"

# 4. Install Tunix and qwen3vl together with the supported runtime extras.
echo "[install] tunix (editable) + qwen3vl (editable) + vanilla extras"
uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match \
  -c "$CONSTRAINT" \
  -e "$TUNIX_DIR" -e "$REPO_DIR" tensorboard absl-py gcsfs importlib_resources \
  'kagglesdk<0.1.24' math-verify==0.9.0 wandb==0.28.0 2>&1 | tail -3

# Install the pinned ChartQAPro prompt/scorer source without its GPU-oriented
# evaluation dependency closure. The GRPO adapter needs only these two small
# runtime dependencies in addition to math-verify above.
echo "[install] pinned ChartQAPro scorer (editable, no-deps)"
uv pip install --python "$VENV/bin/python" --no-deps -e "$VERO_DIR" \
  2>&1 | tail -2
uv pip install --python "$VENV/bin/python" sacrebleu loguru 2>&1 | tail -2

# 5. libtpu is not pulled by the resolver (no [tpu] extra index) — install it.
echo "[install] libtpu (jax-releases find-links)"
uv pip install --python "$VENV/bin/python" libtpu==0.0.39 \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html 2>&1 | tail -2

# 6. Pin the proven datasets version.
echo "[install] datasets==4.8.5"
uv pip install --python "$VENV/bin/python" -c "$CONSTRAINT" datasets==4.8.5 2>&1 | tail -2

# 7. Verify supported imports under JAX 0.9.2.
echo "[verify]"
"$VENV/bin/python" - <<'PY'
import jax
print("jax", jax.__version__)
import flax, transformers
print("flax", flax.__version__, "transformers", transformers.__version__)
import tunix; print("tunix OK")
import qwen3vl; print("qwen3vl OK")
import qwen3vl.chartqa_passk; print("ChartQA scorer OK")
import wandb; print("wandb", wandb.__version__)
PY
df -h / | tail -1
echo "[done] $(hostname): $VENV ready"
