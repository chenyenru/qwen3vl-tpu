#!/bin/bash
# ============================================================================
# setup_env.sh — build the environment for supported vanilla GRPO and pass@k.
# Legacy vLLM and tpu-inference dependencies remain installed for provenance;
# their presence does not make those backends supported.
#
#   bash scripts/setup_env.sh            # from the controller; fans out to all workers
#
# It (a) clones this repo itself onto each worker and pulls its pinned
# submodules (vendor/{vllm,tpu-inference,tunix,tpu-vero-eval}) and (b) builds
# a uv venv at $VENV with jax 0.9.2 + vLLM + tpu-inference + tunix + qwen3vl
# + tpu-vero-eval. Idempotent — safe to re-run; it updates the checkout and
# reuses the venv.
#
# See docs/ENVIRONMENTS.md. The non-obvious bits: (1) libtpu is NOT pulled
# automatically and is installed explicitly from the jax-releases find-links;
# (2) tpu-inference is installed WITH its deps so torchax comes along (vLLM's
# TPU platform import needs it); (3) submodules only resolve inside this
# repo's own .git tree, so the per-worker step clones the repo itself first,
# then runs `git submodule update --init --recursive` rather than cloning
# each fork independently.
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
  source "$HERE/config.sh"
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
VLLM_DIR="$REPO_DIR/vendor/vllm"
TPUINF_DIR="$REPO_DIR/vendor/tpu-inference"
TUNIX_DIR="$REPO_DIR/vendor/tunix"
EVAL_DIR="$REPO_DIR/vendor/tpu-vero-eval"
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
git submodule sync --recursive
git submodule update --init --recursive --force
echo "[config] submodules:"
git submodule status
cd - >/dev/null

# vLLM's tpu.txt has a circular `tpu-inference` dep + a relative `-r common.txt`,
# so write a filtered copy INTO the requirements dir.
grep -v '^tpu-inference' "$VLLM_DIR/requirements/tpu.txt" > "$VLLM_DIR/requirements/tpu_local.txt"

# 3. venv.
if [ ! -x "$VENV/bin/python" ]; then
  echo "[venv] creating $VENV"
  uv venv --python 3.12 "$VENV"
fi

# Hard-lock ONLY the core stack; leave transformers unpinned so the resolver
# finds a version satisfying both vLLM and tunix (<=4.57.1).
CONSTRAINT=/tmp/tpuvlm_constraints.txt
printf 'jax==0.9.2\njaxlib==0.9.2\nlibtpu==0.0.39\nflax==0.12.4\n' > "$CONSTRAINT"

# 4. Resolve vLLM's TPU deps + tunix's + qwen3vl's deps together (one
#    consistent set). `-e "$REPO_DIR"` installs this repo's own `qwen3vl`
#    package (editable) alongside tunix.
echo "[install] vllm tpu reqs + tunix (editable) + qwen3vl (editable) + extras"
uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -c "$CONSTRAINT" \
  -r "$VLLM_DIR/requirements/tpu_local.txt" \
  -e "$TUNIX_DIR" -e "$REPO_DIR" tensorboard absl-py gcsfs importlib_resources \
  'kagglesdk<0.1.24' wandb==0.28.0 2>&1 | tail -3

# 5. Editable vLLM (TPU target, no deps) + tpu-inference WITH deps (pulls
#    torchax + torch 2.10 + qwix 0.1.2 that vLLM's TPU platform import needs).
echo "[install] vllm -e (TPU target, --no-deps)"
VLLM_TARGET_DEVICE=tpu uv pip install --python "$VENV/bin/python" \
  --index-strategy unsafe-best-match --no-deps -e "$VLLM_DIR" 2>&1 | tail -3
echo "[install] tpu-inference -e (with deps)"
uv pip install --python "$VENV/bin/python" -c "$CONSTRAINT" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -e "$TPUINF_DIR" 2>&1 | tail -3

# 6. libtpu is not pulled by the resolver (no [tpu] extra index) — install it.
echo "[install] libtpu (jax-releases find-links)"
uv pip install --python "$VENV/bin/python" libtpu==0.0.39 \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html 2>&1 | tail -2

# 7. The combined resolve backtracks datasets to 2.14.4 (breaks on pyarrow 24);
#    pin it up to the proven version.
echo "[install] datasets==4.8.5"
uv pip install --python "$VENV/bin/python" -c "$CONSTRAINT" datasets==4.8.5 2>&1 | tail -2

# 8. tpu-vero-eval (editable) + its extra deps, so the same shared venv also
#    serves eval — this is the exact recipe jobman's venv-setup previously
#    ran by hand against a separate flat clone; it's now part of the one
#    build so both the manual (scripts/run_eval.sh) and jobman-driven paths
#    get it for free.
echo "[install] tpu-vero-eval (editable) + eval extras"
EVAL_CONSTRAINT=/tmp/tpuvlm_eval_constraints.txt
cat >"$EVAL_CONSTRAINT" <<'EOF'
jax==0.9.2
jaxlib==0.9.2
libtpu==0.0.39
flax==0.12.4
torch==2.10.0
torchvision==0.25.0
transformers==4.57.6
tokenizers==0.22.2
numpy==2.3.5
pillow==12.2.0
EOF
uv pip install --python "$VENV/bin/python" --no-deps -e "$EVAL_DIR"
uv pip install --python "$VENV/bin/python" -c "$EVAL_CONSTRAINT" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  accelerate \
  datasets==4.8.5 \
  evaluate \
  tenacity \
  decord \
  matplotlib \
  qwen-vl-utils==0.0.14 \
  math-verify==0.9.0 \
  mathruler \
  jsonlines \
  sqlitedict \
  pytablewriter \
  nltk \
  sacrebleu 2>&1 | tail -3

# 9. Verify the key imports under jax 0.9.2.
echo "[verify]"
"$VENV/bin/python" - <<'PY'
import jax
print("jax", jax.__version__)
import flax, transformers
print("flax", flax.__version__, "transformers", transformers.__version__)
import vllm; print("vllm", vllm.__version__)
import tpu_inference; print("tpu_inference OK")
import tunix; print("tunix OK")
import qwen3vl; print("qwen3vl OK")
import lmms_eval; print("lmms_eval OK")
import wandb; print("wandb", wandb.__version__)
PY
df -h / | tail -1
echo "[done] $(hostname): $VENV ready"
