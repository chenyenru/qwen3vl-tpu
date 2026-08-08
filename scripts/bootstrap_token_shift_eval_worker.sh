#!/usr/bin/env bash
set -Eeuo pipefail

# Reconstruct the audited token-shift evaluator on a fresh TPU VM without
# requiring worker-side GitHub credentials. The controller stages the three
# verified git bundles before invoking this script independently on each host.

: "${SOURCE_REVISION:?Set the full qwen3vl source revision}"
: "${QWEN_BUNDLE:?Set the staged qwen3vl git bundle path}"
: "${TUNIX_BUNDLE:?Set the staged Tunix git bundle path}"
: "${VERO_BUNDLE:?Set the staged VERO git bundle path}"
: "${QWEN_BUNDLE_SHA256:?Set the verified qwen3vl bundle SHA-256}"
: "${TUNIX_BUNDLE_SHA256:?Set the verified Tunix bundle SHA-256}"
: "${VERO_BUNDLE_SHA256:?Set the verified VERO bundle SHA-256}"

repo=${REPO_DIR:-/home/rebecca/repo/qwen3vl-tpu}
venv=${VENV:-/home/rebecca/.venvs/qwen3vl-grpo-vllm}
tunix_revision=${TUNIX_REVISION:-1e56a38f8ce748dee4da749df328239d1c9eb9e0}
vero_revision=${VERO_REVISION:-6de6554bf96b0b12563338c093694c63f78a246b}
model=${MODEL_DIR:-/home/rebecca/local_cache/models/Qwen3-VL-8B-Instruct}
heldout=${HELDOUT_DIR:-/home/rebecca/local_cache/datasets/chartqapro_heldout_seed42_v1}
copy_chartqapro_heldout=${COPY_CHARTQAPRO_HELDOUT:-1}

test "$(sha256sum "$QWEN_BUNDLE" | cut -d' ' -f1)" = "$QWEN_BUNDLE_SHA256"
test "$(sha256sum "$TUNIX_BUNDLE" | cut -d' ' -f1)" = "$TUNIX_BUNDLE_SHA256"
test "$(sha256sum "$VERO_BUNDLE" | cut -d' ' -f1)" = "$VERO_BUNDLE_SHA256"
for bundle in "$QWEN_BUNDLE" "$TUNIX_BUNDLE" "$VERO_BUNDLE"; do
  git bundle list-heads "$bundle" >/dev/null
done

mount_identity=$(findmnt -rn -o SOURCE,FSTYPE --mountpoint /home/rebecca/bucket)
case "$mount_identity" in
  'rebecca_east5 fuse.gcsfuse'|'rebecca_east5 fuse'|\
  'gcsfuse#rebecca_east5 fuse.gcsfuse'|'gcsfuse#rebecca_east5 fuse') ;;
  *) echo "unexpected bucket mount: $mount_identity" >&2; exit 2 ;;
esac

mkdir -p "$(dirname "$repo")" "$(dirname "$model")"
if [[ "$copy_chartqapro_heldout" == 1 ]]; then
  mkdir -p "$(dirname "$heldout")"
elif [[ "$copy_chartqapro_heldout" != 0 ]]; then
  echo "COPY_CHARTQAPRO_HELDOUT must be 0 or 1" >&2
  exit 2
fi
if [[ ! -d "$repo/.git" ]]; then
  git clone --quiet "$QWEN_BUNDLE" "$repo"
fi
git -C "$repo" checkout --quiet --detach "$SOURCE_REVISION"

mkdir -p "$repo/vendor"
if [[ ! -d "$repo/vendor/tunix/.git" ]]; then
  git clone --quiet "$TUNIX_BUNDLE" "$repo/vendor/tunix"
fi
git -C "$repo/vendor/tunix" checkout --quiet --detach "$tunix_revision"
if [[ ! -d "$repo/vendor/tpu-vero-eval/.git" ]]; then
  git clone --quiet "$VERO_BUNDLE" "$repo/vendor/tpu-vero-eval"
fi
git -C "$repo/vendor/tpu-vero-eval" checkout --quiet --detach "$vero_revision"

if [[ ! -x /home/rebecca/.local/bin/uv ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
export PATH=/home/rebecca/.local/bin:"$PATH"
uv python install 3.12 >/dev/null
if [[ ! -x "$venv/bin/python" ]]; then
  uv venv --python 3.12 "$venv"
fi

constraint=/tmp/qwen3vl_token_shift_constraints.txt
printf 'jax==0.9.2\njaxlib==0.9.2\nlibtpu==0.0.39\nflax==0.12.4\ntransformers==4.57.1\n' > "$constraint"
uv pip install --python "$venv/bin/python" --index-strategy unsafe-best-match \
  -c "$constraint" -e "$repo/vendor/tunix" -e "$repo" \
  tensorboard absl-py gcsfs importlib_resources 'kagglesdk<0.1.24' \
  math-verify==0.9.0 wandb==0.28.0 datasets==4.8.5 matplotlib==3.11.0 \
  sacrebleu loguru pytz==2026.2 accelerate==1.14.0 evaluate==0.4.6 \
  sqlitedict==2.1.0 openai==2.44.0 \
  >/tmp/token_shift_uv_install.log 2>&1
uv pip install --python "$venv/bin/python" --no-deps \
  -e "$repo/vendor/tpu-vero-eval" >>/tmp/token_shift_uv_install.log 2>&1
uv pip install --python "$venv/bin/python" libtpu==0.0.39 \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html \
  >>/tmp/token_shift_uv_install.log 2>&1
uv pip install --python "$venv/bin/python" torch==2.10.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu \
  >>/tmp/token_shift_uv_install.log 2>&1

if [[ ! -f "$model/config.json" ]]; then
  cp -a /home/rebecca/bucket/models/Qwen3-VL-8B-Instruct "$model"
fi
if [[ "$copy_chartqapro_heldout" == 1 && ! -f "$heldout/split_metadata.json" ]]; then
  cp -a /home/rebecca/bucket/hf_datasets_cache/chartqapro_heldout_seed42_v1 \
    "$heldout"
fi

export PYTHONPATH="$repo:$repo/vendor/tpu-vero-eval:$repo/vendor/tunix"
"$venv/bin/python" - <<'PY'
import datasets
import flax
import jax
import transformers
import pytz
import qwen3vl
import qwen3vl.chartqa_passk
import tunix
assert jax.__version__ == '0.9.2'
assert flax.__version__ == '0.12.4'
assert transformers.__version__ == '4.57.1'
assert datasets.__version__ == '4.8.5'
PY

echo "TOKEN_SHIFT_WORKER_READY host=$(hostname) source=$(git -C "$repo" rev-parse HEAD) tunix=$(git -C "$repo/vendor/tunix" rev-parse HEAD) vero=$(git -C "$repo/vendor/tpu-vero-eval" rev-parse HEAD)"
