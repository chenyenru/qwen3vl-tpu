#!/bin/bash
# ============================================================================
# UNSUPPORTED: TPU vLLM inference is known-buggy. This launcher is retained for
# provenance and is excluded from correctness and release gates. Use the
# pure-JAX vanilla pass@k launcher for supported evaluation.
# ============================================================================
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

NUM_PROMPTS="${NUM_PROMPTS:-1}"
TP_SIZE="${TP_SIZE:-$CHIPS_PER_HOST}"
MODALITY="${MODALITY:-image}"
TPUINF_DIR="$REPO_ROOT/qwen3vl-tpu/vendor/tpu-inference"

echo "[inference] model=$MODEL_DIR tp=$TP_SIZE num_prompts=$NUM_PROMPTS modality=$MODALITY"
echo "[inference] driver runs on worker 0 (Ray head); ensure start_ray_cluster.sh ran first."

REMOTE_CMD="set -euo pipefail; \
  export PATH=\$HOME/.local/bin:\$PATH; \
  cd '${TPUINF_DIR}'; \
  TPU_MULTIHOST_BACKEND=ray JAX_PLATFORMS='' \
  SKIP_JAX_PRECOMPILE=1 VLLM_XLA_CHECK_RECOMPILATION=0 \
  '${VENV_PYTHON}' examples/multi_modal_inference.py \
    --model '${MODEL_DIR}' \
    --tensor-parallel-size ${TP_SIZE} \
    --num-prompts ${NUM_PROMPTS} \
    --modality ${MODALITY}"

gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
  --worker=0 \
  --command="bash -lc \"${REMOTE_CMD}\""

echo "[inference] done."
