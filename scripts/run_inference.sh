#!/bin/bash
# ============================================================================
# run_inference.sh — pipeline A: vLLM Qwen3-VL multimodal inference on TPU.
#
#   bash scripts/start_ray_cluster.sh      # 1. bring up Ray (once)
#   bash scripts/run_inference.sh          # 2. run a single-image caption
#
# Uses tpu-inference's example driver (examples/multi_modal_inference.py),
# tensor-parallel over one host's chips, with the Ray executor spanning the
# slice. Runs the driver on worker 0 (the Ray head). The example image is the
# cherry-blossom asset bundled with vLLM.
#
# Override via env:
#   NUM_PROMPTS=1            (1..4 of the driver's built-in questions)
#   TP_SIZE=$CHIPS_PER_HOST  (tensor-parallel size)
#   MODALITY=image           (image|video)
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
