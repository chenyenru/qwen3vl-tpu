#!/bin/bash
# ============================================================================
# UNSUPPORTED: this Ray helper exists only for the known-buggy legacy TPU vLLM
# inference path. It is retained for provenance and is not used by supported
# vanilla GRPO or pass@k workflows.
# ============================================================================
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

RAY_PORT="${RAY_PORT:-6379}"
ACTION="${1:-start}"

if [ "$ACTION" = "stop" ]; then
  gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
    --worker=all --batch-size="$NUM_WORKERS" \
    --command="$VENV/bin/ray stop --force 2>&1 | tail -3"
  exit 0
fi

# Head: start ray with TPU resources.
echo "[head] starting ray on $RAY_HEAD_IP:$RAY_PORT"
"$VENV/bin/ray" stop --force >/dev/null 2>&1 || true
TPU_MULTIHOST_BACKEND=ray JAX_PLATFORMS='' \
  "$VENV/bin/ray" start --head --port="$RAY_PORT" --node-ip-address="$RAY_HEAD_IP" \
  --resources="{\"TPU\": $CHIPS_PER_HOST}" 2>&1 | tail -10
sleep 3

# Workers 1..N-1: join the head.
echo "[workers] joining ray cluster"
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
  --worker="$(seq -s, 1 $((NUM_WORKERS - 1)))" --batch-size="$NUM_WORKERS" \
  --command="export PATH=\$HOME/.local/bin:\$PATH; \
    $VENV/bin/ray stop --force >/dev/null 2>&1 || true; \
    TPU_MULTIHOST_BACKEND=ray JAX_PLATFORMS='' \
    $VENV/bin/ray start --address=$RAY_HEAD_IP:$RAY_PORT \
      --resources='{\"TPU\": $CHIPS_PER_HOST}' 2>&1 | tail -3" 2>&1 | tail -50
sleep 3

echo "[verify] ray status:"
"$VENV/bin/ray" status
