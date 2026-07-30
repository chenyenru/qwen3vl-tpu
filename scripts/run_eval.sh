#!/bin/bash
# ============================================================================
# UNSUPPORTED: this wrapper delegates to the legacy vLLM-backed
# tpu-vero-eval path. It is retained for provenance. Use
# scripts/run_eval_chartqa_vanilla_passk.sh for supported evaluation.
# ============================================================================
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

REPO_DIR="${REPO_DIR:-$REPO_ROOT/qwen3vl-tpu}"
export EVAL_REPO_ROOT="${EVAL_REPO_ROOT:-$REPO_DIR/vendor/tpu-vero-eval}"
export VENV="${VENV}"
export VENV_PYTHON="${VENV_PYTHON}"

exec bash "$EVAL_REPO_ROOT/examples/eval_qwen3vl_tpu.sh" "$@"
