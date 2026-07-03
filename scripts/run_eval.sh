#!/bin/bash
# ============================================================================
# run_eval.sh — pipeline D: Qwen3-VL evaluation via tpu-vero-eval, using the
# same shared venv the other three pipelines use.
#
#   bash scripts/run_eval.sh                                   # default profile
#   TASKS=chartqa_qwen3vl_zs SHARDED=1 bash scripts/run_eval.sh # explicit task
#
# Thin wrapper: points tpu-vero-eval's own launcher at this repo's
# vendor/tpu-vero-eval submodule checkout and at the shared venv (overriding
# its own default of a separate ~/.venvs/qwen3vl-eval), then delegates to it.
# All tuning knobs (PROFILE, TASKS, LIMIT, HBM, TP, ...) are documented in
# vendor/tpu-vero-eval/examples/eval_qwen3vl_tpu.sh and tpu-vero-eval's README.
# ============================================================================
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

REPO_DIR="${REPO_DIR:-$REPO_ROOT/qwen3vl-tpu}"
export EVAL_REPO_ROOT="${EVAL_REPO_ROOT:-$REPO_DIR/vendor/tpu-vero-eval}"
export VENV="${VENV}"
export VENV_PYTHON="${VENV_PYTHON}"

exec bash "$EVAL_REPO_ROOT/examples/eval_qwen3vl_tpu.sh" "$@"
