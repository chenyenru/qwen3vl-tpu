#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/rebecca/geo3k-8b-v4-v5p64-20261013
worker=$1
coordinator=$2
attempt=$3
deadline=$4
resume_step=${5:-}
test "$(date +%s)" -lt "$deadline"
exec 9>"$ROOT/training.lock"
flock -n 9 || exit 75
python3 - <<'PY'
from pathlib import Path
import subprocess
p=[str(x) for x in Path('/dev/vfio').iterdir() if x.name.isdecimal()]
assert len(p)==4
r=subprocess.run(['sudo','-n','fuser',*p],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(),'TPU occupied'
PY
# Preserve the lock inode; repair only an unheld legacy lock that this user cannot create-open.
python3 - <<'LOCKCHECK'
import os,fcntl,subprocess
p='/tmp/libtpu_lockfile'
try:
    f=os.open(p,os.O_CREAT|os.O_RDWR,0o666)
except PermissionError:
    code="import os,fcntl,subprocess; p='/tmp/libtpu_lockfile'; r=subprocess.run(['fuser',p],capture_output=True); assert r.returncode==1 and not r.stdout and not r.stderr; f=os.open(p,os.O_RDWR); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); os.fchown(f,"+str(os.getuid())+","+str(os.getgid())+"); os.close(f)"
    subprocess.run(['sudo','-n','python3','-c',code],check=True)
    f=os.open(p,os.O_CREAT|os.O_RDWR,0o666)
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.close(f)
LOCKCHECK
export PATH="$ROOT/venv/bin:$PATH" PYTHONPATH="$ROOT:$ROOT/source" QWEN_PARITY_ROOT="$ROOT" QWEN_PARITY_PROTOCOL="$ROOT/protocol-train.json"
export HF_HOME="$ROOT/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# W&B credential is staged only on the physical worker that becomes JAX rank 0 (worker 1 on this TPU).
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
if [[ -f "$ROOT/.auth/wandb" ]]; then export WANDB_API_KEY="$(cat "$ROOT/.auth/wandb")"; fi
export WANDB_DIR="$ROOT/wandb"; mkdir -p "$WANDB_DIR"
export QWEN_ATTEMPT_ID="$attempt"
# Performance settings (2026-10-09, profiled): per-image vision attention in rollout, longest-first training
# micro-steps. (Per-rank compilation cache not used: JAX 0.9.2 writes cache entries only from process 0.)
export QWEN3VL_VISION_WINDOW_MAX=1024 QWEN3VL_SORT_MICRO_BY_LENGTH=1
# Decode optimization (2026-10-11, benchmarked 19.95 -> 12.96 ms/step, greedy outputs identical): one shared
# KV-cache write slice when all row cursors match, per-row fallback otherwise.
# Causal mask by sequence index as in HF Qwen3-VL (legacy 'position' let image tokens attend forward; vs HF fp32
# logits: KL 0.12 -> ~0 with fp32 vision).
export QWEN3VL_KV_WRITE=shared_cond QWEN3VL_CAUSAL_MASK=index
# Throughput + numerics (2026-10-12, branch geo3k-v3-opt-20261012 @ a1576a9; analysis/GOAL.md, integ-timing,
# correctness2): Python GC off during the optimizer updates (stalls ~38 s/update), weight gradients sharded like their
# parameters (reduce-scatter), grouped decode of rollout chunk pairs with per-row sampling seeds (user-approved),
# one 1024-patch vision bucket floor (actor micro-batches and rollout/eval chunk targets; no extra compiles), float32 LM-head logits (bf16 logits were rounded unless XLA
# fused them; required for completion micro-batch 2, which config-train.yaml now sets).
export QWEN3VL_GC=update QWEN3VL_GRAD_SHARDING=param QWEN3VL_DECODE_GROUP=2 QWEN3VL_ACTOR_VISION_MIN_PATCHES=1024 QWEN3VL_LOGITS_F32=1
# The per-micro-step NaN probe (QWEN3VL_DEBUG_NONFINITE=1) synchronized the host with every micro-step (~10% of a warm
# update). It is off; the per-update finite gate (loss, grad norm, ratios) still runs before every optimizer apply.
# QWEN3VL_DEBUG_NONFINITE=lagged gives per-micro-step localization without the sync (CPU-tested, not yet run on TPU).
export QWEN3VL_DEBUG_NONFINITE=0
# Continuous batching of training rollouts (2026-10-13, dev-opt4 d3e4c91; analysis/cb-check, integ-cb, integ-p384,
# reviews/review5-*, review6-*): a pool of 128 slots over a ring KV cache (prompt width + max_new = 4480 slots),
# 16-row admissions, 32-step decode segments, pool shrinks to 32 once every row is admitted. Same per-row seeds as
# grouped decode (QWEN3VL_DECODE_GROUP=2 still applies to any non-continuous caller). Held-out eval is unchanged.
# 2026-10-13 batch change: 32 answers per host per rollout -> a 32-slot pool (128 slots would decode empty rows).
# v4 (2026-10-13): 96 answers per host per rollout -> a 96-slot pool (6 admissions of 16), compacting to 48/24.
export QWEN3VL_DECODE_CB_SLOTS=96 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=16
# Training rollouts use rollout.prompt_length=384 (longest real prompt: 350 train / 345 test tokens); the held-out
# eval keeps its 1024-token prompt width (user, 2026-10-13), so its shapes match every earlier v3 eval design.
export QWEN3VL_EVAL_PROMPT_LEN=1024
# Every attempt logs to its own W&B run, so a restart (from a checkpoint or from the original model)
# never has its replayed steps dropped or mixed into a failed attempt's history.
run_id="qwen3vl-8b-geo3k-v4-v5p64-20261013-train-seed0-${attempt:0:8}"
extra=()
if [[ -n "$resume_step" ]]; then
  run_id="${run_id}-r${resume_step}"
  extra=(--set "checkpoint.resume_from=gs://rebecca_central1/qwen3vl-8b-geo3k-v4-v5p64-20261013/checkpoints" --set "checkpoint.resume_step=$resume_step")
fi
extra+=(--set "logging.wandb_run_id=$run_id" --set "logging.wandb_run_name=$run_id")
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=600 JAX_COORDINATOR_ADDRESS="$coordinator:8476" JAX_PROCESS_COUNT=8 JAX_PROCESS_ID="$worker" JAX_ENABLE_COMPILATION_CACHE=false
exec "$ROOT/venv/bin/python" -u "$ROOT/train_worker.py" "$worker" "$attempt" "${extra[@]}"
