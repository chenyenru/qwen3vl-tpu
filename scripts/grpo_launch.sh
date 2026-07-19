#!/bin/bash
# ============================================================================
# grpo_launch.sh — shared launcher for multi-host Qwen3-VL GRPO on ChartQA.
# Don't call this directly; use run_rl_vanilla.sh or run_rl_vllm.sh, which set
# QWEN3VL_ROLLOUT_ENGINE and source this. Both rollout engines run on the SAME
# unified venv ($VENV) — see docs/ENVIRONMENTS.md.
#
# Fans the trainer (qwen3vl.grpo_example) out to ALL workers with pure-JAX
# multi-host (no Ray). Default mesh = (fsdp=NUM_WORKERS, tp=CHIPS_PER_HOST).
#
# Tunables (all optional; defaults match the proven smoke):
#   QWEN3VL_MODEL_SIZE=$MODEL_SIZE     QWEN3VL_ROLLOUT_ENGINE=vanilla|vllm
#   QWEN3VL_GRPO_SEMANTICS=legacy-v0|tunix-v1
#   QWEN3VL_NUM_PROMPTS=2              QWEN3VL_NUM_GENERATIONS=4   (G >= 2)
#   QWEN3VL_NUM_ITERATIONS=1           QWEN3VL_LOSS_AGG_MODE=sequence-mean-token-mean
#   QWEN3VL_TRAIN_MICRO_BATCH_SIZE=<global prompts>
#   QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE=<local completions>
#   QWEN3VL_MAX_STEPS=4               QWEN3VL_LR=1e-6             QWEN3VL_GRAD_CLIP=0
#   QWEN3VL_DISABLE_CHECKPOINTS=0      (smoke wrapper forces this to 1)
#   QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS=10  (0 disables sampled entropy)
#   QWEN3VL_OVERFIT=0                 QWEN3VL_MAX_NEW_TOKENS=128  QWEN3VL_MAX_IMAGE_SIZE=512
#   QWEN3VL_TEMPERATURE=1.0           QWEN3VL_TOP_P=0.95          QWEN3VL_TOP_K=-1
#   QWEN3VL_MESH_SHAPE=<NUM_WORKERS,CHIPS_PER_HOST>
#   QWEN3VL_VLLM_HBM=0.3              QWEN3VL_VLLM_MAX_BATCHED_TOKENS=16384  (vLLM engine only)
#   RUN_NAME=qwen3vl_<size>_chartqa_grpo
#   QWEN3VL_RESUME_FROM=<ckpt mgr dir>  QWEN3VL_RESUME_FROM_STEP=<int>
# ============================================================================
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

ENGINE="${QWEN3VL_ROLLOUT_ENGINE:-vanilla}"
# Where this repo's checkout lives on each worker. Defaults to
# $REPO_ROOT/qwen3vl-tpu (where setup_env.sh clones it); override REPO_DIR in
# config.sh if yours lives elsewhere. qwen3vl is editable-installed in $VENV,
# so it's importable regardless — the cd below is best-effort and skipped if
# the dir is absent.
REPO_DIR="${REPO_DIR:-$REPO_ROOT/qwen3vl-tpu}"

# --- knobs (defaults match the proven smoke) --------------------------------
QWEN3VL_MODEL_SIZE="${QWEN3VL_MODEL_SIZE:-$MODEL_SIZE}"
QWEN3VL_MODEL_DIR="${QWEN3VL_MODEL_DIR:-$MODEL_DIR}"
QWEN3VL_GRPO_SEMANTICS="${QWEN3VL_GRPO_SEMANTICS:-legacy-v0}"
QWEN3VL_VLLM_HBM="${QWEN3VL_VLLM_HBM:-0.3}"
QWEN3VL_DATASET="${QWEN3VL_DATASET:-HuggingFaceM4/ChartQA}"
QWEN3VL_DATASET_SPLIT="${QWEN3VL_DATASET_SPLIT:-train}"
QWEN3VL_MESH_SHAPE="${QWEN3VL_MESH_SHAPE:-${NUM_WORKERS},${CHIPS_PER_HOST}}"
QWEN3VL_NUM_PROMPTS="${QWEN3VL_NUM_PROMPTS:-2}"
QWEN3VL_NUM_GENERATIONS="${QWEN3VL_NUM_GENERATIONS:-4}"
QWEN3VL_NUM_ITERATIONS="${QWEN3VL_NUM_ITERATIONS:-1}"
QWEN3VL_MAX_NEW_TOKENS="${QWEN3VL_MAX_NEW_TOKENS:-128}"
QWEN3VL_MAX_SEQ_LEN="${QWEN3VL_MAX_SEQ_LEN:-1536}"
QWEN3VL_ROLLOUT_CACHE_SIZE="${QWEN3VL_ROLLOUT_CACHE_SIZE:-1536}"
QWEN3VL_ROLLOUT_PROMPT_LEN="${QWEN3VL_ROLLOUT_PROMPT_LEN:-768}"
QWEN3VL_MAX_IMAGE_SIZE="${QWEN3VL_MAX_IMAGE_SIZE:-512}"
QWEN3VL_LR="${QWEN3VL_LR:-1e-6}"
QWEN3VL_GRAD_CLIP="${QWEN3VL_GRAD_CLIP:-0}"
QWEN3VL_GRAD_ACCUM_STEPS="${QWEN3VL_GRAD_ACCUM_STEPS:-1}"
QWEN3VL_FORMAT_REWARD="${QWEN3VL_FORMAT_REWARD:-0.1}"
QWEN3VL_MAX_STEPS="${QWEN3VL_MAX_STEPS:-4}"
QWEN3VL_CKPT_EVERY_N_STEPS="${QWEN3VL_CKPT_EVERY_N_STEPS:-2}"
QWEN3VL_DISABLE_CHECKPOINTS="${QWEN3VL_DISABLE_CHECKPOINTS:-0}"
RUN_NAME="${RUN_NAME:-qwen3vl_${QWEN3VL_MODEL_SIZE}_chartqa_grpo}"
QWEN3VL_RUN_ID="${QWEN3VL_RUN_ID:-$RUN_NAME}"

DATE_TIME_STR="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_ROOT="$BUCKET_MOUNT/tunix_runs/${RUN_NAME}/${DATE_TIME_STR}"
QWEN3VL_CKPT_DIR="${QWEN3VL_CKPT_DIR:-${RUN_ROOT}/checkpoints}"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-$(pwd)/logs/${DATE_TIME_STR}_${RUN_NAME}}"
REMOTE_LOG="/tmp/qwen3vl_grpo_run_$(whoami).log"
mkdir -p "$LOCAL_LOG_DIR"

echo "[grpo] TPU=$TPU_NAME zone=$ZONE  engine=$ENGINE  venv=$VENV_PYTHON"
echo "[grpo] model=$QWEN3VL_MODEL_DIR size=$QWEN3VL_MODEL_SIZE  mesh=$QWEN3VL_MESH_SHAPE"
echo "[grpo] semantics=$QWEN3VL_GRPO_SEMANTICS  iterations=$QWEN3VL_NUM_ITERATIONS  loss_agg=${QWEN3VL_LOSS_AGG_MODE:-auto}"
echo "[grpo] N_prompts=$QWEN3VL_NUM_PROMPTS  G=$QWEN3VL_NUM_GENERATIONS  steps=$QWEN3VL_MAX_STEPS  lr=$QWEN3VL_LR  clip=$QWEN3VL_GRAD_CLIP  overfit=${QWEN3VL_OVERFIT:-0}"
echo "[grpo] lr_warmup_steps=${QWEN3VL_LR_WARMUP_STEPS:-0}  kl_coeff=${QWEN3VL_KL_COEFF:-0}  clip_eps=[${QWEN3VL_CLIP_EPS_LOW:-unset},${QWEN3VL_CLIP_EPS_HIGH:-unset}]  mini_batch_size=${QWEN3VL_MINI_BATCH_SIZE:-unset}  grad_accum=${QWEN3VL_GRAD_ACCUM_STEPS}"
echo "[grpo] format_reward_weight=$QWEN3VL_FORMAT_REWARD  run_id=$QWEN3VL_RUN_ID  wandb_id=${WANDB_RUN_ID:-unset}  wandb_resume=${WANDB_RESUME:-allow}"
echo "[grpo] ckpt=$QWEN3VL_CKPT_DIR"
echo "[grpo] checkpointing_disabled=$QWEN3VL_DISABLE_CHECKPOINTS"
echo "[grpo] wandb=${QWEN3VL_WANDB:-0} entropy_every_n_rollouts=${QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS:-10}"
echo "[grpo] jax_cache=$JAX_COMPILATION_CACHE_DIR  local_log=$LOCAL_LOG_DIR/launcher.log"

# Keep the TPU monitor stack armed for every launcher-driven run. Each worker
# gets its own device/OOM/process-death guard against its worker-local log and
# local HBM/RAM. Worker 0 additionally coordinates the pod-wide silence guard
# and pre-kill all-worker py-spy capture. Any guard breach tears down the
# trainer on every worker.
if [ "${QWEN3VL_START_GRPOMON:-1}" = "1" ]; then
  RUN_SAFE="${RUN_NAME//[^A-Za-z0-9_.-]/_}"
  MONITOR_DIR="$LOCAL_LOG_DIR/grpomon"
  REMOTE_MONITOR_DIR="/tmp/qwen3vl_grpomon_${DATE_TIME_STR}_${RUN_SAFE}"
  mkdir -p "$MONITOR_DIR" "$HOME/.grpomon"

  # Restart old monitors so they watch this run's fresh log rather than a
  # stale path from a previous launch. Patterns are anchored to the script
  # process itself, not this wrapper command line.
  if [ "${QWEN3VL_RESTART_GRPOMON:-1}" = "1" ]; then
    for pat in \
      '^bash .*/device_watchdog[.]sh$' \
      '^bash .*/grpo_worker_watchdog[.]sh$' \
      '^bash .*/stall_watchdog[.]sh$' \
      '^bash .*/pyspy_on_stall[.]sh$'; do
      while read -r pid; do
        [ -n "$pid" ] && kill "$pid" >/dev/null 2>&1 || true
      done < <(pgrep -f "$pat" 2>/dev/null || true)
    done
  fi

  # Arm a device/OOM guard on every worker. Worker homes and /tmp are not
  # shared, so each process must read its own trainer log and sample its own
  # chips. Treat a failure to arm even one guard as a launch failure.
  REMOTE_DEVICE_MONITOR_CMD="set -uo pipefail; \
    mkdir -p '${REMOTE_MONITOR_DIR}'; \
    while read -r pid; do [ -n \"\$pid\" ] && kill \"\$pid\" >/dev/null 2>&1 || true; done < <(pgrep -f '^bash .*/grpo_worker_watchdog[.]sh$' 2>/dev/null || true); \
    nohup env LOG='${REMOTE_LOG}' WD_LOG='${REMOTE_MONITOR_DIR}/device_watchdog.out' \
      TPU_NAME='${TPU_NAME}' ZONE='${ZONE}' NUM_WORKERS='${NUM_WORKERS}' \
      bash '${REPO_DIR}/scripts/grpo_worker_watchdog.sh' >/dev/null 2>&1 & \
    monitor_pid=\$!; \
    sleep 1; \
    kill -0 \"\$monitor_pid\"; \
    echo \"[grpomon] host=\$(hostname) device_watchdog_pid=\$monitor_pid log=${REMOTE_MONITOR_DIR}/device_watchdog.out\""
  REMOTE_DEVICE_MONITOR_SHELL=$(printf 'bash -lc %q' "$REMOTE_DEVICE_MONITOR_CMD")
  echo "[grpo] arming per-worker device/OOM guards"
  if ! gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
      --worker=all --batch-size="$NUM_WORKERS" \
      --command="$REMOTE_DEVICE_MONITOR_SHELL"; then
    echo "[grpo] failed to arm grpomon device guard on every worker; aborting" >&2
    exit 3
  fi

  nohup env LOG="$REMOTE_LOG" WD_LOG="$MONITOR_DIR/stall_watchdog.out" \
    STALL_SECS="${QWEN3VL_STALL_WATCHDOG_SECS:-2700}" \
    TPU_NAME="$TPU_NAME" ZONE="$ZONE" NUM_WORKERS="$NUM_WORKERS" \
    bash "$HOME/.grpomon/stall_watchdog.sh" >/dev/null 2>&1 &
  STALL_WATCHDOG_PID=$!

  nohup env LOG="$REMOTE_LOG" \
    SILENT_SECS="${QWEN3VL_PYSPY_SILENT_SECS:-720}" \
    OUT="$HOME/.grpomon/pyspy_${DATE_TIME_STR}_${RUN_SAFE}" \
    TPU_NAME="$TPU_NAME" ZONE="$ZONE" NUM_WORKERS="$NUM_WORKERS" \
    bash "$HOME/.grpomon/pyspy_on_stall.sh" >"$MONITOR_DIR/pyspy_on_stall.out" 2>&1 &
  PYSPY_WATCHDOG_PID=$!

  echo "[grpo] grpomon monitors started: device=all-workers stall=$STALL_WATCHDOG_PID pyspy=$PYSPY_WATCHDOG_PID"
  echo "[grpo] grpomon logs: coordinator=$MONITOR_DIR per-worker=$REMOTE_MONITOR_DIR"
else
  echo "[grpo] grpomon monitors disabled (QWEN3VL_START_GRPOMON=0)"
fi

# Optional exports (only emitted when set) ------------------------------------
SYS_PROMPT_EXPORT=""
if [ -n "${QWEN3VL_SYSTEM_PROMPT:-}" ]; then
  SYS_PROMPT_EXPORT="export QWEN3VL_SYSTEM_PROMPT='${QWEN3VL_SYSTEM_PROMPT}';"
fi
RESUME_EXPORT_LINES=""
if [ -n "${QWEN3VL_RESUME_FROM:-}" ]; then
  RESUME_EXPORT_LINES="export QWEN3VL_RESUME_FROM='${QWEN3VL_RESUME_FROM}'; export QWEN3VL_RESUME_FROM_STEP='${QWEN3VL_RESUME_FROM_STEP:-}'; export QWEN3VL_RESUME_OPTIMIZER='${QWEN3VL_RESUME_OPTIMIZER:-0}'; export QWEN3VL_RESUME_UPDATE_COUNT='${QWEN3VL_RESUME_UPDATE_COUNT:-}';"
  echo "[grpo] resume_from=$QWEN3VL_RESUME_FROM step=${QWEN3VL_RESUME_FROM_STEP:-} optimizer=${QWEN3VL_RESUME_OPTIMIZER:-0} update_count=${QWEN3VL_RESUME_UPDATE_COUNT:-auto}"
fi
CLIP_EXPORT_LINES=""
if [ -n "${QWEN3VL_CLIP_EPS_LOW:-}" ] || [ -n "${QWEN3VL_CLIP_EPS_HIGH:-}" ]; then
  CLIP_EXPORT_LINES="export QWEN3VL_CLIP_EPS_LOW='${QWEN3VL_CLIP_EPS_LOW:-}'; export QWEN3VL_CLIP_EPS_HIGH='${QWEN3VL_CLIP_EPS_HIGH:-}';"
  echo "[grpo] clip_eps_low=${QWEN3VL_CLIP_EPS_LOW:-} clip_eps_high=${QWEN3VL_CLIP_EPS_HIGH:-}"
fi
KL_EXPORT=""
if [ -n "${QWEN3VL_KL_COEFF:-}" ]; then
  KL_EXPORT="export QWEN3VL_KL_COEFF='${QWEN3VL_KL_COEFF}';"
fi
MINI_BATCH_EXPORT=""
if [ -n "${QWEN3VL_MINI_BATCH_SIZE:-}" ]; then
  MINI_BATCH_EXPORT="export QWEN3VL_MINI_BATCH_SIZE='${QWEN3VL_MINI_BATCH_SIZE}';"
  echo "[grpo] mini_batch_size=$QWEN3VL_MINI_BATCH_SIZE"
fi
TUNIX_BATCH_EXPORTS=""
for name in \
  QWEN3VL_TRAIN_MICRO_BATCH_SIZE \
  QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE \
  QWEN3VL_LOSS_AGG_MODE \
  QWEN3VL_DATA_SHUFFLE_SEED; do
  if [ -n "${!name:-}" ]; then
    TUNIX_BATCH_EXPORTS="${TUNIX_BATCH_EXPORTS} export ${name}='${!name}';"
    echo "[grpo] ${name}=${!name}"
  fi
done
ROLLOUT_BATCH_EXPORT=""
if [ -n "${QWEN3VL_ROLLOUT_BATCH_SIZE:-}" ]; then
  ROLLOUT_BATCH_EXPORT="export QWEN3VL_ROLLOUT_BATCH_SIZE='${QWEN3VL_ROLLOUT_BATCH_SIZE}';"
  echo "[grpo] rollout_batch_size=$QWEN3VL_ROLLOUT_BATCH_SIZE"
fi
DEBUG_EXPORT_LINES=""
for name in \
  QWEN3VL_DUMP_ROLLOUT_INPUTS \
  QWEN3VL_DISABLE_CHUNKED_PREFILL \
  QWEN3VL_PREFILL_CHUNK_SIZE \
  QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS \
  QWEN3VL_ROLLOUT_HEARTBEAT_SEC \
  QWEN3VL_SAFETENSORS_LEAF_LOG; do
  if [ -n "${!name:-}" ]; then
    DEBUG_EXPORT_LINES="${DEBUG_EXPORT_LINES} export ${name}='${!name}';"
    echo "[grpo] ${name}=${!name}"
  fi
done
# Only forward WANDB_API_KEY when it's set in the launch env; otherwise leave it
# unset on the workers so wandb falls back to ~/.netrc (from `wandb login` on
# worker 0). Forcing an empty value would clobber that netrc lookup.
WANDB_KEY_EXPORT=""
if [ -n "${WANDB_API_KEY:-}" ]; then
  WANDB_KEY_EXPORT="export WANDB_API_KEY='${WANDB_API_KEY}';"
  echo "[grpo] WANDB_API_KEY forwarded from launch env"
fi

REMOTE_CMD="set -uo pipefail; \
  if [ ! -r '${QWEN3VL_MODEL_DIR}/config.json' ]; then echo '[grpo] model config preflight failed: ${QWEN3VL_MODEL_DIR}' >&2; exit 2; fi; \
  if [ ! -r '${QWEN3VL_MODEL_DIR}/model.safetensors.index.json' ] && [ ! -r '${QWEN3VL_MODEL_DIR}/model.safetensors' ]; then echo '[grpo] model weights preflight failed: ${QWEN3VL_MODEL_DIR}' >&2; exit 2; fi; \
  export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1; \
  export QWEN3VL_MODEL_DIR='${QWEN3VL_MODEL_DIR}'; \
  export QWEN3VL_MODEL_SIZE='${QWEN3VL_MODEL_SIZE}'; \
  export QWEN3VL_GRPO_SEMANTICS='${QWEN3VL_GRPO_SEMANTICS}'; \
  export QWEN3VL_ROLLOUT_ENGINE='${ENGINE}'; \
  export QWEN3VL_VLLM_HBM='${QWEN3VL_VLLM_HBM}'; \
  export QWEN3VL_VLLM_MAX_BATCHED_TOKENS='${QWEN3VL_VLLM_MAX_BATCHED_TOKENS:-16384}'; \
  export QWEN3VL_DATASET='${QWEN3VL_DATASET}'; \
  export QWEN3VL_DATASET_SPLIT='${QWEN3VL_DATASET_SPLIT}'; \
  export QWEN3VL_MESH_SHAPE='${QWEN3VL_MESH_SHAPE}'; \
  export QWEN3VL_NUM_PROMPTS='${QWEN3VL_NUM_PROMPTS}'; \
  export QWEN3VL_NUM_GENERATIONS='${QWEN3VL_NUM_GENERATIONS}'; \
  export QWEN3VL_NUM_ITERATIONS='${QWEN3VL_NUM_ITERATIONS}'; \
  export QWEN3VL_MAX_NEW_TOKENS='${QWEN3VL_MAX_NEW_TOKENS}'; \
  export QWEN3VL_MAX_SEQ_LEN='${QWEN3VL_MAX_SEQ_LEN}'; \
  export QWEN3VL_ROLLOUT_CACHE_SIZE='${QWEN3VL_ROLLOUT_CACHE_SIZE}'; \
  export QWEN3VL_ROLLOUT_PROMPT_LEN='${QWEN3VL_ROLLOUT_PROMPT_LEN}'; \
  export QWEN3VL_MAX_IMAGE_SIZE='${QWEN3VL_MAX_IMAGE_SIZE}'; \
  export QWEN3VL_LR='${QWEN3VL_LR}'; \
  export QWEN3VL_GRAD_CLIP='${QWEN3VL_GRAD_CLIP}'; \
  export QWEN3VL_GRAD_ACCUM_STEPS='${QWEN3VL_GRAD_ACCUM_STEPS}'; \
  export QWEN3VL_FORMAT_REWARD='${QWEN3VL_FORMAT_REWARD}'; \
  export QWEN3VL_LR_WARMUP_STEPS='${QWEN3VL_LR_WARMUP_STEPS:-0}'; \
  ${KL_EXPORT} \
  export QWEN3VL_MAX_STEPS='${QWEN3VL_MAX_STEPS}'; \
  export QWEN3VL_CKPT_EVERY_N_STEPS='${QWEN3VL_CKPT_EVERY_N_STEPS}'; \
  export QWEN3VL_DISABLE_CHECKPOINTS='${QWEN3VL_DISABLE_CHECKPOINTS}'; \
  export QWEN3VL_CKPT_MAX_TO_KEEP='${QWEN3VL_CKPT_MAX_TO_KEEP:-3}'; \
  export QWEN3VL_CKPT_DIR='${QWEN3VL_CKPT_DIR}'; \
  export HF_DATASETS_CACHE='${HF_DATASETS_CACHE}'; \
  export JAX_COMPILATION_CACHE_DIR='${JAX_COMPILATION_CACHE_DIR}'; \
  export QWEN3VL_OVERFIT='${QWEN3VL_OVERFIT:-0}'; \
  export QWEN3VL_TEMPERATURE='${QWEN3VL_TEMPERATURE:-1.0}'; \
  export QWEN3VL_TOP_P='${QWEN3VL_TOP_P:-0.95}'; \
  export QWEN3VL_TOP_K='${QWEN3VL_TOP_K:--1}'; \
  export QWEN3VL_ROLLOUT_FSDP='${QWEN3VL_ROLLOUT_FSDP:-0}'; \
  export XLA_FLAGS='${XLA_FLAGS:-}'; \
  export QWEN3VL_WANDB='${QWEN3VL_WANDB:-0}'; \
  export QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS='${QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS:-10}'; \
  ${WANDB_KEY_EXPORT} \
  export WANDB_PROJECT='${WANDB_PROJECT:-qwen3vl-grpo-verify}'; \
  export WANDB_ENTITY='${WANDB_ENTITY:-}'; \
  export WANDB_MODE='${WANDB_MODE:-online}'; \
  export WANDB_RUN_ID='${WANDB_RUN_ID:-}'; \
  export WANDB_RESUME='${WANDB_RESUME:-allow}'; \
  export RUN_NAME='${RUN_NAME:-qwen3vl-grpo}'; \
  export QWEN3VL_RUN_ID='${QWEN3VL_RUN_ID}'; \
  ${SYS_PROMPT_EXPORT} \
  ${RESUME_EXPORT_LINES} \
  ${CLIP_EXPORT_LINES} \
  ${MINI_BATCH_EXPORT} \
  ${TUNIX_BATCH_EXPORTS} \
  ${ROLLOUT_BATCH_EXPORT} \
  ${DEBUG_EXPORT_LINES} \
  if [ -d '${REPO_DIR}' ]; then cd '${REPO_DIR}'; fi; \
  set +e; \
  '${VENV_PYTHON}' -m qwen3vl.grpo_example > ${REMOTE_LOG} 2>&1; \
  exit_code=\$?; \
  echo \"[\$(hostname)] exit=\${exit_code}; log=${REMOTE_LOG}\"; \
  tail -40 ${REMOTE_LOG} || true; \
  exit \${exit_code}"

echo "[grpo] launching on all $NUM_WORKERS workers (batched ssh)"
REMOTE_SHELL_CMD=$(printf 'bash -lc %q' "$REMOTE_CMD")
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
  --worker=all --batch-size="$NUM_WORKERS" \
  --command="$REMOTE_SHELL_CMD" \
  2>&1 | tee "$LOCAL_LOG_DIR/launcher.log"

echo "[grpo] done. checkpoints under: $QWEN3VL_CKPT_DIR"
