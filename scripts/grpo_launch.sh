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
#   QWEN3VL_NUM_PROMPTS=2              QWEN3VL_NUM_GENERATIONS=4   (G >= 2)
#   QWEN3VL_MAX_STEPS=4               QWEN3VL_LR=1e-6             QWEN3VL_GRAD_CLIP=0
#   QWEN3VL_OVERFIT=0                 QWEN3VL_MAX_NEW_TOKENS=128  QWEN3VL_MAX_IMAGE_SIZE=512
#   QWEN3VL_TEMPERATURE=1.0           QWEN3VL_TOP_P=0.95          QWEN3VL_MESH_SHAPE=<NUM_WORKERS,CHIPS_PER_HOST>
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
QWEN3VL_VLLM_HBM="${QWEN3VL_VLLM_HBM:-0.3}"
QWEN3VL_DATASET="${QWEN3VL_DATASET:-HuggingFaceM4/ChartQA}"
QWEN3VL_DATASET_SPLIT="${QWEN3VL_DATASET_SPLIT:-train}"
QWEN3VL_MESH_SHAPE="${QWEN3VL_MESH_SHAPE:-${NUM_WORKERS},${CHIPS_PER_HOST}}"
QWEN3VL_NUM_PROMPTS="${QWEN3VL_NUM_PROMPTS:-2}"
QWEN3VL_NUM_GENERATIONS="${QWEN3VL_NUM_GENERATIONS:-4}"
QWEN3VL_MAX_NEW_TOKENS="${QWEN3VL_MAX_NEW_TOKENS:-128}"
QWEN3VL_MAX_SEQ_LEN="${QWEN3VL_MAX_SEQ_LEN:-1536}"
QWEN3VL_ROLLOUT_CACHE_SIZE="${QWEN3VL_ROLLOUT_CACHE_SIZE:-1536}"
QWEN3VL_ROLLOUT_PROMPT_LEN="${QWEN3VL_ROLLOUT_PROMPT_LEN:-768}"
QWEN3VL_MAX_IMAGE_SIZE="${QWEN3VL_MAX_IMAGE_SIZE:-512}"
QWEN3VL_LR="${QWEN3VL_LR:-1e-6}"
QWEN3VL_GRAD_CLIP="${QWEN3VL_GRAD_CLIP:-0}"
QWEN3VL_MAX_STEPS="${QWEN3VL_MAX_STEPS:-4}"
QWEN3VL_CKPT_EVERY_N_STEPS="${QWEN3VL_CKPT_EVERY_N_STEPS:-2}"
RUN_NAME="${RUN_NAME:-qwen3vl_${QWEN3VL_MODEL_SIZE}_chartqa_grpo}"

DATE_TIME_STR="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_ROOT="$BUCKET_MOUNT/tunix_runs/${RUN_NAME}/${DATE_TIME_STR}"
QWEN3VL_CKPT_DIR="${QWEN3VL_CKPT_DIR:-${RUN_ROOT}/checkpoints}"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-$(pwd)/logs/${DATE_TIME_STR}_${RUN_NAME}}"
REMOTE_LOG="/tmp/qwen3vl_grpo_run_$(whoami).log"
mkdir -p "$LOCAL_LOG_DIR"

echo "[grpo] TPU=$TPU_NAME zone=$ZONE  engine=$ENGINE  venv=$VENV_PYTHON"
echo "[grpo] model=$MODEL_DIR size=$QWEN3VL_MODEL_SIZE  mesh=$QWEN3VL_MESH_SHAPE"
echo "[grpo] N_prompts=$QWEN3VL_NUM_PROMPTS  G=$QWEN3VL_NUM_GENERATIONS  steps=$QWEN3VL_MAX_STEPS  lr=$QWEN3VL_LR  clip=$QWEN3VL_GRAD_CLIP  overfit=${QWEN3VL_OVERFIT:-0}"
echo "[grpo] lr_warmup_steps=${QWEN3VL_LR_WARMUP_STEPS:-0}  kl_coeff=${QWEN3VL_KL_COEFF:-0}  clip_eps=[${QWEN3VL_CLIP_EPS_LOW:-unset},${QWEN3VL_CLIP_EPS_HIGH:-unset}]  mini_batch_size=${QWEN3VL_MINI_BATCH_SIZE:-unset}"
echo "[grpo] ckpt=$QWEN3VL_CKPT_DIR"
echo "[grpo] jax_cache=$JAX_COMPILATION_CACHE_DIR  local_log=$LOCAL_LOG_DIR/launcher.log"

# Optional exports (only emitted when set) ------------------------------------
SYS_PROMPT_EXPORT=""
if [ -n "${QWEN3VL_SYSTEM_PROMPT:-}" ]; then
  SYS_PROMPT_EXPORT="export QWEN3VL_SYSTEM_PROMPT='${QWEN3VL_SYSTEM_PROMPT}';"
fi
RESUME_EXPORT_LINES=""
if [ -n "${QWEN3VL_RESUME_FROM:-}" ]; then
  RESUME_EXPORT_LINES="export QWEN3VL_RESUME_FROM='${QWEN3VL_RESUME_FROM}'; export QWEN3VL_RESUME_FROM_STEP='${QWEN3VL_RESUME_FROM_STEP:-}';"
  echo "[grpo] resume_from=$QWEN3VL_RESUME_FROM step=${QWEN3VL_RESUME_FROM_STEP:-}"
fi
CLIP_EXPORT_LINES=""
if [ -n "${QWEN3VL_CLIP_EPS_LOW:-}" ] || [ -n "${QWEN3VL_CLIP_EPS_HIGH:-}" ]; then
  CLIP_EXPORT_LINES="export QWEN3VL_CLIP_EPS_LOW='${QWEN3VL_CLIP_EPS_LOW:-}'; export QWEN3VL_CLIP_EPS_HIGH='${QWEN3VL_CLIP_EPS_HIGH:-}';"
  echo "[grpo] clip_eps_low=${QWEN3VL_CLIP_EPS_LOW:-} clip_eps_high=${QWEN3VL_CLIP_EPS_HIGH:-}"
fi
MINI_BATCH_EXPORT=""
if [ -n "${QWEN3VL_MINI_BATCH_SIZE:-}" ]; then
  MINI_BATCH_EXPORT="export QWEN3VL_MINI_BATCH_SIZE='${QWEN3VL_MINI_BATCH_SIZE}';"
  echo "[grpo] mini_batch_size=$QWEN3VL_MINI_BATCH_SIZE"
fi
ROLLOUT_BATCH_EXPORT=""
if [ -n "${QWEN3VL_ROLLOUT_BATCH_SIZE:-}" ]; then
  ROLLOUT_BATCH_EXPORT="export QWEN3VL_ROLLOUT_BATCH_SIZE='${QWEN3VL_ROLLOUT_BATCH_SIZE}';"
  echo "[grpo] rollout_batch_size=$QWEN3VL_ROLLOUT_BATCH_SIZE"
fi
# Only forward WANDB_API_KEY when it's set in the launch env; otherwise leave it
# unset on the workers so wandb falls back to ~/.netrc (from `wandb login` on
# worker 0). Forcing an empty value would clobber that netrc lookup.
WANDB_KEY_EXPORT=""
if [ -n "${WANDB_API_KEY:-}" ]; then
  WANDB_KEY_EXPORT="export WANDB_API_KEY='${WANDB_API_KEY}';"
  echo "[grpo] WANDB_API_KEY forwarded from launch env"
fi

REMOTE_CMD="set -euo pipefail; \
  export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1; \
  export QWEN3VL_MODEL_DIR='${MODEL_DIR}'; \
  export QWEN3VL_MODEL_SIZE='${QWEN3VL_MODEL_SIZE}'; \
  export QWEN3VL_ROLLOUT_ENGINE='${ENGINE}'; \
  export QWEN3VL_VLLM_HBM='${QWEN3VL_VLLM_HBM}'; \
  export QWEN3VL_VLLM_MAX_BATCHED_TOKENS='${QWEN3VL_VLLM_MAX_BATCHED_TOKENS:-16384}'; \
  export QWEN3VL_DATASET='${QWEN3VL_DATASET}'; \
  export QWEN3VL_DATASET_SPLIT='${QWEN3VL_DATASET_SPLIT}'; \
  export QWEN3VL_MESH_SHAPE='${QWEN3VL_MESH_SHAPE}'; \
  export QWEN3VL_NUM_PROMPTS='${QWEN3VL_NUM_PROMPTS}'; \
  export QWEN3VL_NUM_GENERATIONS='${QWEN3VL_NUM_GENERATIONS}'; \
  export QWEN3VL_MAX_NEW_TOKENS='${QWEN3VL_MAX_NEW_TOKENS}'; \
  export QWEN3VL_MAX_SEQ_LEN='${QWEN3VL_MAX_SEQ_LEN}'; \
  export QWEN3VL_ROLLOUT_CACHE_SIZE='${QWEN3VL_ROLLOUT_CACHE_SIZE}'; \
  export QWEN3VL_ROLLOUT_PROMPT_LEN='${QWEN3VL_ROLLOUT_PROMPT_LEN}'; \
  export QWEN3VL_MAX_IMAGE_SIZE='${QWEN3VL_MAX_IMAGE_SIZE}'; \
  export QWEN3VL_LR='${QWEN3VL_LR}'; \
  export QWEN3VL_GRAD_CLIP='${QWEN3VL_GRAD_CLIP}'; \
  export QWEN3VL_LR_WARMUP_STEPS='${QWEN3VL_LR_WARMUP_STEPS:-0}'; \
  export QWEN3VL_KL_COEFF='${QWEN3VL_KL_COEFF:-0}'; \
  export QWEN3VL_MAX_STEPS='${QWEN3VL_MAX_STEPS}'; \
  export QWEN3VL_CKPT_EVERY_N_STEPS='${QWEN3VL_CKPT_EVERY_N_STEPS}'; \
  export QWEN3VL_CKPT_MAX_TO_KEEP='${QWEN3VL_CKPT_MAX_TO_KEEP:-3}'; \
  export QWEN3VL_CKPT_DIR='${QWEN3VL_CKPT_DIR}'; \
  export HF_DATASETS_CACHE='${HF_DATASETS_CACHE}'; \
  export JAX_COMPILATION_CACHE_DIR='${JAX_COMPILATION_CACHE_DIR}'; \
  export QWEN3VL_OVERFIT='${QWEN3VL_OVERFIT:-0}'; \
  export QWEN3VL_TEMPERATURE='${QWEN3VL_TEMPERATURE:-1.0}'; \
  export QWEN3VL_TOP_P='${QWEN3VL_TOP_P:-0.95}'; \
  export QWEN3VL_ROLLOUT_FSDP='${QWEN3VL_ROLLOUT_FSDP:-0}'; \
  export XLA_FLAGS='${XLA_FLAGS:-}'; \
  export QWEN3VL_WANDB='${QWEN3VL_WANDB:-0}'; \
  ${WANDB_KEY_EXPORT} \
  export WANDB_PROJECT='${WANDB_PROJECT:-qwen3vl-grpo-verify}'; \
  export WANDB_ENTITY='${WANDB_ENTITY:-}'; \
  export WANDB_MODE='${WANDB_MODE:-online}'; \
  export RUN_NAME='${RUN_NAME:-qwen3vl-grpo}'; \
  ${SYS_PROMPT_EXPORT} \
  ${RESUME_EXPORT_LINES} \
  ${CLIP_EXPORT_LINES} \
  ${MINI_BATCH_EXPORT} \
  ${ROLLOUT_BATCH_EXPORT} \
  if [ -d '${REPO_DIR}' ]; then cd '${REPO_DIR}'; fi; \
  '${VENV_PYTHON}' -m qwen3vl.grpo_example > ${REMOTE_LOG} 2>&1; \
  exit_code=\$?; \
  echo \\\"[\$(hostname)] exit=\${exit_code}; log=${REMOTE_LOG}\\\"; \
  tail -40 ${REMOTE_LOG}; \
  exit \${exit_code}"

echo "[grpo] launching on all $NUM_WORKERS workers (batched ssh)"
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
  --worker=all --batch-size="$NUM_WORKERS" \
  --command="bash -lc \"${REMOTE_CMD}\"" \
  2>&1 | tee "$LOCAL_LOG_DIR/launcher.log"

echo "[grpo] done. checkpoints under: $QWEN3VL_CKPT_DIR"
