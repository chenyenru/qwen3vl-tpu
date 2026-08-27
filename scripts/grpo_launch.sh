#!/bin/bash
# ============================================================================
# grpo_launch.sh — shared launcher for multi-host Qwen3-VL GRPO on ChartQA.
# The supported entry point is run_rl_vanilla.sh. The vLLM branches below are
# retained only for provenance; they are known-buggy and unsupported.
#
# Fans the trainer (qwen3vl.grpo) out to ALL workers with pure-JAX
# multi-host (no Ray). Default mesh = (fsdp=NUM_WORKERS, tp=CHIPS_PER_HOST).
#
# Common vanilla overrides:
#   QWEN3VL_MODEL_SIZE=$MODEL_SIZE     QWEN3VL_ROLLOUT_ENGINE=vanilla
#   QWEN3VL_NUM_PROMPTS=2              QWEN3VL_NUM_GENERATIONS=4   (G >= 2)
#   QWEN3VL_NUM_ITERATIONS=1           QWEN3VL_LOSS_AGG_MODE=sequence-mean-token-mean
#   QWEN3VL_TRAIN_MICRO_BATCH_SIZE=<global prompts>
#   QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE=<local completions>
#   QWEN3VL_DATA_SHUFFLE_SEED=<uint32>  (prompt epochs + logical train chunks)
#   QWEN3VL_TRAIN_SEQ_LEN_BUCKETS=auto|1024,1536,...,<MAX_SEQ_LEN>
#   QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE=6144,17152  (diagnostic-only)
#   QWEN3VL_MAX_STEPS=4               QWEN3VL_LR=1e-6
#   QWEN3VL_WEIGHT_DECAY=1e-4         QWEN3VL_GRAD_CLIP=0
#   QWEN3VL_CLIP_RATIO_C=<optional>    QWEN3VL_ADVANTAGE_EPSILON=1e-4
#   QWEN3VL_REWARD_ALPHA=0.2          (answer=1-alpha, format=alpha)
#   QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH=0  (generated tokens; 0 disables)
#   QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY=1.0
#   QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH=<MAX_NEW_TOKENS>
#   QWEN3VL_DISABLE_CHECKPOINTS=0      (smoke wrapper forces this to 1)
#   QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS=10  (0 disables sampled entropy)
#   QWEN3VL_OVERFIT=0                 QWEN3VL_MAX_NEW_TOKENS=128  QWEN3VL_MAX_IMAGE_SIZE=512
#   QWEN3VL_MAX_IMAGE_PIXELS=<side^2> (smart-resize area cap; Vero uses 16777216)
#   QWEN3VL_EXPECTED_RUNTIME_FINGERPRINT=<64-hex> (optional fail-closed gate)
#   QWEN3VL_FORCED_VISION_LENGTH=<patches> QWEN3VL_FORCED_VISION_WINDOWS=<cu cap>
#   QWEN3VL_FORCED_VISION_HW=<positional entries>  (vanilla; set all three)
#   QWEN3VL_TEMPERATURE=1.0           QWEN3VL_TOP_P=0.95          QWEN3VL_TOP_K=-1
#   QWEN3VL_MESH_SHAPE=<NUM_WORKERS,CHIPS_PER_HOST>
#   QWEN3VL_PERSISTENT_COMPILATION_CACHE=1 (process-isolated bucket cache)
#   RUN_NAME=qwen3vl_<size>_chartqa_grpo
#   QWEN3VL_RESUME_FROM=<ckpt mgr dir>  QWEN3VL_RESUME_FROM_STEP=<int>
#   QWEN3VL_WANDB_REWIND=1  (explicitly truncate same-run history to resume step)
# W&B identity is stored in the checkpoint directory. RUN_NAME is never used
# as a resume id; leave WANDB_RUN_ID and WANDB_RESUME unset for normal use.
# ============================================================================
set -euo pipefail
DEFAULT_CONFIG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"
source "${QWEN3VL_CONFIG_FILE:-$DEFAULT_CONFIG}"

# Do this before the first subprocess. W&B runs only on process 0 and reads
# that worker's ~/.netrc; no gcloud, preflight, monitor, or trainer command
# may inherit a credential from the launch shell.
if [ -n "${WANDB_API_KEY:-}" ]; then
  echo "[grpo] WANDB_API_KEY is not forwarded; using worker credential files"
  unset WANDB_API_KEY
fi
if [ -n "${WANDB_IDENTITY_TOKEN_FILE:-}" ]; then
  echo "[grpo] WANDB_IDENTITY_TOKEN_FILE is not forwarded"
  unset WANDB_IDENTITY_TOKEN_FILE
fi

ENGINE="${QWEN3VL_ROLLOUT_ENGINE:-vanilla}"
# Where this repo's checkout lives on each worker. Defaults to
# $REPO_ROOT/qwen3vl-tpu (where setup_env.sh clones it); override REPO_DIR in
# config.sh if yours lives elsewhere. qwen3vl is editable-installed in $VENV,
# so it's importable regardless — the cd below is best-effort and skipped if
# the dir is absent.
REPO_DIR="${REPO_DIR:-$REPO_ROOT/qwen3vl-tpu}"
CONTROLLER_REPO_DIR="${QWEN3VL_CONTROLLER_REPO_DIR:-$REPO_DIR}"

# --- knobs (defaults match the proven smoke) --------------------------------
QWEN3VL_MODEL_SIZE="${QWEN3VL_MODEL_SIZE:-$MODEL_SIZE}"
QWEN3VL_MODEL_DIR="${QWEN3VL_MODEL_DIR:-$MODEL_DIR}"
QWEN3VL_VLLM_HBM="${QWEN3VL_VLLM_HBM:-0.3}"
QWEN3VL_DATASET="${QWEN3VL_DATASET:-HuggingFaceM4/ChartQA}"
QWEN3VL_DATASET_SPLIT="${QWEN3VL_DATASET_SPLIT:-train}"
QWEN3VL_DATASET_TASK="${QWEN3VL_DATASET_TASK:-chartqa}"
QWEN3VL_CHARTQAPRO_PARTITION="${QWEN3VL_CHARTQAPRO_PARTITION:-all}"
QWEN3VL_CHARTQAPRO_TRAIN_FRACTION="${QWEN3VL_CHARTQAPRO_TRAIN_FRACTION:-0.8}"
QWEN3VL_CHARTQAPRO_SPLIT_SEED="${QWEN3VL_CHARTQAPRO_SPLIT_SEED:-42}"
QWEN3VL_MESH_SHAPE="${QWEN3VL_MESH_SHAPE:-${NUM_WORKERS},${CHIPS_PER_HOST}}"
QWEN3VL_NUM_PROMPTS="${QWEN3VL_NUM_PROMPTS:-2}"
QWEN3VL_NUM_GENERATIONS="${QWEN3VL_NUM_GENERATIONS:-4}"
QWEN3VL_NUM_ITERATIONS="${QWEN3VL_NUM_ITERATIONS:-1}"
QWEN3VL_MAX_NEW_TOKENS="${QWEN3VL_MAX_NEW_TOKENS:-128}"
QWEN3VL_MAX_SEQ_LEN="${QWEN3VL_MAX_SEQ_LEN:-1536}"
QWEN3VL_ROLLOUT_CACHE_SIZE="${QWEN3VL_ROLLOUT_CACHE_SIZE:-1536}"
QWEN3VL_ROLLOUT_PROMPT_LEN="${QWEN3VL_ROLLOUT_PROMPT_LEN:-768}"
QWEN3VL_MAX_IMAGE_SIZE="${QWEN3VL_MAX_IMAGE_SIZE:-512}"
QWEN3VL_MAX_IMAGE_PIXELS="${QWEN3VL_MAX_IMAGE_PIXELS:-$((QWEN3VL_MAX_IMAGE_SIZE * QWEN3VL_MAX_IMAGE_SIZE))}"
QWEN3VL_LR="${QWEN3VL_LR:-1e-6}"
QWEN3VL_WEIGHT_DECAY="${QWEN3VL_WEIGHT_DECAY:-1e-4}"
QWEN3VL_GRAD_CLIP="${QWEN3VL_GRAD_CLIP:-0}"
QWEN3VL_CLIP_EPS_LOW="${QWEN3VL_CLIP_EPS_LOW:-0.2}"
QWEN3VL_CLIP_EPS_HIGH="${QWEN3VL_CLIP_EPS_HIGH:-$QWEN3VL_CLIP_EPS_LOW}"
QWEN3VL_CLIP_RATIO_C="${QWEN3VL_CLIP_RATIO_C:-}"
QWEN3VL_ADVANTAGE_EPSILON="${QWEN3VL_ADVANTAGE_EPSILON:-1e-4}"
QWEN3VL_KL_COEFF="${QWEN3VL_KL_COEFF:-0.04}"
QWEN3VL_LOSS_AGG_MODE="${QWEN3VL_LOSS_AGG_MODE:-sequence-mean-token-mean}"
legacy_format_reward_var=QWEN3VL_FORMAT_"REWARD"
if [[ -v $legacy_format_reward_var ]]; then
  echo "[grpo] the legacy format-reward control was removed; set QWEN3VL_REWARD_ALPHA in [0,1]" >&2
  exit 2
fi
QWEN3VL_REWARD_ALPHA="${QWEN3VL_REWARD_ALPHA:-0.2}"
QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH="${QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH:-0}"
QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY="${QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY:-1.0}"
QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH="${QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH:-$QWEN3VL_MAX_NEW_TOKENS}"
QWEN3VL_MAX_STEPS="${QWEN3VL_MAX_STEPS:-4}"
QWEN3VL_CKPT_EVERY_N_STEPS="${QWEN3VL_CKPT_EVERY_N_STEPS:-2}"
QWEN3VL_DISABLE_CHECKPOINTS="${QWEN3VL_DISABLE_CHECKPOINTS:-0}"
QWEN3VL_SSH_BATCH_SIZE="${QWEN3VL_SSH_BATCH_SIZE:-$NUM_WORKERS}"
RUN_NAME="${RUN_NAME:-qwen3vl_${QWEN3VL_MODEL_SIZE}_chartqa_grpo}"
QWEN3VL_RUN_ID="${QWEN3VL_RUN_ID:-$RUN_NAME}"
JAX_ENABLE_COMPILATION_CACHE="${JAX_ENABLE_COMPILATION_CACHE:-false}"
QWEN3VL_PERSISTENT_COMPILATION_CACHE="${QWEN3VL_PERSISTENT_COMPILATION_CACHE:-0}"
QWEN3VL_JAX_CACHE_BUCKET_ROOT="${QWEN3VL_JAX_CACHE_BUCKET_ROOT:-$JAX_COMPILATION_CACHE_DIR}"
QWEN3VL_CACHE_TPU_TYPE="${QWEN3VL_CACHE_TPU_TYPE:-unknown}"
QWEN3VL_CACHE_SYNC_INTERVAL_SECONDS="${QWEN3VL_CACHE_SYNC_INTERVAL_SECONDS:-120}"
if [ "$QWEN3VL_PERSISTENT_COMPILATION_CACHE" = 1 ]; then
  case "$QWEN3VL_JAX_CACHE_BUCKET_ROOT" in
    gs://*) ;;
    *)
      echo "[grpo] persistent cache root must be a gs:// URI" >&2
      exit 2
      ;;
  esac
fi

# Resolve fixed vision caps from the configured maximum image area for the
# vanilla rollout unless the caller supplied explicit values. ChartQA uses a
# fixed square; Vero preserves aspect ratio and lets Qwen smart-resize under
# this area cap.
# Qwen3-VL uses 16x16 spatial patches; cu_seqlens has one frame boundary per
# image, plus one extra isolated padding window required by pad_vision_inputs.
if [ "$ENGINE" = "vanilla" ]; then
  if [ $((QWEN3VL_MAX_IMAGE_SIZE % 16)) -ne 0 ]; then
    echo "[grpo] QWEN3VL_MAX_IMAGE_SIZE must be divisible by 16 for automatic vision caps" >&2
    exit 2
  fi
  VISION_CAP_COUNT=0
  for name in QWEN3VL_FORCED_VISION_LENGTH QWEN3VL_FORCED_VISION_WINDOWS QWEN3VL_FORCED_VISION_HW; do
    [ -n "${!name:-}" ] && VISION_CAP_COUNT=$((VISION_CAP_COUNT + 1))
  done
  if [ "$VISION_CAP_COUNT" -ne 0 ] && [ "$VISION_CAP_COUNT" -ne 3 ]; then
    echo "[grpo] all three QWEN3VL_FORCED_VISION_* caps must be set together" >&2
    exit 2
  fi
  if [ "$VISION_CAP_COUNT" -eq 0 ]; then
    VISION_ROLLOUT_BATCH="${QWEN3VL_ROLLOUT_BATCH_SIZE:-$((QWEN3VL_NUM_PROMPTS * QWEN3VL_NUM_GENERATIONS))}"
    VISION_PATCHES_PER_IMAGE=$(((QWEN3VL_MAX_IMAGE_PIXELS + 255) / 256))
    QWEN3VL_FORCED_VISION_LENGTH=$((VISION_ROLLOUT_BATCH * VISION_PATCHES_PER_IMAGE))
    QWEN3VL_FORCED_VISION_WINDOWS=$((VISION_ROLLOUT_BATCH + 1))
    QWEN3VL_FORCED_VISION_HW="$QWEN3VL_FORCED_VISION_LENGTH"
  fi
fi

DATE_TIME_STR="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_ROOT="$BUCKET_MOUNT/tunix_runs/${RUN_NAME}/${DATE_TIME_STR}"
QWEN3VL_CKPT_DIR="${QWEN3VL_CKPT_DIR:-${RUN_ROOT}/checkpoints}"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-$(pwd)/logs/${DATE_TIME_STR}_${RUN_NAME}}"
RUN_SAFE="${RUN_NAME//[^A-Za-z0-9_.-]/_}"
REMOTE_LOG="/tmp/qwen3vl_grpo_run_$(whoami).log"
SOURCE_GIT_COMMIT="$(git -C "$CONTROLLER_REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
SOURCE_MANIFEST_HASH="${QWEN3VL_SOURCE_MANIFEST_HASH:-${SOURCE_GIT_COMMIT:0:12}}"
if ! git -C "$CONTROLLER_REPO_DIR" diff --no-ext-diff --quiet -- . 2>/dev/null; then
  SOURCE_MANIFEST_HASH="${SOURCE_MANIFEST_HASH}-dirty"
fi
mkdir -p "$LOCAL_LOG_DIR"

echo "[grpo] TPU=$TPU_NAME zone=$ZONE  engine=$ENGINE  venv=$VENV_PYTHON"
echo "[grpo] model=$QWEN3VL_MODEL_DIR size=$QWEN3VL_MODEL_SIZE  mesh=$QWEN3VL_MESH_SHAPE"
echo "[grpo] dataset=$QWEN3VL_DATASET split=$QWEN3VL_DATASET_SPLIT task=$QWEN3VL_DATASET_TASK partition=$QWEN3VL_CHARTQAPRO_PARTITION train_fraction=$QWEN3VL_CHARTQAPRO_TRAIN_FRACTION split_seed=$QWEN3VL_CHARTQAPRO_SPLIT_SEED"
echo "[grpo] image_side_bound=$QWEN3VL_MAX_IMAGE_SIZE image_area_cap=$QWEN3VL_MAX_IMAGE_PIXELS"
echo "[grpo] vllm_dp=${QWEN3VL_VLLM_DP:-1} (1=one rank per controller in global-mesh mode)"
echo "[grpo] semantics=tunix-v1  iterations=$QWEN3VL_NUM_ITERATIONS  loss_agg=$QWEN3VL_LOSS_AGG_MODE"
echo "[grpo] N_prompts=$QWEN3VL_NUM_PROMPTS  G=$QWEN3VL_NUM_GENERATIONS  steps=$QWEN3VL_MAX_STEPS  lr=$QWEN3VL_LR  weight_decay=$QWEN3VL_WEIGHT_DECAY  clip=$QWEN3VL_GRAD_CLIP  overfit=${QWEN3VL_OVERFIT:-0}"
echo "[grpo] forced_vision_padding length=${QWEN3VL_FORCED_VISION_LENGTH:-off} windows=${QWEN3VL_FORCED_VISION_WINDOWS:-off} hw=${QWEN3VL_FORCED_VISION_HW:-off}"
echo "[grpo] lr_warmup_steps=${QWEN3VL_LR_WARMUP_STEPS:-0} lr_schedule_updates_per_step=${QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP:-1}  kl_coeff=$QWEN3VL_KL_COEFF  clip_eps=[$QWEN3VL_CLIP_EPS_LOW,$QWEN3VL_CLIP_EPS_HIGH]  clip_ratio_c=${QWEN3VL_CLIP_RATIO_C:-off} advantage_epsilon=$QWEN3VL_ADVANTAGE_EPSILON  train_micro_batch_global=${QWEN3VL_TRAIN_MICRO_BATCH_SIZE:-all-prompts}"
echo "[grpo] reward_alpha=$QWEN3VL_REWARD_ALPHA  answer_weight=1-alpha  format_weight=alpha  run_id=$QWEN3VL_RUN_ID  wandb_id=${WANDB_RUN_ID:-auto}  wandb_resume=${WANDB_RESUME:-auto-safe}"
echo "[grpo] dapo_overlong buffer_tokens=$QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH  reward_max_tokens=$QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH  rollout_max_tokens=$QWEN3VL_MAX_NEW_TOKENS  penalty=$QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY"
echo "[grpo] ckpt=$QWEN3VL_CKPT_DIR"
echo "[grpo] checkpointing_disabled=$QWEN3VL_DISABLE_CHECKPOINTS"
echo "[grpo] ssh_batch_size=$QWEN3VL_SSH_BATCH_SIZE"
echo "[grpo] wandb=${QWEN3VL_WANDB:-0} entropy_every_n_rollouts=${QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS:-10}"
echo "[grpo] jax_cache_enabled=$JAX_ENABLE_COMPILATION_CACHE  jax_cache=$JAX_COMPILATION_CACHE_DIR  local_log=$LOCAL_LOG_DIR/launcher.log"
echo "[grpo] persistent_process_cache=$QWEN3VL_PERSISTENT_COMPILATION_CACHE root=$QWEN3VL_JAX_CACHE_BUCKET_ROOT tpu_type=$QWEN3VL_CACHE_TPU_TYPE sync_seconds=$QWEN3VL_CACHE_SYNC_INTERVAL_SECONDS"

# Fail closed before starting monitors or the trainer. Worker homes are not
# shared, so a local git check is insufficient: compare the complete runtime
# source/environment/model identity from every worker, verify storage region,
# then run one real cross-host TPU collective.
TPU_REGION="${ZONE%-?}"
BUCKET_LOCATION="$(gcloud storage buckets describe "$GCS_BUCKET" \
  --format='value(location)' 2>/dev/null)" || {
    echo "[preflight] could not resolve location for $GCS_BUCKET" >&2
    exit 4
  }
if [ "${BUCKET_LOCATION,,}" != "${TPU_REGION,,}" ]; then
  echo "[preflight] region mismatch: TPU zone=$ZONE region=$TPU_REGION bucket=$GCS_BUCKET location=$BUCKET_LOCATION" >&2
  exit 4
fi

PREFLIGHT_RESUME_ARGS=""
if [ -n "${QWEN3VL_RESUME_FROM:-}" ]; then
  PREFLIGHT_RESUME_ARGS="--checkpoint-dir '${QWEN3VL_RESUME_FROM}' --checkpoint-step '${QWEN3VL_RESUME_FROM_STEP:-}'"
fi
PREFLIGHT_WANDB_ARGS=""
case "${QWEN3VL_WANDB:-0}:${WANDB_MODE:-online}" in
  1:online|true:online|True:online|1:shared|true:shared|True:shared)
    PREFLIGHT_WANDB_ARGS="--require-wandb-auth"
    ;;
esac
PREFLIGHT_CMD="set -euo pipefail; cd '${REPO_DIR}'; \
  unset WANDB_API_KEY WANDB_IDENTITY_TOKEN_FILE; \
  export HF_HUB_OFFLINE=1; export HF_DATASETS_OFFLINE=1; \
  '${VENV_PYTHON}' scripts/grpo_multihost_preflight.py --emit \
  --repo '${REPO_DIR}' --model-dir '${QWEN3VL_MODEL_DIR}' \
  --bucket-mount '${BUCKET_MOUNT}' --gcs-bucket '${GCS_BUCKET}' \
  --zone '${ZONE}' --bucket-location '${BUCKET_LOCATION}' \
  --checkpoint-destination '${QWEN3VL_CKPT_DIR}' \
  --dataset-id '${QWEN3VL_DATASET}' \
  --dataset-split '${QWEN3VL_DATASET_SPLIT}' \
  --dataset-task '${QWEN3VL_DATASET_TASK}' \
  --dataset-cache '${HF_DATASETS_CACHE}' \
  --process-count '${NUM_WORKERS}' --chips-per-host '${CHIPS_PER_HOST}' \
  --mesh-shape '${QWEN3VL_MESH_SHAPE}' ${PREFLIGHT_RESUME_ARGS} \
  ${PREFLIGHT_WANDB_ARGS}"
PREFLIGHT_SHELL="$(printf 'bash -lc %q' "$PREFLIGHT_CMD")"
PREFLIGHT_REPORT="$LOCAL_LOG_DIR/preflight_workers.log"
echo "[preflight] comparing source, environment, model, data, checkpoint, topology, and mounts"
if ! timeout "${QWEN3VL_PREFLIGHT_TIMEOUT_SEC:-1800}" \
    gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
      --worker=all --batch-size="$QWEN3VL_SSH_BATCH_SIZE" \
      --command="$PREFLIGHT_SHELL" 2>&1 | tee "$PREFLIGHT_REPORT"; then
  echo "[preflight] worker identity collection failed" >&2
  exit 4
fi
PREFLIGHT_COMPARE_OUTPUT="$(
  "$VENV_PYTHON" "$CONTROLLER_REPO_DIR/scripts/grpo_multihost_preflight.py" \
    --compare "$PREFLIGHT_REPORT" --expected-workers "$NUM_WORKERS"
)"
echo "$PREFLIGHT_COMPARE_OUTPUT"
SOURCE_MANIFEST_HASH="$(
  awk -F= '/^QWEN3VL_PREFLIGHT_FINGERPRINT=/{print $2}' \
    <<<"$PREFLIGHT_COMPARE_OUTPUT"
)"
if [ -z "$SOURCE_MANIFEST_HASH" ]; then
  echo "[preflight] comparison did not return a source fingerprint" >&2
  exit 4
fi
if [ -n "${QWEN3VL_EXPECTED_RUNTIME_FINGERPRINT:-}" ]; then
  if [[ ! "$QWEN3VL_EXPECTED_RUNTIME_FINGERPRINT" =~ ^[0-9a-f]{64}$ ]]; then
    echo "[preflight] expected runtime fingerprint is not 64 lowercase hex" >&2
    exit 4
  fi
  if [ "$SOURCE_MANIFEST_HASH" != "$QWEN3VL_EXPECTED_RUNTIME_FINGERPRINT" ]; then
    echo "[preflight] runtime fingerprint changed: expected=$QWEN3VL_EXPECTED_RUNTIME_FINGERPRINT observed=$SOURCE_MANIFEST_HASH" >&2
    exit 4
  fi
  echo "[preflight] runtime fingerprint matches trusted earlier stage"
fi

PREFLIGHT_COLLECTIVE_CMD="set -euo pipefail; cd '${REPO_DIR}'; \
  export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1; \
  export TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=180; \
  export JAX_ENABLE_COMPILATION_CACHE=false; \
  export JAX_PLATFORMS=tpu; \
  '${VENV_PYTHON}' scripts/grpo_multihost_preflight.py --collective \
  --expected-workers '${NUM_WORKERS}' \
  --expected-local-devices '${CHIPS_PER_HOST}'"
PREFLIGHT_COLLECTIVE_SHELL="$(
  printf 'bash -lc %q' "$PREFLIGHT_COLLECTIVE_CMD"
)"
echo "[preflight] running cross-host TPU collective"
if ! timeout "${QWEN3VL_PREFLIGHT_COLLECTIVE_TIMEOUT_SEC:-600}" \
    gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
      --worker=all --batch-size="$QWEN3VL_SSH_BATCH_SIZE" \
      --command="$PREFLIGHT_COLLECTIVE_SHELL" \
      2>&1 | tee "$LOCAL_LOG_DIR/preflight_collective.log"; then
  echo "[preflight] cross-host TPU collective failed" >&2
  exit 4
fi
echo "[preflight] PASS region=$TPU_REGION"

# Keep the TPU monitor stack armed for every launcher-driven run. Each worker
# gets its own device/OOM/process-death guard against its worker-local log and
# local HBM/RAM. Worker 0 additionally coordinates the pod-wide silence guard
# and pre-kill all-worker py-spy capture. Any guard breach tears down the
# trainer on every worker.
# Watchdogs are opt-in. Production runs execute on capacity owned by
# persistent Jobman hold tasks, and a watchdog failure must not tear down a
# healthy trainer. Set QWEN3VL_START_GRPOMON=1 explicitly for a supervised
# debugging run that needs the guard stack.
if [ "${QWEN3VL_START_GRPOMON:-0}" = "1" ]; then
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
    if [ -e '${REMOTE_LOG}' ] || [ -L '${REMOTE_LOG}' ]; then mv '${REMOTE_LOG}' '${REMOTE_LOG}.prelaunch.${DATE_TIME_STR}'; fi; \
    if [ -e /tmp/qwen3vl_watchdog_killed ]; then mv /tmp/qwen3vl_watchdog_killed '/tmp/qwen3vl_watchdog_killed.prelaunch.${DATE_TIME_STR}'; fi; \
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
      --worker=all --batch-size="$QWEN3VL_SSH_BATCH_SIZE" \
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
  printf -v SYS_PROMPT_QUOTED '%q' "$QWEN3VL_SYSTEM_PROMPT"
  SYS_PROMPT_EXPORT="export QWEN3VL_SYSTEM_PROMPT=${SYS_PROMPT_QUOTED};"
fi
RESUME_EXPORT_LINES=""
if [ -n "${QWEN3VL_RESUME_FROM:-}" ]; then
  RESUME_EXPORT_LINES="export QWEN3VL_RESUME_FROM='${QWEN3VL_RESUME_FROM}'; export QWEN3VL_RESUME_FROM_STEP='${QWEN3VL_RESUME_FROM_STEP:-}';"
  echo "[grpo] full_state_resume_from=$QWEN3VL_RESUME_FROM step=${QWEN3VL_RESUME_FROM_STEP:-}"
fi
TUNIX_BATCH_EXPORTS=""
for name in \
  QWEN3VL_TRAIN_MICRO_BATCH_SIZE \
  QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE \
  QWEN3VL_TRAIN_SEQ_LEN_BUCKETS \
  QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE \
  QWEN3VL_MEMORY_PROBE_EXAMPLE_ID \
  QWEN3VL_DATA_SHUFFLE_SEED \
  QWEN3VL_TRAIN_EPOCHS \
  QWEN3VL_VERO_PROMPT_AUDIT_SHA256 \
  QWEN3VL_VERO_PROMPT_AUDIT_MAX_TOKENS \
  QWEN3VL_VERO_PROMPT_AUDIT_SELECTED_ROWS; do
  if [ -n "${!name:-}" ]; then
    TUNIX_BATCH_EXPORTS="${TUNIX_BATCH_EXPORTS} export ${name}='${!name}';"
    echo "[grpo] ${name}=${!name}"
  fi
done
for name in \
  QWEN3VL_SAMPLE_DUMP_DIR \
  QWEN3VL_GRADIENT_DIAGNOSTICS_DIR \
  QWEN3VL_REPLICATE_PROMPTS; do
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
VISION_PADDING_EXPORTS=""
for name in \
  QWEN3VL_FORCED_VISION_LENGTH \
  QWEN3VL_FORCED_VISION_WINDOWS \
  QWEN3VL_FORCED_VISION_HW; do
  if [ -n "${!name:-}" ]; then
    VISION_PADDING_EXPORTS="${VISION_PADDING_EXPORTS} export ${name}='${!name}';"
  fi
done
DEBUG_EXPORT_LINES=""
for name in \
  SKIP_JAX_PRECOMPILE \
  QWEN3VL_LOGPROB_PARITY_DIR \
  QWEN3VL_TEXT_LOGPROB_DIAGNOSTIC \
  QWEN3VL_VISION_BATCH_DIAGNOSTIC_ONLY \
  QWEN3VL_LONG_DECODE_DIAGNOSTIC_ONLY \
  QWEN3VL_LONG_DECODE_TOKENS \
  QWEN3VL_MEMORY_PROBE_MAX_IMAGE \
  QWEN3VL_INPUT_OWNERSHIP_DIAGNOSTIC_ONLY \
  QWEN3VL_INPUT_OWNERSHIP_B4_ONLY \
  QWEN3VL_VISION_LAYER_DIAGNOSTIC_ONLY \
  QWEN3VL_DECODER_LAYER_DIAGNOSTIC_ONLY \
  QWEN3VL_DECODER_LAYER0_SUBDIAGNOSTIC_ONLY \
  QWEN3VL_DECODER_LOCAL_B8_CONTROL \
  QWEN3VL_DECODER_LOCAL_TP_CONTROL \
  QWEN3VL_DECODER_ATTENTION_BACKEND \
  QWEN3VL_STABLE_PARITY_MATH \
  QWEN3VL_DUMP_ROLLOUT_INPUTS \
  QWEN3VL_DISABLE_CHUNKED_PREFILL \
  QWEN3VL_PREFILL_CHUNK_SIZE \
  QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS \
  QWEN3VL_ALLOW_LEGACY_MANIFEST \
  QWEN3VL_VLLM_GLOBAL_MESH \
  QWEN3VL_VLLM_INIT_WAVE_SIZE \
  QWEN3VL_ROLLOUT_HEARTBEAT_SEC \
  QWEN3VL_SAFETENSORS_LEAF_LOG; do
  if [ -n "${!name:-}" ]; then
    DEBUG_EXPORT_LINES="${DEBUG_EXPORT_LINES} export ${name}='${!name}';"
    echo "[grpo] ${name}=${!name}"
  fi
done
WANDB_OPTIONAL_EXPORTS=""
for name in \
  WANDB_PROJECT \
  WANDB_ENTITY \
  WANDB_MODE \
  WANDB_RUN_ID \
  WANDB_RESUME; do
  if [ -n "${!name:-}" ]; then
    printf -v WANDB_QUOTED_VALUE '%q' "${!name}"
    WANDB_OPTIONAL_EXPORTS="${WANDB_OPTIONAL_EXPORTS} export ${name}=${WANDB_QUOTED_VALUE};"
  fi
done
REMOTE_CMD="set -uo pipefail; \
  unset QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE; \
  unset WANDB_API_KEY WANDB_IDENTITY_TOKEN_FILE; \
  unset WANDB_PROJECT WANDB_ENTITY WANDB_MODE WANDB_RUN_ID WANDB_RESUME; \
  if [ ! -r '${QWEN3VL_MODEL_DIR}/config.json' ]; then echo '[grpo] model config preflight failed: ${QWEN3VL_MODEL_DIR}' >&2; exit 2; fi; \
  if [ ! -r '${QWEN3VL_MODEL_DIR}/model.safetensors.index.json' ] && [ ! -r '${QWEN3VL_MODEL_DIR}/model.safetensors' ]; then echo '[grpo] model weights preflight failed: ${QWEN3VL_MODEL_DIR}' >&2; exit 2; fi; \
  export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1; \
  export QWEN3VL_MODEL_DIR='${QWEN3VL_MODEL_DIR}'; \
  export QWEN3VL_MODEL_SIZE='${QWEN3VL_MODEL_SIZE}'; \
  export QWEN3VL_ROLLOUT_ENGINE='${ENGINE}'; \
  export QWEN3VL_VLLM_HBM='${QWEN3VL_VLLM_HBM}'; \
  export QWEN3VL_VLLM_DP='${QWEN3VL_VLLM_DP:-1}'; \
  export QWEN3VL_VLLM_MAX_BATCHED_TOKENS='${QWEN3VL_VLLM_MAX_BATCHED_TOKENS:-16384}'; \
  export QWEN3VL_DATASET='${QWEN3VL_DATASET}'; \
  export QWEN3VL_DATASET_SPLIT='${QWEN3VL_DATASET_SPLIT}'; \
  export QWEN3VL_DATASET_TASK='${QWEN3VL_DATASET_TASK}'; \
  export QWEN3VL_CHARTQAPRO_PARTITION='${QWEN3VL_CHARTQAPRO_PARTITION}'; \
  export QWEN3VL_CHARTQAPRO_TRAIN_FRACTION='${QWEN3VL_CHARTQAPRO_TRAIN_FRACTION}'; \
  export QWEN3VL_CHARTQAPRO_SPLIT_SEED='${QWEN3VL_CHARTQAPRO_SPLIT_SEED}'; \
  export QWEN3VL_MESH_SHAPE='${QWEN3VL_MESH_SHAPE}'; \
  export QWEN3VL_NUM_PROMPTS='${QWEN3VL_NUM_PROMPTS}'; \
  export QWEN3VL_NUM_GENERATIONS='${QWEN3VL_NUM_GENERATIONS}'; \
  export QWEN3VL_NUM_ITERATIONS='${QWEN3VL_NUM_ITERATIONS}'; \
  export QWEN3VL_MAX_NEW_TOKENS='${QWEN3VL_MAX_NEW_TOKENS}'; \
  export QWEN3VL_MAX_SEQ_LEN='${QWEN3VL_MAX_SEQ_LEN}'; \
  export QWEN3VL_ROLLOUT_CACHE_SIZE='${QWEN3VL_ROLLOUT_CACHE_SIZE}'; \
  export QWEN3VL_ROLLOUT_PROMPT_LEN='${QWEN3VL_ROLLOUT_PROMPT_LEN}'; \
  export QWEN3VL_MAX_IMAGE_SIZE='${QWEN3VL_MAX_IMAGE_SIZE}'; \
  export QWEN3VL_MAX_IMAGE_PIXELS='${QWEN3VL_MAX_IMAGE_PIXELS}'; \
  export QWEN3VL_LR='${QWEN3VL_LR}'; \
  export QWEN3VL_WEIGHT_DECAY='${QWEN3VL_WEIGHT_DECAY}'; \
  export QWEN3VL_GRAD_CLIP='${QWEN3VL_GRAD_CLIP}'; \
  export QWEN3VL_CLIP_EPS_LOW='${QWEN3VL_CLIP_EPS_LOW}'; \
  export QWEN3VL_CLIP_EPS_HIGH='${QWEN3VL_CLIP_EPS_HIGH}'; \
  export QWEN3VL_CLIP_RATIO_C='${QWEN3VL_CLIP_RATIO_C}'; \
  export QWEN3VL_ADVANTAGE_EPSILON='${QWEN3VL_ADVANTAGE_EPSILON}'; \
  export QWEN3VL_KL_COEFF='${QWEN3VL_KL_COEFF}'; \
  export QWEN3VL_LOSS_AGG_MODE='${QWEN3VL_LOSS_AGG_MODE}'; \
  export QWEN3VL_REWARD_ALPHA='${QWEN3VL_REWARD_ALPHA}'; \
  export QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH='${QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH}'; \
  export QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY='${QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY}'; \
  export QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH='${QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH}'; \
  export QWEN3VL_LR_WARMUP_STEPS='${QWEN3VL_LR_WARMUP_STEPS:-0}'; \
  export QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP='${QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP:-1}'; \
  export QWEN3VL_MAX_STEPS='${QWEN3VL_MAX_STEPS}'; \
  export QWEN3VL_CKPT_EVERY_N_STEPS='${QWEN3VL_CKPT_EVERY_N_STEPS}'; \
  export QWEN3VL_DISABLE_CHECKPOINTS='${QWEN3VL_DISABLE_CHECKPOINTS}'; \
  export QWEN3VL_CKPT_MAX_TO_KEEP='${QWEN3VL_CKPT_MAX_TO_KEEP:-3}'; \
  export QWEN3VL_CKPT_DIR='${QWEN3VL_CKPT_DIR}'; \
  export HF_DATASETS_CACHE='${HF_DATASETS_CACHE}'; \
  export JAX_ENABLE_COMPILATION_CACHE='${JAX_ENABLE_COMPILATION_CACHE}'; \
  export JAX_COMPILATION_CACHE_DIR='${JAX_COMPILATION_CACHE_DIR}'; \
  export QWEN3VL_PERSISTENT_COMPILATION_CACHE='${QWEN3VL_PERSISTENT_COMPILATION_CACHE}'; \
  export QWEN3VL_JAX_CACHE_BUCKET_ROOT='${QWEN3VL_JAX_CACHE_BUCKET_ROOT}'; \
  export QWEN3VL_CACHE_TPU_TYPE='${QWEN3VL_CACHE_TPU_TYPE}'; \
  export QWEN3VL_CACHE_SYNC_INTERVAL_SECONDS='${QWEN3VL_CACHE_SYNC_INTERVAL_SECONDS}'; \
  export QWEN3VL_OVERFIT='${QWEN3VL_OVERFIT:-0}'; \
  export QWEN3VL_TEMPERATURE='${QWEN3VL_TEMPERATURE:-1.0}'; \
  export QWEN3VL_TOP_P='${QWEN3VL_TOP_P:-0.95}'; \
  export QWEN3VL_TOP_K='${QWEN3VL_TOP_K:--1}'; \
  export QWEN3VL_ROLLOUT_FSDP='${QWEN3VL_ROLLOUT_FSDP:-0}'; \
  export XLA_FLAGS='${XLA_FLAGS:-}'; \
  export QWEN3VL_WANDB='${QWEN3VL_WANDB:-0}'; \
  export QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS='${QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS:-10}'; \
  export QWEN3VL_WANDB_REWIND='${QWEN3VL_WANDB_REWIND:-0}'; \
  ${WANDB_OPTIONAL_EXPORTS} \
  export RUN_NAME='${RUN_NAME:-qwen3vl-grpo}'; \
  export QWEN3VL_RUN_ID='${QWEN3VL_RUN_ID}'; \
  export QWEN3VL_RUN_SAFE='${RUN_SAFE}'; \
  export QWEN3VL_SOURCE_MANIFEST_HASH='${SOURCE_MANIFEST_HASH}'; \
  export QWEN3VL_SOURCE_GIT_COMMIT='${SOURCE_GIT_COMMIT}'; \
  export QWEN3VL_DIAGNOSTICS_INCLUDE_JAX=1; \
  ${SYS_PROMPT_EXPORT} \
  ${RESUME_EXPORT_LINES} \
  ${TUNIX_BATCH_EXPORTS} \
  ${ROLLOUT_BATCH_EXPORT} \
  ${VISION_PADDING_EXPORTS} \
  ${DEBUG_EXPORT_LINES} \
  if [ -d '${REPO_DIR}' ]; then cd '${REPO_DIR}'; fi; \
  remote_host=\$(hostname); \
  launch_pid=\$\$; \
  remote_unique_log=\"/tmp/qwen3vl_grpo_${RUN_SAFE}_host_\${remote_host}_pid_\${launch_pid}.log\"; \
  export QWEN3VL_IDENTITY_PATH=\"/tmp/qwen3vl_grpo_${RUN_SAFE}_identity.json\"; \
  export QWEN3VL_ROLLOUT_SHAPES_PATH=\"/tmp/qwen3vl_grpo_${RUN_SAFE}_rollout_shapes.jsonl\"; \
  rm -f '${REMOTE_LOG}'; \
  ln -s \"\${remote_unique_log}\" '${REMOTE_LOG}'; \
  echo \"[grpo] launch_utc=\$(date -u +%Y-%m-%dT%H:%M:%SZ) host=\${remote_host} pid=\${launch_pid} run=${RUN_NAME} run_safe=${RUN_SAFE} source_manifest_hash=${SOURCE_MANIFEST_HASH} log=\${remote_unique_log}\" > \"\${remote_unique_log}\"; \
  cache_env=\"/tmp/qwen3vl_jax_cache_${RUN_SAFE}.env\"; \
  cache_sync_pid=; \
  if [ \"\$QWEN3VL_PERSISTENT_COMPILATION_CACHE\" = 1 ]; then \
    bash scripts/jax_compilation_cache_worker.sh prepare \"\$cache_env\" >> \"\${remote_unique_log}\" 2>&1 || exit 12; \
    source \"\$cache_env\"; \
    bash scripts/jax_compilation_cache_worker.sh sync-loop \"\$cache_env\" >> \"\${remote_unique_log}\" 2>&1 & \
    cache_sync_pid=\$!; \
  fi; \
  set +e; \
  '${VENV_PYTHON}' -m qwen3vl.grpo >> \"\${remote_unique_log}\" 2>&1; \
  exit_code=\$?; \
  if [ -n \"\$cache_sync_pid\" ]; then \
    kill \"\$cache_sync_pid\" >/dev/null 2>&1 || true; \
    wait \"\$cache_sync_pid\" 2>/dev/null || true; \
    bash scripts/jax_compilation_cache_worker.sh sync-once \"\$cache_env\" >> \"\${remote_unique_log}\" 2>&1 || true; \
  fi; \
  echo \"[\$(hostname)] exit=\${exit_code}; log=\${remote_unique_log} compat=${REMOTE_LOG}\"; \
  tail -40 \"\${remote_unique_log}\" || true; \
  exit \${exit_code}"

echo "[grpo] launching on all $NUM_WORKERS workers (batched ssh)"
REMOTE_LAUNCH_SCRIPT="/tmp/qwen3vl_grpo_launch_${DATE_TIME_STR}_${RUN_SAFE}.sh"
LOCAL_LAUNCH_SCRIPT=$(mktemp)
cleanup_local_launch_script() {
  rm -f "$LOCAL_LAUNCH_SCRIPT"
}
trap cleanup_local_launch_script EXIT
printf '#!/bin/bash\n%s\n' "$REMOTE_CMD" >"$LOCAL_LAUNCH_SCRIPT"
chmod 700 "$LOCAL_LAUNCH_SCRIPT"

# Passing the full trainer command inline to 16 concurrent OpenSSH processes
# can trigger a gcloud TPU-VM fan-out bug where ssh reports random bytes as a
# nonexistent line 54 of /etc/ssh/ssh_config. Stage the payload once per
# worker, then keep the concurrent SSH command short. Concurrent startup is
# still required: a serialized foreground launch deadlocks distributed init.
gcloud compute tpus tpu-vm scp "$LOCAL_LAUNCH_SCRIPT" \
  "${REMOTE_USER:-rebecca}@${TPU_NAME}:${REMOTE_LAUNCH_SCRIPT}" \
  --zone="$ZONE" --worker=all
REMOTE_SHELL_CMD=$(printf 'bash %q' "$REMOTE_LAUNCH_SCRIPT")
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" \
  --worker=all --batch-size="$QWEN3VL_SSH_BATCH_SIZE" \
  --command="$REMOTE_SHELL_CMD" \
  2>&1 | tee "$LOCAL_LOG_DIR/launcher.log"

echo "[grpo] done. checkpoints under: $QWEN3VL_CKPT_DIR"
