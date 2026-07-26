#!/bin/bash
# Per-worker guard for multi-host GRPO runs.
#
# One copy runs on every TPU worker. It samples local HBM/RAM, watches the
# worker-local trainer log for crashes/OOMs, and notices an unexpected local
# trainer exit. A breach kills the trainer locally and then on every worker.
set -uo pipefail

VENV_PY="${VENV_PY:-/home/rebecca/.venvs/qwen3vl-grpo-vllm/bin/python}"
LOG="${LOG:-/tmp/qwen3vl_grpo_run_rebecca.log}"
WD_LOG="${WD_LOG:-/tmp/qwen3vl_worker_watchdog.out}"
INTERVAL="${INTERVAL:-12}"
TPU_KILL_PCT="${TPU_KILL_PCT:-96}"
RAM_KILL_PCT="${RAM_KILL_PCT:-93}"
CPU_KILL_PCT="${CPU_KILL_PCT:-95}"
TPU_NAME="${TPU_NAME:-zhuangl-v5p-64}"
ZONE="${ZONE:-us-central1-a}"
NUM_WORKERS="${NUM_WORKERS:-8}"
STOP_MARKER="${STOP_MARKER:-/tmp/qwen3vl_watchdog_killed}"
TRAINER_RE='^/home/rebecca/\.venvs/qwen3vl-grpo-vllm/bin/python -m qwen3vl\.grpo$'

log() {
  echo "[worker-watchdog $(date +%H:%M:%S) host=$(hostname)] $*" >> "$WD_LOG"
}

hbm_pct() {
  timeout 20 "$VENV_PY" - <<'PY' 2>/dev/null || echo 0
from tpu_info import device, metrics
try:
    chip_type, _ = device.get_local_chips()
    usage = metrics.get_chip_usage(chip_type)
    print(round(max(u.memory_usage / u.total_memory * 100.0 for u in usage), 1))
except Exception:
    print(0)
PY
}

ram_pct() {
  awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{if(t>0) printf "%.1f", 100*(1-a/t); else print 0}' /proc/meminfo
}

read_cpu_counters() {
  awk '
    /^cpu / {
      idle=$5+$6
      total=0
      for (i=2; i<=NF; i++) total+=$i
      print total, idle
      exit
    }
  ' /proc/stat
}

teardown() {
  local reason="$1"
  log "BREACH: $reason; tearing down trainer on all workers"
  printf '%s\n' "$reason" > "$STOP_MARKER" 2>/dev/null || true
  # Exact trainer cmdline only. The local gcloud launcher embeds
  # "qwen3vl.grpo" in its remote command and must not self-match.
  pkill -9 -f "$TRAINER_RE" 2>/dev/null || true
  # One batched SSH keeps teardown bounded by a single timeout. Sequential
  # 40-second calls can remain alive for more than five minutes; if a retry
  # starts during that window, a delayed old call can kill the new trainer.
  timeout 60 gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
    --worker=all --batch-size="$NUM_WORKERS" --zone="$ZONE" \
    --command="pkill -9 -f '$TRAINER_RE' >/dev/null 2>&1; echo killed" \
    >/dev/null 2>&1 || true
  log "teardown complete"
}

start_epoch=$(date +%s)
run_seen=0
read -r prev_cpu_total prev_cpu_idle < <(read_cpu_counters)
log "started LOG=$LOG interval=${INTERVAL}s hbm_limit=${TPU_KILL_PCT}% ram_limit=${RAM_KILL_PCT}% cpu_limit=${CPU_KILL_PCT}%"

fresh() {
  [ "$(stat -c %Y "$LOG" 2>/dev/null || echo 0)" -ge "$start_epoch" ]
}

while true; do
  if fresh; then
    if grep -qE 'GRPO smoke complete|GRPO .*complete|Checkpoints in' "$LOG" 2>/dev/null; then
      log "run reported completion; exiting clean"
      exit 0
    fi
    if grep -qiE 'RESOURCE_EXHAUSTED|RuntimeProgramAllocationFailure|JaxRuntimeError|Traceback \(most recent' "$LOG" 2>/dev/null; then
      teardown "OOM or traceback detected in $LOG"
      exit 1
    fi
    if pgrep -f "$TRAINER_RE" >/dev/null 2>&1; then
      run_seen=1
    elif [ "$run_seen" = 1 ]; then
      teardown "local trainer vanished before clean completion"
      exit 1
    fi
  fi

  hbm=$(hbm_pct)
  ram=$(ram_pct)
  read -r cpu_total cpu_idle < <(read_cpu_counters)
  cpu_delta=$((cpu_total - prev_cpu_total))
  idle_delta=$((cpu_idle - prev_cpu_idle))
  if (( cpu_delta > 0 )); then
    cpu=$(awk -v total="$cpu_delta" -v idle="$idle_delta" \
      'BEGIN {printf "%.1f", 100 * (total-idle) / total}')
  else
    cpu="0.0"
  fi
  prev_cpu_total="$cpu_total"
  prev_cpu_idle="$cpu_idle"
  log "HBM_max=${hbm}% CPU=${cpu}% RAM=${ram}%"
  if awk -v value="$hbm" -v limit="$TPU_KILL_PCT" 'BEGIN{exit !(value>=limit)}'; then
    teardown "TPU HBM ${hbm}% >= ${TPU_KILL_PCT}%"
    exit 1
  fi
  if awk -v value="$ram" -v limit="$RAM_KILL_PCT" 'BEGIN{exit !(value>=limit)}'; then
    teardown "host RAM ${ram}% >= ${RAM_KILL_PCT}%"
    exit 1
  fi
  if awk -v value="$cpu" -v limit="$CPU_KILL_PCT" \
      'BEGIN{exit !(limit>0 && value>=limit)}'; then
    teardown "host CPU ${cpu}% >= ${CPU_KILL_PCT}%"
    exit 1
  fi
  sleep "$INTERVAL"
done
