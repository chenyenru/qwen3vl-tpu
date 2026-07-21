#!/bin/bash
# Per-worker TPU/CPU/RAM and stall watchdog for vanilla pass@k evaluation.
#
# Every worker runs one copy beside its evaluator. A local breach writes a
# shared stop marker on the bucket mount; all other workers observe that marker
# on their next sample and stop their own evaluator. This coordinates teardown
# without requiring nested gcloud SSH from TPU workers.
set -uo pipefail

EVAL_PID="${EVAL_PID:?set EVAL_PID}"
EVAL_LOG="${EVAL_LOG:?set EVAL_LOG}"
WD_LOG="${WD_LOG:?set WD_LOG}"
SHARED_STOP_MARKER="${SHARED_STOP_MARKER:?set SHARED_STOP_MARKER}"
WORKER_INDEX="${WORKER_INDEX:-unknown}"
VENV_PYTHON="${VENV_PYTHON:-/home/rebecca/.venvs/qwen3vl-grpo-vllm/bin/python}"
INTERVAL="${EVAL_MONITOR_INTERVAL:-12}"
STALL_SECS="${EVAL_STALL_SECS:-1800}"
HBM_KILL_PCT="${EVAL_HBM_KILL_PCT:-96}"
RAM_KILL_PCT="${EVAL_RAM_KILL_PCT:-93}"
# CPU is measured across the entire host, so 95% still permits normal
# preprocessing bursts while preventing a runaway evaluator from saturating
# the VM indefinitely. Set to 0 explicitly to disable this guard.
CPU_KILL_PCT="${EVAL_CPU_KILL_PCT:-95}"

mkdir -p "$(dirname "$WD_LOG")" "$(dirname "$SHARED_STOP_MARKER")"
touch "$WD_LOG"

log() {
  echo "[eval-watchdog worker=$WORKER_INDEX $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" \
    | tee -a "$WD_LOG"
}

is_eval_alive() {
  kill -0 "$EVAL_PID" 2>/dev/null
}

stop_local_eval() {
  local reason="$1"
  if is_eval_alive; then
    log "stopping evaluator pid=$EVAL_PID reason=$reason"
    kill -TERM "$EVAL_PID" 2>/dev/null || true
    for _ in $(seq 1 10); do
      is_eval_alive || return 0
      sleep 1
    done
    kill -KILL "$EVAL_PID" 2>/dev/null || true
  fi
}

publish_breach() {
  local reason="$1"
  local tmp_marker="${SHARED_STOP_MARKER}.worker_${WORKER_INDEX}.$$"
  printf 'worker=%s time=%s reason=%s\n' \
    "$WORKER_INDEX" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$reason" \
    >"$tmp_marker"
  # First breach wins. A racing mv is harmless because every payload is a
  # stop request and all evaluators watch the same final path.
  mv "$tmp_marker" "$SHARED_STOP_MARKER"
  log "BREACH: $reason; published $SHARED_STOP_MARKER"
  stop_local_eval "$reason"
}

tpu_usage() {
  timeout 20 "$VENV_PYTHON" - <<'PY' 2>/dev/null || echo "0 0 0"
from tpu_info import device, metrics

try:
  chip_type, _ = device.get_local_chips()
  usages = metrics.get_chip_usage(chip_type)
  hbm = [u.memory_usage / u.total_memory * 100.0 for u in usages]
  duty = [float(u.duty_cycle_pct) for u in usages]
  print(
      f"{max(hbm, default=0.0):.1f} "
      f"{sum(duty) / len(duty) if duty else 0.0:.1f} "
      f"{max(duty, default=0.0):.1f}"
  )
except Exception:
  print("0 0 0")
PY
}

ram_pct() {
  awk '
    /MemTotal/ {total=$2}
    /MemAvailable/ {available=$2}
    END {
      if (total > 0) printf "%.1f", 100 * (1 - available / total)
      else print "0"
    }
  ' /proc/meminfo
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

read -r prev_cpu_total prev_cpu_idle < <(read_cpu_counters)
ncores="$(nproc)"
start_epoch="$(date +%s)"
log "started pid=$EVAL_PID interval=${INTERVAL}s stall=${STALL_SECS}s HBM_KILL=${HBM_KILL_PCT}% RAM_KILL=${RAM_KILL_PCT}% CPU_KILL=${CPU_KILL_PCT}% cores=$ncores"

while true; do
  if [[ -f "$SHARED_STOP_MARKER" ]]; then
    reason="shared stop: $(tr '\n' ' ' <"$SHARED_STOP_MARKER" 2>/dev/null)"
    log "$reason"
    stop_local_eval "$reason"
    exit 2
  fi

  if ! is_eval_alive; then
    log "evaluator pid=$EVAL_PID exited; watchdog complete"
    exit 0
  fi

  read -r hbm_pct duty_mean duty_max < <(tpu_usage)
  host_ram_pct="$(ram_pct)"
  read -r cpu_total cpu_idle < <(read_cpu_counters)
  cpu_delta=$((cpu_total - prev_cpu_total))
  idle_delta=$((cpu_idle - prev_cpu_idle))
  if (( cpu_delta > 0 )); then
    host_cpu_pct="$(awk -v total="$cpu_delta" -v idle="$idle_delta" \
      'BEGIN {printf "%.1f", 100 * (total-idle) / total}')"
  else
    host_cpu_pct="0.0"
  fi
  prev_cpu_total="$cpu_total"
  prev_cpu_idle="$cpu_idle"
  load_one="$(awk '{print $1}' /proc/loadavg)"
  load_per_core_pct="$(awk -v l="$load_one" -v n="$ncores" \
    'BEGIN {if (n > 0) printf "%.1f", 100 * l / n; else print "0.0"}')"
  eval_rss_kib="$(ps -o rss= -p "$EVAL_PID" 2>/dev/null | awk '{print $1+0}')"
  eval_rss_gib="$(awk -v kib="${eval_rss_kib:-0}" \
    'BEGIN {printf "%.2f", kib / 1024 / 1024}')"
  log_mtime="$(stat -c %Y "$EVAL_LOG" 2>/dev/null || echo 0)"
  now_epoch="$(date +%s)"
  activity_epoch=$((log_mtime > start_epoch ? log_mtime : start_epoch))
  log_age=$((now_epoch - activity_epoch))

  log "HBM_max=${hbm_pct}% TPU_duty_mean=${duty_mean}% TPU_duty_max=${duty_max}% CPU=${host_cpu_pct}% RAM=${host_ram_pct}% load=${load_one}(${load_per_core_pct}%/core) eval_RSS=${eval_rss_gib}GiB log_age=${log_age}s"

  if grep -qiE \
    'RESOURCE_EXHAUSTED|RuntimeProgramAllocationFailure|JaxRuntimeError|Traceback \(most recent|Out of memory|OOM' \
    "$EVAL_LOG" 2>/dev/null; then
    publish_breach "error/OOM detected in $EVAL_LOG"
    exit 1
  fi
  if awk -v value="$hbm_pct" -v limit="$HBM_KILL_PCT" \
      'BEGIN {exit !(value >= limit)}'; then
    publish_breach "TPU HBM ${hbm_pct}% >= ${HBM_KILL_PCT}%"
    exit 1
  fi
  if awk -v value="$host_ram_pct" -v limit="$RAM_KILL_PCT" \
      'BEGIN {exit !(value >= limit)}'; then
    publish_breach "host RAM ${host_ram_pct}% >= ${RAM_KILL_PCT}%"
    exit 1
  fi
  if awk -v value="$host_cpu_pct" -v limit="$CPU_KILL_PCT" \
      'BEGIN {exit !(limit > 0 && value >= limit)}'; then
    publish_breach "host CPU ${host_cpu_pct}% >= ${CPU_KILL_PCT}%"
    exit 1
  fi
  if (( STALL_SECS > 0 && log_age > STALL_SECS )); then
    publish_breach "evaluator log silent for ${log_age}s > ${STALL_SECS}s"
    exit 1
  fi

  sleep "$INTERVAL"
done
