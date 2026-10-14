#!/bin/bash
# Helpers for forwarding trainer settings from the controller to TPU workers.

# Print "export NAME=value;" for every non-empty QWEN3VL_* shell variable,
# quoted for bash, except settings that only the controller uses. The trainer
# config (python -m qwen3vl.grpo.config) and the performance switches
# (docs/OPTIMIZATION.md) all travel this way, so new settings need no
# launcher change.
qwen3vl_forward_exports() {
  local name quoted out=""
  for name in $(compgen -v QWEN3VL_ | LC_ALL=C sort); do
    case "$name" in
      QWEN3VL_CONFIG_FILE | QWEN3VL_CONTROLLER_REPO_DIR | \
        QWEN3VL_SSH_BATCH_SIZE | QWEN3VL_PREFLIGHT_*)
        continue
        ;;
    esac
    [ -n "${!name}" ] || continue
    printf -v quoted '%q' "${!name}"
    out+=" export ${name}=${quoted};"
  done
  printf '%s' "$out"
}
