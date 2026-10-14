"""scripts/lib/forward_env.sh forwards QWEN3VL_* settings to the workers."""

from pathlib import Path
import subprocess

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/lib/forward_env.sh'


def _exports(assignments: str) -> str:
  """Run the helper on the controller side with these shell assignments."""
  return subprocess.run(
      ['bash', '-c', f'source {SCRIPT}; {assignments}; qwen3vl_forward_exports'],
      check=True, capture_output=True, text=True,
  ).stdout


def _on_worker(exports: str, names: list[str]) -> list[str]:
  """Evaluate the exports in a clean shell, as the worker launch script does."""
  printed = ' '.join(f'"${{{name}-unset}}"' for name in names)
  out = subprocess.run(
      ['env', '-i', 'bash', '-c', f"{exports} printf '%s\\n' {printed}"],
      check=True, capture_output=True, text=True,
  ).stdout
  return out.splitlines()


def test_values_survive_quoting():
  exports = _exports(
      'QWEN3VL_SYSTEM_PROMPT="It\'s a \\$HOME test"; QWEN3VL_LOGITS_F32=1; '
      'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS=1024,4480'
  )
  assert _on_worker(exports, [
      'QWEN3VL_SYSTEM_PROMPT', 'QWEN3VL_LOGITS_F32',
      'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS',
  ]) == ["It's a $HOME test", '1', '1024,4480']


def test_controller_only_and_empty_settings_stay_behind():
  exports = _exports(
      'QWEN3VL_SSH_BATCH_SIZE=8; QWEN3VL_PREFLIGHT_TIMEOUT_SEC=5; '
      'QWEN3VL_EVAL_PROMPT_LEN=; QWEN3VL_GC=update'
  )
  assert _on_worker(exports, [
      'QWEN3VL_SSH_BATCH_SIZE', 'QWEN3VL_PREFLIGHT_TIMEOUT_SEC',
      'QWEN3VL_EVAL_PROMPT_LEN', 'QWEN3VL_GC',
  ]) == ['unset', 'unset', 'unset', 'update']
