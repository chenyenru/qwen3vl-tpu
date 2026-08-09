"""Regression tests for the intentionally minimal vendored Tunix API."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_specific_tunix_import_does_not_load_unrelated_training_stacks() -> None:
  repo_root = Path(__file__).resolve().parents[1]
  env = os.environ.copy()
  env['JAX_PLATFORMS'] = 'cpu'
  env['PYTHONPATH'] = os.pathsep.join(
      (str(repo_root / 'vendor' / 'tunix'), str(repo_root))
  )
  check_imports = """
import sys
from tunix.rl import common

forbidden_prefixes = (
    'tunix.distillation',
    'tunix.rl.agentic',
    'tunix.rl.grpo',
    'tunix.rl.ppo',
    'tunix.sft.dpo',
)
unexpected = sorted(
    name
    for name in sys.modules
    if name.startswith(forbidden_prefixes)
)
if unexpected:
  raise RuntimeError(f'unrelated Tunix modules were loaded: {unexpected}')
"""

  subprocess.run(
      [sys.executable, '-c', check_imports],
      cwd=repo_root,
      env=env,
      check=True,
  )
