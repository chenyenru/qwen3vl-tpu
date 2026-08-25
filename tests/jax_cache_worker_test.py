"""Tests for process-isolated JAX cache staging."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'jax_compilation_cache_worker.sh'
)


def _executable(path: Path, source: str) -> None:
  path.write_text(source)
  path.chmod(0o700)


def test_prepare_uses_worker_specific_local_and_remote_prefixes(
    tmp_path: Path,
) -> None:
  binaries = tmp_path / 'bin'
  binaries.mkdir()
  _executable(
      binaries / 'hostname',
      '#!/bin/sh\nprintf "%s\\n" t1v-n-test-w-7\n',
  )
  _executable(
      binaries / 'python',
      '#!/bin/sh\ncat >/dev/null\nprintf "%s\\n" '
      '"jax=1;jaxlib=1;libtpu=1;flax=1;tunix=1"\n',
  )
  _executable(
      binaries / 'gcloud',
      '#!/bin/sh\nexit 1\n',
  )
  env_file = tmp_path / 'cache.env'
  local_root = tmp_path / 'cache'
  env = {
      **os.environ,
      'PATH': f'{binaries}:{os.environ["PATH"]}',
      'VENV_PYTHON': str(binaries / 'python'),
      'QWEN3VL_JAX_CACHE_BUCKET_ROOT': 'gs://bucket/cache',
      'QWEN3VL_JAX_CACHE_LOCAL_ROOT': str(local_root),
      'QWEN3VL_SOURCE_MANIFEST_HASH': 'a' * 64,
      'QWEN3VL_SOURCE_GIT_COMMIT': 'b' * 40,
      'QWEN3VL_CACHE_TPU_TYPE': 'v5p-128',
      'QWEN3VL_MESH_SHAPE': '16,4',
      'QWEN3VL_MODEL_SIZE': '8b',
      'QWEN3VL_ROLLOUT_ENGINE': 'vanilla',
  }

  result = subprocess.run(
      ['bash', str(SCRIPT), 'prepare', str(env_file)],
      env=env,
      check=True,
      capture_output=True,
      text=True,
  )

  exports = env_file.read_text()
  assert 'process-07' in exports
  assert str(local_root) in exports
  assert 'gs://bucket/cache/' in exports
  assert 'starting empty' in result.stderr
  manifests = list(local_root.glob('*/process-07/cache-identity.txt'))
  assert len(manifests) == 1
  manifest = manifests[0].read_text()
  assert 'worker_index=7' in manifest
  assert 'tpu_type=v5p-128' in manifest


def test_cache_guard_script_has_periodic_and_final_sync_modes() -> None:
  source = SCRIPT.read_text()
  assert 'sync-loop)' in source
  assert 'sync-once)' in source
  assert 'gcloud storage rsync --recursive' in source
