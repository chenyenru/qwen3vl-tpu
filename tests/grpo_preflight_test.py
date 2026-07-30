"""Tests for the fail-closed multihost GRPO preflight."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess

import pytest


_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'grpo_multihost_preflight.py'
)
_SPEC = importlib.util.spec_from_file_location('grpo_multihost_preflight', _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
preflight = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(preflight)


def _git(repo: Path, *args: str) -> None:
  subprocess.run(
      ['git', *args],
      cwd=repo,
      check=True,
      capture_output=True,
      text=True,
  )


def test_tunix_runtime_change_is_rejected_and_changes_fingerprint(
    tmp_path: Path,
) -> None:
  repo = tmp_path / 'tunix'
  runtime = repo / 'tunix'
  runtime.mkdir(parents=True)
  source = runtime / 'rollout.py'
  source.write_text('VERSION = 1\n')
  _git(repo, 'init')
  _git(repo, 'config', 'user.email', 'test@example.com')
  _git(repo, 'config', 'user.name', 'Test')
  _git(repo, 'add', '.')
  _git(repo, 'commit', '-m', 'initial')

  first = preflight._submodule_runtime_identity(repo, ('tunix/',))
  source.write_text('VERSION = 2\n')
  with pytest.raises(RuntimeError, match='not clean'):
    preflight._submodule_runtime_identity(repo, ('tunix/',))
  _git(repo, 'add', '.')
  _git(repo, 'commit', '-m', 'change runtime')
  second = preflight._submodule_runtime_identity(repo, ('tunix/',))

  assert first['head'] != second['head']
  assert first['runtime']['sha256'] != second['runtime']['sha256']


def test_dataset_artifact_change_changes_fingerprint(tmp_path: Path) -> None:
  first_file = tmp_path / 'train-00000.arrow'
  second_file = tmp_path / 'dataset_info.json'
  first_file.write_bytes(b'row-a')
  second_file.write_text('{"rows": 1}\n')
  before = preflight._file_set_identity(
      tmp_path, [first_file, second_file]
  )

  first_file.write_bytes(b'row-b')
  after = preflight._file_set_identity(
      tmp_path, [first_file, second_file]
  )

  assert before['sha256'] != after['sha256']
  before_hashes = {row['name']: row['sha256'] for row in before['files']}
  after_hashes = {row['name']: row['sha256'] for row in after['files']}
  assert (
      before_hashes['train-00000.arrow']
      != after_hashes['train-00000.arrow']
  )
