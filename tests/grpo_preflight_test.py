"""Tests for the multi-host GRPO preflight."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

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


def _report(host: str, *, head: str = 'abc') -> dict:
  return {
      'schema_version': 1,
      'host': host,
      'comparable': {
          'source': {'git_head': head, 'submodules': {}},
          'imports': {},
          'paths': {},
          'storage': {},
          'topology': {},
      },
  }


def test_compare_reports_accepts_matching_workers(tmp_path: Path) -> None:
  path = tmp_path / 'workers.log'
  path.write_text('\n'.join(
      preflight.encode_transport_report(_report(host))
      for host in ('worker-0', 'worker-1')
  ))
  preflight.compare_reports(path, expected_workers=2)


def test_compare_reports_rejects_mismatch_and_invalid_json(
    tmp_path: Path,
) -> None:
  path = tmp_path / 'workers.log'
  path.write_text('\n'.join((
      preflight.encode_transport_report(_report('worker-0')),
      preflight.encode_transport_report(_report('worker-1', head='def')),
  )))
  with pytest.raises(RuntimeError, match='prerequisites differ'):
    preflight.compare_reports(path, expected_workers=2)

  path.write_text(preflight.REPORT_PREFIX + '{')
  with pytest.raises(RuntimeError, match='invalid JSON'):
    preflight.compare_reports(path, expected_workers=1)


def _mountinfo(mount: Path, *, source: str, options: str = 'rw') -> str:
  return (
      f'42 1 0:99 / {mount} {options},nosuid,nodev - '
      f'fuse.gcsfuse {source} rw,user_id=1000\n'
  )


def test_storage_checks_bucket_region_scope_and_write(tmp_path: Path) -> None:
  mount = tmp_path / 'bucket'
  source = mount / 'runs/source'
  destination = mount / 'runs/new/checkpoints'
  source.mkdir(parents=True)
  identity = preflight._storage_identity(
      bucket_mount=mount,
      gcs_bucket='gs://test_bucket',
      zone='us-east5-a',
      bucket_location='US-EAST5',
      checkpoint_source=source,
      checkpoint_destination=destination,
      mountinfo_text=_mountinfo(mount, source='test_bucket'),
  )
  assert identity == {
      'bucket': 'test_bucket',
      'region': 'us-east5',
      'mount_point': str(mount),
      'filesystem': 'fuse.gcsfuse',
  }
  assert not list(mount.rglob('.qwen3vl_preflight_*'))


@pytest.mark.parametrize(
    ('source', 'location', 'destination_scope', 'match'),
    [
        ('wrong_bucket', 'US-EAST5', 'inside', 'does not match'),
        ('test_bucket', 'US-CENTRAL1', 'inside', 'differ'),
        ('test_bucket', 'US-EAST5', 'outside', 'outside'),
    ],
)
def test_storage_rejects_invalid_configuration(
    tmp_path: Path,
    source: str,
    location: str,
    destination_scope: str,
    match: str,
) -> None:
  mount = tmp_path / 'bucket'
  mount.mkdir()
  destination = (
      mount / 'run' if destination_scope == 'inside' else tmp_path / 'outside'
  )
  with pytest.raises(RuntimeError, match=match):
    preflight._storage_identity(
        bucket_mount=mount,
        gcs_bucket='gs://test_bucket',
        zone='us-east5-a',
        bucket_location=location,
        checkpoint_source=None,
        checkpoint_destination=destination,
        mountinfo_text=_mountinfo(mount, source=source),
        probe_writable=False,
    )


def test_path_and_topology_checks(tmp_path: Path) -> None:
  model = tmp_path / 'model'
  model.mkdir()
  (model / 'config.json').write_text('{}')
  (model / 'model.safetensors').write_bytes(b'weights')
  cache = tmp_path / 'datasets'
  cache.mkdir()
  destination = tmp_path / 'bucket/checkpoints'
  args = argparse.Namespace(
      model_dir=model,
      dataset_cache=cache,
      dataset_id='HuggingFaceM4/ChartQA',
      checkpoint_dir=None,
      checkpoint_step=None,
      checkpoint_destination=destination,
      process_count=4,
      chips_per_host=8,
      mesh_shape='4,8',
  )
  assert preflight._path_identity(args)['model_dir'] == str(model)
  assert preflight._topology(args)['mesh_shape'] == [4, 8]
  args.mesh_shape = '8,4'
  with pytest.raises(RuntimeError, match='Mesh must be'):
    preflight._topology(args)
