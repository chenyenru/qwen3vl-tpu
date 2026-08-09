"""Tests for the fail-closed multihost GRPO preflight."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import tensorstore as ts


_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'grpo_multihost_preflight.py'
)
_SPEC = importlib.util.spec_from_file_location('grpo_multihost_preflight', _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
preflight = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(preflight)


def test_preflight_pins_wandb_resume_semantics_and_imports_entrypoint() -> None:
  assert preflight.REQUIRED_DISTRIBUTION_VERSIONS == {
      'math-verify': '0.9.0',
      'wandb': '0.28.0',
  }
  assert preflight.RUNTIME_SUBMODULES == {
      'vendor/tunix': ('tunix/',),
      'vendor/tpu-vero-eval': ('lmms_eval/',),
  }
  source = _SCRIPT.read_text()
  assert "'wandb'," in source
  assert "'qwen3vl.grpo.__main__'," in source
  assert "'lmms_eval.tasks.chartqa_pro.utils'," in source
  assert "'vero_chart_ocr': ('qwen3vl.reward_fn.vero',)" in source
  assert "_import_identity(repo, args.dataset_task)" in source
  assert "'--ignore-submodules=all'" in source


def test_wandb_auth_identity_reads_netrc_without_serializing_key(
    tmp_path: Path, monkeypatch
) -> None:
  secret = 'a' * 40
  netrc = tmp_path / 'wandb.netrc'
  netrc.write_text(
      'machine api.wandb.ai login test-user password ' + secret + '\n'
  )
  netrc.chmod(0o600)
  monkeypatch.setenv('NETRC', str(netrc))
  monkeypatch.delenv('WANDB_API_KEY', raising=False)

  identity = preflight._wandb_auth_identity(required=True)

  assert identity == {'required': True, 'configured': True}
  assert secret not in json.dumps(identity)
  assert preflight._wandb_auth_identity(required=False) == {
      'required': False,
      'configured': False,
  }


def test_wandb_auth_identity_rejects_unsafe_or_invalid_netrc(
    tmp_path: Path, monkeypatch, capsys
) -> None:
  netrc = tmp_path / 'wandb.netrc'
  netrc.write_text(
      'machine api.wandb.ai login test-user password invalid-secret\n'
  )
  netrc.chmod(0o600)
  monkeypatch.setenv('NETRC', str(netrc))

  with pytest.raises(RuntimeError, match='valid W&B authentication') as error:
    preflight._wandb_auth_identity(required=True)
  assert 'invalid-secret' not in str(error.value)

  parse_secret = 'never-log-malformed-netrc-secret'
  netrc.write_text(
      'machine api.wandb.ai login test-user password '
      + parse_secret
      + ' unexpected-token\n'
  )
  with pytest.raises(RuntimeError, match='valid W&B authentication') as error:
    preflight._wandb_auth_identity(required=True)
  captured = capsys.readouterr()
  assert parse_secret not in str(error.value)
  assert parse_secret not in captured.out
  assert parse_secret not in captured.err

  netrc.write_text(
      'machine api.wandb.ai login test-user password ' + ('b' * 40) + '\n'
  )
  netrc.chmod(0o644)
  with pytest.raises(RuntimeError, match='inaccessible'):
    preflight._wandb_auth_identity(required=True)

  netrc.unlink()
  with pytest.raises(RuntimeError, match='every worker'):
    preflight._wandb_auth_identity(required=True)


def test_wandb_auth_check_is_not_part_of_runtime_fingerprint() -> None:
  source = _SCRIPT.read_text()
  checks = source.index("'checks': checks")
  comparable = source.index("'comparable': comparable")
  assert checks < comparable
  build_report = source[source.index('def build_report'):source.index(
      'def compare_reports'
  )]
  comparable_block = build_report[
      build_report.index('comparable:'):build_report.index('canonical =')
  ]
  assert "'wandb_auth'" not in comparable_block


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


def test_transport_report_compacts_large_file_inventories() -> None:
  files = [
      {
          'name': f'default/ocdbt.process_0/d/{index:08d}',
          'size': 2_000_000_000,
          'sha256': f'{index:064x}',
      }
      for index in range(1_000)
  ]
  report = {
      'schema_version': 2,
      'host': 'worker-0',
      'fingerprint': 'f' * 64,
      'runtime_fingerprint': 'r' * 64,
      'checks': {'wandb_auth': {'configured': True, 'required': True}},
      'comparable': {
          'source': {'git_head': 'a' * 40},
          'checkpoint': {
              'payload': {
                  'file_count': len(files),
                  'sha256': 'c' * 64,
                  'files': files,
              },
          },
      },
      'errors': [],
  }

  encoded = preflight.encode_transport_report(report)
  decoded = json.loads(encoded.removeprefix(preflight.REPORT_PREFIX))

  assert preflight.MAX_TRANSPORT_REPORT_BYTES < 32 * 1024
  assert len(encoded.encode()) <= preflight.MAX_TRANSPORT_REPORT_BYTES
  assert decoded['fingerprint'] == report['fingerprint']
  assert decoded['runtime_fingerprint'] == report['runtime_fingerprint']
  assert decoded['comparable']['checkpoint']['payload'] == {
      'file_count': 1_000,
      'sha256': 'c' * 64,
  }
  assert 'files' in report['comparable']['checkpoint']['payload']


def test_transport_report_rejects_oversized_compacted_payload() -> None:
  report = {
      'errors': ['x' * preflight.MAX_TRANSPORT_REPORT_BYTES],
  }
  with pytest.raises(RuntimeError, match='safe SSH transport limit'):
    preflight.encode_transport_report(report)


def test_compare_reports_rejects_truncated_json_cleanly(tmp_path: Path) -> None:
  reports = tmp_path / 'workers.log'
  reports.write_text(preflight.REPORT_PREFIX + '{"host":"worker-0"')

  with pytest.raises(RuntimeError, match='truncated or invalid JSON'):
    preflight.compare_reports(reports, expected_workers=1)


def _fake_checkpoint(root: Path, *, process_count: int = 2) -> Path:
  checkpoint = root / 'checkpoints'
  checkpoint.mkdir()
  (checkpoint / 'grpo_run_config.json').write_text(json.dumps({
      'manifest_version': 2,
      'grpo_semantics': 'tunix-v1',
      'immutable': {
          'process_count': process_count,
          'optimizer_updates_per_rollout': 4,
      },
      'mutable': {},
  }))
  step = checkpoint / '12'
  item = step / 'default'
  (item / 'array_metadatas').mkdir(parents=True)
  (step / '_CHECKPOINT_METADATA').write_text(json.dumps({
      'item_handlers': {
          'default': (
              'orbax.checkpoint._src.handlers.'
              'pytree_checkpoint_handler.PyTreeCheckpointHandler'
          ),
      },
      'init_timestamp_nsecs': 100,
      'commit_timestamp_nsecs': 200,
      'custom_metadata': {},
  }))

  def leaf(*keys: str) -> dict:
    return {
        'key_metadata': [{'key': key, 'key_type': 2} for key in keys],
        'value_metadata': {'value_type': 'np.ndarray'},
    }

  (item / '_METADATA').write_text(json.dumps({
      'tree_metadata': {
          'model': leaf('model', 'weight', 'value'),
          'optimizer': leaf('optimizer', 'state', 'value'),
          'optimizer_step': leaf('optimizer', 'step', 'value'),
          'total_updates': leaf('total_updates'),
          'rollout_step': leaf('rollout_step'),
      },
      'use_ocdbt': True,
      'use_zarr3': False,
  }))
  (item / 'manifest.ocdbt').write_bytes(b'merged-manifest')
  (item / 'd').mkdir()
  (item / 'd' / 'payload').write_bytes(b'payload')
  for process_index in range(process_count):
    process = item / f'ocdbt.process_{process_index}'
    process.mkdir()
    (process / 'manifest.ocdbt').write_bytes(
        f'process-{process_index}'.encode()
    )
    (item / 'array_metadatas' / f'process_{process_index}').write_bytes(
        f'metadata-{process_index}'.encode()
    )
  return checkpoint


def test_checkpoint_identity_hashes_complete_finalized_payload(
    tmp_path: Path, monkeypatch
) -> None:
  checkpoint = _fake_checkpoint(tmp_path)
  counters = {
      ('total_updates',): 12,
      ('rollout_step',): 3,
      ('optimizer', 'step', 'value'): 12,
  }
  monkeypatch.setattr(
      preflight,
      '_read_ocdbt_scalar',
      lambda item, leaf, use_zarr3: counters[leaf],
  )
  before = preflight._checkpoint_identity(checkpoint, 12)
  assert before is not None
  assert before['counters'] == {
      'total_updates': 12,
      'rollout_step': 3,
      'optimizer_step': 12,
      'optimizer_updates_per_rollout': 4,
  }

  payload = checkpoint / '12' / 'default' / 'd' / 'payload'
  payload.write_bytes(b'changed payload')
  after = preflight._checkpoint_identity(checkpoint, 12)
  assert after is not None
  assert before['payload']['sha256'] != after['payload']['sha256']


def test_checkpoint_counter_reader_uses_actual_ocdbt_values(
    tmp_path: Path,
) -> None:
  item = tmp_path / 'default'
  item.mkdir()
  base = str(item) + '/'
  for name, value, dtype in (
      ('total_updates', 12, '<i8'),
      ('rollout_step', 3, '<i8'),
      ('optimizer.step.value', 12, '<u4'),
  ):
    store = ts.open({
        'driver': 'zarr',
        'kvstore': {
            'driver': 'ocdbt',
            'base': {'driver': 'file', 'path': base},
            'path': name,
        },
        'metadata': {'shape': [], 'chunks': [], 'dtype': dtype},
    }, create=True, open=True).result()
    store.write(np.asarray(value, dtype=np.dtype(dtype))).result()

  assert preflight._read_ocdbt_scalar(
      item, ('total_updates',), use_zarr3=False
  ) == 12
  assert preflight._read_ocdbt_scalar(
      item, ('rollout_step',), use_zarr3=False
  ) == 3
  assert preflight._read_ocdbt_scalar(
      item, ('optimizer', 'step', 'value'), use_zarr3=False
  ) == 12


def test_checkpoint_identity_rejects_incomplete_or_bad_counters(
    tmp_path: Path, monkeypatch
) -> None:
  checkpoint = _fake_checkpoint(tmp_path)
  values = {
      ('total_updates',): 12,
      ('rollout_step',): 2,
      ('optimizer', 'step', 'value'): 11,
  }
  monkeypatch.setattr(
      preflight,
      '_read_ocdbt_scalar',
      lambda item, leaf, use_zarr3: values[leaf],
  )
  with pytest.raises(RuntimeError, match='optimizer step'):
    preflight._checkpoint_identity(checkpoint, 12)

  values[('optimizer', 'step', 'value')] = 12
  with pytest.raises(RuntimeError, match='rollout counter'):
    preflight._checkpoint_identity(checkpoint, 12)

  values[('rollout_step',)] = 3
  metadata = checkpoint / '12/default/array_metadatas/process_1'
  metadata.unlink()
  with pytest.raises(RuntimeError, match='array metadata is incomplete'):
    preflight._checkpoint_identity(checkpoint, 12)


def _mountinfo(mount: Path, *, source: str, options: str = 'rw') -> str:
  return (
      f'42 1 0:99 / {mount} {options},nosuid,nodev - '
      f'fuse.gcsfuse {source} rw,user_id=1000\n'
  )


def test_storage_identity_verifies_mount_bucket_region_paths_and_write(
    tmp_path: Path,
) -> None:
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
  assert identity['filesystem'] == 'fuse.gcsfuse'
  assert identity['mount_source'] == 'test_bucket'
  assert identity['tpu_region'] == 'us-east5'
  assert identity['checkpoint_source'] == str(source)
  assert not list(mount.rglob('.qwen3vl_preflight_*'))


@pytest.mark.parametrize(
    ('source', 'location', 'destination_scope', 'match'),
    [
        ('wrong_bucket', 'US-EAST5', 'inside', 'does not match'),
        ('test_bucket', 'US-CENTRAL1', 'inside', 'region'),
        ('test_bucket', 'US-EAST5', 'outside', 'outside verified'),
    ],
)
def test_storage_identity_rejects_mismatched_storage(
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
