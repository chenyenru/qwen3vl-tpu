"""Tests for append-only, same-run W&B checkpoint continuation."""

from __future__ import annotations

import dataclasses
import json
import sys
import types

import numpy as np
import pytest

from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import runtime
from qwen3vl.grpo import tracking
from qwen3vl.grpo import wandb_continuation


def _config(tmp_path, **changes):
  config = config_lib.TrainerConfig.from_env({})
  return dataclasses.replace(
      config,
      wandb_enabled=True,
      ckpt_dir=str(tmp_path / 'destination'),
      **changes,
  )


def _metadata(
    *,
    run_id='original-id',
    project='project',
    entity='entity',
    original_name='original-name',
    mode='online',
):
  return tracking.WandbRunMetadata(
      run_id=run_id,
      project=project,
      entity=entity,
      original_name=original_name,
      mode=mode,
      url=f'https://wandb.example/{entity}/{project}/{run_id}',
  )


def _resume_config(tmp_path, **changes):
  source = tmp_path / 'source'
  tracking.persist_wandb_run_metadata(source, _metadata())
  defaults = dict(
      resume_from=str(source),
      resume_from_step=4,
      wandb_project='project',
      wandb_project_explicit=True,
      wandb_entity='entity',
      wandb_entity_explicit=True,
      wandb_run_name='new-launch-name',
  )
  defaults.update(changes)
  return _config(tmp_path, **defaults)


def test_metadata_round_trip_retains_legacy_id(tmp_path) -> None:
  metadata = _metadata()
  tracking.persist_wandb_run_metadata(tmp_path, metadata)
  assert tracking.read_wandb_run_metadata(tmp_path) == metadata
  assert (
      tmp_path / tracking.WANDB_RUN_ID_FILENAME
  ).read_text().strip() == metadata.run_id
  raw = json.loads(
      (tmp_path / tracking.WANDB_RUN_METADATA_FILENAME).read_text()
  )
  assert raw['schema_version'] == 1
  assert raw['original_name'] == 'original-name'


def test_logged_watermark_is_mandatory_only_for_resumable_runs(
    tmp_path, monkeypatch
) -> None:
  calls = []

  def write(directory, filename, value):
    calls.append((directory, filename, value))

  monkeypatch.setattr(tracking, 'write_int_file', write)
  assert not tracking.persist_wandb_logged_until(
      tmp_path, 8, checkpoints_disabled=True
  )
  assert calls == []
  assert tracking.persist_wandb_logged_until(
      tmp_path, 8, checkpoints_disabled=False
  )
  assert calls == [(tmp_path, tracking.WANDB_LOGGED_UNTIL_FILENAME, 8)]


def test_logged_watermark_io_failure_is_fatal_for_resumable_run(
    tmp_path, monkeypatch
) -> None:
  def fail(*_args, **_kwargs):
    raise OSError('gcsfuse write failed')

  monkeypatch.setattr(tracking, 'write_int_file', fail)
  with pytest.raises(OSError, match='gcsfuse write failed'):
    tracking.persist_wandb_logged_until(
        tmp_path, 8, checkpoints_disabled=False
    )


def _continuation_checkpoint(
    tmp_path, *, step: int, updates_per_rollout: int, rollout_step: int
):
  manifest = tracking.build_run_manifest(
      immutable={
          'optimizer_updates_per_rollout': updates_per_rollout,
      },
      mutable={},
  )
  tracking.ensure_run_manifest(tmp_path, manifest)
  step_path = tmp_path / str(step)
  step_path.mkdir()
  (step_path / '_CHECKPOINT_METADATA').write_text(json.dumps({
      'custom_metadata': {
          'qwen3vl_full_state_schema_version': 1,
          'total_updates': step,
          'optimizer_step': step,
          'rollout_step': rollout_step,
      },
  }))


def test_continuation_counters_derive_rollout_from_v2_manifest(tmp_path) -> None:
  _continuation_checkpoint(
      tmp_path, step=12, updates_per_rollout=3, rollout_step=4
  )
  assert wandb_continuation._checkpoint_counters(str(tmp_path), 12) == {
      'qwen3vl_full_state_schema_version': 1,
      'total_updates': 12,
      'optimizer_step': 12,
      'rollout_step': 4,
  }


def test_continuation_counters_reject_manifest_or_counter_drift(
    tmp_path,
) -> None:
  _continuation_checkpoint(
      tmp_path, step=10, updates_per_rollout=3, rollout_step=3
  )
  with pytest.raises(RuntimeError, match='expected'):
    wandb_continuation._checkpoint_counters(str(tmp_path), 10)

  manifest_path = tmp_path / tracking.RUN_MANIFEST_FILENAME
  manifest = json.loads(manifest_path.read_text())
  manifest['immutable']['optimizer_updates_per_rollout'] = True
  manifest_path.write_text(json.dumps(manifest))
  with pytest.raises(RuntimeError, match='optimizer_updates_per_rollout'):
    wandb_continuation._checkpoint_counters(str(tmp_path), 10)


def test_metadata_rejects_legacy_id_disagreement(tmp_path) -> None:
  tracking.persist_wandb_run_metadata(tmp_path, _metadata())
  tracking.write_text_file(
      tmp_path, tracking.WANDB_RUN_ID_FILENAME, 'different-id'
  )
  with pytest.raises(RuntimeError, match='identity mismatch'):
    tracking.read_wandb_run_metadata(tmp_path)


def test_metadata_publishes_structured_identity_before_legacy_id(
    tmp_path, monkeypatch
) -> None:
  calls = []
  original_json = tracking._write_json_file
  original_text = tracking.write_text_file

  def record_json(*args, **kwargs):
    calls.append('json')
    return original_json(*args, **kwargs)

  def interrupt_legacy(*args, **kwargs):
    calls.append('legacy')
    raise OSError('simulated compatibility write interruption')

  monkeypatch.setattr(tracking, '_write_json_file', record_json)
  monkeypatch.setattr(tracking, 'write_text_file', interrupt_legacy)
  with pytest.raises(OSError, match='simulated'):
    tracking.persist_wandb_run_metadata(tmp_path, _metadata())
  assert calls == ['json', 'legacy']
  monkeypatch.setattr(tracking, 'write_text_file', original_text)
  assert tracking.read_wandb_run_metadata(tmp_path) == _metadata()


def test_fresh_explicit_id_uses_never_and_not_run_name(tmp_path) -> None:
  config = _config(
      tmp_path, wandb_run_id='explicit-id', wandb_run_name='display-name'
  )
  spec = tracking.resolve_wandb_run_spec(config, restored_step=0)
  assert spec is not None
  assert spec.run_id == 'explicit-id'
  assert spec.name == 'display-name'
  assert spec.resume == 'never'

  automatic = dataclasses.replace(config, wandb_run_id=None)
  automatic_spec = tracking.resolve_wandb_run_spec(
      automatic, restored_step=0
  )
  assert automatic_spec is not None
  assert automatic_spec.run_id is None
  assert automatic_spec.resume is None


def test_cross_directory_resume_uses_source_identity_and_name(tmp_path) -> None:
  config = _resume_config(tmp_path)
  spec = tracking.resolve_wandb_run_spec(config, restored_step=4)
  assert spec is not None
  assert spec.run_id == 'original-id'
  assert spec.project == 'project'
  assert spec.entity == 'entity'
  assert spec.original_name == 'original-name'
  assert spec.name is None
  assert spec.resume == 'must'
  assert spec.resume_from is None


def test_chained_resume_keeps_one_identity_across_destinations(tmp_path) -> None:
  first_config = _resume_config(tmp_path)
  first_spec = tracking.resolve_wandb_run_spec(
      first_config, restored_step=4
  )
  assert first_spec is not None
  tracking.persist_wandb_run_metadata(
      first_config.ckpt_dir, _metadata()
  )
  tracking.write_int_file(
      first_config.ckpt_dir, tracking.WANDB_LOGGED_UNTIL_FILENAME, 8
  )

  second_destination = tmp_path / 'second-destination'
  second_config = dataclasses.replace(
      first_config,
      resume_from=first_config.ckpt_dir,
      resume_from_step=8,
      ckpt_dir=str(second_destination),
      wandb_run_name='another-new-name',
  )
  second_spec = tracking.resolve_wandb_run_spec(
      second_config, restored_step=8
  )
  assert second_spec is not None
  assert second_spec.run_id == first_spec.run_id == 'original-id'
  assert second_spec.original_name == 'original-name'
  assert second_spec.name is None
  assert second_spec.resume == 'must'


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'wandb_run_id': 'wrong'}, 'WANDB_RUN_ID'),
        ({'wandb_project': 'wrong'}, 'WANDB_PROJECT'),
        ({'wandb_entity': 'wrong'}, 'WANDB_ENTITY'),
        (
            {'wandb_mode': 'offline', 'wandb_mode_explicit': True},
            'WANDB_MODE',
        ),
    ],
)
def test_resume_rejects_explicit_identity_mismatch(
    tmp_path, change, message
) -> None:
  config = _resume_config(tmp_path, **change)
  with pytest.raises(RuntimeError, match=message):
    tracking.resolve_wandb_run_spec(config, restored_step=4)


@pytest.mark.parametrize('mode', ['offline', 'disabled', 'shared'])
def test_checkpoint_resume_rejects_unverifiable_wandb_mode(
    tmp_path, mode
) -> None:
  source = tmp_path / 'source'
  tracking.persist_wandb_run_metadata(source, _metadata(mode=mode))
  config = _config(
      tmp_path,
      resume_from=str(source),
      resume_from_step=4,
      wandb_project='project',
      wandb_project_explicit=True,
      wandb_entity='entity',
      wandb_entity_explicit=True,
      wandb_mode=mode,
      wandb_mode_explicit=True,
  )
  with pytest.raises(RuntimeError, match='requires source mode "online"'):
    tracking.resolve_wandb_run_spec(config, restored_step=4)


def test_resume_rejects_destination_identity_mismatch(tmp_path) -> None:
  config = _resume_config(tmp_path)
  tracking.persist_wandb_run_metadata(
      config.ckpt_dir, _metadata(run_id='other-id')
  )
  with pytest.raises(RuntimeError, match='destination'):
    tracking.resolve_wandb_run_spec(config, restored_step=4)


@pytest.mark.parametrize('field', ['original_name', 'url'])
def test_rewind_rejects_destination_metadata_conflict_before_init(
    tmp_path, field
) -> None:
  config = _resume_config(tmp_path, wandb_rewind=True)
  destination = dataclasses.replace(
      _metadata(), **{field: f'different-{field}'}
  )
  tracking.persist_wandb_run_metadata(config.ckpt_dir, destination)
  with pytest.raises(RuntimeError, match='destination'):
    tracking.resolve_wandb_run_spec(config, restored_step=4)


def test_legacy_source_accepts_server_verified_destination_on_retry(
    tmp_path,
) -> None:
  source = tmp_path / 'source'
  tracking.write_text_file(
      source, tracking.WANDB_RUN_ID_FILENAME, 'original-id'
  )
  config = _config(
      tmp_path,
      resume_from=str(source),
      resume_from_step=4,
      wandb_project='project',
      wandb_project_explicit=True,
      wandb_run_name='retry-name',
  )
  tracking.persist_wandb_run_metadata(config.ckpt_dir, _metadata())
  spec = tracking.resolve_wandb_run_spec(config, restored_step=4)
  assert spec is not None
  assert spec.entity == 'entity'
  assert spec.original_name == 'original-name'
  assert spec.require_entity_match


def test_legacy_retry_rejects_explicit_entity_destination_conflict(
    tmp_path,
) -> None:
  source = tmp_path / 'source'
  tracking.write_text_file(
      source, tracking.WANDB_RUN_ID_FILENAME, 'original-id'
  )
  config = _config(
      tmp_path,
      resume_from=str(source),
      resume_from_step=4,
      wandb_project='project',
      wandb_project_explicit=True,
      wandb_entity='explicit-entity',
      wandb_entity_explicit=True,
  )
  tracking.persist_wandb_run_metadata(
      config.ckpt_dir, _metadata(entity='different-entity')
  )
  with pytest.raises(RuntimeError, match='legacy resume source'):
    tracking.resolve_wandb_run_spec(config, restored_step=4)


def test_resume_checks_source_and_destination_watermarks(tmp_path) -> None:
  config = _resume_config(tmp_path)
  tracking.write_int_file(
      config.resume_from, tracking.WANDB_LOGGED_UNTIL_FILENAME, 5
  )
  tracking.write_int_file(
      config.ckpt_dir, tracking.WANDB_LOGGED_UNTIL_FILENAME, 7
  )
  with pytest.raises(RuntimeError, match='step 7'):
    tracking.resolve_wandb_run_spec(config, restored_step=4)

  rewind_config = dataclasses.replace(config, wandb_rewind=True)
  spec = tracking.resolve_wandb_run_spec(rewind_config, restored_step=4)
  assert spec is not None
  assert spec.known_logged_until == 7
  assert spec.resume is None
  assert spec.resume_from == 'original-id?_step=4'


def test_resume_rejects_malformed_watermark(tmp_path) -> None:
  config = _resume_config(tmp_path)
  tracking.write_text_file(
      config.resume_from, tracking.WANDB_LOGGED_UNTIL_FILENAME, 'not-an-int'
  )
  with pytest.raises(RuntimeError, match='Invalid wandb_logged_until'):
    tracking.resolve_wandb_run_spec(config, restored_step=4)


@pytest.mark.parametrize('resume', ['allow', 'never'])
def test_checkpoint_resume_rejects_non_must_policy(tmp_path, resume) -> None:
  config = _resume_config(tmp_path, wandb_resume=resume)
  with pytest.raises(RuntimeError, match='unset or "must"'):
    tracking.resolve_wandb_run_spec(config, restored_step=4)


class _FakeRun:
  def __init__(
      self,
      *,
      run_id,
      project,
      entity,
      name,
      step,
      url='https://wandb.example/entity/project/original-id',
  ):
    self.id = run_id
    self.project = project
    self.entity = entity
    self.name = name
    self.step = step
    self.url = url
    self.finished = []

  def finish(self, exit_code=None):
    self.finished.append(exit_code)


class _FakeWandb(types.SimpleNamespace):
  def __init__(self, run):
    super().__init__()
    self.run = run
    self.init_kwargs = None
    self.metrics = []

  def init(self, **kwargs):
    self.init_kwargs = kwargs
    return self.run

  def define_metric(self, *args, **kwargs):
    self.metrics.append((args, kwargs))


def test_initialize_allows_next_step_n_plus_one_and_persists_metadata(
    tmp_path, monkeypatch
) -> None:
  config = _resume_config(tmp_path)
  spec = tracking.resolve_wandb_run_spec(config, restored_step=4)
  fake_run = _FakeRun(
      run_id='original-id',
      project='project',
      entity='entity',
      name='original-name',
      step=5,
  )
  fake_wandb = _FakeWandb(fake_run)
  monkeypatch.setitem(sys.modules, 'wandb', fake_wandb)

  result = tracking.initialize_wandb(
      config,
      is_primary=True,
      run_spec=spec,
      optimizer_updates_per_rollout=2,
  )

  assert result is fake_wandb
  assert fake_wandb.init_kwargs['id'] == 'original-id'
  assert fake_wandb.init_kwargs['name'] is None
  assert fake_wandb.init_kwargs['force'] is True
  assert fake_wandb.init_kwargs['settings'] == {
      'init_timeout': 90.0,
      'finish_timeout': 15.0,
  }
  assert fake_wandb.init_kwargs['resume'] == 'must'
  assert 'resume_from' not in fake_wandb.init_kwargs
  persisted = tracking.read_wandb_run_metadata(config.ckpt_dir)
  assert persisted is not None
  assert persisted.run_id == 'original-id'
  assert persisted.original_name == 'original-name'
  assert persisted.url == _metadata().url


def test_initialize_rejects_remote_history_ahead_of_checkpoint(
    tmp_path, monkeypatch
) -> None:
  config = _resume_config(tmp_path)
  spec = tracking.resolve_wandb_run_spec(config, restored_step=4)
  fake_run = _FakeRun(
      run_id='original-id',
      project='project',
      entity='entity',
      name='original-name',
      step=8,
  )
  monkeypatch.setitem(sys.modules, 'wandb', _FakeWandb(fake_run))
  with pytest.raises(RuntimeError, match='already at step 7'):
    tracking.initialize_wandb(
        config,
        is_primary=True,
        run_spec=spec,
        optimizer_updates_per_rollout=2,
    )
  assert fake_run.finished == [1]
  assert not (
      tmp_path / 'destination' / tracking.WANDB_RUN_METADATA_FILENAME
  ).exists()


def test_initialize_explicit_rewind_uses_resume_from(
    tmp_path, monkeypatch
) -> None:
  config = _resume_config(tmp_path, wandb_rewind=True)
  spec = tracking.resolve_wandb_run_spec(config, restored_step=4)
  fake_run = _FakeRun(
      run_id='original-id',
      project='project',
      entity='entity',
      name='original-name',
      step=5,
  )
  fake_wandb = _FakeWandb(fake_run)
  monkeypatch.setitem(sys.modules, 'wandb', fake_wandb)
  tracking.initialize_wandb(
      config,
      is_primary=True,
      run_spec=spec,
      optimizer_updates_per_rollout=2,
  )
  assert 'resume' not in fake_wandb.init_kwargs
  assert 'id' not in fake_wandb.init_kwargs
  assert fake_wandb.init_kwargs['resume_from'] == 'original-id?_step=4'


@pytest.mark.parametrize(
    ('attribute', 'value', 'message'),
    [
        ('id', 'different-id', 'initialized id'),
        ('project', 'different-project', 'initialized project'),
        ('entity', 'different-entity', 'initialized entity'),
        ('url', 'https://different-url', 'resumed run URL'),
    ],
)
def test_rewind_rejects_returned_identity_drift(
    tmp_path, monkeypatch, attribute, value, message
) -> None:
  config = _resume_config(tmp_path, wandb_rewind=True)
  spec = tracking.resolve_wandb_run_spec(config, restored_step=4)
  fake_run = _FakeRun(
      run_id='original-id',
      project='project',
      entity='entity',
      name='original-name',
      step=5,
  )
  setattr(fake_run, attribute, value)
  monkeypatch.setitem(sys.modules, 'wandb', _FakeWandb(fake_run))
  with pytest.raises(RuntimeError, match=message):
    tracking.initialize_wandb(
        config,
        is_primary=True,
        run_spec=spec,
        optimizer_updates_per_rollout=2,
    )
  assert fake_run.finished == [1]


class _FakeCoordinationClient:
  def __init__(self, status=None):
    self.values = {}
    if status is not None:
      self.values['run_wandb_init_primary_status'] = json.dumps(status)
    self.barriers = []
    self.deleted = []

  def key_value_set(self, key, value):
    self.values[key] = value

  def wait_at_barrier(self, name, timeout_ms):
    self.barriers.append((name, timeout_ms))

  def blocking_key_value_get(self, key, timeout_ms):
    return self.values[key]

  def key_value_delete(self, key):
    self.deleted.append(key)
    self.values.pop(key, None)


def test_multihost_wandb_metrics_use_coordination_service(monkeypatch) -> None:
  config = config_lib.TrainerConfig.from_env({'QWEN3VL_RUN_ID': 'run'})
  client = _FakeCoordinationClient()
  peer = {
      'train': {'shape': [1, 2], 'values': [[3.0, 4.0]]},
      'reward': {'shape': [2], 'values': [0.3, 0.4]},
  }
  client.values['run_wandb_metrics_7_1'] = json.dumps(peer)
  monkeypatch.setattr(runtime.jax, 'process_count', lambda: 2)
  monkeypatch.setattr(runtime.jax, 'process_index', lambda: 0)
  monkeypatch.setattr(runtime.jax_distributed.global_state, 'client', client)

  gathered = runtime.gather_wandb_metrics(
      config,
      7,
      {
          'train': np.asarray([[1.0, 2.0]], dtype=np.float32),
          'reward': np.asarray([0.1, 0.2], dtype=np.float32),
      },
  )

  assert gathered is not None
  np.testing.assert_allclose(
      gathered['train'], [[[1.0, 2.0]], [[3.0, 4.0]]]
  )
  np.testing.assert_allclose(gathered['reward'], [[0.1, 0.2], [0.3, 0.4]])
  assert client.barriers == [('run_wandb_metrics_7_ready', 1_800_000)]
  assert client.deleted == [
      'run_wandb_metrics_7_0',
      'run_wandb_metrics_7_1',
  ]


def test_nonprimary_wandb_metrics_return_after_barrier(monkeypatch) -> None:
  config = config_lib.TrainerConfig.from_env({'QWEN3VL_RUN_ID': 'run'})
  client = _FakeCoordinationClient()
  monkeypatch.setattr(runtime.jax, 'process_count', lambda: 2)
  monkeypatch.setattr(runtime.jax, 'process_index', lambda: 1)
  monkeypatch.setattr(runtime.jax_distributed.global_state, 'client', client)

  assert runtime.gather_wandb_metrics(
      config, 3, {'value': np.asarray([1.0])}
  ) is None
  assert 'run_wandb_metrics_3_1' in client.values
  assert client.barriers == [('run_wandb_metrics_3_ready', 1_800_000)]


def test_primary_wandb_failure_is_published_to_all_hosts(monkeypatch) -> None:
  config = config_lib.TrainerConfig.from_env({'QWEN3VL_RUN_ID': 'run'})
  client = _FakeCoordinationClient()
  monkeypatch.setattr(runtime.jax, 'process_count', lambda: 2)
  monkeypatch.setattr(runtime.jax, 'process_index', lambda: 0)
  monkeypatch.setattr(runtime.jax_distributed.global_state, 'client', client)
  with pytest.raises(RuntimeError, match='login failed'):
    runtime.coordinate_primary_initialization(
        config, 'wandb_init', ValueError('login failed')
    )
  assert json.loads(
      client.values['run_wandb_init_primary_status']
  ) == {'ok': False, 'error': 'ValueError: login failed'}

  peer_client = _FakeCoordinationClient(
      {'ok': False, 'error': 'ValueError: login failed'}
  )
  monkeypatch.setattr(runtime.jax, 'process_index', lambda: 1)
  monkeypatch.setattr(
      runtime.jax_distributed.global_state, 'client', peer_client
  )
  with pytest.raises(RuntimeError, match='login failed'):
    runtime.coordinate_primary_initialization(
        config, 'wandb_init', None
    )
