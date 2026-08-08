from __future__ import annotations

import json
from pathlib import Path
import types

import pytest

from qwen3vl.token_shift import checkpoints


def _write_checkpoint_metadata(
    root: Path, *, step: int, custom_metadata: dict | None
) -> None:
  step_root = root / str(step)
  default = step_root / 'default'
  default.mkdir(parents=True)
  (step_root / '_CHECKPOINT_METADATA').write_text(json.dumps({
      'custom_metadata': custom_metadata,
  }))
  leaves = [
      ('model', 'layer', 'value'),
      ('optimizer', 'step', 'value'),
      ('optimizer', 'opt_state', '0', 'count', 'value'),
      ('optimizer', 'opt_state', '2', 'count', 'value'),
      ('total_updates',),
      ('rollout_step',),
  ]
  tree_metadata = {
      str(index): {
          'key_metadata': [{'key': key} for key in leaf],
      }
      for index, leaf in enumerate(leaves)
  }
  (default / '_METADATA').write_text(json.dumps({
      'tree_metadata': tree_metadata,
      'use_ocdbt': True,
      'use_zarr3': False,
  }))


def _counter_values() -> dict[tuple[str, ...], int]:
  return {
      ('total_updates',): 222,
      ('rollout_step',): 111,
      ('optimizer', 'step', 'value'): 222,
      ('optimizer', 'opt_state', '0', 'count', 'value'): 222,
      ('optimizer', 'opt_state', '2', 'count', 'value'): 222,
  }


def test_legacy_checkpoint_reads_authoritative_ocdbt_counters(
    tmp_path: Path, monkeypatch
) -> None:
  _write_checkpoint_metadata(tmp_path, step=222, custom_metadata={})
  values = _counter_values()
  monkeypatch.setattr(
      checkpoints,
      '_read_checkpoint_scalar',
      lambda item_path, leaf, use_zarr3: values[leaf],
  )

  observed = checkpoints.validate_checkpoint_counters(tmp_path, 222)

  assert observed['total_updates'] == 222
  assert observed['optimizer_step'] == 222
  assert observed['rollout_step'] == 111
  assert observed['optimizer_counts'] == {
      'optimizer.opt_state.0.count.value': 222,
      'optimizer.opt_state.2.count.value': 222,
  }
  assert observed['validation_method'] == 'orbax_ocdbt_scalars_legacy_v1'


def test_modern_checkpoint_crosschecks_custom_and_stored_counters(
    tmp_path: Path, monkeypatch
) -> None:
  custom = {
      'qwen3vl_full_state_schema_version': 1,
      'total_updates': 222,
      'optimizer_step': 222,
      'rollout_step': 111,
  }
  _write_checkpoint_metadata(tmp_path, step=222, custom_metadata=custom)
  values = _counter_values()
  monkeypatch.setattr(
      checkpoints,
      '_read_checkpoint_scalar',
      lambda item_path, leaf, use_zarr3: values[leaf],
  )
  observed = checkpoints.validate_checkpoint_counters(tmp_path, 222)
  assert observed['validation_method'].endswith(
      'custom_metadata_crosscheck_v1'
  )

  values[('optimizer', 'opt_state', '2', 'count', 'value')] = 221
  with pytest.raises(ValueError, match='optimizer counts'):
    checkpoints.validate_checkpoint_counters(tmp_path, 222)


def test_checkpoint_rejects_custom_counter_disagreement(
    tmp_path: Path, monkeypatch
) -> None:
  custom = {
      'total_updates': 222,
      'optimizer_step': 222,
      'rollout_step': 110,
  }
  _write_checkpoint_metadata(tmp_path, step=222, custom_metadata=custom)
  values = _counter_values()
  monkeypatch.setattr(
      checkpoints,
      '_read_checkpoint_scalar',
      lambda item_path, leaf, use_zarr3: values[leaf],
  )
  with pytest.raises(ValueError, match='do not match stored counters'):
    checkpoints.validate_checkpoint_counters(tmp_path, 222)


def test_distributed_initialization_precedes_topology_check(monkeypatch) -> None:
  calls = []
  monkeypatch.setattr(
      checkpoints.jax.distributed, 'is_initialized', lambda: False
  )
  monkeypatch.setattr(
      checkpoints.jax.distributed,
      'initialize',
      lambda **kwargs: calls.append(('initialize', kwargs)),
  )
  monkeypatch.setattr(
      checkpoints.jax, 'process_count', lambda: calls.append(('count',)) or 16
  )
  monkeypatch.setattr(
      checkpoints.jax, 'process_index', lambda: calls.append(('index',)) or 7
  )

  observed = checkpoints.initialize_distributed(16, timeout_seconds=123)

  assert calls == [
      ('initialize', {'initialization_timeout': 123}),
      ('count',),
      ('index',),
  ]
  assert observed == 7


def test_distributed_finalization_uses_host_barrier_before_shutdown(
    monkeypatch,
) -> None:
  calls = []
  client = types.SimpleNamespace(
      wait_at_barrier=lambda key, timeout: calls.append(
          ('barrier', key, timeout)
      )
  )
  monkeypatch.setattr(
      checkpoints.jax.distributed, 'is_initialized', lambda: True
  )
  monkeypatch.setattr(checkpoints.jax, 'process_count', lambda: 16)
  monkeypatch.setattr(
      checkpoints,
      'jax_distributed',
      types.SimpleNamespace(global_state=types.SimpleNamespace(client=client)),
  )
  monkeypatch.setattr(
      checkpoints.jax.distributed,
      'shutdown',
      lambda: calls.append(('shutdown',)),
  )

  checkpoints.finalize_distributed('run_score_ready', timeout_seconds=321)

  assert calls == [
      ('barrier', 'run_score_ready', 321_000),
      ('shutdown',),
  ]


def test_host_barrier_uses_coordination_service_without_shutdown(
    monkeypatch,
) -> None:
  calls = []
  client = types.SimpleNamespace(
      wait_at_barrier=lambda key, timeout: calls.append(
          ('barrier', key, timeout)
      )
  )
  monkeypatch.setattr(
      checkpoints.jax.distributed, 'is_initialized', lambda: True
  )
  monkeypatch.setattr(checkpoints.jax, 'process_count', lambda: 16)
  monkeypatch.setattr(
      checkpoints,
      'jax_distributed',
      types.SimpleNamespace(global_state=types.SimpleNamespace(client=client)),
  )
  monkeypatch.setattr(
      checkpoints.jax.distributed,
      'shutdown',
      lambda: calls.append(('shutdown',)),
  )

  checkpoints.wait_at_host_barrier(
      'run_sentinels_ready', timeout_seconds=456
  )

  assert calls == [('barrier', 'run_sentinels_ready', 456_000)]
