from __future__ import annotations

import types

from qwen3vl.token_shift import checkpoints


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
