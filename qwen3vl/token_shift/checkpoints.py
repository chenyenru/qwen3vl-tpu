"""Fail-closed full-state checkpoint restore helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from flax import nnx
import jax
from jax._src import distributed as jax_distributed
import orbax.checkpoint as ocp


def initialize_distributed(
    expected_process_count: int,
    *,
    timeout_seconds: int = 600,
) -> int:
  """Initialize PJRT before Orbax and return its canonical process index."""
  if not jax.distributed.is_initialized():
    jax.distributed.initialize(initialization_timeout=timeout_seconds)
  observed_count = jax.process_count()
  observed_index = jax.process_index()
  if observed_count != expected_process_count:
    raise ValueError(
        'JAX distributed process count differs from the requested shard count: '
        f'{observed_count} != {expected_process_count}.'
    )
  if not 0 <= observed_index < observed_count:
    raise ValueError(f'invalid JAX process index {observed_index}/{observed_count}.')
  return observed_index


def finalize_distributed(
    barrier_key: str,
    *,
    timeout_seconds: int = 1800,
) -> None:
  """Wait on the host coordination service, then shut JAX down together.

  A device collective is deliberately not used here: workers score independent
  trajectories and can finish many minutes apart. Dispatching a cross-host
  device collective while a straggler is still executing host-local inference
  can wedge its TPU queue. The coordination-service barrier is host-only and
  makes every process enter JAX's shutdown barrier at approximately the same
  time.
  """
  if not jax.distributed.is_initialized():
    return
  wait_at_host_barrier(barrier_key, timeout_seconds=timeout_seconds)
  jax.distributed.shutdown()


def wait_at_host_barrier(
    barrier_key: str,
    *,
    timeout_seconds: int = 1800,
) -> None:
  """Synchronize distributed hosts without dispatching a TPU collective.

  This is required between host-local eager inference and a subsequent device
  collective. A fast host must not enqueue that collective while a slow host
  still has local inference in flight, or the slow host's TPU queue can wedge
  behind the pending collective.
  """
  if not jax.distributed.is_initialized() or jax.process_count() <= 1:
    return
  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        f'distributed client is unavailable before barrier {barrier_key!r}.'
    )
  client.wait_at_barrier(barrier_key, timeout_seconds * 1000)


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
      digest.update(chunk)
  return digest.hexdigest()


def validate_checkpoint_counters(
    checkpoint_dir: str | Path, step: int
) -> dict[str, Any]:
  """Validate finalized metadata and update/optimizer/rollout counters."""
  step_root = Path(checkpoint_dir) / str(step)
  checkpoint_metadata_path = step_root / '_CHECKPOINT_METADATA'
  pytree_metadata_path = step_root / 'default' / '_METADATA'
  if not checkpoint_metadata_path.is_file() or not pytree_metadata_path.is_file():
    raise FileNotFoundError(
        f'checkpoint {step_root} is not finalized or lacks PyTree metadata.'
    )
  metadata = json.loads(checkpoint_metadata_path.read_text(encoding='utf-8'))
  custom = metadata.get('custom_metadata')
  if not isinstance(custom, Mapping):
    raise ValueError(f'checkpoint {step_root} has no custom counter metadata.')
  counters = {
      'total_updates': int(custom.get('total_updates', -1)),
      'optimizer_step': int(custom.get('optimizer_step', -1)),
      'rollout_step': int(custom.get('rollout_step', -1)),
  }
  if counters['total_updates'] != step or counters['optimizer_step'] != step:
    raise ValueError(f'checkpoint {step_root} counters are {counters}.')
  if not 1 <= counters['rollout_step'] <= step:
    raise ValueError(f'checkpoint {step_root} counters are {counters}.')
  return {
      **counters,
      'checkpoint_metadata_sha256': _sha256_file(checkpoint_metadata_path),
      'pytree_metadata_sha256': _sha256_file(pytree_metadata_path),
  }


def restore_model_state(
    manager: ocp.CheckpointManager,
    step: int,
    model: nnx.Module,
):
  """Restore only the actor subtree from a validated full-state checkpoint."""
  validate_checkpoint_counters(manager.directory, step)
  target = {'model': nnx.state(model, nnx.Param)}
  restore_args = ocp.checkpoint_utils.construct_restore_args(target=target)
  restored = manager.restore(
      step,
      args=ocp.args.PyTreeRestore(
          item=target,
          restore_args=restore_args,
          partial_restore=True,
      ),
  )
  if not isinstance(restored, Mapping) or 'model' not in restored:
    raise ValueError(f'checkpoint {step} did not restore an actor subtree.')
  return restored['model']


def update_model(model: nnx.Module, state) -> None:
  """Install restored parameters and block until all arrays are readable."""
  nnx.update(model, state)
  for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)):
    block = getattr(leaf, 'block_until_ready', None)
    if block is not None:
      block()
  jax.effects_barrier()
