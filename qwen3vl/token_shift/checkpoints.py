"""Fail-closed full-state checkpoint restore helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from flax import nnx
import jax
from jax._src import distributed as jax_distributed
import numpy as np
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


def _orbax_leaf_names(metadata: Mapping[str, Any]) -> set[tuple[str, ...]]:
  """Return logical PyTree leaf paths from finalized Orbax metadata."""
  tree_metadata = metadata.get('tree_metadata')
  if not isinstance(tree_metadata, Mapping):
    raise ValueError('Orbax _METADATA has no tree_metadata object.')
  leaves: set[tuple[str, ...]] = set()
  for row in tree_metadata.values():
    keys = row.get('key_metadata') if isinstance(row, Mapping) else None
    if not isinstance(keys, list) or not keys:
      raise ValueError('Orbax tree metadata contains an invalid leaf.')
    try:
      leaves.add(tuple(str(key['key']) for key in keys))
    except (KeyError, TypeError) as error:
      raise ValueError('Orbax tree metadata contains an invalid key.') from error
  return leaves


def _read_checkpoint_scalar(
    item_path: Path, leaf: tuple[str, ...], *, use_zarr3: bool
) -> int:
  """Read one integer scalar from a finalized Orbax OCDBT item."""
  import tensorstore as ts

  name = '.'.join(leaf)
  spec = {
      'driver': 'zarr3' if use_zarr3 else 'zarr',
      'kvstore': {
          'driver': 'ocdbt',
          'base': {'driver': 'file', 'path': str(item_path) + os.sep},
          'path': name,
      },
  }
  try:
    value = np.asarray(ts.open(spec, open=True).result().read().result())
  except Exception as error:
    raise ValueError(
        f'checkpoint scalar {name!r} is unreadable in {item_path}.'
    ) from error
  if value.shape != () or value.dtype.kind not in 'iu':
    raise ValueError(
        f'checkpoint scalar {name!r} must be an integer scalar; '
        f'got shape={value.shape}, dtype={value.dtype}.'
    )
  return int(value)


def validate_checkpoint_counters(
    checkpoint_dir: str | Path, step: int
) -> dict[str, Any]:
  """Validate finalized metadata and stored update/optimizer counters.

  Newer Qwen3-VL checkpoints duplicate the counters in manager-level custom
  metadata. Historical checkpoints (including the canonical ChartQA step 222)
  predate that duplication but store the authoritative scalar leaves in the
  finalized Orbax OCDBT item. Always read those leaves, and cross-check custom
  metadata when it is present.
  """
  step_root = Path(checkpoint_dir) / str(step)
  checkpoint_metadata_path = step_root / '_CHECKPOINT_METADATA'
  pytree_metadata_path = step_root / 'default' / '_METADATA'
  if not checkpoint_metadata_path.is_file() or not pytree_metadata_path.is_file():
    raise FileNotFoundError(
        f'checkpoint {step_root} is not finalized or lacks PyTree metadata.'
    )
  try:
    metadata = json.loads(
        checkpoint_metadata_path.read_text(encoding='utf-8')
    )
    pytree_metadata = json.loads(
        pytree_metadata_path.read_text(encoding='utf-8')
    )
  except (OSError, TypeError, ValueError) as error:
    raise ValueError(f'checkpoint {step_root} has invalid metadata.') from error
  if not isinstance(metadata, Mapping) or not isinstance(
      pytree_metadata, Mapping
  ):
    raise ValueError(f'checkpoint {step_root} metadata must be JSON objects.')

  leaves = _orbax_leaf_names(pytree_metadata)
  required_roots = {'model', 'optimizer', 'total_updates', 'rollout_step'}
  missing_roots = sorted(required_roots - {leaf[0] for leaf in leaves})
  if missing_roots:
    raise ValueError(
        f'checkpoint {step_root} is missing full-state roots: {missing_roots}.'
    )
  optimizer_step_leaf = ('optimizer', 'step', 'value')
  required_leaves = {
      ('total_updates',),
      ('rollout_step',),
      optimizer_step_leaf,
  }
  missing_leaves = sorted(required_leaves - leaves)
  if missing_leaves:
    raise ValueError(
        f'checkpoint {step_root} is missing counter leaves: {missing_leaves}.'
    )
  optimizer_count_leaves = sorted(
      leaf
      for leaf in leaves
      if len(leaf) >= 4
      and leaf[0] == 'optimizer'
      and leaf[-2:] == ('count', 'value')
  )
  if not optimizer_count_leaves:
    raise ValueError(f'checkpoint {step_root} has no optimizer count leaves.')

  item_path = step_root / 'default'
  use_zarr3 = bool(pytree_metadata.get('use_zarr3', False))
  counters = {
      'total_updates': _read_checkpoint_scalar(
          item_path, ('total_updates',), use_zarr3=use_zarr3
      ),
      'optimizer_step': _read_checkpoint_scalar(
          item_path, optimizer_step_leaf, use_zarr3=use_zarr3
      ),
      'rollout_step': _read_checkpoint_scalar(
          item_path, ('rollout_step',), use_zarr3=use_zarr3
      ),
  }
  if counters['total_updates'] != step or counters['optimizer_step'] != step:
    raise ValueError(f'checkpoint {step_root} counters are {counters}.')
  if not 1 <= counters['rollout_step'] <= step:
    raise ValueError(f'checkpoint {step_root} counters are {counters}.')
  optimizer_counts = {
      '.'.join(leaf): _read_checkpoint_scalar(
          item_path, leaf, use_zarr3=use_zarr3
      )
      for leaf in optimizer_count_leaves
  }
  mismatched_counts = {
      name: value
      for name, value in optimizer_counts.items()
      if value != step
  }
  if mismatched_counts:
    raise ValueError(
        f'checkpoint {step_root} optimizer counts are {mismatched_counts}.'
    )

  custom = metadata.get('custom_metadata')
  if custom is not None and not isinstance(custom, Mapping):
    raise ValueError(
        f'checkpoint {step_root} custom metadata must be an object.'
    )
  custom = custom or {}
  if custom:
    custom_counters = {}
    for name in ('total_updates', 'optimizer_step', 'rollout_step'):
      value = custom.get(name)
      if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f'checkpoint {step_root} has invalid custom counter {name}.'
        )
      custom_counters[name] = value
    if custom_counters != counters:
      raise ValueError(
          f'checkpoint {step_root} custom counters {custom_counters} do not '
          f'match stored counters {counters}.'
      )
  return {
      **counters,
      'optimizer_counts': dict(sorted(optimizer_counts.items())),
      'validation_method': (
          'orbax_ocdbt_scalars_with_custom_metadata_crosscheck_v1'
          if custom
          else 'orbax_ocdbt_scalars_legacy_v1'
      ),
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
