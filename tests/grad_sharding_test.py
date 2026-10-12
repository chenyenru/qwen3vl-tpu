"""CPU tests for QWEN3VL_GRAD_SHARDING=param (training.GRAD_SHARDING): gradients constrained to parameter specs.

Run alone: the fake 8-device CPU platform must be configured before JAX initializes its backends.
"""

import os

os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=8')

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model as model_lib
from qwen3vl.grpo import training
from tests.master_weights_test import _batch, _master_and_bf16


def _accumulate(model, batch, mode, monkeypatch):
  monkeypatch.setattr(training, 'GRAD_SHARDING', mode)
  step = nnx.jit(
      training._completion_grad_accumulate_step_impl,
      static_argnames=('loss_agg_mode',),
  )
  acc = None
  for scale in (0.25, 0.75):
    loss, _, acc = step(model, acc, jnp.asarray(scale, jnp.float32), **batch)
  return float(loss), acc


def test_param_grad_sharding_keeps_values(monkeypatch) -> None:
  master, _ = _master_and_bf16()
  batch = _batch()
  loss_d, grads_d = _accumulate(master, batch, '', monkeypatch)
  loss_p, grads_p = _accumulate(master, batch, 'param', monkeypatch)
  assert loss_d == loss_p
  assert jax.tree.structure(grads_d) == jax.tree.structure(grads_p)
  for a, b in zip(jax.tree.leaves(grads_d), jax.tree.leaves(grads_p)):
    assert a.dtype == b.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_param_specs_align_with_grads_and_shard_on_a_mesh() -> None:
  """The specs tree matches the gradient tree and every spec is valid on a 4x2 (fsdp, tp) mesh (the tiny model has 2 kv heads)."""
  if len(jax.devices()) < 8:
    pytest.skip('needs the fake 8-device CPU platform (run this file alone)')
  master, _ = _master_and_bf16()
  _, _, grads = training._completion_grad_step_impl(master, **_batch())
  specs = nnx.get_partition_spec(nnx.state(master, nnx.Param))
  mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:8]).reshape(4, 2), ('fsdp', 'tp'))
  shardings = jax.tree.map(
      lambda spec: jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec)),
      specs,
  )
  constrained = jax.jit(
      lambda tree: jax.tree.map(jax.lax.with_sharding_constraint, tree, shardings)
  )(grads)
  sharded_leaves = 0
  for g, c, s in zip(jax.tree.leaves(grads), jax.tree.leaves(constrained),
                     jax.tree.leaves(shardings)):
    np.testing.assert_array_equal(np.asarray(g), np.asarray(c))
    assert c.sharding.is_equivalent_to(s, c.ndim)
    sharded_leaves += any(axis is not None for axis in s.spec)
  # The decoder kernels carry fsdp/tp metadata, so most leaves must be sharded.
  assert sharded_leaves >= len(jax.tree.leaves(grads)) // 2, sharded_leaves


def test_invalid_mode_is_rejected(monkeypatch) -> None:
  import importlib
  monkeypatch.setenv('QWEN3VL_GRAD_SHARDING', 'bogus')
  with pytest.raises(ValueError, match='QWEN3VL_GRAD_SHARDING'):
    importlib.reload(training)
  monkeypatch.delenv('QWEN3VL_GRAD_SHARDING')
  importlib.reload(training)
