"""CPU tests for QWEN3VL_REMAT (model.REMAT_MODE): rematerialization policy changes memory, not values."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model
from qwen3vl.grpo import training
from tests.master_weights_test import _batch, _master_and_bf16

_COMPUTE_VIEW = training.compute_view


def _grads(master, mode, monkeypatch, fp32=False):
  monkeypatch.setattr(model, 'REMAT_MODE', mode)
  monkeypatch.setattr(training, 'compute_view', (lambda m: m) if fp32 else _COMPUTE_VIEW)
  for _, m in nnx.iter_graph(master):
    if isinstance(getattr(m, 'config', None), model.ModelConfig):
      m.config.remat_config = model.RematConfig.BLOCK
  step = nnx.jit(training._completion_grad_step_impl, static_argnames=('loss_agg_mode',))
  loss, _, grads = step(master, **_batch())
  return float(loss), jax.tree.leaves(grads)


@pytest.mark.parametrize('mode', ['dots', 'none'])
def test_remat_modes_match_block_in_fp32(mode, monkeypatch) -> None:
  master, _ = _master_and_bf16()
  loss_b, grads_b = _grads(master, 'block', monkeypatch, fp32=True)
  loss_m, grads_m = _grads(master, mode, monkeypatch, fp32=True)
  np.testing.assert_allclose(loss_m, loss_b, rtol=1e-6, atol=1e-8)
  for a, b in zip(grads_m, grads_b):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize('mode', ['dots', 'none'])
def test_remat_modes_match_block_in_bf16_to_rounding(mode, monkeypatch) -> None:
  """With bf16 compute, saved vs recomputed activations may round differently."""
  master, _ = _master_and_bf16()
  loss_b, grads_b = _grads(master, 'block', monkeypatch)
  loss_m, grads_m = _grads(master, mode, monkeypatch)
  np.testing.assert_allclose(loss_m, loss_b, rtol=1e-2)
  for a, b in zip(grads_m, grads_b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert np.linalg.norm(a - b) <= 2e-2 * max(np.linalg.norm(b), 1e-12)


def test_invalid_remat_mode_is_rejected(monkeypatch) -> None:
  import importlib
  monkeypatch.setenv('QWEN3VL_REMAT', 'bogus')
  with pytest.raises(ValueError, match='QWEN3VL_REMAT'):
    importlib.reload(model)
  monkeypatch.delenv('QWEN3VL_REMAT')
  importlib.reload(model)
