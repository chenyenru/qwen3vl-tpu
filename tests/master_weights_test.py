"""CPU tests for fp32 master weights (training.master_weights_dtype='float32')."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from pathlib import Path

from qwen3vl import model as model_lib
from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import runtime
from qwen3vl.grpo import training


def _tiny(param_dtype):
  config = model_lib.ModelConfig(
      num_layers=2, vocab_size=64, embed_dim=64, hidden_dim=96, num_heads=4,
      head_dim=16, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=param_dtype, decoder_attention_backend='xla',
  )
  return model_lib.Qwen3VL(config, rngs=nnx.Rngs(5))


def _params(model):
  return jax.tree.leaves(nnx.state(model, nnx.Param))


def _master_and_bf16():
  """An fp32 master model and a bf16 model holding the same (bf16-exact) values."""
  bf16 = _tiny(jnp.bfloat16)
  # Some kernels (the MLP) are zero-initialized; use random weights at a
  # realistic scale (~0.02) so every parameter gets a gradient.
  keys = iter(jax.random.split(jax.random.key(9), 1000))
  nnx.update(bf16, jax.tree.map(
      lambda x: (0.02 * jax.random.normal(next(keys), x.shape)).astype(x.dtype)
      if x.ndim > 1 else x,
      nnx.state(bf16, nnx.Param)))
  master = _tiny(jnp.float32)
  nnx.update(master, jax.tree.map(lambda x: x.astype(jnp.float32),
                                  nnx.state(bf16, nnx.Param)))
  return master, bf16


def _batch():
  rng = np.random.default_rng(0)
  b, t = 2, 12
  tokens = jnp.asarray(rng.integers(1, 64, (b, t)), jnp.int32)
  positions = jnp.broadcast_to(jnp.arange(t)[None, None, :], (3, b, t))
  padding = jnp.ones((b, t), jnp.bool_)
  completion = jnp.zeros((b, t), jnp.int32).at[:, 6:].set(1)
  advantages = jnp.asarray([1.0, -0.5], jnp.float32)
  old = jnp.full((b, t - 1), -4.0, jnp.float32)
  return dict(input_tokens=tokens, positions=positions, pixel_values=None,
              vision_grid=None, padding_mask=padding,
              completion_mask=completion, advantages=advantages,
              old_per_token_logps=old, loss_agg_mode='token-mean')


def test_compute_view_casts_only_fp32_params() -> None:
  master, bf16 = _master_and_bf16()
  view = training.compute_view(master)
  assert {x.dtype for x in _params(view)} == {jnp.dtype(jnp.bfloat16)}
  assert {x.dtype for x in _params(master)} == {jnp.dtype(jnp.float32)}
  assert training.compute_view(bf16) is bf16
  for a, b in zip(_params(view), _params(bf16)):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_master_loss_matches_bf16_and_grads_are_fp32() -> None:
  master, bf16 = _master_and_bf16()
  batch = _batch()
  loss_m, _, grads_m = training._completion_grad_step_impl(master, **batch)
  loss_b, _, grads_b = training._completion_grad_step_impl(bf16, **batch)
  np.testing.assert_allclose(float(loss_m), float(loss_b), rtol=1e-6, atol=1e-7)
  assert {x.dtype for x in jax.tree.leaves(grads_m)} == {jnp.dtype(jnp.float32)}
  # Same bf16 compute: gradients agree up to the final bf16 rounding.
  for gm, gb in zip(jax.tree.leaves(grads_m), jax.tree.leaves(grads_b)):
    np.testing.assert_allclose(np.asarray(gm, np.float32),
                               np.asarray(gb, np.float32), rtol=2e-2, atol=1e-5)


def _changed_fraction(model, lr):
  before = [np.asarray(x, np.float32) for x in _params(model)]
  optimizer = nnx.Optimizer(model, optax.adamw(lr, weight_decay=0.0), wrt=nnx.Param)
  _, _, grads = training._completion_grad_step_impl(model, **_batch())
  live = [np.asarray(g) != 0 for g in jax.tree.leaves(grads)]
  optimizer.update(model, grads)
  after = [np.asarray(x, np.float32) for x in _params(model)]
  changed = sum(int(np.sum((a != b) & m)) for a, b, m in zip(after, before, live))
  return changed / max(sum(int(m.sum()) for m in live), 1)


@pytest.mark.parametrize('lr', [1e-6, 3e-6])
def test_small_updates_survive_only_with_fp32_master(lr) -> None:
  master, bf16 = _master_and_bf16()
  master_changed = _changed_fraction(master, lr)
  bf16_changed = _changed_fraction(bf16, lr)
  # Adam's first step moves every parameter with a non-zero gradient by ~lr;
  # in bf16 most such steps round away (weights ~0.02 have spacing ~1.2e-4).
  assert master_changed > 0.9, master_changed
  assert bf16_changed < 0.25, bf16_changed


def test_rollout_param_view_casts_to_bf16() -> None:
  master, _ = _master_and_bf16()
  view = runtime.rollout_param_view(nnx.state(master, nnx.Param))
  assert {x.dtype for x in jax.tree.leaves(view)} == {jnp.dtype(jnp.bfloat16)}


def test_config_field_validates() -> None:
  base = str(Path(__file__).resolve().parents[1] / 'config/grpo/geo3k-8b.yaml')
  cfg = config_lib.load_config(
      ['--config', base, '--set', 'training.master_weights_dtype=float32']
  )
  assert cfg.master_weights_dtype == 'float32'
  assert cfg.to_dict()['training']['master_weights_dtype'] == 'float32'
  with pytest.raises(ValueError, match='master_weights_dtype'):
    config_lib.load_config(
        ['--config', base, '--set', 'training.master_weights_dtype=float16']
    )


def test_require_master_dtype_rejects_bf16_state() -> None:
  master, bf16 = _master_and_bf16()
  opt_master = nnx.Optimizer(master, optax.adamw(1e-6), wrt=nnx.Param)
  training.require_master_dtype(master, opt_master, 'float32')
  opt_bf16 = nnx.Optimizer(bf16, optax.adamw(1e-6), wrt=nnx.Param)
  with pytest.raises(RuntimeError, match='expected float32'):
    training.require_master_dtype(bf16, opt_bf16, 'float32')
  training.require_master_dtype(bf16, opt_bf16, 'bfloat16')
