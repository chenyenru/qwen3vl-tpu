"""Small-model integration tests for Tunix-compatible gradient application."""

from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from qwen3vl import grpo_example


class _TinyPolicy(nnx.Module):
  """Token lookup logits with the Qwen3-VL call signature."""

  def __init__(self):
    self.kernel = nnx.Param(
        jnp.arange(64, dtype=jnp.float32).reshape(8, 8) / 100.0
    )

  def __call__(
      self,
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache,
      padding_mask,
  ):
    del positions, pixel_values, vision_grid, cache, padding_mask
    return self.kernel[input_tokens], None


def _inputs(row_slice=slice(None)):
  input_tokens = jnp.array([
      [0, 1, 2, 3, 0],
      [0, 4, 5, 6, 7],
  ])[row_slice]
  batch_size = input_tokens.shape[0]
  completion_mask = jnp.array([
      [0, 0, 1, 1, 0],
      [0, 0, 1, 1, 1],
  ])[row_slice]
  advantages = jnp.array([1.0, -0.5])[row_slice]
  return dict(
      input_tokens=input_tokens,
      positions=jnp.zeros((3, batch_size, 5), dtype=jnp.int32),
      pixel_values=jnp.zeros((1, 1), dtype=jnp.float32),
      vision_grid=None,
      padding_mask=input_tokens != 0,
      completion_mask=completion_mask,
      advantages=advantages,
  )


def test_weighted_completion_microbatches_match_unsplit_optimizer_update() -> None:
  full_model = _TinyPolicy()
  split_model = _TinyPolicy()
  full_optimizer = nnx.Optimizer(
      full_model, optax.sgd(0.1), wrt=nnx.Param
  )
  split_optimizer = nnx.Optimizer(
      split_model, optax.sgd(0.1), wrt=nnx.Param
  )

  grpo_example._train_step(
      full_model,
      full_optimizer,
      **_inputs(),
      clip_eps_low=0.2,
      clip_eps_high=0.2,
      kl_coeff=0.0,
      loss_agg_mode='sequence-mean-token-mean',
      tunix_v1=True,
  )

  accumulated_grads = None
  for row in range(2):
    _, _, grads = grpo_example._completion_grad_step(
        split_model,
        **_inputs(slice(row, row + 1)),
        clip_eps_low=0.2,
        clip_eps_high=0.2,
        kl_coeff=0.0,
        loss_agg_mode='sequence-mean-token-mean',
    )
    grads = jax.tree.map(lambda value: value * 0.5, grads)
    accumulated_grads = (
        grads
        if accumulated_grads is None
        else jax.tree.map(
            lambda accumulated, current: accumulated + current,
            accumulated_grads,
            grads,
        )
    )
  grpo_example._apply_completion_grads(
      split_model, split_optimizer, accumulated_grads
  )

  np.testing.assert_allclose(
      np.asarray(full_model.kernel),
      np.asarray(split_model.kernel),
      rtol=1e-6,
      atol=1e-6,
  )
