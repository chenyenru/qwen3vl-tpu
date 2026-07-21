"""Small-model integration tests for Tunix-compatible gradient application."""

from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from qwen3vl.grpo import training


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

  training.train_step(
      full_model,
      full_optimizer,
      **_inputs(),
      clip_eps_low=0.2,
      clip_eps_high=0.2,
      kl_coeff=0.0,
      loss_agg_mode='sequence-mean-token-mean',
  )

  accumulated_grads = None
  for row in range(2):
    _, _, grads = training.completion_grad_step(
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
  training.apply_completion_grads(
      split_model, split_optimizer, accumulated_grads
  )

  np.testing.assert_allclose(
      np.asarray(full_model.kernel),
      np.asarray(split_model.kernel),
      rtol=1e-6,
      atol=1e-6,
  )


def test_diagnostic_optimizer_update_matches_standard_update() -> None:
  standard_model = _TinyPolicy()
  diagnostic_model = _TinyPolicy()
  standard_optimizer = nnx.Optimizer(
      standard_model, optax.adamw(0.01), wrt=nnx.Param
  )
  diagnostic_optimizer = nnx.Optimizer(
      diagnostic_model, optax.adamw(0.01), wrt=nnx.Param
  )
  _, _, standard_grads = training.completion_grad_step(
      standard_model,
      **_inputs(),
      clip_eps_low=0.2,
      clip_eps_high=0.2,
      kl_coeff=0.0,
      loss_agg_mode='sequence-mean-token-mean',
  )
  _, _, diagnostic_grads = training.completion_grad_step(
      diagnostic_model,
      **_inputs(),
      clip_eps_low=0.2,
      clip_eps_high=0.2,
      kl_coeff=0.0,
      loss_agg_mode='sequence-mean-token-mean',
  )

  standard_norm = training.apply_completion_grads(
      standard_model, standard_optimizer, standard_grads
  )
  diagnostic_norm, update_norm, parameter_norm = (
      training.apply_completion_grads_with_diagnostics(
          diagnostic_model, diagnostic_optimizer, diagnostic_grads
      )
  )

  np.testing.assert_allclose(standard_norm, diagnostic_norm)
  assert float(update_norm) > 0
  assert float(parameter_norm) > 0
  np.testing.assert_allclose(
      np.asarray(standard_model.kernel),
      np.asarray(diagnostic_model.kernel),
      rtol=1e-6,
      atol=1e-6,
  )
  assert int(standard_optimizer.step[...]) == 1
  assert int(diagnostic_optimizer.step[...]) == 1
