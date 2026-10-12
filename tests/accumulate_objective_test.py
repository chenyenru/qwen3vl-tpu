"""CPU test: runner._accumulate_objective (jitted bookkeeping) == the eager loss/aux merge it replaced."""

import jax
import jax.numpy as jnp
import numpy as np

from qwen3vl.grpo import runner
from qwen3vl.grpo import tracking


def _aux(rng):
  keys = (
      sorted(tracking.WEIGHTED_AUX_KEYS) + sorted(tracking.ADDITIVE_AUX_KEYS)
      + sorted(tracking.MIN_AUX_KEYS) + sorted(tracking.MAX_AUX_KEYS)
      + ['ratio_mean', 'some_alias']
  )
  return {key: jnp.asarray(rng.normal(), jnp.float32) for key in keys}


def test_jitted_bookkeeping_matches_eager() -> None:
  rng = np.random.default_rng(0)
  micro = [(jnp.asarray(rng.normal(), jnp.float32), _aux(rng),
            jnp.asarray(rng.uniform(0.01, 0.5), jnp.float32)) for _ in range(5)]
  eager_loss, eager_aux = jnp.asarray(0.0, jnp.float32), None
  jit_loss, jit_aux = jnp.asarray(0.0, jnp.float32), None
  for loss, aux, scale in micro:
    eager_loss = eager_loss + loss * scale
    eager_aux = tracking.merge_objective_aux(eager_aux, aux, scale)
    jit_loss, jit_aux = runner._accumulate_objective(jit_loss, jit_aux, loss, aux, scale)
  np.testing.assert_allclose(np.asarray(jit_loss), np.asarray(eager_loss), rtol=1e-6)
  assert set(jit_aux) == set(eager_aux)
  for key in eager_aux:
    np.testing.assert_allclose(np.asarray(jit_aux[key]), np.asarray(eager_aux[key]),
                               rtol=1e-6, atol=1e-7, err_msg=key)


def test_alias_mean_is_loss_scale_weighted_from_the_first_micro_batch() -> None:
  # Every micro-batch has ratio 1 and the scales sum to 1, so the weighted alias must be 1 (was 2 - 1/N).
  scales = [0.25, 0.25, 0.25, 0.25]
  aux = None
  for scale in scales:
    aux = tracking.merge_objective_aux(aux, {'ratio_mean': jnp.asarray(1.0, jnp.float32)}, jnp.asarray(scale))
  np.testing.assert_allclose(float(aux['ratio_mean']), 1.0, rtol=1e-6)
