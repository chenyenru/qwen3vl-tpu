"""CPU tests for runner._check_nonfinite_probe (QWEN3VL_DEBUG_NONFINITE=1|lagged)."""

import types

import numpy as np
import pytest

from qwen3vl.grpo import runner


def _ctx():
  e = types.SimpleNamespace(
      input_tokens=np.asarray([[1, 2, 3]]), completion_mask=np.asarray([[0, 1, 1]]),
      input_mask=np.asarray([[1, 1, 1]]), pixel_values=np.zeros((4, 2)))
  micro = {'advantages': np.asarray([1.0]), 'sampled_old_logps': np.zeros((1, 2))}
  return e, micro, 0, {'micro_chunks': [micro]}


def test_finite_probe_passes() -> None:
  runner._check_nonfinite_probe([np.float32(0.5), np.float32(-1.0)], ['logp_mean'], *_ctx())


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_non_finite_probe_raises(bad) -> None:
  with pytest.raises(FloatingPointError, match='non-finite micro-step'):
    runner._check_nonfinite_probe([np.float32(0.5), np.float32(bad)], ['metric_ratio_max'], *_ctx())


def test_lagged_probe_path_catches_a_device_nan() -> None:
  """The lagged mode's plumbing: async host copy of device scalars, checked one micro-step later."""
  import jax.numpy as jnp
  import jax
  pending = None
  caught = None
  for step, value in enumerate([0.5, float('nan'), 0.25]):
    arrays = [jnp.asarray(value, jnp.float32), jnp.asarray(-1.0, jnp.float32)]
    for array in arrays:
      array.copy_to_host_async()
    if pending is not None:
      try:
        runner._check_nonfinite_probe(jax.device_get(pending[0]), ['logp_mean'], *_ctx())
      except FloatingPointError:
        caught = pending[1]
        break
    pending = (arrays, step)
  assert caught == 1  # the NaN of micro-step 1 is reported while micro-step 2 is in flight
