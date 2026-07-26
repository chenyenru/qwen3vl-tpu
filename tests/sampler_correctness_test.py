"""Regression tests for structural decode bookkeeping."""

import jax.numpy as jnp
import numpy as np

from qwen3vl import sampler


def test_trim_preserves_generated_pad_id_before_stop() -> None:
  tokens = np.asarray([7, 0, 8, 151645, 0, 0], dtype=np.int32)
  valid = np.asarray([True, True, True, True, False, False])

  completion, terminated, cut = sampler._trim_generated_row(
      tokens, valid, {151643, 151645}
  )

  np.testing.assert_array_equal(completion, [7, 0, 8])
  assert terminated
  assert cut == 3


def test_trim_uses_structural_validity_when_no_stop_is_present() -> None:
  tokens = np.asarray([4, 5, 0, 0], dtype=np.int32)
  valid = np.asarray([True, True, False, False])

  completion, terminated, cut = sampler._trim_generated_row(
      tokens, valid, {151643, 151645}
  )

  np.testing.assert_array_equal(completion, [4, 5])
  assert not terminated
  assert cut == 2


def test_first_token_stop_check_uses_complete_stop_set() -> None:
  actual = sampler._stop_token_mask(
      jnp.asarray([151643, 151645, 7], dtype=jnp.int32),
      jnp.asarray([151643, 151645], dtype=jnp.int32),
  )

  np.testing.assert_array_equal(actual, [True, True, False])
