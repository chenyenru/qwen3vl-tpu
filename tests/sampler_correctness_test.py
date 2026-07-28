"""Regression tests for structural decode bookkeeping."""

import jax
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


def test_stable_nucleus_membership_matches_top_k_tie_order() -> None:
  # Stable top-k preserves the original token-ID order for equal values.
  probs = jnp.tile(
      jnp.asarray([[0.4, 0.2, 0.2, 0.2]], dtype=jnp.float32),
      (4, 1),
  )
  sampled = jnp.arange(4, dtype=jnp.int32)

  actual = sampler._in_stable_nucleus(probs, sampled, top_p=0.5)

  # Token 0 has no preceding mass. Token 1 has 0.4 preceding mass. The two
  # later tied tokens have 0.6 and 0.8, respectively, so they are truncated.
  np.testing.assert_array_equal(actual, [True, True, False, False])


def test_unrestricted_top_p_rejection_has_expected_distribution() -> None:
  logits = jnp.asarray([[2.0, 1.0, 0.0, -1.0]], dtype=jnp.float32)
  logits = jnp.tile(logits, (8192, 1))
  probs = jax.nn.softmax(logits, axis=-1)
  keys = jax.random.split(jax.random.PRNGKey(7), logits.shape[0])

  sampled = jax.jit(sampler._sample_unrestricted_top_p)(
      logits, probs, 0.8, keys
  )
  sampled = np.asarray(sampled)

  # The stable 0.8 nucleus is tokens {0, 1}; their expected conditional
  # probabilities are softmax([2, 1]).
  assert set(np.unique(sampled)) <= {0, 1}
  expected_token_zero = float(
      jax.nn.softmax(jnp.asarray([2.0, 1.0], dtype=jnp.float32))[0]
  )
  assert abs(np.mean(sampled == 0) - expected_token_zero) < 0.025


def test_unrestricted_top_p_supports_shared_key_batch() -> None:
  logits = jnp.asarray(
      [
          [3.0, 2.0, 1.0, 0.0],
          [0.0, 1.0, 2.0, 3.0],
          [2.0, 0.0, 1.0, 3.0],
          [1.0, 3.0, 0.0, 2.0],
      ],
      dtype=jnp.float32,
  )
  probs = jax.nn.softmax(logits, axis=-1)

  sampled = jax.jit(sampler._sample_unrestricted_top_p)(
      logits, probs, 0.8, jax.random.PRNGKey(11)
  )

  assert sampled.shape == (4,)
  np.testing.assert_array_equal(
      sampler._in_stable_nucleus(probs, sampled, 0.8),
      np.ones(4, dtype=np.bool_),
  )


def test_unrestricted_top_p_supports_eager_first_token_sampling() -> None:
  logits = jnp.asarray(
      [[[3.0, 2.0, 1.0, 0.0]], [[0.0, 1.0, 2.0, 3.0]]],
      dtype=jnp.float32,
  )

  sampled, _ = sampler.Qwen3VLSampler._sample_token(
      None,
      logits,
      'top_p',
      1.0,
      0.8,
      None,
      None,
      jax.random.PRNGKey(17),
      0,
  )

  probs = jax.nn.softmax(logits[:, 0, :], axis=-1)
  np.testing.assert_array_equal(
      sampler._in_stable_nucleus(probs, sampled, 0.8),
      np.ones(2, dtype=np.bool_),
  )


def test_unrestricted_top_p_one_uses_direct_categorical_path() -> None:
  logits = jnp.asarray(
      [
          [[3.0, 2.0, 1.0, 0.0]],
          [[0.0, 1.0, 2.0, 3.0]],
          [[2.0, 0.0, 1.0, 3.0]],
          [[1.0, 3.0, 0.0, 2.0]],
      ],
      dtype=jnp.float32,
  )
  seed = jax.random.PRNGKey(5)

  sampled, new_seed = sampler.Qwen3VLSampler._sample_token(
      None,
      logits,
      'top_p',
      1.0,
      1.0,
      None,
      None,
      seed,
      0,
  )

  expected_key = jax.random.fold_in(seed, 0)
  expected_sampled = jax.random.categorical(
      expected_key, logits[:, 0, :], axis=-1
  )
  np.testing.assert_array_equal(sampled, expected_sampled)
  np.testing.assert_array_equal(new_seed, jax.random.fold_in(seed, 1))


def test_explicit_finite_top_k_keeps_top_k_sampling_path() -> None:
  logits = jnp.asarray(
      [[[4.0, 3.0, 2.0, 1.0]], [[1.0, 2.0, 3.0, 4.0]]],
      dtype=jnp.float32,
  )

  sampled, _ = sampler.Qwen3VLSampler._sample_token(
      None,
      logits,
      'top_p',
      1.0,
      1.0,
      2,
      None,
      jax.random.PRNGKey(13),
      0,
  )

  assert int(sampled[0]) in (0, 1)
  assert int(sampled[1]) in (2, 3)


def test_unrestricted_top_p_hlo_has_no_full_vocabulary_top_k_or_sort() -> None:
  def sample(logits, key):
    sampled, _ = sampler.Qwen3VLSampler._sample_token(
        None,
        logits,
        'top_p',
        1.0,
        0.95,
        None,
        None,
        key,
        0,
    )
    return sampled

  lowered = jax.jit(sample).lower(
      jax.ShapeDtypeStruct((1, 1, 151_936), jnp.float32),
      jax.ShapeDtypeStruct((2,), jnp.uint32),
  )
  stablehlo = str(lowered.compiler_ir(dialect='stablehlo')).lower()

  assert 'top_k' not in stablehlo
  assert 'stablehlo.sort' not in stablehlo
