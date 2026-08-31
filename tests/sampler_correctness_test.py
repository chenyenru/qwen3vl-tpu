"""Regression tests for structural decode bookkeeping."""

import types

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import sampler
from qwen3vl.utils import EncodedBatch


_PREFILL_MODEL_TRACES: list[None] = []


class _TinyPrefillModel(nnx.Module):
  """Minimal NNX model used to observe top-level prefill tracing."""

  def __init__(self):
    self.scale = nnx.Param(jnp.asarray(2.0, dtype=jnp.float32))
    self.config = types.SimpleNamespace(vision_config=None, vocab_size=1)

  def __call__(
      self,
      input_tokens,
      positions,
      pixel_values,
      vision_precomputed,
      cache,
      padding_mask,
      last_token_logits_only=False,
  ):
    del pixel_values, vision_precomputed, padding_mask
    _PREFILL_MODEL_TRACES.append(None)
    logits = (
        input_tokens.astype(jnp.float32)[..., None] * self.scale[...]
        + positions[0, ..., None].astype(jnp.float32)
    )
    if last_token_logits_only:
      logits = logits[:, -1:, :]
    return logits, cache


def test_trim_preserves_generated_pad_id_before_stop() -> None:
  tokens = np.asarray([7, 0, 8, 151645, 0, 0], dtype=np.int32)
  valid = np.asarray([True, True, True, True, False, False])

  completion, terminated, cut = sampler._trim_generated_row(
      tokens, valid, {151643, 151645}
  )

  np.testing.assert_array_equal(completion, [7, 0, 8])
  assert terminated
  assert cut == 3


def test_prefill_model_jit_is_reused_for_fixed_shapes() -> None:
  _PREFILL_MODEL_TRACES.clear()
  processor = types.SimpleNamespace(
      tokenizer=types.SimpleNamespace(pad_token_id=0, eos_token_id=2)
  )
  instance = sampler.Qwen3VLSampler(
      _TinyPrefillModel(), processor, cache_size=8
  )
  positions = jnp.zeros((3, 1, 4), dtype=jnp.int32)
  mask = jnp.ones((1, 4), dtype=jnp.bool_)
  cache = {'value': jnp.zeros((1,), dtype=jnp.float32)}

  def run(token: int):
    tokens = jnp.full((1, 4), token, dtype=jnp.int32)
    output = instance._run_compiled_prefill_model(
        instance._flattened_model_state,
        tokens,
        positions,
        None,
        None,
        cache,
        mask,
    )
    return jax.block_until_ready(output)

  first_logits, _ = run(3)
  second_logits, _ = run(5)

  assert len(_PREFILL_MODEL_TRACES) == 1
  assert first_logits.shape == (1, 1, 1)
  assert second_logits.shape == (1, 1, 1)
  np.testing.assert_array_equal(first_logits, 6.0)
  np.testing.assert_array_equal(second_logits, 10.0)


def test_prefill_model_activates_named_parameter_mesh() -> None:
  if len(jax.devices()) < 2:
    pytest.skip('requires a nontrivial local rollout mesh')
  mesh = jax.sharding.Mesh(
      np.asarray(jax.devices()[:2], dtype=object).reshape((2, 1)),
      ('fsdp', 'tp'),
  )
  replicated = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec()
  )
  model = _TinyPrefillModel()
  model.scale[...] = jax.device_put(model.scale[...], replicated)
  processor = types.SimpleNamespace(
      tokenizer=types.SimpleNamespace(pad_token_id=0, eos_token_id=2)
  )
  instance = sampler.Qwen3VLSampler(model, processor, cache_size=8)

  assert instance._prefill_mesh == mesh
  logits, _ = instance._run_compiled_prefill_model(
      instance._flattened_model_state,
      jax.device_put(jnp.ones((1, 4), dtype=jnp.int32), replicated),
      jax.device_put(jnp.zeros((3, 1, 4), dtype=jnp.int32), replicated),
      None,
      None,
      {'value': jax.device_put(jnp.zeros((1,)), replicated)},
      jax.device_put(jnp.ones((1, 4), dtype=jnp.bool_), replicated),
  )

  np.testing.assert_array_equal(jax.block_until_ready(logits), 2.0)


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


def test_top_k_without_top_p_enables_sampling() -> None:
  mode, top_p, top_k = sampler._resolve_sampling_mode(
      temperature=0.9, top_p=None, top_k=50
  )

  assert mode == 'top_p'
  assert top_p == 1.0
  assert top_k == 50


def test_zero_temperature_forces_greedy_sampling() -> None:
  mode, top_p, top_k = sampler._resolve_sampling_mode(
      temperature=0.0, top_p=0.95, top_k=50
  )

  assert (mode, top_p, top_k) == ('greedy', 1.0, None)


def test_sampler_public_call_returns_texts() -> None:
  instance = object.__new__(sampler.Qwen3VLSampler)
  instance._tokenizer = types.SimpleNamespace(
      pad_token_id=0, eos_token_id=2
  )
  instance.generate_with_tokens = types.MethodType(
      lambda self, **kwargs: {
          'texts': ['answer'],
          'prompt_tokens': np.asarray([[0, 10]], dtype=np.int32),
          'completion_tokens': [np.asarray([11], dtype=np.int32)],
      },
      instance,
  )

  assert instance(['prompt']) == ['answer']


def test_generate_rejects_zero_new_tokens_before_prefill() -> None:
  instance = object.__new__(sampler.Qwen3VLSampler)

  with pytest.raises(ValueError, match='at least 1'):
    instance.generate_with_tokens(['prompt'], max_new_tokens=0)


def test_forced_prompt_length_rejects_processor_overflow(
    monkeypatch,
) -> None:
  instance = object.__new__(sampler.Qwen3VLSampler)
  instance._config = types.SimpleNamespace(vision_config=object())
  instance._processor = object()
  instance._tokenizer = types.SimpleNamespace(eos_token_id=2)
  instance._cache_size = 32
  encoded = EncodedBatch(
      input_tokens=np.asarray([[1, 2, 3, 4, 5]], dtype=np.int32),
      input_mask=np.ones((1, 5), dtype=bool),
      completion_mask=np.zeros((1, 5), dtype=bool),
      positions=np.zeros((3, 1, 5), dtype=np.int32),
      pixel_values=None,
      vision_grid=None,
  )
  call_kwargs = {}

  def fake_encode_batch(*args, **kwargs):
    del args
    call_kwargs.update(kwargs)
    return encoded

  monkeypatch.setattr(sampler, 'encode_batch', fake_encode_batch)
  with pytest.raises(ValueError, match='exceeds forced_prompt_length'):
    instance.generate_with_tokens(
        ['prompt'],
        max_new_tokens=1,
        forced_prompt_length=4,
    )

  assert call_kwargs['pad_to_multiple_of'] is None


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
