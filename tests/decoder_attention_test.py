from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import decoder_attention as decoder


def _inputs():
  key = jax.random.key(7)
  query = jax.random.normal(
      key, (2, 7, 4, 128), dtype=jnp.bfloat16
  ) * jnp.bfloat16(0.1)
  kv_key = jax.random.normal(
      jax.random.fold_in(key, 1), (2, 9, 2, 128), dtype=jnp.bfloat16
  ) * jnp.bfloat16(0.1)
  value = jax.random.normal(
      jax.random.fold_in(key, 2), (2, 9, 2, 128), dtype=jnp.bfloat16
  ) * jnp.bfloat16(0.1)
  query_positions = jnp.asarray(
      [[0, 0, 1, 2, 2, 2, 3], [0, 1, 1, 1, 2, 3, 4]],
      dtype=jnp.int32,
  )
  key_positions = jnp.asarray(
      [
          [0, 0, 1, 2, 2, 2, 3, 0, 0],
          [0, 1, 1, 1, 2, 3, 4, 0, 0],
      ],
      dtype=jnp.int32,
  )
  key_valid = jnp.asarray(
      [
          [False, True, True, True, True, True, True, False, False],
          [True, True, True, True, True, True, True, False, False],
      ]
  )
  mask = decoder.DecoderAttentionMask(
      query_positions=query_positions,
      key_positions=key_positions,
      key_valid=key_valid,
  )
  return query, kv_key, value, mask


def test_materialized_mask_uses_positions_and_key_validity() -> None:
  _, _, _, mask = _inputs()
  dense = np.asarray(decoder.materialize_decoder_attention_mask(mask))
  assert dense.shape == (2, 7, 9)
  assert not dense[0, 0, 0]
  assert dense[0, 0, 1]
  assert not dense[0, 0, 2]
  assert dense[0, 3, 3]
  assert dense[0, 3, 4]
  assert dense[0, 3, 5]
  assert not dense[0, 3, 6]
  assert not dense[:, :, 7:].any()


def test_optional_mesh_axis_requires_divisible_dimensions() -> None:
  mesh = jax.sharding.AbstractMesh((4, 2), ('fsdp', 'tp'))
  assert decoder._axis_if_divisible(mesh, 'fsdp', 16) == 'fsdp'
  assert decoder._axis_if_divisible(mesh, 'fsdp', 1) is None
  assert decoder._axis_if_divisible(mesh, 'tp', 32, 8) == 'tp'
  assert decoder._axis_if_divisible(mesh, 'tp', 32, 7) is None
  assert decoder._axis_if_divisible(mesh, 'missing', 16) is None


def test_splash_local_callable_is_stable_across_shard_map_cache_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  captured = []

  def fake_shard_map(local_callable, **unused_kwargs):
    captured.append(local_callable)
    return local_callable

  monkeypatch.setattr(jax, 'shard_map', fake_shard_map)
  decoder._decoder_splash_local_callable.cache_clear()
  decoder._decoder_splash_shard_map.cache_clear()
  first_mesh = jax.sharding.AbstractMesh((1, 1), ('fsdp', 'tp'))
  equivalent_mesh = jax.sharding.AbstractMesh((1, 1), ('fsdp', 'tp'))
  other_mesh = jax.sharding.AbstractMesh((1, 1), ('data', 'model'))

  decoder._decoder_splash_shard_map(
      first_mesh, 'fsdp', 'tp', interpret=False
  )
  decoder._decoder_splash_shard_map.cache_clear()
  decoder._decoder_splash_shard_map(
      equivalent_mesh, 'fsdp', 'tp', interpret=False
  )
  decoder._decoder_splash_shard_map(
      other_mesh, 'data', 'model', interpret=False
  )

  assert captured[0] is captured[1]
  assert captured[0] is not captured[2]


def test_splash_gqa_matches_dense_forward_and_gradients() -> None:
  query, key, value, mask = _inputs()
  scale = 128**-0.5

  splash = decoder.splash_decoder_attention(
      query,
      key,
      value,
      mask,
      scale=scale,
      batch_axis=None,
      head_axis=None,
      interpret=True,
  )
  dense = decoder.dense_decoder_attention(
      query, key, value, mask, scale=scale
  )
  np.testing.assert_allclose(
      np.asarray(splash, dtype=np.float32),
      np.asarray(dense, dtype=np.float32),
      atol=2e-3,
      rtol=2e-2,
  )

  def splash_loss(q, k, v):
    out = decoder.splash_decoder_attention(
        q,
        k,
        v,
        mask,
        scale=scale,
        batch_axis=None,
        head_axis=None,
        interpret=True,
    )
    return jnp.mean(out.astype(jnp.float32) ** 2)

  def dense_loss(q, k, v):
    out = decoder.dense_decoder_attention(q, k, v, mask, scale=scale)
    return jnp.mean(out.astype(jnp.float32) ** 2)

  splash_grads = jax.grad(splash_loss, argnums=(0, 1, 2))(
      query, key, value
  )
  dense_grads = jax.grad(dense_loss, argnums=(0, 1, 2))(
      query, key, value
  )
  for actual, expected in zip(splash_grads, dense_grads):
    assert bool(jnp.all(jnp.isfinite(actual)))
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        atol=5e-6,
        rtol=5e-2,
    )


def test_splash_uses_legacy_actor_mesh_with_globally_sharded_state() -> None:
  if len(jax.devices()) < 2:
    pytest.skip('requires a nontrivial actor mesh')
  decoder._decoder_splash_kernel.cache_clear()
  decoder._decoder_splash_shard_map.cache_clear()
  query, key, value, mask = _inputs()
  rollout_mask = decoder.DecoderAttentionMask(
      mask.query_positions[:1],
      mask.key_positions[:1],
      mask.key_valid[:1],
  )
  rollout_output = decoder.splash_decoder_attention(
      query[:1],
      key[:1],
      value[:1],
      rollout_mask,
      scale=128**-0.5,
      batch_axis=None,
      head_axis=None,
      interpret=True,
  )
  jax.block_until_ready(rollout_output)

  devices = np.asarray(jax.devices()[:2], dtype=object).reshape((2, 1))
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  state = jax.device_put(
      jnp.ones((8, 8), dtype=jnp.float32),
      jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec('fsdp', None)
      ),
  )

  def attention(q):
    return decoder.splash_decoder_attention(
        q,
        key,
        value,
        mask,
        scale=128**-0.5,
        batch_axis='fsdp',
        head_axis='tp',
        interpret=True,
    )

  @jax.jit
  def actor_forward(actor_state, q):
    return attention(q), actor_state.sum()

  @jax.jit
  def actor_gradient(actor_state, q):
    return jax.grad(
        lambda current: (
            attention(current).astype(jnp.float32).sum()
            + actor_state.sum() * 0.0
        )
    )(q)

  with mesh:
    output, state_sum = actor_forward(state, query)
    gradient = actor_gradient(state, query)

  assert output.shape == query.shape
  assert gradient.shape == query.shape
  assert float(state_sum) == 64.0
  assert bool(jnp.all(jnp.isfinite(output)))
  assert bool(jnp.all(jnp.isfinite(gradient)))


def test_splash_prefill_jit_recovers_local_rollout_array_mesh() -> None:
  if len(jax.devices()) < 2:
    pytest.skip('requires a nontrivial local rollout mesh')
  decoder._decoder_splash_kernel.cache_clear()
  decoder._decoder_splash_shard_map.cache_clear()
  query, key, value, mask = _inputs()
  mesh = jax.sharding.Mesh(
      np.asarray(jax.devices()[:2], dtype=object).reshape((2, 1)),
      ('fsdp', 'tp'),
  )
  replicated = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec()
  )
  query = jax.device_put(query[:1], replicated)
  key = jax.device_put(key[:1], replicated)
  value = jax.device_put(value[:1], replicated)
  query_positions = jax.device_put(mask.query_positions[:1], replicated)
  key_positions = jax.device_put(mask.key_positions[:1], replicated)
  key_valid = jax.device_put(mask.key_valid[:1], replicated)

  @jax.jit
  def prefill(q, k, v, q_pos, k_pos, valid):
    return decoder.splash_decoder_attention(
        q,
        k,
        v,
        decoder.DecoderAttentionMask(q_pos, k_pos, valid),
        scale=128**-0.5,
        batch_axis=None,
        head_axis=None,
        interpret=True,
    )

  with jax.set_mesh(mesh):
    first = prefill(
        query, key, value, query_positions, key_positions, key_valid
    )
    second = prefill(
        query, key, value, query_positions + 1, key_positions, key_valid
    )

  assert first.shape == query.shape
  assert second.shape == query.shape
  assert bool(jnp.all(jnp.isfinite(first)))
  assert bool(jnp.all(jnp.isfinite(second)))


def test_splash_cache_does_not_capture_position_tracers() -> None:
  # CPU interpret mode reuses the same one-device mesh for eager custom-VJP
  # and outer-jit traces, unlike production where rollout and actor meshes are
  # distinct. Rebuild the local kernel and shard-map wrapper for the actor
  # trace; the concrete metadata cache behavior itself is covered by the two
  # calls below.
  decoder._decoder_splash_kernel.cache_clear()
  decoder._decoder_splash_shard_map.cache_clear()
  query, key, value, mask = _inputs()
  scale = 128**-0.5

  @jax.jit
  def run(q, k, v, q_pos, k_pos, k_valid):
    dynamic_mask = decoder.DecoderAttentionMask(q_pos, k_pos, k_valid)
    return decoder.splash_decoder_attention(
        q,
        k,
        v,
        dynamic_mask,
        scale=scale,
        batch_axis=None,
        head_axis=None,
        interpret=True,
    )

  first = run(
      query,
      key,
      value,
      mask.query_positions,
      mask.key_positions,
      mask.key_valid,
  )
  shifted_query_positions = mask.query_positions + jnp.int32(1)
  second = run(
      query,
      key,
      value,
      shifted_query_positions,
      mask.key_positions,
      mask.key_valid,
  )
  assert first.shape == second.shape == query.shape
  assert bool(jnp.any(first != second))
