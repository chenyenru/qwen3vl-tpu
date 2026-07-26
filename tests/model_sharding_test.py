"""Tests for model projection layouts that do not require a device mesh."""

from flax import nnx
import jax.numpy as jnp
import numpy as np

from qwen3vl import model


def _tiny_config() -> model.ModelConfig:
  return model.ModelConfig(
      num_layers=1,
      vocab_size=16,
      embed_dim=4,
      hidden_dim=6,
      num_heads=1,
      head_dim=4,
      num_kv_heads=1,
      rope_theta=10_000,
      norm_eps=1e-6,
  )


def test_mlp_canonical_projection_matches_dense_reference() -> None:
  mlp = model.MLP(
      _tiny_config(), rngs=nnx.Rngs(0), param_dtype=jnp.float32
  )
  gate_weight = jnp.arange(24, dtype=jnp.float32).reshape(4, 6) / 17
  up_weight = jnp.arange(24, dtype=jnp.float32).reshape(4, 6) / 23
  down_weight = jnp.arange(24, dtype=jnp.float32).reshape(6, 4) / 29
  mlp.gate_proj.kernel[...] = gate_weight
  mlp.up_proj.kernel[...] = up_weight
  mlp.down_proj.kernel[...] = down_weight
  hidden = jnp.arange(16, dtype=jnp.float32).reshape(2, 2, 4) / 13

  actual = mlp(hidden)

  gate = jnp.einsum('BTD,DF->BTF', hidden, gate_weight)
  up = jnp.einsum('BTD,DF->BTF', hidden, up_weight)
  expected = jnp.einsum(
      'BTF,FD->BTD', nnx.silu(gate) * up, down_weight
  )
  np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_attention_cache_updates_each_rows_own_end_index(monkeypatch) -> None:
  monkeypatch.setattr(model, 'apply_rope', lambda inputs, *args, **kwargs: inputs)
  config = _tiny_config()
  attention = model.Attention(
      config, rngs=nnx.Rngs(0), param_dtype=jnp.float32
  )
  attention.q_proj.w[...] = jnp.ones_like(attention.q_proj.w)
  attention.k_proj.w[...] = jnp.ones_like(attention.k_proj.w)
  attention.v_proj.w[...] = jnp.ones_like(attention.v_proj.w)
  attention.o_proj.w[...] = jnp.ones_like(attention.o_proj.w)
  hidden = jnp.ones((2, 1, config.embed_dim), dtype=jnp.float32)
  positions = jnp.zeros((3, 2, 1), dtype=jnp.int32)
  cache = {
      'k': jnp.zeros(
          (2, 6, config.num_kv_heads, config.head_dim), dtype=jnp.float32
      ),
      'v': jnp.zeros(
          (2, 6, config.num_kv_heads, config.head_dim), dtype=jnp.float32
      ),
      'end_index': jnp.asarray([1, 4], dtype=jnp.int32),
  }
  mask = jnp.ones((2, 1, 6), dtype=jnp.bool_)

  new_cache, _ = attention.block(hidden, positions, cache, mask)

  np.testing.assert_array_equal(new_cache['end_index'], [2, 5])
  assert np.any(np.asarray(new_cache['k'][0, 1]) != 0)
  assert np.all(np.asarray(new_cache['k'][0, 4]) == 0)
  assert np.any(np.asarray(new_cache['k'][1, 4]) != 0)
  assert np.all(np.asarray(new_cache['k'][1, 1]) == 0)
