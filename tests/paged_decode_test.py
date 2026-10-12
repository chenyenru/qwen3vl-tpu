"""CPU tests for the length-aware paged decode path (QWEN3VL_PAGED_DECODE=1).

The Pallas ``paged_attention`` kernel runs here through JAX's TPU interpret
mode, so the exact kernel code the TPU compiles is checked against a plain-JAX
oracle and against the existing dense masked decode.
"""

import os
import subprocess
import sys
import textwrap

from flax import nnx
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model
from qwen3vl import paged_decode


def _dense_decode(q, k_cache, v_cache, lengths, scale):
  """The dense sampler's decode: masked attention over every cache slot."""
  k = jnp.transpose(k_cache, (1, 2, 0, 3))  # [B, S, K, H]
  v = jnp.transpose(v_cache, (1, 2, 0, 3))
  slots = k.shape[1]
  mask = (jnp.arange(slots)[None, :] < lengths[:, None])[:, None, None, :]
  return jax.nn.dot_product_attention(q, k, v, mask=mask, scale=scale)


def _random_cache(key, batch, slots, kv_heads, head_dim, dtype):
  kk, kv, kq = jax.random.split(key, 3)
  shape = (kv_heads, batch, slots, head_dim)
  return (
      jax.random.normal(kq, (batch, 1, kv_heads * 4, head_dim), dtype),
      jax.random.normal(kk, shape, dtype),
      jax.random.normal(kv, shape, dtype),
  )


@pytest.mark.parametrize(
    'dtype,megacore',
    [(jnp.float32, ''), (jnp.bfloat16, ''), (jnp.bfloat16, 'kv_head'),
     (jnp.bfloat16, 'batch')],
)
def test_kernel_matches_reference_and_dense_on_ragged_lengths(
    monkeypatch, dtype, megacore
) -> None:
  monkeypatch.setattr(paged_decode, 'MEGACORE', megacore)
  monkeypatch.setattr(paged_decode, 'PAGE_SIZE', 128)
  monkeypatch.setattr(paged_decode, 'PAGES_PER_COMPUTE_BLOCK', 2)
  batch, slots, kv_heads, head_dim = 4, 512, 2, 128
  query, k_cache, v_cache = _random_cache(
      jax.random.key(0), batch, slots, kv_heads, head_dim, dtype
  )
  # One token, a page boundary +/- 1, a mid-block length and a full cache.
  lengths = jnp.asarray([1, 127, 129, 512], dtype=jnp.int32)
  # Garbage beyond each row's length must not leak into the output.
  beyond = jnp.arange(slots)[None, :] >= lengths[:, None]  # [B, S]
  k_cache = jnp.where(beyond[None, :, :, None], 1e4, k_cache).astype(dtype)
  v_cache = jnp.where(beyond[None, :, :, None], 1e4, v_cache).astype(dtype)
  scale = head_dim**-0.5

  outputs = {}
  for impl in ('reference', 'kernel'):
    monkeypatch.setattr(paged_decode, 'IMPL', impl)
    with pltpu.force_tpu_interpret_mode():
      outputs[impl] = np.asarray(
          paged_decode.decode_attention(
              query, k_cache, v_cache, lengths, scale=scale, batch_axis=None
          ),
          dtype=np.float32,
      )
  dense = np.asarray(
      _dense_decode(query, k_cache, v_cache, lengths, scale), dtype=np.float32
  )

  tol = 1e-5 if dtype == jnp.float32 else 2e-2
  assert outputs['kernel'].shape == (batch, 1, kv_heads * 4, head_dim)
  np.testing.assert_allclose(outputs['reference'], dense, rtol=tol, atol=tol)
  # The Pallas kernel always loads K/V as bfloat16 (its _maybe_dequantize), so
  # its exact oracle is the reference on bf16-rounded K/V (a no-op for the
  # production bf16 cache).
  monkeypatch.setattr(paged_decode, 'IMPL', 'reference')
  rounded = np.asarray(
      paged_decode.decode_attention(
          query,
          k_cache.astype(jnp.bfloat16).astype(dtype),
          v_cache.astype(jnp.bfloat16).astype(dtype),
          lengths,
          scale=scale,
          batch_axis=None,
      ),
      dtype=np.float32,
  )
  np.testing.assert_allclose(outputs['kernel'], rounded, rtol=tol, atol=tol)
  assert np.abs(outputs['kernel']).max() < 100  # no 1e4 leakage


def test_write_prefill_moves_real_tokens_to_slot_zero() -> None:
  batch, seq_len, kv_heads, head_dim, slots = 3, 6, 2, 4, 16
  new = jnp.arange(batch * seq_len * kv_heads * head_dim, dtype=jnp.float32)
  new = new.reshape(batch, seq_len, kv_heads, head_dim) + 1
  real_len = jnp.asarray([6, 4, 1], dtype=jnp.int32)
  cache = jnp.zeros((kv_heads, batch, slots, head_dim), jnp.float32)

  out = np.asarray(paged_decode.write_prefill(cache, new, real_len))

  for row, n in enumerate([6, 4, 1]):
    expected = np.transpose(np.asarray(new[row, seq_len - n:]), (1, 0, 2))
    np.testing.assert_array_equal(out[:, row, :n], expected)
    assert np.all(out[:, row, seq_len:] == 0)


def test_write_decode_uses_each_rows_cursor_and_clamps() -> None:
  cache = jnp.zeros((2, 3, 8, 4), jnp.float32)
  new = jnp.ones((3, 1, 2, 4), jnp.float32) * jnp.asarray([1.0, 2.0, 3.0])[
      :, None, None, None
  ]
  out = np.asarray(
      paged_decode.write_decode(cache, new, jnp.asarray([0, 5, 9]))
  )
  assert np.all(out[:, 0, 0] == 1) and np.count_nonzero(out[:, 0]) == 8
  assert np.all(out[:, 1, 5] == 2) and np.count_nonzero(out[:, 1]) == 8
  # A full cache clamps to its last slot rather than wrapping (dense parity).
  assert np.all(out[:, 2, 7] == 3) and np.count_nonzero(out[:, 2]) == 8


def test_cache_shape_rejects_partial_pages(monkeypatch) -> None:
  monkeypatch.setattr(paged_decode, 'PAGE_SIZE', 128)
  assert paged_decode.cache_shape(2, 5120, 8, 128) == (8, 2, 5120, 128)
  with pytest.raises(ValueError, match='divisible'):
    paged_decode.cache_shape(2, 5000, 8, 128)


def _tiny_text_model() -> model.Qwen3VL:
  config = model.ModelConfig(
      num_layers=2,
      vocab_size=64,
      embed_dim=64,
      hidden_dim=96,
      num_heads=4,
      head_dim=128,
      num_kv_heads=2,
      rope_theta=1_000_000,
      norm_eps=1e-6,
      param_dtype=jnp.float32,
      decoder_attention_backend='xla',
  )
  return model.Qwen3VL(config, rngs=nnx.Rngs(3))


def _rollout_logits(qwen, monkeypatch, *, paged, impl='reference'):
  """Left-padded prefill + teacher-forced decode, as the sampler drives it."""
  monkeypatch.setattr(paged_decode, 'ENABLED', paged)
  monkeypatch.setattr(paged_decode, 'IMPL', impl)
  monkeypatch.setattr(paged_decode, 'PAGE_SIZE', 128)
  monkeypatch.setattr(paged_decode, 'PAGES_PER_COMPUTE_BLOCK', 1)
  real = [8, 5, 1]
  batch, seq_len, cache_size, steps = len(real), 8, 256, 6
  rng = np.random.default_rng(0)
  tokens = np.zeros((batch, seq_len), np.int32)
  valid = np.zeros((batch, seq_len), bool)
  positions = np.zeros((batch, seq_len), np.int32)
  for row, n in enumerate(real):
    tokens[row, seq_len - n:] = rng.integers(1, 64, n)
    valid[row, seq_len - n:] = True
    positions[row, seq_len - n:] = np.arange(n)
  forced = rng.integers(1, 64, (steps, batch)).astype(np.int32)

  cache = qwen.init_cache(batch, cache_size, jnp.float32)
  pos3 = jnp.broadcast_to(jnp.asarray(positions), (3, batch, seq_len))
  logits, cache = qwen(
      jnp.asarray(tokens), pos3, None, None, cache, jnp.asarray(valid)
  )
  collected = [np.asarray(logits[:, -1])]
  buffer_valid = np.zeros((batch, seq_len + steps), bool)
  buffer_valid[:, :seq_len] = valid
  next_pos = positions.max(axis=1) + 1
  for step in range(steps):
    buffer_valid[:, seq_len + step] = True
    pos = jnp.broadcast_to(jnp.asarray(next_pos)[None, :, None], (3, batch, 1))
    logits, cache = qwen(
        jnp.asarray(forced[step])[:, None],
        pos,
        None,
        None,
        cache,
        jnp.asarray(buffer_valid),
    )
    collected.append(np.asarray(logits[:, -1]))
    next_pos = next_pos + 1
  end_index = np.asarray(next(iter(cache.values()))['end_index'])
  return np.stack(collected), end_index


def test_tiny_model_paged_rollout_matches_dense(monkeypatch) -> None:
  qwen = _tiny_text_model()
  dense, dense_end = _rollout_logits(qwen, monkeypatch, paged=False)
  ref, ref_end = _rollout_logits(qwen, monkeypatch, paged=True)
  with pltpu.force_tpu_interpret_mode():
    kernel, kernel_end = _rollout_logits(
        qwen, monkeypatch, paged=True, impl='kernel'
    )

  # Dense cursors include left padding; paged cursors count only real tokens.
  np.testing.assert_array_equal(dense_end, [14, 14, 14])
  np.testing.assert_array_equal(ref_end, [14, 11, 7])
  np.testing.assert_array_equal(kernel_end, ref_end)
  np.testing.assert_allclose(ref, dense, rtol=2e-4, atol=2e-4)
  # The kernel reads this f32 test cache as bf16 (see the kernel test), which
  # perturbs logits by ~1e-3 of their scale; greedy choices must not move.
  scale = np.abs(dense).max()
  np.testing.assert_allclose(kernel, dense, rtol=0, atol=5e-3 * scale)
  np.testing.assert_array_equal(kernel.argmax(-1), dense.argmax(-1))


def test_decode_attention_shards_batch_and_heads_on_a_mesh() -> None:
  """2x2 fsdp x tp mesh on fake CPU devices; runs in a fresh interpreter.

  The mesh uses 4 of 8 host devices: TPU interpret mode stalls when every
  host device runs the kernel at once on a small (4-CPU) machine.
  """
  script = textwrap.dedent(
      """
      import jax, jax.numpy as jnp, numpy as np
      from jax.experimental.pallas import tpu as pltpu
      from qwen3vl import paged_decode
      paged_decode.PAGE_SIZE = 128
      mesh = jax.make_mesh((2, 2), ('fsdp', 'tp'),
                           axis_types=(jax.sharding.AxisType.Auto,) * 2)
      B, S, K, H = 8, 256, 2, 128
      kq, kk, kv = jax.random.split(jax.random.key(1), 3)
      q = jax.random.normal(kq, (B, 1, 4 * K, H))
      # bf16-representable K/V: the kernel loads K/V as bf16 (see above).
      k = jax.random.normal(kk, (K, B, S, H)).astype(jnp.bfloat16).astype(jnp.float32)
      v = jax.random.normal(kv, (K, B, S, H)).astype(jnp.bfloat16).astype(jnp.float32)
      lengths = jnp.asarray([1, 2, 128, 129, 200, 255, 256, 64], jnp.int32)
      out = {}
      for impl in ('reference', 'kernel'):
        paged_decode.IMPL = impl
        with jax.set_mesh(mesh), pltpu.force_tpu_interpret_mode():
          fn = jax.jit(lambda q, k, v, l: paged_decode.decode_attention(
              q, k, v, l, scale=H ** -0.5, batch_axis='fsdp', head_axis='tp'))
          out[impl] = np.asarray(fn(q, k, v, lengths))
      paged_decode.IMPL = 'reference'
      single = np.asarray(paged_decode.decode_attention(
          q, k, v, lengths, scale=H ** -0.5, batch_axis=None))
      np.testing.assert_allclose(out['reference'], single, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(out['kernel'], single, rtol=1e-5, atol=1e-5)
      print('MESH_OK')
      """
  )
  env = dict(os.environ)
  env['XLA_FLAGS'] = '--xla_force_host_platform_device_count=8'
  env['JAX_PLATFORMS'] = 'cpu'
  result = subprocess.run(
      [sys.executable, '-c', script],
      env=env,
      capture_output=True,
      text=True,
      timeout=600,
  )
  assert result.returncode == 0, result.stderr[-4000:]
  assert 'MESH_OK' in result.stdout
