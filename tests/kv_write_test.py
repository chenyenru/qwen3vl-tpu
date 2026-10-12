"""CPU tests for the dense KV-cache write modes (model.KV_WRITE_MODE)."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model


def _config():
  return model.ModelConfig(
      num_layers=2, vocab_size=64, embed_dim=32, hidden_dim=48, num_heads=4,
      head_dim=8, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=jnp.float32, decoder_attention_backend='xla',
  )


def _attention():
  config = _config()
  attention = model.Attention(config, rngs=nnx.Rngs(0), param_dtype=jnp.float32)
  keys = iter(jax.random.split(jax.random.key(1), 16))
  nnx.update(attention, jax.tree.map(
      lambda x: 0.2 * jax.random.normal(next(keys), x.shape, x.dtype),
      nnx.state(attention, nnx.Param)))
  return config, attention


def _step(attention, config, end_index, seq_len, mode, monkeypatch):
  monkeypatch.setattr(model, 'KV_WRITE_MODE', mode)
  batch, slots = len(end_index), 12
  hidden = jax.random.normal(jax.random.key(2), (batch, seq_len, config.embed_dim))
  positions = jnp.broadcast_to(
      jnp.asarray(end_index)[None, :, None] + jnp.arange(seq_len)[None, None, :],
      (3, batch, seq_len),
  )
  cache = {
      'k': jax.random.normal(jax.random.key(3), (batch, slots, config.num_kv_heads, config.head_dim)),
      'v': jax.random.normal(jax.random.key(4), (batch, slots, config.num_kv_heads, config.head_dim)),
      'end_index': jnp.asarray(end_index, jnp.int32),
  }
  keys = jnp.arange(slots)[None, None, :]
  ends = jnp.asarray(end_index)[:, None, None] + jnp.arange(seq_len)[None, :, None]
  mask = keys <= ends  # [B, T, S]
  new_cache, out = attention.block(hidden, positions, cache, mask)
  return (np.asarray(out), np.asarray(new_cache['k']), np.asarray(new_cache['v']),
          np.asarray(new_cache['end_index']))


@pytest.mark.parametrize('seq_len', [1, 3])
def test_all_modes_identical_when_cursors_match(monkeypatch, seq_len) -> None:
  config, attention = _attention()
  ref = _step(attention, config, [5, 5, 5], seq_len, 'per_row', monkeypatch)
  for mode in ('shared', 'shared_cond'):
    got = _step(attention, config, [5, 5, 5], seq_len, mode, monkeypatch)
    for a, b in zip(ref, got):
      np.testing.assert_array_equal(a, b)


def test_shared_cond_falls_back_for_ragged_cursors(monkeypatch) -> None:
  config, attention = _attention()
  ref = _step(attention, config, [1, 4, 7], 1, 'per_row', monkeypatch)
  got = _step(attention, config, [1, 4, 7], 1, 'shared_cond', monkeypatch)
  for a, b in zip(ref, got):
    np.testing.assert_array_equal(a, b)
  # 'shared' assumes equal cursors and writes every row at row 0's position.
  shared = _step(attention, config, [1, 4, 7], 1, 'shared', monkeypatch)
  assert not np.array_equal(ref[1], shared[1])


def _rollout_logits(qwen, monkeypatch, mode):
  """Left-padded prefill + teacher-forced decode, as the sampler drives it."""
  monkeypatch.setattr(model, 'KV_WRITE_MODE', mode)
  real = [8, 5, 1]
  batch, seq_len, cache_size, steps = len(real), 8, 24, 6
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
  logits, cache = qwen(jnp.asarray(tokens), pos3, None, None, cache, jnp.asarray(valid))
  out = [np.asarray(logits[:, -1])]
  buffer_valid = np.zeros((batch, seq_len + steps), bool)
  buffer_valid[:, :seq_len] = valid
  next_pos = positions.max(axis=1) + 1
  for step in range(steps):
    buffer_valid[:, seq_len + step] = True
    pos = jnp.broadcast_to(jnp.asarray(next_pos)[None, :, None], (3, batch, 1))
    logits, cache = qwen(jnp.asarray(forced[step])[:, None], pos, None, None,
                         cache, jnp.asarray(buffer_valid))
    out.append(np.asarray(logits[:, -1]))
    next_pos = next_pos + 1
  return np.stack(out), np.asarray(next(iter(cache.values()))['end_index'])


def test_tiny_model_rollout_identical_across_modes(monkeypatch) -> None:
  qwen = model.Qwen3VL(_config(), rngs=nnx.Rngs(3))
  keys = iter(jax.random.split(jax.random.key(7), 64))
  nnx.update(qwen, jax.tree.map(
      lambda x: (0.05 * jax.random.normal(next(keys), x.shape)).astype(x.dtype)
      if x.ndim > 1 else x,
      nnx.state(qwen, nnx.Param)))
  ref, ref_end = _rollout_logits(qwen, monkeypatch, 'per_row')
  np.testing.assert_array_equal(ref_end, [14, 14, 14])  # shared cursor
  for mode in ('shared', 'shared_cond'):
    got, end = _rollout_logits(qwen, monkeypatch, mode)
    np.testing.assert_array_equal(end, ref_end)
    np.testing.assert_array_equal(got, ref)
