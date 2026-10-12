"""CPU tests for the decoder causal-mask rule (model.CAUSAL_MASK_MODE)."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model


def _qwen(backend='xla'):
  config = model.ModelConfig(
      num_layers=2, vocab_size=64, embed_dim=32, hidden_dim=48, num_heads=4,
      head_dim=8, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=jnp.float32, decoder_attention_backend=backend,
  )
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(3))
  keys = iter(jax.random.split(jax.random.key(11), 64))
  nnx.update(qwen, jax.tree.map(
      lambda x: (0.1 * jax.random.normal(next(keys), x.shape)).astype(x.dtype)
      if x.ndim > 1 else x,
      nnx.state(qwen, nnx.Param)))
  return qwen


# Temporal M-RoPE positions of a prompt whose tokens 2..5 form an "image"
# (they share one temporal position, as Qwen3-VL image tokens do).
POS = np.asarray([[0, 1, 2, 2, 2, 2, 3, 4]], np.int32)


def _logits(qwen, tokens, monkeypatch, mode, padding=None):
  monkeypatch.setattr(model, 'CAUSAL_MASK_MODE', mode)
  pos3 = jnp.broadcast_to(jnp.asarray(POS), (3,) + POS.shape)
  mask = jnp.ones(POS.shape, jnp.bool_) if padding is None else padding
  logits, _ = qwen(jnp.asarray(tokens), pos3, None, None, None, mask)
  return np.asarray(logits[0])


def test_mask_matrix_index_vs_position(monkeypatch) -> None:
  idx = jnp.broadcast_to(jnp.arange(POS.shape[1])[None], POS.shape)
  index = np.asarray(model.make_causal_mask_from_positions(idx))[0]
  legacy = np.asarray(model.make_causal_mask_from_positions(jnp.asarray(POS)))[0]
  np.testing.assert_array_equal(index, np.tril(np.ones((8, 8), bool)))
  # Legacy: image token 2 sees image token 5 (same temporal position).
  assert legacy[2, 5] and not index[2, 5]


@pytest.mark.parametrize('mode,should_change', [('index', False), ('position', True)])
def test_later_image_token_does_not_leak_backwards_with_index_mask(
    monkeypatch, mode, should_change
) -> None:
  qwen = _qwen()
  tokens = np.asarray([[5, 9, 3, 4, 7, 8, 10, 11]], np.int32)
  base = _logits(qwen, tokens, monkeypatch, mode)
  changed = tokens.copy()
  changed[0, 5] = 40  # last "image" token
  got = _logits(qwen, changed, monkeypatch, mode)
  earlier_same = np.allclose(base[:5], got[:5], atol=1e-6)
  assert earlier_same != should_change


def test_left_padded_prefill_plus_decode_matches_full_forward(monkeypatch) -> None:
  monkeypatch.setattr(model, 'CAUSAL_MASK_MODE', 'index')
  qwen = _qwen()
  # Row 0 unpadded; row 1 left-padded by 3. Image-like repeated positions.
  tokens = np.asarray([[5, 9, 3, 4, 7, 8, 10, 11],
                       [0, 0, 0, 3, 4, 7, 8, 12]], np.int32)
  valid = np.asarray([[1] * 8, [0, 0, 0, 1, 1, 1, 1, 1]], bool)
  pos = np.asarray([[0, 1, 2, 2, 2, 2, 3, 4],
                    [0, 0, 0, 0, 1, 1, 2, 3]], np.int32)
  pos3 = jnp.broadcast_to(jnp.asarray(pos), (3,) + pos.shape)
  full, _ = qwen(jnp.asarray(tokens), pos3, None, None, None, jnp.asarray(valid))
  # Prefill the first 6 tokens into a cache, then decode the last 2.
  cache = qwen.init_cache(2, 16, jnp.float32)
  pre, cache = qwen(jnp.asarray(tokens[:, :6]), pos3[:, :, :6], None, None,
                    cache, jnp.asarray(valid[:, :6]))
  np.testing.assert_allclose(np.asarray(pre[:, -1]), np.asarray(full[:, 5]),
                             rtol=1e-5, atol=1e-5)
  buffer_valid = np.zeros((2, 8), bool)
  buffer_valid[:, :6] = valid[:, :6]
  for t in (6, 7):
    buffer_valid[:, t] = True
    step, cache = qwen(jnp.asarray(tokens[:, t:t + 1]), pos3[:, :, t:t + 1],
                       None, None, cache, jnp.asarray(buffer_valid))
    np.testing.assert_allclose(np.asarray(step[:, -1]), np.asarray(full[:, t]),
                               rtol=1e-5, atol=1e-5)


def test_splash_and_xla_agree_with_index_mask(monkeypatch) -> None:
  monkeypatch.setattr(model, 'CAUSAL_MASK_MODE', 'index')
  tokens = jnp.asarray(np.tile(np.arange(1, 129, dtype=np.int32) % 60, (1, 1)))
  pos = np.zeros((1, 128), np.int32)
  pos[0, :10] = np.arange(10)
  pos[0, 10:74] = 10  # 64 "image" tokens sharing a temporal position
  pos[0, 74:] = np.arange(11, 65)
  pos3 = jnp.broadcast_to(jnp.asarray(pos), (3, 1, 128))
  mask = jnp.ones((1, 128), jnp.bool_)
  xla = _qwen('xla')
  splash = _qwen('splash-position-gqa-v1')
  nnx.update(splash, nnx.state(xla, nnx.Param))
  a, _ = xla(tokens, pos3, None, None, None, mask)
  b, _ = splash(tokens, pos3, None, None, None, mask)
  np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=2e-4, atol=2e-4)
