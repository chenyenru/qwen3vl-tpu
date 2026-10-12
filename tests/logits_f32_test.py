"""CPU tests for QWEN3VL_LOGITS_F32 (model.LOGITS_F32): float32 LM-head output."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from qwen3vl import model


def _qwen():
  config = model.ModelConfig(
      num_layers=1, vocab_size=64, embed_dim=32, hidden_dim=48, num_heads=4,
      head_dim=8, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=jnp.bfloat16, decoder_attention_backend='xla',
  )
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(0))
  keys = iter(jax.random.split(jax.random.key(1), 64))
  nnx.update(qwen, jax.tree.map(
      lambda x: (2.0 * jax.random.normal(next(keys), x.shape)).astype(x.dtype)
      if x.ndim > 1 else x, nnx.state(qwen, nnx.Param)))
  return qwen


def test_f32_logits_are_the_unrounded_contraction(monkeypatch) -> None:
  qwen = _qwen()
  x = (4.0 * jax.random.normal(jax.random.key(2), (2, 5, 32))).astype(jnp.bfloat16)
  monkeypatch.setattr(model, 'LOGITS_F32', False)
  bf16 = qwen.decode_logits(x)
  monkeypatch.setattr(model, 'LOGITS_F32', True)
  f32 = qwen.decode_logits(x)
  assert bf16.dtype == jnp.bfloat16 and f32.dtype == jnp.float32
  w = qwen.lm_head.w[...] if not qwen.config.use_tied_embedding else qwen.embedder.input_embedding[...].T
  exact = np.einsum('btd,dv->btv', np.asarray(x, np.float32), np.asarray(w, np.float32))
  np.testing.assert_allclose(np.asarray(f32), exact, rtol=1e-5, atol=1e-4)
  # bf16 output is that value rounded to bf16, the error the flag removes.
  np.testing.assert_array_equal(np.asarray(bf16), np.asarray(f32.astype(jnp.bfloat16)))
  assert np.abs(np.asarray(bf16, np.float32) - exact).max() > 1e-3
