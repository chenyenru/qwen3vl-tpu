"""CPU: extra left padding of the prompt (rollout.prompt_length 1024 -> 384) is inert.

Same rows left-padded to two widths: (a) teacher-forced logits at every real position and (b) greedy decode
tokens/logprobs agree to f32 rounding. Real-token positions come from the masked-in tokens only (get_rope_index),
and the index causal mask excludes pad keys, so only the amount of masked padding differs.
"""

import types

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model
from qwen3vl import sampler

CACHE = 64


def _tiny_sampler():
  config = model.ModelConfig(
      num_layers=2, vocab_size=64, embed_dim=32, hidden_dim=48, num_heads=4,
      head_dim=8, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=jnp.float32, decoder_attention_backend='xla',
  )
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(3))
  keys = iter(jax.random.split(jax.random.key(11), 64))
  nnx.update(qwen, jax.tree.map(
      lambda x: (0.3 * jax.random.normal(next(keys), x.shape)).astype(x.dtype)
      if x.ndim > 1 else x,
      nnx.state(qwen, nnx.Param)))
  processor = types.SimpleNamespace(
      tokenizer=types.SimpleNamespace(pad_token_id=0, eos_token_id=2))
  return sampler.Qwen3VLSampler(qwen, processor, CACHE)


def _rows(width, real_lens, seed=0):
  rng = np.random.default_rng(seed)
  reals = [rng.integers(3, 64, n) for n in real_lens]
  tokens = np.zeros((len(reals), width), np.int32)
  valid = np.zeros((len(reals), width), np.int32)
  positions = np.zeros((len(reals), width), np.int32)
  for row, r in enumerate(reals):
    tokens[row, width - len(r):] = r
    valid[row, width - len(r):] = 1
    positions[row, width - len(r):] = np.arange(len(r))
  return tokens, valid, positions


@pytest.mark.parametrize('narrow,wide', [(8, 24), (8, 9)])
def test_teacher_forced_logits_do_not_depend_on_left_padding(narrow, wide) -> None:
  s = _tiny_sampler()
  m = s._model
  lens = [3, 8, 5]
  out = {}
  for width in (narrow, wide):
    tokens, valid, positions = _rows(width, lens)
    logits, _ = m(jnp.asarray(tokens), jnp.broadcast_to(jnp.asarray(positions), (3,) + tokens.shape), None, None,
                  None, jnp.asarray(valid))
    out[width] = [np.asarray(logits[row, width - n:]) for row, n in enumerate(lens)]
  for a, b in zip(out[narrow], out[wide]):
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_greedy_decode_does_not_depend_on_left_padding() -> None:
  s = _tiny_sampler()
  lens = [3, 8, 5, 1]
  eos_ids = jnp.asarray([-1], jnp.int32)
  new = 20
  got = {}
  for width in (8, 24):
    tokens, valid, positions = _rows(width, lens, seed=4)
    st = s._prefill(
        input_ids=tokens, attention_mask=valid,
        positions_3d=jnp.broadcast_to(jnp.asarray(positions), (3,) + tokens.shape),
        total_sampling_steps=width + new, vision_grid=None, pixel_values=None,
        sampling_mode='greedy', temperature=1.0, top_p=1.0, top_k=None, eos_ids=eos_ids,
        forbidden_token_ids=None, seed=jax.random.PRNGKey(0), include_logits=False,
        include_sampled_logprobs=True)
    tb, vm, lp = sampler._host_buffers(jax.jit(s._decode_fn)(s._flattened_model_state, st, eos_ids))
    got[width] = (tb[:, width:width + new], lp[:, width:width + new])
  np.testing.assert_array_equal(got[8][0], got[24][0])
  np.testing.assert_allclose(got[8][1], got[24][1], rtol=1e-5, atol=1e-5)
