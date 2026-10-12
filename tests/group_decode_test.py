"""CPU tests for the grouped decode (sampler._decode_group): merged survivors == each batch decoded alone."""

import types

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model
from qwen3vl import sampler

CACHE, SEQ = 48, 8


def _tiny_sampler():
  config = model.ModelConfig(
      num_layers=2, vocab_size=64, embed_dim=32, hidden_dim=48, num_heads=4,
      head_dim=8, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=jnp.float32, decoder_attention_backend='xla',
  )
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(3))
  keys = iter(jax.random.split(jax.random.key(7), 64))
  nnx.update(qwen, jax.tree.map(
      lambda x: (0.3 * jax.random.normal(next(keys), x.shape)).astype(x.dtype)
      if x.ndim > 1 else x,
      nnx.state(qwen, nnx.Param)))
  processor = types.SimpleNamespace(
      tokenizer=types.SimpleNamespace(pad_token_id=0, eos_token_id=2))
  return sampler.Qwen3VLSampler(qwen, processor, CACHE)


def _prefill(s, batch_index, eos_ids, batch=4):
  batch = int(batch)
  rng = np.random.default_rng(batch_index)
  real = rng.integers(1, SEQ + 1, batch)
  tokens = np.zeros((batch, SEQ), np.int32)
  valid = np.zeros((batch, SEQ), np.int32)
  positions = np.zeros((batch, SEQ), np.int32)
  for row, n in enumerate(real):
    tokens[row, SEQ - n:] = rng.integers(3, 64, n)
    valid[row, SEQ - n:] = 1
    positions[row, SEQ - n:] = np.arange(n)
  row_keys = jax.vmap(jax.random.PRNGKey)(
      jnp.arange(batch, dtype=jnp.uint32) + 100 * batch_index)
  return s._prefill(
      input_ids=tokens, attention_mask=valid,
      positions_3d=jnp.broadcast_to(jnp.asarray(positions), (3, batch, SEQ)),
      total_sampling_steps=CACHE, vision_grid=None, pixel_values=None,
      sampling_mode='sampling', temperature=1.0, top_p=1.0, top_k=None,
      eos_ids=eos_ids, forbidden_token_ids=None, seed=row_keys,
      include_logits=False, include_sampled_logprobs=True,
  )


def _alone(s, state, eos_ids):
  out = jax.jit(s._decode_fn)(s._flattened_model_state, state, eos_ids)
  return sampler._host_buffers(out)


def _trimmed(tokens, valid, logps, eos):
  comp, terminated, cut = sampler._trim_generated_row(tokens[SEQ:], valid[SEQ:], set(eos))
  return comp, terminated, logps[SEQ:SEQ + cut]


# Stop sets: [-1] never stops (no merge possible); [5, 9, 17, 33] stops rows at different steps.
def _check(s, groups, eos, segment, offset=0, batch=4):
  eos_ids = jnp.asarray(eos, jnp.int32)
  alone = [_alone(s, _prefill(s, offset + g, eos_ids, batch), eos_ids) for g in range(groups)]
  final, merges, last_step = s._decode_group(
      [_prefill(s, offset + g, eos_ids, batch) for g in range(groups)], eos_ids, segment)
  for g in range(groups):
    for row in range(batch):
      want = _trimmed(alone[g][0][row], alone[g][1][row], alone[g][2][row], eos)
      got = _trimmed(*final[(g, row)], eos)
      np.testing.assert_array_equal(got[0], want[0])
      assert got[1] == want[1]
      np.testing.assert_allclose(got[2], want[2], rtol=1e-5, atol=1e-5)
  return merges, last_step


# Stop sets: [-1] never stops (no merge possible); [5, 9, 17, 33] stops rows at different steps.
@pytest.mark.parametrize('eos', [[-1], [5, 9, 17, 33]])
@pytest.mark.parametrize('segment', [4, 8])
@pytest.mark.parametrize('groups', [2, 3])
def test_grouped_decode_matches_each_batch_alone(eos, segment, groups) -> None:
  merges, last_step = _check(_tiny_sampler(), groups, eos, segment)
  if eos == [-1]:
    assert merges == 0 and last_step == CACHE - 1


def test_grouped_decode_matches_when_survivors_are_merged() -> None:
  """Find seeds where two batches' survivors are merged mid-decode; outputs still match."""
  s = _tiny_sampler()
  merged_cases = 0
  for offset in range(0, 40, 2):
    merges, _ = _check(s, 2, [5], 4, offset=offset, batch=8)
    merged_cases += merges > 0
    if merged_cases >= 2:
      break
  assert merged_cases >= 2


def test_grouped_decode_rejects_shared_key() -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  state = _prefill(s, 0, eos_ids).replace(seed=jax.random.PRNGKey(0))
  with pytest.raises(ValueError, match='per-row'):
    s._decode_group([state, state], eos_ids, 4)


def test_three_batches_merge_twice_and_every_row_is_harvested_once() -> None:
  s = _tiny_sampler()
  found = False
  for eos in ([5, 9], [5, 9, 17], [5]):
    for offset in range(0, 45, 3):
      merges, _ = _check(s, 3, eos, 4, offset=offset, batch=4)
      if merges >= 2:
        found = True
        break
    if found:
      break
  assert found, 'no seed produced a merge chain'


def test_final_holds_every_row_exactly_once() -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([5], jnp.int32)
  final, _, _ = s._decode_group([_prefill(s, g, eos_ids, 8) for g in range(3)], eos_ids, 4)
  assert sorted(final) == [(g, r) for g in range(3) for r in range(8)]


def test_grouped_decode_rejects_paged_decode(monkeypatch) -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  states = [_prefill(s, 0, eos_ids), _prefill(s, 1, eos_ids)]
  monkeypatch.setattr(sampler.paged_decode, 'ENABLED', True)
  with pytest.raises(ValueError, match='dense KV cache'):
    s._decode_group(states, eos_ids, 4)
