"""CPU tests for continuous batching (sampler._decode_continuous): every row == its group decoded alone."""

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


def _prefill(s, group, eos_ids, batch, total, greedy=False, cache_size=None):
  rng = np.random.default_rng(group)
  real = rng.integers(1, SEQ + 1, batch)
  tokens = np.zeros((batch, SEQ), np.int32)
  valid = np.zeros((batch, SEQ), np.int32)
  positions = np.zeros((batch, SEQ), np.int32)
  for row, n in enumerate(real):
    tokens[row, SEQ - n:] = rng.integers(3, 64, n)
    valid[row, SEQ - n:] = 1
    positions[row, SEQ - n:] = np.arange(n)
  row_keys = jax.vmap(jax.random.PRNGKey)(
      jnp.arange(batch, dtype=jnp.uint32) + 100 * group)
  return s._prefill(
      input_ids=tokens, attention_mask=valid,
      positions_3d=jnp.broadcast_to(jnp.asarray(positions), (3, batch, SEQ)),
      total_sampling_steps=total, vision_grid=None, pixel_values=None,
      sampling_mode='greedy' if greedy else 'sampling', temperature=1.0,
      top_p=1.0, top_k=None, eos_ids=eos_ids, forbidden_token_ids=None,
      seed=row_keys, include_logits=False, include_sampled_logprobs=True,
      cache_size=cache_size,
  )


def _pending(s, group, eos_ids, batch, total, greedy=False, cache_size=None):
  return dict(state=_prefill(s, group, eos_ids, batch, total, greedy, cache_size),
              eos_ids=eos_ids, seq_len=SEQ, total_sampling_steps=total)


def _trimmed(tokens, valid, logps, eos):
  comp, terminated, cut = sampler._trim_generated_row(
      tokens[SEQ:], valid[SEQ:], set(eos))
  return comp, terminated, logps[SEQ:SEQ + cut]


def _check(s, groups, batch, slots, eos, segment, min_slots=None,
           total=CACHE, offset=0, greedy=False):
  eos_ids = jnp.asarray(eos, jnp.int32)
  decode = jax.jit(s._decode_fn)
  alone = [
      sampler._host_buffers(decode(
          s._flattened_model_state,
          _prefill(s, offset + g, eos_ids, batch, total, greedy), eos_ids))
      for g in range(groups)
  ]
  final, pendings, stats = s._decode_continuous(
      lambda g: _pending(s, offset + g, eos_ids, batch, total, greedy),
      groups, slots, segment, min_slots)
  assert sorted(final) == [(g, r) for g in range(groups) for r in range(batch)]
  assert sorted(pendings) == list(range(groups))
  assert all('state' not in p for p in pendings.values())
  for g in range(groups):
    for row in range(batch):
      want = _trimmed(alone[g][0][row], alone[g][1][row], alone[g][2][row], eos)
      buffers = final[(g, row)]
      assert buffers[0].shape == (total,)
      # The prompt region comes back unchanged.
      np.testing.assert_array_equal(buffers[0][:SEQ], alone[g][0][row][:SEQ])
      np.testing.assert_array_equal(buffers[1][:SEQ], alone[g][1][row][:SEQ])
      got = _trimmed(*buffers, eos)
      np.testing.assert_array_equal(got[0], want[0])
      assert got[1] == want[1]
      np.testing.assert_allclose(got[2], want[2], rtol=1e-5, atol=1e-5)
  return stats


@pytest.mark.parametrize('eos', [[-1], [5, 9, 17, 33]])
@pytest.mark.parametrize('segment', [3, 8])
@pytest.mark.parametrize('slots', [4, 8, 12])
def test_continuous_matches_each_group_alone(eos, segment, slots) -> None:
  stats = _check(_tiny_sampler(), 5, 4, slots, eos, segment)
  assert stats['admissions'] == 5
  # The ring wraps: far more steps than the cache holds.
  if eos == [-1] and slots == 4:
    assert stats['steps'] >= 5 * (CACHE - SEQ - 1)


@pytest.mark.parametrize('eos', [[-1], [5, 9]])
def test_compaction_keeps_outputs(eos) -> None:
  stats = _check(_tiny_sampler(), 6, 4, 16, eos, 4, min_slots=4)
  if eos == [5, 9]:
    assert stats['compactions'] >= 1


def test_total_shorter_than_ring() -> None:
  _check(_tiny_sampler(), 4, 4, 8, [5, 9, 17], 5, total=SEQ + 20)


def test_greedy_matches() -> None:
  _check(_tiny_sampler(), 4, 4, 8, [5, 9, 17], 6, greedy=True)


def test_rows_admitted_mid_decode_see_only_their_slots() -> None:
  """Stop early in some rows so later groups are admitted into reused slot rows at wrapped offsets."""
  s = _tiny_sampler()
  found = False
  for offset in range(0, 30, 3):
    stats = _check(s, 6, 4, 8, [5], 2, offset=offset)
    if stats['admissions'] == 6 and stats['steps'] < 6 * (CACHE - SEQ):
      found = True
      break
  assert found


def test_rejects_shared_key() -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)

  def start(g):
    p = _pending(s, g, eos_ids, 4, CACHE)
    p['state'] = p['state'].replace(seed=jax.random.PRNGKey(0))
    return p

  with pytest.raises(ValueError, match='per-row'):
    s._decode_continuous(start, 2, 8)


def test_rejects_slots_not_multiple_of_group() -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  with pytest.raises(ValueError, match='multiple'):
    s._decode_continuous(
        lambda g: _pending(s, g, eos_ids, 4, CACHE), 2, 6)


def test_rejects_paged_decode(monkeypatch) -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  monkeypatch.setattr(sampler.paged_decode, 'ENABLED', True)
  with pytest.raises(ValueError, match='dense KV cache'):
    s._decode_continuous(lambda g: _pending(s, g, eos_ids, 4, CACHE), 2, 8)


def test_validity_mask_only_equals_causal_mask_when_slots_are_in_order() -> None:
  """Model-level: with in-order slots, the validity-only decode mask == the causal+validity mask."""
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  st = _prefill(s, 1, eos_ids, 4, CACHE)
  m = s._model
  last = st.token_buffer[:, SEQ:SEQ + 1]
  pos = jnp.stack([st.next_position[:, None]] * 3, axis=0)
  a, _ = m(last, pos, None, None, st.cache, st.token_valid_mask)
  b, _ = m(last, pos, None, None, st.cache, st.token_valid_mask,
           decode_validity_mask_only=True)
  np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('shift', [1, 17, CACHE - SEQ, CACHE - 1])
def test_validity_mask_only_on_rotated_cache_equals_in_order_causal(shift) -> None:
  """Rotating every slot-axis array by ``shift`` (as admission does) leaves the decode logits unchanged."""
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  st = _prefill(s, 2, eos_ids, 4, CACHE)
  m = s._model
  last = st.token_buffer[:, SEQ:SEQ + 1]
  pos = jnp.stack([st.next_position[:, None]] * 3, axis=0)
  want, _ = m(last, pos, None, None, st.cache, st.token_valid_mask)
  cursor = jnp.full((4,), (SEQ + shift) % CACHE, jnp.int32)
  rolled = {name: dict(k=jnp.roll(layer['k'], shift, axis=1), v=jnp.roll(layer['v'], shift, axis=1), end_index=cursor)
            for name, layer in st.cache.items()}
  got, new_cache = m(last, pos, None, None, rolled, jnp.roll(st.token_valid_mask, shift, axis=1),
                     decode_validity_mask_only=True)
  np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
  # The new K/V went to the cursor slot.
  layer = next(iter(new_cache))
  assert not np.allclose(np.asarray(new_cache[layer]['k'][:, (SEQ + shift) % CACHE]), 0.0)


@pytest.mark.parametrize('max_new', [1, 2, 3])
def test_short_generations_match(max_new) -> None:
  _check(_tiny_sampler(), 3, 4, 8, [5, 9, 17], 2, total=SEQ + max_new)


def test_rejects_pool_sizes_that_do_not_fit() -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  with pytest.raises(ValueError, match='min_slots'):
    s._decode_continuous(lambda g: _pending(s, g, eos_ids, 4, CACHE), 2, 8, 4, 16)


@pytest.mark.parametrize('segment,min_slots', [(0, None), (4, 0)])
def test_rejects_zero_controls(segment, min_slots) -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  with pytest.raises(ValueError, match='segment_steps'):
    s._decode_continuous(lambda g: _pending(s, g, eos_ids, 4, CACHE), 2, 8, segment, min_slots)


@pytest.mark.parametrize('size,live,min_slots,devices,want', [
    (128, 40, 32, 4, 64), (128, 10, 32, 4, 32), (128, 10, 16, 4, 16), (128, 100, 16, 4, 128),
    (144, 10, 16, 4, 36),  # 18 would not split over 4 chips
    (24, 3, 4, 4, 12), (24, 3, 4, 1, 6), (8, 0, 8, 4, 8),
])
def test_compact_size_rule(size, live, min_slots, devices, want) -> None:
  assert sampler._ring_compact_size(size, live, min_slots, devices) == want


def test_ring_shorter_than_sampler_cache() -> None:
  """Groups prefilled with cache_size = prompt + max_new (< the sampler's cache) decode in a ring of that length."""
  s = _tiny_sampler()
  eos = [5, 9, 17]
  eos_ids = jnp.asarray(eos, jnp.int32)
  total = SEQ + 24
  decode = jax.jit(s._decode_fn)
  alone = [sampler._host_buffers(decode(s._flattened_model_state, _prefill(s, g, eos_ids, 4, total), eos_ids))
           for g in range(5)]
  final, _, stats = s._decode_continuous(
      lambda g: _pending(s, g, eos_ids, 4, total, cache_size=total), 5, 8, 3)
  assert stats['steps'] > total  # the 32-slot ring wraps
  for g in range(5):
    for row in range(4):
      want = _trimmed(alone[g][0][row], alone[g][1][row], alone[g][2][row], eos)
      got = _trimmed(*final[(g, row)], eos)
      np.testing.assert_array_equal(got[0], want[0])
      np.testing.assert_allclose(got[2], want[2], rtol=1e-5, atol=1e-5)


def test_rejects_groups_with_different_ring_lengths() -> None:
  s = _tiny_sampler()
  eos_ids = jnp.asarray([-1], jnp.int32)
  with pytest.raises(ValueError, match='ring length'):
    s._decode_continuous(
        lambda g: _pending(s, g, eos_ids, 4, SEQ + 20, cache_size=SEQ + 20 + 4 * g), 2, 8)
