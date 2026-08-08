from __future__ import annotations

from flax import nnx
import jax.numpy as jnp
import numpy as np

from qwen3vl import model
from qwen3vl.token_shift import decoder


def _tiny_model(seed: int):
  config = model.ModelConfig(
      num_layers=1,
      vocab_size=32,
      embed_dim=8,
      hidden_dim=16,
      num_heads=2,
      head_dim=4,
      num_kv_heads=1,
      rope_theta=10_000,
      norm_eps=1e-6,
      param_dtype=jnp.float32,
      stable_parity_math=True,
      vision_config=None,
  )
  return model.Qwen3VL(config, rngs=nnx.Rngs(seed))


def test_forced_decoder_keeps_only_per_token_metrics() -> None:
  base = _tiny_model(7)
  identical = _tiny_model(7)
  prompt_tokens = jnp.asarray([[1, 2, 3]], dtype=jnp.int32)
  positions = jnp.broadcast_to(
      jnp.asarray([0, 1, 2], dtype=jnp.int32)[None, None, :], (3, 1, 3)
  )
  observed = decoder.score_forced_trajectory(
      base,
      identical,
      prompt_tokens=prompt_tokens,
      prompt_positions=positions,
      prompt_mask=jnp.ones((1, 3), dtype=jnp.bool_),
      pixel_values=None,
      vision_grid=None,
      completion_tokens=jnp.asarray([4, 5, 6], dtype=jnp.int32),
      cache_size=6,
      top_p=0.7,
      candidate_cap=32,
  )
  assert observed['js_full'].shape == (1, 3)
  assert observed['grpo_top_base_ranks'].shape == (1, 3, 3)
  assert observed['topk_overlap'].shape == (1, 3, 6)
  assert not any(name.startswith('_') for name in observed)
  np.testing.assert_allclose(np.asarray(observed['js_full']), 0.0, atol=1e-7)
  np.testing.assert_allclose(
      np.asarray(observed['js_truncated']), 0.0, atol=1e-7
  )
  assert np.all(np.asarray(observed['nucleus_covered']))

  aliased = decoder.score_forced_trajectory(
      base,
      base,
      prompt_tokens=prompt_tokens,
      prompt_positions=positions,
      prompt_mask=jnp.ones((1, 3), dtype=jnp.bool_),
      pixel_values=None,
      vision_grid=None,
      completion_tokens=jnp.asarray([4], dtype=jnp.int32),
      cache_size=4,
      top_p=0.7,
      candidate_cap=32,
  )
  np.testing.assert_allclose(np.asarray(aliased['js_full']), 0.0, atol=1e-7)
  np.testing.assert_allclose(
      np.asarray(aliased['js_truncated']), 0.0, atol=1e-7
  )


def test_crosssample_endpoint_invariants() -> None:
  base = _tiny_model(3)
  grpo = _tiny_model(11)
  prompt_tokens = jnp.asarray([[1, 2, 3]], dtype=jnp.int32)
  positions = jnp.broadcast_to(
      jnp.asarray([0, 1, 2], dtype=jnp.int32)[None, None, :], (3, 1, 3)
  )
  common = dict(
      prompt_tokens=prompt_tokens,
      prompt_positions=positions,
      prompt_mask=jnp.ones((1, 3), dtype=jnp.bool_),
      pixel_values=None,
      vision_grid=None,
      base_key=jnp.asarray([0, 17], dtype=jnp.uint32),
      grpo_key=jnp.asarray([0, 29], dtype=jnp.uint32),
      threshold=1.0,
      budget=0,
      stop_token_ids=jnp.asarray([30, 31], dtype=jnp.int32),
      pad_token_id=0,
      cache_size=9,
      max_new_tokens=6,
      top_p=0.7,
      candidate_cap=32,
  )
  base_primary = decoder.crosssample_trajectory(
      base, grpo, primary_is_grpo=False, **common
  )
  grpo_primary = decoder.crosssample_trajectory(
      base, grpo, primary_is_grpo=True, **common
  )
  switched_to_grpo = decoder.crosssample_trajectory(
      base,
      grpo,
      primary_is_grpo=False,
      **{**common, 'threshold': -1.0, 'budget': -1},
  )
  switched_to_base = decoder.crosssample_trajectory(
      base,
      grpo,
      primary_is_grpo=True,
      **{**common, 'threshold': -1.0, 'budget': -1},
  )
  np.testing.assert_array_equal(
      np.asarray(base_primary['selected_token']),
      np.asarray(switched_to_base['selected_token']),
  )
  np.testing.assert_array_equal(
      np.asarray(grpo_primary['selected_token']),
      np.asarray(switched_to_grpo['selected_token']),
  )
  assert not np.any(np.asarray(base_primary['triggered']))
  assert not np.any(np.asarray(grpo_primary['triggered']))


def test_crosssample_stops_dynamic_loop_after_stop_token() -> None:
  base = _tiny_model(3)
  grpo = _tiny_model(11)
  observed = decoder.crosssample_trajectory(
      base,
      grpo,
      prompt_tokens=jnp.asarray([[1, 2, 3]], dtype=jnp.int32),
      prompt_positions=jnp.broadcast_to(
          jnp.asarray([0, 1, 2], dtype=jnp.int32)[None, None, :], (3, 1, 3)
      ),
      prompt_mask=jnp.ones((1, 3), dtype=jnp.bool_),
      pixel_values=None,
      vision_grid=None,
      base_key=jnp.asarray([0, 17], dtype=jnp.uint32),
      grpo_key=jnp.asarray([0, 29], dtype=jnp.uint32),
      primary_is_grpo=False,
      threshold=1.0,
      budget=0,
      stop_token_ids=jnp.arange(32, dtype=jnp.int32),
      pad_token_id=0,
      cache_size=9,
      max_new_tokens=6,
      top_p=0.7,
      candidate_cap=32,
  )
  np.testing.assert_array_equal(
      np.asarray(observed['decision_valid']),
      [[True, False, False, False, False, False]],
  )
  assert not np.any(np.asarray(observed['output_valid']))


def test_primary_prefix_branch_matches_dense_budget_completion() -> None:
  base = _tiny_model(3)
  grpo = _tiny_model(11)
  prompt_tokens = jnp.asarray([[1, 2, 3]], dtype=jnp.int32)
  positions = jnp.broadcast_to(
      jnp.asarray([0, 1, 2], dtype=jnp.int32)[None, None, :], (3, 1, 3)
  )
  common = dict(
      prompt_tokens=prompt_tokens,
      prompt_positions=positions,
      prompt_mask=jnp.ones((1, 3), dtype=jnp.bool_),
      pixel_values=None,
      vision_grid=None,
      base_key=jnp.asarray([0, 17], dtype=jnp.uint32),
      grpo_key=jnp.asarray([0, 29], dtype=jnp.uint32),
      primary_is_grpo=False,
      threshold=-1.0,
      stop_token_ids=jnp.asarray([100], dtype=jnp.int32),
      pad_token_id=0,
      cache_size=9,
      max_new_tokens=6,
      top_p=0.7,
      candidate_cap=32,
  )
  unlimited = decoder.crosssample_trajectory(
      base, grpo, budget=-1, **common
  )
  limited = decoder.crosssample_trajectory(
      base, grpo, budget=2, **common
  )
  prefix = np.asarray(unlimited['selected_token'])[0]
  branch = decoder.sample_primary_from_prefix(
      base,
      prompt_tokens=prompt_tokens,
      prompt_positions=positions,
      prompt_mask=jnp.ones((1, 3), dtype=jnp.bool_),
      pixel_values=None,
      vision_grid=None,
      prefix_tokens=jnp.asarray(prefix),
      prefix_length=jnp.asarray(2, dtype=jnp.int32),
      key=jnp.asarray([0, 17], dtype=jnp.uint32),
      stop_token_ids=jnp.asarray([100], dtype=jnp.int32),
      pad_token_id=0,
      cache_size=9,
      max_new_tokens=6,
      top_p=0.7,
      candidate_cap=32,
  )
  for name in ('selected_token', 'decision_valid', 'output_valid'):
    np.testing.assert_array_equal(
        np.asarray(branch[name]), np.asarray(limited[name])
    )
