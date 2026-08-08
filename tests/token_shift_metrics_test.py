from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl.token_shift import interventions
from qwen3vl.token_shift import metrics


def test_js_is_symmetric_bounded_and_zero_for_identity() -> None:
  first = np.asarray([0.7, 0.2, 0.1])
  second = np.asarray([0.1, 0.3, 0.6])
  forward = metrics.js_divergence_numpy(first, second)
  reverse = metrics.js_divergence_numpy(second, first)
  assert forward == pytest.approx(reverse, abs=1e-15)
  assert 0 < forward < math.log(2)
  assert metrics.js_divergence_numpy(first, first) == pytest.approx(0.0)


def test_independent_nucleus_keeps_boundary_and_renormalizes() -> None:
  probabilities = np.asarray([0.4, 0.3, 0.2, 0.1])
  truncated, audit = metrics.nucleus_distribution_numpy(
      probabilities, top_p=0.7, candidate_cap=3
  )
  np.testing.assert_allclose(truncated, [4 / 7, 3 / 7, 0, 0])
  assert audit['nucleus_size'] == 2
  assert audit['candidate_covered_mass'] == pytest.approx(0.9)


def test_nucleus_candidate_cap_fails_closed() -> None:
  with pytest.raises(ValueError, match='covers only'):
    metrics.nucleus_distribution_numpy(
        np.asarray([0.4, 0.3, 0.2, 0.1]), top_p=0.8, candidate_cap=2
    )


def test_stable_rank_breaks_ties_by_token_id() -> None:
  logits = np.asarray([4.0, 2.0, 2.0, 1.0])
  assert metrics.stable_rank_numpy(logits, 0) == 1
  assert metrics.stable_rank_numpy(logits, 1) == 2
  assert metrics.stable_rank_numpy(logits, 2) == 3


def test_distribution_metrics_promotions_overlap_and_base_vs_base() -> None:
  base = np.asarray([5.0, 4.0, 3.0, 2.0, 1.0])
  grpo = np.asarray([1.0, 4.0, 6.0, 2.0, 5.0])
  observed = metrics.distribution_metrics_numpy(
      base,
      grpo,
      target_token_id=4,
      top_p=0.7,
      candidate_cap=5,
      top_ks=(1, 2, 3, 5),
  )
  assert observed['grpo_top1_token_id'] == 2
  assert observed['grpo_top_base_ranks'].tolist() == [3, 5, 2]
  np.testing.assert_allclose(observed['topk_overlap'], [0, 0, 2 / 3, 1])
  identity = metrics.distribution_metrics_numpy(
      base,
      base,
      target_token_id=3,
      top_p=0.7,
      candidate_cap=5,
      top_ks=(1, 2, 3, 5),
  )
  assert identity['js_full'] < 1e-12
  assert identity['js_truncated'] < 1e-12


def test_jax_and_numpy_metric_implementations_match() -> None:
  base = np.asarray([2.0, 0.5, -1.0, 1.2, 0.1], dtype=np.float32)
  grpo = np.asarray([0.1, 1.0, 2.2, -0.4, 0.7], dtype=np.float32)
  expected = metrics.distribution_metrics_numpy(
      base,
      grpo,
      target_token_id=1,
      top_p=0.7,
      candidate_cap=5,
      top_ks=(1, 2, 3, 5),
  )
  observed = metrics.distribution_metrics_jax(
      jnp.asarray(base[None]),
      jnp.asarray(grpo[None]),
      jnp.asarray([1]),
      top_p=0.7,
      candidate_cap=5,
      top_ks=(1, 2, 3, 5),
  )
  for name in (
      'js_full',
      'js_truncated',
      'base_entropy',
      'grpo_entropy',
      'target_base_probability',
      'target_grpo_probability',
  ):
    assert float(np.asarray(observed[name])[0]) == pytest.approx(
        expected[name], abs=2e-6
    )
  np.testing.assert_array_equal(
      np.asarray(observed['grpo_top_base_ranks'])[0],
      expected['grpo_top_base_ranks'],
  )
  np.testing.assert_allclose(
      np.asarray(observed['topk_overlap'])[0], expected['topk_overlap']
  )


def test_intervention_budgets_and_identity_swaps() -> None:
  selected, count, triggered = interventions.choose_policy(
      primary='base',
      divergence=0.2,
      threshold=0.1,
      interventions_used=0,
      budget=0,
  )
  assert (selected, count, triggered) == ('base', 0, False)
  selected, count, triggered = interventions.choose_policy(
      primary='base',
      divergence=0.2,
      threshold=0.1,
      interventions_used=0,
      budget=1,
  )
  assert (selected, count, triggered) == ('grpo', 1, True)
  selected, count, triggered = interventions.choose_policy(
      primary='base',
      divergence=0.3,
      threshold=0.1,
      interventions_used=count,
      budget=1,
  )
  assert (selected, count, triggered) == ('base', 1, False)
  assert interventions.select_sample(
      primary='base', selected_policy='grpo', base_sample=4, grpo_sample=4
  ) == (4, False)
  assert interventions.select_sample(
      primary='base', selected_policy='grpo', base_sample=4, grpo_sample=7
  ) == (7, True)


def test_policy_rng_streams_are_deterministic_and_separate() -> None:
  args = (12, 3)
  first = interventions.trajectory_seed('base', *args, namespace='audit-v1')
  second = interventions.trajectory_seed('base', *args, namespace='audit-v1')
  grpo = interventions.trajectory_seed('grpo', *args, namespace='audit-v1')
  assert first == second
  assert first != grpo
