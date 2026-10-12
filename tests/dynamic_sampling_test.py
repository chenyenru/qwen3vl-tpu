"""Tests for fixed-budget dynamic sampling (rollout.dynamic_sampling_rounds)."""

import numpy as np
import pytest

from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import dynamic_sampling
from qwen3vl.rollout import qwen3vl_vanilla_rollout


def _rewards(groups):
  return np.asarray([r for g in groups for r in g], dtype=np.float32)


def test_informative_uses_total_reward_including_length_penalty() -> None:
  rewards = _rewards([
      [1, 1, 1],           # all correct: zero variance
      [0, 0, 0],           # all wrong: zero variance
      [1, 0, 1],           # mixed answers
      [1, 1, 0.75],        # same answers, one overlong penalty
  ])
  np.testing.assert_array_equal(
      dynamic_sampling.informative_groups(rewards, 3),
      [False, False, True, True],
  )


def test_select_prefers_informative_in_order_and_fills_shortfall() -> None:
  # 6 generated groups, keep 4; informative groups are 1, 3 and 4.
  rewards = _rewards([[1, 1], [1, 0], [0, 0], [0, 1], [0.5, 1], [1, 1]])
  kept, counts = dynamic_sampling.select_groups(rewards, 2, 4)
  # Informative 1, 3, 4 plus the earliest zero-variance group 0, sorted.
  np.testing.assert_array_equal(kept, [0, 1, 3, 4])
  assert counts == {
      'generated_groups': 6,
      'informative_groups': 3,
      'kept_informative_groups': 3,
      'filled_zero_variance_groups': 1,
      'discarded_groups': 2,
  }


def test_select_drops_late_informative_groups_beyond_keep() -> None:
  rewards = _rewards([[1, 0], [0, 0], [0, 1], [1, 0], [1, 0]])
  kept, counts = dynamic_sampling.select_groups(rewards, 2, 2)
  np.testing.assert_array_equal(kept, [0, 2])
  assert counts['filled_zero_variance_groups'] == 0
  assert counts['kept_informative_groups'] == 2


def test_select_with_no_informative_groups_keeps_first_groups() -> None:
  rewards = _rewards([[1, 1], [0, 0], [1, 1]])
  kept, counts = dynamic_sampling.select_groups(rewards, 2, 2)
  np.testing.assert_array_equal(kept, [0, 1])
  assert counts['filled_zero_variance_groups'] == 2


def test_select_rejects_keeping_more_than_generated() -> None:
  with pytest.raises(ValueError):
    dynamic_sampling.select_groups(_rewards([[1, 0]]), 2, 2)


def test_completion_indices_expand_groups() -> None:
  np.testing.assert_array_equal(
      dynamic_sampling.completion_indices(np.asarray([0, 2]), 3),
      [0, 1, 2, 6, 7, 8],
  )


def test_take_preserves_container_types() -> None:
  idx = np.asarray([2, 0])
  assert dynamic_sampling.take(['a', 'b', 'c'], idx) == ['c', 'a']
  assert dynamic_sampling.take(('a', 'b', 'c'), idx) == ('c', 'a')
  np.testing.assert_array_equal(
      dynamic_sampling.take(np.arange(3) * 10, idx), [20, 0]
  )
  assert dynamic_sampling.take(None, idx) is None


def test_subset_rollout_output_keeps_aligned_fields() -> None:
  n = 6
  out = qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput(
      text=[f't{i}' for i in range(n)],
      logits=None,
      tokens=[np.arange(i + 1) for i in range(n)],
      left_padded_prompt_tokens=np.arange(n * 4).reshape(n, 4),
      logprobs=[np.full(i + 1, -float(i)) for i in range(n)],
      prompt_seq_len=4,
      terminated=[i % 2 == 0 for i in range(n)],
  )
  idx = dynamic_sampling.completion_indices(np.asarray([0, 2]), 2)  # 0,1,4,5
  sub = dynamic_sampling.subset_rollout_output(out, idx, n)
  assert isinstance(sub, qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput)
  assert sub.text == ['t0', 't1', 't4', 't5']
  assert [len(t) for t in sub.tokens] == [1, 2, 5, 6]
  np.testing.assert_array_equal(
      sub.left_padded_prompt_tokens, out.left_padded_prompt_tokens[idx]
  )
  assert [float(lp[0]) for lp in sub.logprobs] == [0.0, -1.0, -4.0, -5.0]
  assert sub.terminated == [True, False, True, False]
  assert sub.prompt_seq_len == 4 and sub.logits is None
  assert out.text[2] == 't2'  # original untouched


def test_generated_metrics_cover_every_generated_completion() -> None:
  raw = _rewards([[1, 1], [1, 0], [0, 0], [0, 1]])
  total = raw.copy()
  metrics = dynamic_sampling.generated_metrics(
      raw_answer_rewards=raw,
      rewards=total,
      completion_lengths=np.asarray([10, 20, 30, 40, 50, 60, 70, 80]),
      terminated=np.asarray([1, 1, 1, 0, 1, 1, 1, 1]),
      num_generations=2,
      selection_counts=[{
          'generated_groups': 4, 'informative_groups': 2,
          'kept_informative_groups': 2, 'filled_zero_variance_groups': 0,
      }],
  )
  assert metrics['dynamic_sampling/informative_fraction'] == 0.5
  assert metrics['dynamic_sampling/answer_informative_fraction'] == 0.5
  assert metrics['dynamic_sampling/generated/answer_raw_mean'] == 0.5
  assert metrics['dynamic_sampling/generated/length_mean'] == 45
  assert metrics['dynamic_sampling/generated/truncation_ratio'] == 0.125
  assert metrics['dynamic_sampling/kept_groups'] == 2
  assert metrics['dynamic_sampling/filled_fraction'] == 0


def test_config_field_defaults_off_and_validates() -> None:
  base = '/home/rebecca/geo3k-8b-v5p64-20261009/config-train.yaml'
  assert config_lib.load_config(['--config', base]).dynamic_sampling_rounds == 1
  cfg = config_lib.load_config(
      ['--config', base, '--set', 'rollout.dynamic_sampling_rounds=2']
  )
  assert cfg.dynamic_sampling_rounds == 2
  assert cfg.to_dict()['rollout']['dynamic_sampling_rounds'] == 2
  with pytest.raises(ValueError, match='dynamic_sampling_rounds'):
    config_lib.load_config(
        ['--config', base, '--set', 'rollout.dynamic_sampling_rounds=0']
    )
