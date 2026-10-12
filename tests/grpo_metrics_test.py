"""Tests for globally aggregated GRPO metrics."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from qwen3vl.grpo import tracking
from qwen3vl.grpo import training


def test_global_rollout_aggregation_and_cumulative_timing() -> None:
  metrics = tracking.aggregate_rollout_metrics(
      rewards=[0.0, 1.0, 2.0, 3.0],
      raw_answer_rewards=[0.0, 1.0, 1.0, 1.0],
      answer_rewards=[0.0, 1.0, 1.0, 2.0],
      raw_format_rewards=[0.0, 1.0, 1.0, 1.0],
      weighted_format_rewards=[0.0, 0.1, 0.1, 0.1],
      dapo_overlong_rewards=[0.0, 0.0, -0.5, -1.0],
      advantages=[-1.0, 0.0, 0.0, 1.0],
      group_reward_stds=[0.0, 2.0],
      completion_lengths=[2, 4, 6, 8],
      terminated=[True, False, True, False],
      prompt_token_count=20,
      timings={
          'rollout': [2.0, 3.0], 'barrier': [0.5, 1.0],
          'train': [4.0, 5.0], 'synchronization': [1.0, 1.5],
          'total_step': [8.0, 10.0],
      },
  )
  assert metrics['reward/mean'] == 1.5
  assert metrics['reward/group_zero_std_fraction'] == 0.5
  assert metrics['completion/truncation_ratio'] == 0.5
  assert metrics['completion/terminated_length/mean'] == 4.0
  assert metrics['tokens/completion'] == 20
  assert metrics['tokens/total'] == 40
  assert metrics['timing/total_step_sec'] == 10.0
  assert metrics['throughput/completion_tokens_per_sec'] == 2.0
  assert metrics['actor_critic/score/mean'] == metrics['reward/mean']
  assert metrics['reward/answer_raw/mean'] == 0.75
  assert metrics['reward/dapo_overlong/mean'] == -0.375


def test_no_terminated_completions_is_well_defined() -> None:
  metrics = tracking.aggregate_rollout_metrics(
      rewards=[0.0, 0.0], raw_answer_rewards=[0.0, 0.0],
      answer_rewards=[0.0, 0.0],
      raw_format_rewards=[0.0, 0.0], weighted_format_rewards=[0.0, 0.0],
      dapo_overlong_rewards=[0.0, 0.0],
      advantages=[0.0, 0.0], group_reward_stds=[0.0],
      completion_lengths=[8, 8], terminated=[False, False],
      prompt_token_count=4,
      timings={'rollout': 1, 'barrier': 0, 'train': 1,
               'synchronization': 1, 'total_step': 3},
  )
  assert metrics['completion/terminated_count'] == 0
  assert metrics['completion/truncation_ratio'] == 1
  assert 'completion/terminated_length/mean' not in metrics


def test_clip_regions_distinguish_out_of_band_from_objective_clipping() -> None:
  ratios = jnp.array([[0.5], [1.5], [0.5], [1.5]])
  old = jnp.zeros((4, 1))
  current = jnp.log(ratios)
  _, aux = training.grpo_objective(
      current,
      jnp.ones_like(current),
      jnp.array([1.0, 1.0, -1.0, -1.0]),
      old_per_token_logps=old,
      ref_per_token_logps=None,
      config=training.CoreGRPOConfig(
          beta=0.0, epsilon=0.2
      ),
  )
  assert float(aux['metric_below_low_count']) == 2
  assert float(aux['metric_above_high_count']) == 2
  assert float(aux['metric_clip_low_count']) == 1  # negative advantage only
  assert float(aux['metric_clip_high_count']) == 1  # positive advantage only
  assert float(aux['pg_clipfrac']) == 0.5


def test_split_microbatch_metric_stats_match_unsplit_variable_lengths() -> None:
  current = jnp.array([
      [-1.0, -2.0, -3.0], [-0.2, -0.4, -0.6],
      [-1.5, -1.0, -0.5], [-0.1, -0.3, -0.9],
  ])
  old = current + jnp.array([
      [0.3, 0.0, 0.0], [0.0, -0.3, 0.0],
      [0.1, 0.2, 0.0], [-0.2, 0.0, 0.4],
  ])
  mask = jnp.array([
      [1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 1, 0],
  ], dtype=jnp.float32)
  advantages = jnp.array([1.0, -1.0, 0.5, -0.5])
  config = training.CoreGRPOConfig(
      beta=0.0,
      loss_agg_mode='sequence-mean-token-mean',
  )
  _, full = training.grpo_objective(
      current, mask, advantages, old_per_token_logps=old,
      ref_per_token_logps=None, config=config,
  )
  scales = training.completion_microbatch_loss_scales(
      [mask[:2], mask[2:]], config.loss_agg_mode
  )
  merged = None
  for sl, scale in ((slice(0, 2), scales[0]), (slice(2, 4), scales[1])):
    _, part = training.grpo_objective(
        current[sl], mask[sl], advantages[sl],
        old_per_token_logps=old[sl], ref_per_token_logps=None, config=config,
    )
    merged = tracking.merge_objective_aux(merged, part, scale)
  for key in tracking.ADDITIVE_AUX_KEYS:
    np.testing.assert_allclose(merged[key], full[key], rtol=1e-6, atol=1e-6)
  for key in tracking.MIN_AUX_KEYS | tracking.MAX_AUX_KEYS:
    np.testing.assert_allclose(merged[key], full[key], rtol=1e-6, atol=1e-6)


class _FakeWandb:
  def __init__(self):
    self.calls = []
    self.summary = {}

  def log(self, payload, step, commit=None):
    self.calls.append((step, payload, commit))


def test_wandb_logs_every_update_and_attaches_rollout_to_final_update() -> None:
  wandb = _FakeWandb()
  records = [
      {'optimizer_step': step, 'rollout_step': 1, 'loss/total': float(step)}
      for step in range(1, 17)
  ]
  tracking.log_rollout_updates(wandb, records, {'reward/mean': 0.5})
  assert [step for step, _, _ in wandb.calls] == list(range(1, 17))
  assert all(commit is True for _, _, commit in wandb.calls)
  assert all(
      'reward/mean' not in payload for _, payload, _ in wandb.calls[:-1]
  )
  assert wandb.calls[-1][1]['reward/mean'] == 0.5


def test_wandb_rollout_progress_updates_summary_without_history_step() -> None:
  wandb = _FakeWandb()
  tracking.update_wandb_rollout_progress(
      wandb,
      rollout_step=8,
      optimizer_updates_completed=28,
      chunks_completed=168,
      chunks_total=320,
      last_chunk_seconds=11.45,
  )
  assert wandb.calls == []
  assert wandb.summary == {
      'progress/phase': 'rollout',
      'progress/rollout_step': 8,
      'progress/optimizer_updates_completed': 28,
      'progress/rollout_chunks_completed': 168,
      'progress/rollout_chunks_total': 320,
      'progress/rollout_fraction': 0.525,
      'progress/last_chunk_seconds': 11.45,
  }


def test_entropy_sampling_cadence() -> None:
  observed = [
      step for step in range(1, 32)
      if tracking.entropy_is_due(step, 10)
  ]
  assert observed == [1, 11, 21, 31]
  assert not any(tracking.entropy_is_due(step, 0) for step in range(1, 5))


def test_checkpoint_cadence_validation() -> None:
  tracking.validate_checkpoint_cadence(
      checkpoints_disabled=False,
      every_n_steps=224, optimizer_updates_per_rollout=16,
  )
  try:
    tracking.validate_checkpoint_cadence(
        checkpoints_disabled=False,
        every_n_steps=220, optimizer_updates_per_rollout=16,
    )
  except ValueError as exc:
    assert 'rollout boundaries' in str(exc)
  else:
    raise AssertionError('unaligned Tunix cadence was accepted')
  # Smoke runs can disable checkpoint I/O regardless of cadence alignment.
  tracking.validate_checkpoint_cadence(
      checkpoints_disabled=True,
      every_n_steps=220, optimizer_updates_per_rollout=16,
  )
