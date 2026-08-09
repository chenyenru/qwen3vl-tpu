"""Deterministic tests for Qwen3-VL core GRPO semantics."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import types

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
import pytest

from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib
from qwen3vl.grpo import runtime as runtime_lib
from qwen3vl.grpo import tracking
from qwen3vl.grpo import training
from qwen3vl import utils as utils_lib
from tunix.rl import common as tunix_common
from tunix.rl.grpo import grpo_learner


def test_vero_lr_schedule_groups_both_updates_per_outer_rollout() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_LR': '1e-6',
      'QWEN3VL_LR_WARMUP_STEPS': '40',
      'QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP': '2',
  })
  schedule = training.create_learning_rate_schedule(config)
  observed = np.asarray([
      float(schedule(count)) for count in (0, 1, 2, 3, 4, 5, 76, 77, 78,
                                           79, 80, 81)
  ])
  expected = np.asarray([
      0.0, 0.0,
      1e-6 / 40, 1e-6 / 40,
      2e-6 / 40, 2e-6 / 40,
      38e-6 / 40, 38e-6 / 40,
      39e-6 / 40, 39e-6 / 40,
      1e-6, 1e-6,
  ])
  np.testing.assert_allclose(observed, expected, rtol=2e-6, atol=0)


def test_load_hf_dataset_uses_load_dataset_for_non_saved_path(
    monkeypatch,
) -> None:
  expected = object()
  monkeypatch.setattr(
      data_lib.datasets,
      'load_dataset',
      lambda dataset_id, split: (dataset_id, split, expected),
  )
  assert data_lib._load_hf_dataset('HuggingFaceM4/ChartQA', 'train') == (
      'HuggingFaceM4/ChartQA',
      'train',
      expected,
  )


def test_load_hf_dataset_uses_load_from_disk_for_saved_dataset(
    tmp_path: Path, monkeypatch
) -> None:
  (tmp_path / 'state.json').write_text('{}')
  expected = object()
  monkeypatch.setattr(
      data_lib.datasets, 'load_from_disk', lambda path: expected
  )
  monkeypatch.setattr(
      data_lib.datasets,
      'load_dataset',
      lambda *args, **kwargs: pytest.fail('load_dataset must not be called'),
  )
  assert data_lib._load_hf_dataset(str(tmp_path), 'train') is expected


def test_chartqapro_split_is_deterministic_and_chart_disjoint() -> None:
  red = Image.new('RGB', (2, 2), 'red')
  blue = Image.new('RGB', (2, 2), 'blue')
  green = Image.new('RGB', (2, 2), 'green')
  rows = [
      {'image': red},
      {'image': red.copy()},
      {'image': blue},
      {'image': blue.copy()},
      {'image': green},
  ]

  train, heldout = data_lib.chartqapro_partition_indices(
      rows, train_fraction=0.6, seed=42
  )
  repeated = data_lib.chartqapro_partition_indices(
      rows, train_fraction=0.6, seed=42
  )

  assert (train, heldout) == repeated
  assert set(train).isdisjoint(heldout)
  assert sorted(train + heldout) == list(range(len(rows)))
  assert ({0, 1} <= set(train)) or ({0, 1} <= set(heldout))
  assert ({2, 3} <= set(train)) or ({2, 3} <= set(heldout))


def test_chartqapro_prepare_and_official_reward() -> None:
  row = {
      'image': Image.new('RGB', (8, 8), 'white'),
      'Question': ['What is shown?', 'What is the value?'],
      'Answer': ['A chart', '100'],
      'Question Type': 'Conversational',
      'Year': ['NO', 'NO'],
  }
  prepared = data_lib.PrepareChartQAPro(4).map(row)

  assert prepared['image'].size == (4, 4)
  assert 'What is shown?' in prepared['question']
  assert 'What is the value?' in prepared['question']
  rewards = data_lib.score_completions(
      [prepared['question']] * 2,
      [r'Reasoning. \boxed{100}', '100'],
      [prepared['label']] * 2,
      reward_alpha=0.2,
      dataset_task='chartqapro',
      reward_documents=[prepared['reward_document']] * 2,
  )
  np.testing.assert_array_equal(rewards[0], [1.0, 1.0])
  np.testing.assert_array_equal(rewards[2], [1.0, 0.0])
  np.testing.assert_allclose(rewards[-1], [1.0, 0.8])


def test_reward_alpha_is_literal_answer_format_mixture() -> None:
  (
      raw_answer,
      weighted_answer,
      raw_format,
      weighted_format,
      total,
  ) = data_lib.score_completions(
      ['q'] * 4,
      [
          '<think>reason</think><answer>5</answer>',
          '<think>reason</think><answer>wrong</answer>',
          '5',
          'wrong',
      ],
      [['5']] * 4,
      reward_alpha=0.2,
  )
  np.testing.assert_array_equal(raw_answer, [1.0, 0.0, 1.0, 0.0])
  np.testing.assert_allclose(weighted_answer, [0.8, 0.0, 0.8, 0.0])
  np.testing.assert_array_equal(raw_format, [1.0, 1.0, 0.0, 0.0])
  np.testing.assert_allclose(weighted_format, [0.2, 0.2, 0.0, 0.0])
  np.testing.assert_allclose(total, [1.0, 0.2, 0.8, 0.0])


def test_dapo_overlong_reward_uses_generated_token_counts() -> None:
  rewards = data_lib.dapo_overlong_rewards(
      [70, 80, 90, 100],
      buffer_length=20,
      buffer_penalty=1.0,
      max_response_length=100,
  )
  np.testing.assert_allclose(rewards, [0.0, 0.0, -0.5, -1.0])


def test_disabled_dapo_overlong_reward_is_exactly_zero() -> None:
  rewards = data_lib.dapo_overlong_rewards(
      [0, 128],
      buffer_length=0,
      buffer_penalty=1.0,
      max_response_length=128,
  )
  np.testing.assert_array_equal(rewards, np.zeros(2, dtype=np.float32))


def test_dapo_overlong_reward_allows_vero_rollout_above_reward_max() -> None:
  rewards = data_lib.dapo_overlong_rewards(
      [14_336, 15_360, 16_384, 18_432],
      buffer_length=2_048,
      buffer_penalty=1.0,
      max_response_length=16_384,
  )
  np.testing.assert_allclose(rewards, [0.0, -0.5, -1.0, -2.0])


def test_compute_advantages_matches_tunix() -> None:
  rewards = np.array([0.0, 0.5, 1.0, 1.5, 3.0, 3.0, 5.0, 7.0])
  np.testing.assert_allclose(
      training.compute_advantages(rewards, 4),
      grpo_learner.compute_advantages(rewards, 4),
      rtol=1e-12,
      atol=1e-12,
  )


def test_compute_advantages_accepts_vero_epsilon() -> None:
  rewards = np.asarray([0.0, 0.0, 0.0, 1e-5])
  default = training.compute_advantages(rewards, 4)
  vero = training.compute_advantages(rewards, 4, epsilon=1e-6)
  assert np.max(np.abs(vero)) > np.max(np.abs(default))
  with pytest.raises(ValueError, match='epsilon'):
    training.compute_advantages(rewards, 4, epsilon=0)


@pytest.mark.parametrize(
    ('shape', 'batch_axis', 'expected_spec'),
    [
        ((2, 4), 0, jax.sharding.PartitionSpec('fsdp', None)),
        ((3, 2, 4), 1, jax.sharding.PartitionSpec(None, 'fsdp', None)),
        ((2,), 0, jax.sharding.PartitionSpec('fsdp')),
    ],
)
def test_make_process_global_array_preserves_values_and_batch_axis_sharding(
    shape, batch_axis, expected_spec
) -> None:
  devices = np.asarray(jax.devices()[:1], dtype=object).reshape(1, 1)
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  local = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)

  global_array = runtime_lib.make_process_global_array(
      mesh, local, batch_axis=batch_axis, dtype=np.int32
  )

  np.testing.assert_array_equal(np.asarray(global_array), local)
  assert global_array.sharding.spec == expected_spec


def test_make_process_global_array_rejects_values_without_a_batch_axis(
) -> None:
  devices = np.asarray(jax.devices()[:1], dtype=object).reshape(1, 1)
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))

  with pytest.raises(ValueError, match='rank at least 1'):
    runtime_lib.make_process_global_array(mesh, np.asarray(1), batch_axis=0)


def test_make_local_tensor_parallel_mesh_uses_every_local_device() -> None:
  mesh = runtime_lib.make_local_tensor_parallel_mesh()

  assert mesh.axis_names == ('fsdp', 'tp')
  assert mesh.shape == {
      'fsdp': 1,
      'tp': jax.local_device_count(),
  }
  assert set(mesh.devices.flat) == set(jax.local_devices())


@pytest.mark.parametrize(
    'mode',
    ['token-mean', 'sequence-mean-token-mean'],
)
def test_objective_matches_tunix_core_math(mode: str) -> None:
  current = jnp.array([
      [-1.0, -1.2, -1.4, -1.6],
      [-0.7, -0.9, -1.1, -1.3],
  ])
  old = jnp.array([
      [-1.4, -1.1, -1.7, -1.6],
      [-0.5, -1.2, -1.0, -1.5],
  ])
  reference = jnp.array([
      [-1.2, -1.0, -1.5, -1.8],
      [-0.8, -1.0, -1.3, -1.1],
  ])
  mask = jnp.array([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=jnp.float32)
  advantages = jnp.array([0.75, -0.4])
  config = training.CoreGRPOConfig(
      num_generations=2,
      beta=0.04,
      epsilon=0.2,
      epsilon_high=0.28,
      loss_agg_mode=mode,
  )

  ratio = jnp.exp(current - old)
  clipped_ratio = jnp.clip(ratio, 0.8, 1.28)
  pg_1 = -ratio * advantages[:, None]
  pg_2 = -clipped_ratio * advantages[:, None]
  kl = tunix_common.compute_kl_divergence(current, reference)
  per_token_loss = jnp.maximum(pg_1, pg_2) + 0.04 * kl
  expected_loss = tunix_common.aggregate_loss(per_token_loss, mask, mode)
  expected_clipfrac = ((pg_2 > pg_1) * mask).sum() / mask.sum()
  expected_kl = (kl * mask).sum() / mask.sum()

  loss, aux = training.grpo_objective(
      current,
      mask,
      advantages,
      old_per_token_logps=old,
      ref_per_token_logps=reference,
      config=config,
  )

  np.testing.assert_allclose(loss, expected_loss, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(
      aux['pg_clipfrac'], expected_clipfrac, rtol=1e-6, atol=1e-6
  )
  np.testing.assert_allclose(aux['kl'], expected_kl, rtol=1e-6, atol=1e-6)


def test_single_iteration_stop_gradient_has_value_one_ratio_and_gradient() -> None:
  current = jnp.array([[-1.0, -1.5], [-0.5, -0.8]])
  mask = jnp.ones_like(current)
  advantages = jnp.array([1.0, -0.5])
  config = training.CoreGRPOConfig(
      num_generations=2,
      beta=0.0,
      epsilon=0.2,
  )

  def loss_fn(logps):
    return training.grpo_objective(
        logps,
        mask,
        advantages,
        old_per_token_logps=None,
        ref_per_token_logps=None,
        config=config,
    )[0]

  loss, gradient = jax.value_and_grad(loss_fn)(current)
  np.testing.assert_allclose(loss, -advantages.mean(), rtol=1e-6, atol=1e-6)
  assert np.all(np.isfinite(np.asarray(gradient)))
  assert np.any(np.asarray(gradient) != 0)


def test_vero_dual_clip_caps_negative_advantage_loss() -> None:
  current = jnp.asarray([[np.log(20.0)]], dtype=jnp.float32)
  old = jnp.zeros_like(current)
  mask = jnp.ones_like(current)
  advantages = jnp.asarray([-1.0], dtype=jnp.float32)
  loss, aux = training.grpo_objective(
      current,
      mask,
      advantages,
      old_per_token_logps=old,
      ref_per_token_logps=None,
      config=training.CoreGRPOConfig(
          num_generations=2,
          beta=0,
          epsilon=0.0003,
          epsilon_high=0.0004,
          clip_ratio_c=10.0,
      ),
  )
  np.testing.assert_allclose(loss, 10.0, rtol=1e-6)
  np.testing.assert_allclose(aux['pg_dual_clipfrac'], 1.0)


def test_vero_log_ratio_clamp_is_finite_at_extreme_deltas() -> None:
  current = jnp.asarray([[1e6], [-1e6]], dtype=jnp.float32)
  old = jnp.zeros_like(current)
  loss, aux = training.grpo_objective(
      current,
      jnp.ones_like(current),
      jnp.asarray([1.0, -1.0]),
      old_per_token_logps=old,
      ref_per_token_logps=None,
      config=training.CoreGRPOConfig(
          num_generations=2,
          beta=0,
          epsilon=0.0003,
          epsilon_high=0.0004,
          clip_ratio_c=10.0,
      ),
  )
  assert np.isfinite(np.asarray(loss))
  assert np.isfinite(np.asarray(aux['ratio_mean']))


def test_selected_token_logps_matches_log_softmax_value_and_gradient() -> None:
  logits = jnp.asarray(
      np.random.default_rng(7).normal(size=(2, 3, 11)),
      dtype=jnp.float32,
  )
  targets = jnp.asarray([[0, 5, 10], [7, 2, 9]], dtype=jnp.int32)
  weights = jnp.asarray(
      [[0.25, -0.5, 1.0], [0.75, -1.25, 0.125]], dtype=jnp.float32
  )

  def compact_loss(value):
    return jnp.sum(training.selected_token_logps(value, targets) * weights)

  def reference_loss(value):
    logps = jax.nn.log_softmax(value, axis=-1)
    selected = jnp.take_along_axis(
        logps, targets[..., None], axis=-1
    )[..., 0]
    return jnp.sum(selected * weights)

  compact_value, compact_grad = jax.value_and_grad(compact_loss)(logits)
  reference_value, reference_grad = jax.value_and_grad(reference_loss)(logits)
  np.testing.assert_allclose(
      compact_value, reference_value, rtol=1e-6, atol=1e-6
  )
  np.testing.assert_allclose(
      compact_grad, reference_grad, rtol=1e-6, atol=1e-6
  )


def test_kl_is_applied_without_nondefault_clipping() -> None:
  current = jnp.array([[-1.0, -1.2]])
  reference = jnp.array([[-1.5, -0.9]])
  config = training.CoreGRPOConfig(num_generations=2, beta=0.3)
  loss, aux = training.grpo_objective(
      current,
      jnp.ones_like(current),
      jnp.array([0.0]),
      old_per_token_logps=None,
      ref_per_token_logps=reference,
      config=config,
  )
  expected_kl = tunix_common.compute_kl_divergence(current, reference).mean()
  np.testing.assert_allclose(loss, 0.3 * expected_kl, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(aux['kl'], expected_kl, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ('mode', 'expected'),
    [
        ('token-mean', [0.6, 0.4]),
        ('sequence-mean-token-mean', [0.5, 0.5]),
    ],
)
def test_completion_microbatch_loss_scales(mode, expected) -> None:
  masks = [
      np.array([[1, 1, 1], [1, 1, 1]], dtype=bool),
      np.array([[1, 1, 0], [1, 1, 0]], dtype=bool),
  ]
  np.testing.assert_allclose(
      training.completion_microbatch_loss_scales(masks, mode), expected
  )


def test_tunix_batching_counts_prompts_and_preserves_generation_groups() -> None:
  plan = config_lib.resolve_batching(
      local_num_prompts=2,
      num_generations=8,
      process_count=8,
      train_micro_batch_global=8,
      completion_micro_batch_size=1,
      num_iterations=3,
  )
  assert plan.global_prompt_batch == 16
  assert plan.train_micro_batch_local == 1
  assert plan.logical_splits == 2
  assert plan.local_completions_per_logical_batch == 8
  assert plan.optimizer_updates_per_rollout == 6


def test_smaller_completion_microbatch_keeps_two_updates_per_rollout() -> None:
  plan = config_lib.resolve_batching(
      local_num_prompts=16,
      num_generations=8,
      process_count=16,
      train_micro_batch_global=128,
      completion_micro_batch_size=4,
      num_iterations=1,
  )
  assert plan.global_prompt_batch == 256
  assert plan.train_micro_batch_local == 8
  assert plan.local_completions_per_logical_batch == 64
  assert plan.completion_micro_batch_size == 4
  assert plan.logical_splits == 2
  assert plan.optimizer_updates_per_rollout == 2


def test_align_completion_logps_uses_shifted_model_coordinates() -> None:
  mask = np.array([
      [0, 0, 0, 1, 1, 0],
      [0, 0, 0, 1, 0, 0],
  ], dtype=bool)
  aligned = data_lib.align_completion_logps(
      [np.array([-0.1, -0.2]), np.array([-0.3])], mask
  )
  np.testing.assert_array_equal(
      aligned,
      np.array([
          [0.0, 0.0, -0.1, -0.2, 0.0],
          [0.0, 0.0, -0.3, 0.0, 0.0],
      ], dtype=np.float32),
  )


def test_behavior_logps_are_validated_aligned_and_frozen() -> None:
  mask = np.array([
      [0, 0, 1, 1, 0],
      [0, 0, 1, 0, 0],
  ], dtype=bool)
  aligned = data_lib.validate_and_align_behavior_logps(
      [np.array([7, 8]), np.array([9])],
      [np.array([-0.2, -0.3]), np.array([-0.4])],
      mask,
  )
  np.testing.assert_array_equal(
      aligned,
      np.array([
          [0.0, -0.2, -0.3, 0.0],
          [0.0, -0.4, 0.0, 0.0],
      ], dtype=np.float32),
  )
  assert not aligned.flags.writeable


@pytest.mark.parametrize(
    ('tokens', 'logps', 'message'),
    [
        ([np.array([1])], None, 'did not return'),
        (
            [np.array([1, 2])],
            [np.array([-0.1])],
            '2 sampled tokens but 1 log-probabilities',
        ),
        (
            [np.array([1])],
            [np.array([np.nan])],
            'non-finite',
        ),
    ],
)
def test_behavior_logps_fail_closed(tokens, logps, message) -> None:
  with pytest.raises(RuntimeError, match=message):
    data_lib.validate_and_align_behavior_logps(
        tokens, logps, np.array([[0, 1]], dtype=bool)
    )


def test_global_token_mean_scales_use_every_process(monkeypatch) -> None:
  monkeypatch.setattr(runtime_lib.jax, 'process_count', lambda: 2)
  monkeypatch.setattr(
      runtime_lib.multihost_utils,
      'process_allgather',
      lambda value, tiled: np.asarray([[3.0, 1.0], [1.0, 7.0]]),
  )
  scales = runtime_lib.global_completion_microbatch_loss_scales(
      [
          np.ones((1, 3), dtype=bool),
          np.ones((1, 1), dtype=bool),
      ],
      'token-mean',
  )
  np.testing.assert_allclose(scales, [1 / 3, 2 / 3])


def test_global_token_scales_match_unsplit_objective_with_unequal_hosts(
    monkeypatch,
) -> None:
  monkeypatch.setattr(runtime_lib.jax, 'process_count', lambda: 2)
  monkeypatch.setattr(
      runtime_lib.multihost_utils,
      'process_allgather',
      lambda value, tiled: np.asarray([[3.0, 1.0], [1.0, 7.0]]),
  )
  masks = [
      jnp.asarray([
          [1, 1, 1, 0, 0, 0, 0],
          [1, 0, 0, 0, 0, 0, 0],
      ], dtype=jnp.float32),
      jnp.asarray([
          [1, 0, 0, 0, 0, 0, 0],
          [1, 1, 1, 1, 1, 1, 1],
      ], dtype=jnp.float32),
  ]
  current = [
      jnp.asarray([[-1.0] * 7, [-0.8] * 7]),
      jnp.asarray([[-1.3] * 7, [-0.6] * 7]),
  ]
  old = [
      current[0] + jnp.asarray([[0.2] * 7, [-0.1] * 7]),
      current[1] + jnp.asarray([[0.3] * 7, [-0.2] * 7]),
  ]
  advantages = [
      jnp.asarray([1.0, -0.5]),
      jnp.asarray([0.25, -1.25]),
  ]
  config = training.CoreGRPOConfig(
      num_generations=2, beta=0.0, loss_agg_mode='token-mean'
  )
  micro_losses = [
      training.grpo_objective(
          current[index],
          masks[index],
          advantages[index],
          old_per_token_logps=old[index],
          ref_per_token_logps=None,
          config=config,
      )[0]
      for index in range(2)
  ]
  scales = runtime_lib.global_completion_microbatch_loss_scales(
      [np.asarray(masks[0][0:1]), np.asarray(masks[1][0:1])],
      'token-mean',
  )
  split_loss = sum(
      scale * loss for scale, loss in zip(scales, micro_losses)
  )
  full_loss = training.grpo_objective(
      jnp.concatenate(current),
      jnp.concatenate(masks),
      jnp.concatenate(advantages),
      old_per_token_logps=jnp.concatenate(old),
      ref_per_token_logps=None,
      config=config,
  )[0]
  np.testing.assert_allclose(split_loss, full_loss, rtol=1e-6, atol=1e-6)


def test_vanilla_actor_topology_is_process_fsdp_and_local_tp() -> None:
  runtime_lib.validate_vanilla_actor_topology(
      (8, 4), process_count=8, local_device_count=4, device_count=32
  )
  with pytest.raises(RuntimeError, match='expected \\(8, 4\\)'):
    runtime_lib.validate_vanilla_actor_topology(
        (4, 8), process_count=8, local_device_count=4, device_count=32
    )
  with pytest.raises(RuntimeError, match='inconsistent'):
    runtime_lib.validate_vanilla_actor_topology(
        (8, 4), process_count=8, local_device_count=4, device_count=31
    )


def test_multihost_requires_preflight_sha256() -> None:
  runtime_lib.validate_multihost_preflight_identity(None, process_count=1)
  runtime_lib.validate_multihost_preflight_identity(
      'a' * 64, process_count=8
  )
  for invalid in (None, 'unknown', 'a' * 12, 'g' * 64):
    with pytest.raises(RuntimeError, match='launcher preflight'):
      runtime_lib.validate_multihost_preflight_identity(
          invalid, process_count=8
      )


def test_single_process_finite_gate_rejects_before_update(monkeypatch) -> None:
  monkeypatch.setattr(runtime_lib.jax, 'process_count', lambda: 1)
  monkeypatch.setattr(runtime_lib.jax, 'process_index', lambda: 0)
  runtime_lib.require_finite_update(
      types.SimpleNamespace(run_id='test'),
      rollout_step=1,
      optimizer_step=1,
      values={'loss': 0.5, 'ratio_max': 1.1, 'grad_norm': 2.0},
  )
  with pytest.raises(FloatingPointError, match='finite gate failed'):
    runtime_lib.require_finite_update(
        types.SimpleNamespace(run_id='test'),
        rollout_step=1,
        optimizer_step=1,
        values={'loss': np.nan, 'ratio_max': 1.1, 'grad_norm': 2.0},
    )


def test_multihost_finite_gate_propagates_peer_failure(monkeypatch) -> None:
  class FakeClient:
    values = {}

    def key_value_set(self, key, value):
      self.values[key] = value

    def wait_at_barrier(self, key, timeout):
      del key, timeout

    def blocking_key_value_get(self, key, timeout):
      del timeout
      if key.endswith('_1'):
        return json.dumps({
            'process_index': 1,
            'values': {'loss': float('nan')},
            'finite': False,
        })
      return self.values[key]

  monkeypatch.setattr(runtime_lib.jax, 'process_count', lambda: 2)
  monkeypatch.setattr(runtime_lib.jax, 'process_index', lambda: 0)
  monkeypatch.setattr(
      runtime_lib.jax_distributed.global_state, 'client', FakeClient()
  )
  with pytest.raises(FloatingPointError, match='"process_index": 1'):
    runtime_lib.require_finite_update(
        types.SimpleNamespace(run_id='test'),
        rollout_step=2,
        optimizer_step=3,
        values={'loss': 0.5, 'ratio_max': 1.1, 'grad_norm': 2.0},
    )


@pytest.mark.parametrize(
    'mode', ['token-mean', 'sequence-mean-token-mean']
)
def test_completion_microbatch_gradients_match_unsplit(mode: str) -> None:
  current = jnp.array([
      [-1.0, -1.1, -1.2],
      [-0.7, -0.8, -0.9],
      [-1.4, -1.3, -1.2],
      [-0.4, -0.5, -0.6],
  ])
  old = current + jnp.array([
      [0.3, 0.0, -0.1],
      [-0.2, 0.1, 0.0],
      [0.0, -0.1, 0.2],
      [0.1, 0.2, -0.3],
  ])
  mask = jnp.array([
      [1, 1, 1],
      [1, 0, 0],
      [1, 1, 0],
      [1, 1, 1],
  ], dtype=jnp.float32)
  advantages = jnp.array([1.0, -0.5, 0.25, -1.25])
  config = training.CoreGRPOConfig(
      num_generations=2, beta=0.0, loss_agg_mode=mode
  )

  def objective(logps, old_logps, chunk_mask, chunk_advantages):
    return training.grpo_objective(
        logps,
        chunk_mask,
        chunk_advantages,
        old_per_token_logps=old_logps,
        ref_per_token_logps=None,
        config=config,
    )[0]

  full_gradient = jax.grad(objective)(current, old, mask, advantages)
  masks = [mask[:2], mask[2:]]
  scales = training.completion_microbatch_loss_scales(masks, mode)
  split_gradient = jnp.concatenate([
      jax.grad(objective)(current[:2], old[:2], mask[:2], advantages[:2])
      * scales[0],
      jax.grad(objective)(current[2:], old[2:], mask[2:], advantages[2:])
      * scales[1],
  ])
  np.testing.assert_allclose(
      split_gradient, full_gradient, rtol=1e-6, atol=1e-6
  )


def test_sequence_padding_length_does_not_change_masked_objective() -> None:
  current = jnp.array([[-1.0, -1.2, -1.4], [-0.7, -0.8, 0.0]])
  old = jnp.array([[-1.1, -1.1, -1.5], [-0.6, -0.9, 0.0]])
  ref = jnp.array([[-1.2, -1.3, -1.3], [-0.8, -0.7, 0.0]])
  mask = jnp.array([[1, 1, 1], [1, 1, 0]], dtype=jnp.float32)
  advantages = jnp.array([1.0, -0.5])
  config = training.CoreGRPOConfig(num_generations=2)

  compact_loss, compact_aux = training.grpo_objective(
      current,
      mask,
      advantages,
      old_per_token_logps=old,
      ref_per_token_logps=ref,
      config=config,
  )
  pad_width = ((0, 0), (0, 5))
  padded_loss, padded_aux = training.grpo_objective(
      jnp.pad(current, pad_width),
      jnp.pad(mask, pad_width),
      advantages,
      old_per_token_logps=jnp.pad(old, pad_width),
      ref_per_token_logps=jnp.pad(ref, pad_width),
      config=config,
  )
  np.testing.assert_allclose(padded_loss, compact_loss, rtol=1e-6, atol=1e-6)
  for key in compact_aux:
    np.testing.assert_allclose(
        padded_aux[key], compact_aux[key], rtol=1e-6, atol=1e-6
    )


@dataclasses.dataclass
class _FakeTokenizer:
  pad_token_id: int = 0
  eos_token_id: int = 2


@dataclasses.dataclass
class _FakeProcessor:
  tokenizer: _FakeTokenizer = dataclasses.field(default_factory=_FakeTokenizer)


def test_exact_trajectory_uses_raw_completion_tokens(monkeypatch) -> None:
  prompt_tokens = np.array([[0, 0, 10, 11], [0, 20, 21, 22]], dtype=np.int32)
  prompt_positions = np.array([
      [[0, 0, 4, 5], [0, 8, 9, 10]],
      [[0, 0, 2, 3], [0, 4, 5, 6]],
      [[0, 0, 1, 2], [0, 1, 2, 3]],
  ], dtype=np.int32)
  captured_images = None
  input_images = [object(), object()]

  def fake_encode_batch(*args, **kwargs):
    nonlocal captured_images
    captured_images = args[2]
    del args, kwargs
    from qwen3vl.utils import EncodedBatch
    return EncodedBatch(
        input_tokens=prompt_tokens,
        input_mask=prompt_tokens != 0,
        completion_mask=np.zeros_like(prompt_tokens, dtype=bool),
        positions=prompt_positions,
        pixel_values=np.array([[1.0]], dtype=np.float32),
        vision_grid='vision-grid',
    )

  monkeypatch.setattr(data_lib, 'encode_batch', fake_encode_batch)
  completions = [np.array([31, 32]), np.array([41, 42, 43])]
  encoded = data_lib.build_exact_trajectory(
      _FakeProcessor(),
      ['prompt-a', 'prompt-b'],
      input_images,
      prompt_tokens,
      completions,
      vcfg=object(),
      max_seq_len=8,
  )

  np.testing.assert_array_equal(encoded.input_tokens[0], [0, 0, 10, 11, 31, 32, 0, 0])
  np.testing.assert_array_equal(encoded.input_tokens[1], [0, 20, 21, 22, 41, 42, 43, 0])
  np.testing.assert_array_equal(encoded.completion_mask[0], [0, 0, 0, 0, 1, 1, 0, 0])
  np.testing.assert_array_equal(encoded.completion_mask[1], [0, 0, 0, 0, 1, 1, 1, 0])
  np.testing.assert_array_equal(encoded.positions[:, 0, 4:6], [[6, 7], [6, 7], [6, 7]])
  np.testing.assert_array_equal(encoded.positions[:, 1, 4:7], [[11, 12, 13]] * 3)
  assert captured_images == [[input_images[0]], [input_images[1]]]


def test_normalize_image_rows_supports_text_and_multi_image_batches() -> None:
  image_a = object()
  image_b = object()

  assert utils_lib.normalize_image_rows(None, 2) == [[], []]
  assert utils_lib.normalize_image_rows([None], 1) == [[]]
  assert utils_lib.normalize_image_rows(
      [[], [image_a, image_b]], 2
  ) == [[], [image_a, image_b]]


def test_encode_batch_rejects_ragged_processor_output() -> None:
  class RaggedProcessor:

    tokenizer = dataclasses.replace(_FakeTokenizer())
    tokenizer.padding_side = 'right'

    def __call__(self, **kwargs):
      del kwargs
      return {
          'input_ids': [[1, 2], [3, 4, 5]],
          'attention_mask': [[1, 1], [1, 1, 1]],
      }

  with pytest.raises(ValueError, match='ragged token rows'):
    utils_lib.encode_batch(
        RaggedProcessor(),
        ['a', 'b'],
        [[], []],
        vcfg=object(),
        max_length=2,
        truncation=False,
    )


def test_exact_trajectory_rejects_prompt_token_drift(monkeypatch) -> None:
  from qwen3vl.utils import EncodedBatch
  reconstructed = np.array([[0, 10, 99]], dtype=np.int32)
  monkeypatch.setattr(
      data_lib,
      'encode_batch',
      lambda *args, **kwargs: EncodedBatch(
          input_tokens=reconstructed,
          input_mask=reconstructed != 0,
          completion_mask=np.zeros_like(reconstructed, dtype=bool),
          positions=np.zeros((3, 1, 3), dtype=np.int32),
          pixel_values=None,
          vision_grid=None,
      ),
  )
  with pytest.raises(RuntimeError, match='differ'):
    data_lib.build_exact_trajectory(
        _FakeProcessor(),
        ['prompt'],
        [object()],
        np.array([[0, 10, 11]], dtype=np.int32),
        [np.array([12])],
        vcfg=object(),
        max_seq_len=4,
    )


def test_manifest_is_fixed_tunix_and_append_only(tmp_path) -> None:
  manifest = tracking.build_run_manifest(
      immutable={'model_id': 'Qwen3-VL-8B-Instruct'},
      mutable={'max_steps': 10},
  )
  assert manifest['grpo_semantics'] == 'tunix-v1'
  assert manifest['manifest_version'] == 2
  path = tracking.ensure_run_manifest(tmp_path, manifest)
  assert json.loads(
      (tmp_path / tracking.RUN_MANIFEST_FILENAME).read_text()
  ) == manifest
  assert path == str(tmp_path / tracking.RUN_MANIFEST_FILENAME)
  assert tracking.ensure_run_manifest(tmp_path, manifest) == path

  changed = tracking.build_run_manifest(
      immutable={'model_id': 'different-model'},
      mutable={'max_steps': 10},
  )
  with pytest.raises(RuntimeError, match='immutable training'):
    tracking.ensure_run_manifest(tmp_path, changed)

  extended = tracking.build_run_manifest(
      immutable={'model_id': 'Qwen3-VL-8B-Instruct'},
      mutable={'max_steps': 20},
  )
  assert tracking.ensure_run_manifest(tmp_path, extended) == path
  with pytest.raises(RuntimeError, match='immutable training'):
    tracking.validate_resume_manifest(tmp_path, changed)

  old_checkpoint = tmp_path / 'old-checkpoint'
  old_checkpoint.mkdir()
  with pytest.raises(RuntimeError, match='no grpo_run_config.json'):
    tracking.validate_resume_manifest(old_checkpoint)

  legacy_checkpoint = tmp_path / 'legacy-checkpoint'
  legacy_checkpoint.mkdir()
  (legacy_checkpoint / tracking.RUN_MANIFEST_FILENAME).write_text(
      json.dumps({'manifest_version': 1, 'grpo_semantics': 'legacy-v0'})
  )
  with pytest.raises(RuntimeError, match='tunix-v1'):
    tracking.validate_resume_manifest(legacy_checkpoint)

  with pytest.raises(ValueError, match='Only .*tunix-v1'):
    tracking.build_run_manifest(grpo_semantics='legacy-v0')


def test_legacy_manifest_requires_explicit_compatible_migration(tmp_path) -> None:
  legacy = tmp_path / 'legacy'
  legacy.mkdir()
  (legacy / tracking.RUN_MANIFEST_FILENAME).write_text(json.dumps({
      'manifest_version': 1,
      'grpo_semantics': 'tunix-v1',
      'model_id': 'model-a',
      'num_generations': 8,
      'max_steps': 100,
  }))
  expected = tracking.build_run_manifest(
      immutable={'model_id': 'model-a', 'num_generations': 8},
      mutable={'max_steps': 200},
  )
  with pytest.raises(RuntimeError, match='manifest_version=2'):
    tracking.validate_resume_manifest(legacy, expected)
  assert tracking.validate_resume_manifest(
      legacy, expected, allow_legacy=True
  )['manifest_version'] == 1
  incompatible = tracking.build_run_manifest(
      immutable={'model_id': 'model-b', 'num_generations': 8},
  )
  with pytest.raises(RuntimeError, match='known immutable'):
    tracking.validate_resume_manifest(
        legacy, incompatible, allow_legacy=True
    )


def test_tunix_manifest_rejects_nonempty_pre_manifest_directory(tmp_path) -> None:
  (tmp_path / '150').mkdir()
  manifest = tracking.build_run_manifest(
      immutable={'model_id': 'Qwen3-VL-8B-Instruct'},
  )
  with pytest.raises(RuntimeError, match='non-empty pre-manifest'):
    tracking.ensure_run_manifest(tmp_path, manifest)


def test_full_state_checkpoint_rejects_model_only_payload() -> None:
  with pytest.raises(RuntimeError, match='optimizer.*rollout_step'):
    tracking.validate_full_state_items({'model': object()})
  tracking.validate_full_state_items({
      'model': object(),
      'optimizer': object(),
      'total_updates': 12,
      'rollout_step': 3,
  })


def test_restored_checkpoint_counters_are_consistent() -> None:
  tracking.validate_restored_counters(
      requested_step=12,
      total_updates=12,
      rollout_step=3,
      optimizer_step=12,
      optimizer_updates_per_rollout=4,
  )
  with pytest.raises(RuntimeError, match='total_updates=11'):
    tracking.validate_restored_counters(
        requested_step=12,
        total_updates=11,
        rollout_step=3,
        optimizer_step=11,
        optimizer_updates_per_rollout=4,
    )
  with pytest.raises(RuntimeError, match='optimizer_step=11'):
    tracking.validate_restored_counters(
        requested_step=12,
        total_updates=12,
        rollout_step=3,
        optimizer_step=11,
        optimizer_updates_per_rollout=4,
    )
  for rollout_step in (2, 4):
    with pytest.raises(RuntimeError, match='expected 3=ceil'):
      tracking.validate_restored_counters(
          requested_step=12,
          total_updates=12,
          rollout_step=rollout_step,
          optimizer_step=12,
          optimizer_updates_per_rollout=4,
      )


def test_restored_rollout_counter_uses_ceiling_for_partial_rollout() -> None:
  tracking.validate_restored_counters(
      requested_step=10,
      total_updates=10,
      rollout_step=3,
      optimizer_step=10,
      optimizer_updates_per_rollout=4,
  )
  with pytest.raises(RuntimeError, match='expected 3=ceil'):
    tracking.validate_restored_counters(
        requested_step=10,
        total_updates=10,
        rollout_step=2,
        optimizer_step=10,
        optimizer_updates_per_rollout=4,
    )
  with pytest.raises(ValueError, match='must be at least 1'):
    tracking.validate_restored_counters(
        requested_step=10,
        total_updates=10,
        rollout_step=3,
        optimizer_step=10,
        optimizer_updates_per_rollout=0,
    )


def test_restore_rejects_bad_optimizer_counter_before_mutation(
    monkeypatch,
) -> None:
  class FakeManager:

    def restore(self, step, *, args):
      del step, args
      return {
          'model': {'weight': np.asarray(1)},
          'optimizer': {'step': np.asarray(11)},
          'total_updates': np.asarray(12),
          'rollout_step': np.asarray(3),
      }

    def close(self):
      pass

  updates = []
  monkeypatch.setattr(
      tracking.ocp, 'CheckpointManager', lambda directory: FakeManager()
  )
  monkeypatch.setattr(
      tracking.ocp.checkpoint_utils,
      'construct_restore_args',
      lambda target: {},
  )
  monkeypatch.setattr(tracking.nnx, 'state', lambda *args: {})
  monkeypatch.setattr(
      tracking.nnx, 'update', lambda *args: updates.append(args)
  )

  with pytest.raises(RuntimeError, match='optimizer_step=11'):
    tracking.restore_full_state(
        '/checkpoint',
        12,
        object(),
        object(),
        optimizer_updates_per_rollout=4,
    )
  assert updates == []
