"""Focused tests for the deep log-probability parity report helpers."""

import numpy as np
import jax
import jax.numpy as jnp
from jax import sharding as shd

from qwen3vl import vision
from qwen3vl.grpo import text_logprob_diagnostic as diagnostic


def test_comparison_rows_decomposes_target_and_full_vocab_difference() -> None:
  first = np.asarray([[1.0, 2.0, 4.0]], dtype=np.float32)
  second = np.asarray([[1.0, 2.5, 4.0]], dtype=np.float32)

  rows = diagnostic._comparison_rows(
      'case', 'test', np.asarray([1], dtype=np.int32), first, second,
      first_label='first', second_label='second',
  )

  assert len(rows) == 1
  assert rows[0]['target_token_id_from_rollout'] == 1
  assert rows[0]['first_target_logit'] == 2.0
  assert rows[0]['second_target_logit'] == 2.5
  assert rows[0]['max_abs_full_vocab_logit_difference'] == 0.5
  assert rows[0]['max_difference_token_id'] == 1
  assert rows[0]['first_top1_token_id'] == 2
  assert rows[0]['second_top1_token_id'] == 2


def test_summarize_rows_reports_exact_logits_separately_from_logprobs() -> None:
  logits = np.asarray([[0.0, 1.0]], dtype=np.float32)
  rows = diagnostic._comparison_rows(
      'case', 'test', np.asarray([1], dtype=np.int32), logits, logits.copy(),
      first_label='first', second_label='second',
  )

  summary = diagnostic._summarize_rows(rows)

  assert summary['exact_logits']
  assert summary['max_abs_logit_difference'] == 0.0
  assert summary['max_abs_logprob_difference'] == 0.0


def test_array_difference_reports_hashes_and_maximum() -> None:
  first = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
  second = first.copy()
  second[1, 0] += 0.25

  result = diagnostic._array_difference(first, second)

  assert not result['exact']
  assert result['shape'] == [2, 2]
  assert result['max_abs_difference'] == 0.25
  assert result['first_sha256'] != result['second_sha256']


def test_logit_batch_report_compares_each_row_to_selected_single() -> None:
  single_0 = np.asarray([[[0.0, 2.0]]], dtype=np.float32)
  single_1 = np.asarray([[[3.0, 0.0]]], dtype=np.float32)
  batch = np.concatenate([single_0, single_1], axis=0)

  report = diagnostic._logit_batch_report(
      batch,
      [single_0, single_1],
      [0, 1],
      np.asarray([1], dtype=np.int32),
      name='batch',
  )

  assert report['0']['exact_logits']
  assert report['1']['exact_logits']
  assert report['0']['max_abs_logprob_difference'] == 0.0


def test_shorten_two_token_case_keeps_required_teacher_forcing_prefix() -> None:
  case = {
      'prompt_tokens': np.zeros((1, 4), dtype=np.int32),
      'tokens': np.arange(8, dtype=np.int32)[None, :],
      'positions': np.broadcast_to(
          np.arange(8, dtype=np.int32)[None, None, :], (3, 1, 8)
      ),
      'mask': np.ones((1, 8), dtype=bool),
      'prediction_indices': np.asarray([3, 4], dtype=np.int32),
      'completion_ids': np.asarray([91, 92], dtype=np.int32),
  }

  shortened = diagnostic._shorten_two_token_case(case)

  assert shortened['tokens'].shape == (1, 5)
  assert shortened['positions'].shape == (3, 1, 5)
  assert shortened['mask'].shape == (1, 5)
  np.testing.assert_array_equal(
      shortened['prediction_indices'], np.asarray([3, 4])
  )


def test_explicit_inputs_globalize_batch_fields_and_preserve_local_row_order(
) -> None:
  devices = np.asarray(jax.devices()[:1], dtype=object).reshape(1, 1)
  mesh = shd.Mesh(devices, ('fsdp', 'tp'))
  vision_grid = vision.VisionGridData(
      cos=jnp.ones((8, 2), dtype=jnp.float32),
      sin=jnp.zeros((8, 2), dtype=jnp.float32),
      cu_seqlens=jnp.asarray([0, 4, 8], dtype=jnp.int32),
      pos_embed_idx=jnp.zeros((4, 0), dtype=jnp.int32),
      pos_embed_weights=jnp.zeros((4, 0), dtype=jnp.float32),
      pos_embed_gather=jnp.zeros((8,), dtype=jnp.int32),
      row_token_counts=jnp.asarray([1, 1], dtype=jnp.int32),
  )
  case = {
      'tokens': np.asarray([[11, 12], [21, 22]], dtype=np.int32),
      'positions': np.arange(12, dtype=np.int32).reshape(3, 2, 2),
      'pixel_values': np.arange(32, dtype=np.float32).reshape(8, 4),
      'vision_grid': vision_grid,
      'mask': np.asarray([[True, True], [True, False]]),
      'prediction_indices': np.asarray([0], dtype=np.int32),
  }

  inputs, row_ids = diagnostic._build_teacher_inputs(
      case, actor_mesh=mesh, globalize_batch_major=True
  )

  np.testing.assert_array_equal(np.asarray(inputs['input_tokens']), case['tokens'])
  np.testing.assert_array_equal(np.asarray(inputs['positions']), case['positions'])
  np.testing.assert_array_equal(np.asarray(inputs['padding_mask']), case['mask'])
  np.testing.assert_array_equal(np.asarray(row_ids), np.asarray([0, 1]))
  assert inputs['input_tokens'].sharding.spec == shd.PartitionSpec('fsdp', None)
  assert inputs['positions'].sharding.spec == shd.PartitionSpec(
      None, 'fsdp', None
  )
  assert inputs['padding_mask'].sharding.spec == shd.PartitionSpec(
      'fsdp', None
  )
  np.testing.assert_array_equal(
      np.asarray(inputs['pixel_values']),
      case['pixel_values'].reshape(2, 4, 4).astype(jnp.bfloat16),
  )
  assert inputs['pixel_values'].sharding.spec == shd.PartitionSpec(
      'fsdp', None, None
  )
  assert inputs['vision_grid'].cos.sharding.spec == shd.PartitionSpec(
      'fsdp', None, None
  )
  np.testing.assert_array_equal(
      np.asarray(inputs['vision_grid'].row_token_counts), [1, 1]
  )


def test_direct_teacher_inputs_have_safe_local_defaults() -> None:
  case = {
      'tokens': np.asarray([[11, 12]], dtype=np.int32),
      'positions': np.arange(6, dtype=np.int32).reshape(3, 1, 2),
      'pixel_values': np.arange(8, dtype=np.float32).reshape(2, 4),
      'vision_grid': object(),
      'mask': np.asarray([[True, True]]),
      'prediction_indices': np.asarray([0], dtype=np.int32),
  }

  inputs, row_ids = diagnostic._build_teacher_inputs(case)

  np.testing.assert_array_equal(inputs['input_tokens'], case['tokens'])
  np.testing.assert_array_equal(inputs['positions'], case['positions'])
  np.testing.assert_array_equal(inputs['padding_mask'], case['mask'])
  np.testing.assert_array_equal(row_ids, [jax.process_index()])
  assert inputs['vision_grid'] is case['vision_grid']


def test_dense_deepstack_addition_preserves_row_ownership() -> None:
  hidden = jnp.zeros((2, 4, 2), dtype=jnp.float32)
  visual_mask = jnp.asarray([
      [False, True, True, False],
      [True, False, True, False],
  ])
  features = jnp.asarray([
      [[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]],
      [[5.0, 6.0], [7.0, 8.0], [88.0, 88.0]],
  ])

  result = diagnostic._add_owned_deepstack(
      hidden, visual_mask, features
  )

  np.testing.assert_array_equal(result[0, 1], [1.0, 2.0])
  np.testing.assert_array_equal(result[0, 2], [3.0, 4.0])
  np.testing.assert_array_equal(result[1, 0], [5.0, 6.0])
  np.testing.assert_array_equal(result[1, 2], [7.0, 8.0])
  np.testing.assert_array_equal(result[:, 3], 0.0)


def test_batch_comparison_reports_rowwise_logprob_acceptance_signal() -> None:
  first = np.asarray([
      [[0.0, 2.0, 1.0]],
      [[2.0, 0.0, 1.0]],
  ], dtype=np.float32)
  second = first.copy()

  comparison = diagnostic._batch_comparison(
      first,
      second,
      np.asarray([1], dtype=np.int32),
      name='ownership',
      first_label='actor',
      second_label='reference',
  )

  assert comparison['compatible']
  assert comparison['exact_logits']
  assert comparison['max_abs_logprob_difference'] == 0.0
  assert set(comparison['rows']) == {'0', '1'}


def test_numpy_token_metrics_selects_forced_token_logprob() -> None:
  logits = np.asarray([[
      [0.0, 1.0, 2.0],
      [3.0, 1.0, 0.0],
  ]], dtype=np.float32)
  targets = np.asarray([2, 0], dtype=np.int32)

  logprobs, target_logits, top1 = diagnostic._numpy_token_metrics(
      logits, targets
  )

  expected = logits[0, [0, 1], targets] - np.logaddexp.reduce(
      logits[0], axis=-1
  )
  np.testing.assert_allclose(logprobs[0], expected)
  np.testing.assert_array_equal(target_logits[0], [2.0, 3.0])
  np.testing.assert_array_equal(top1[0], targets)


def test_metric_comparison_reports_first_and_max_difference() -> None:
  first = (
      np.asarray([[0.0, -0.2], [0.0, -0.4]], dtype=np.float32),
      np.asarray([[2.0, 3.0], [2.0, 3.0]], dtype=np.float32),
      np.asarray([[7, 8], [7, 8]], dtype=np.int32),
  )
  second = (
      np.asarray([[0.0, -0.1], [0.0, -0.1]], dtype=np.float32),
      np.asarray([[2.0, 3.0], [2.0, 3.0]], dtype=np.float32),
      np.asarray([[7, 8], [7, 9]], dtype=np.int32),
  )

  result = diagnostic._metric_comparison(first, second)

  assert not result['exact_logprobs']
  assert np.isclose(result['max_abs_logprob_difference'], 0.3)
  assert result['top1_mismatch_count'] == 1
  assert result['first_difference'] == [0, 1]
