from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pytest

from qwen3vl.token_shift import causal
from scripts import eval_token_shift_causal as causal_worker
from scripts import eval_token_shift_sample_parallel as sample_parallel


def _frame(
    documents: int = 3,
    samples: int = 2,
    budgets: tuple[int, ...] = causal.BUDGETS,
) -> pd.DataFrame:
  rows = []
  for doc_id in range(documents):
    for sample_index in range(samples):
      for direction in causal.DIRECTIONS:
        for budget in budgets:
          progress = 1.0 if budget == -1 else min(budget / 8.0, 1.0)
          relaxed = progress if direction == 'forward' else 1.0 - progress
          if budget == 0:
            relaxed = 0.0 if direction == 'forward' else 1.0
          interventions = 0 if budget == 0 else min(8, 8 if budget == -1 else budget)
          rows.append({
              'doc_id': doc_id,
              'source_id': str(100 + doc_id),
              'sample_index': sample_index,
              'direction': direction,
              'budget': budget,
              'budget_label': causal.budget_label(budget),
              'relaxed_score': relaxed,
              'full_correct': relaxed >= 0.5,
              'decision_count': 10,
              'intervention_count': interventions,
              'effective_count': interventions // 2,
              'response_length': 9,
              'prompt_image_sha256': f'hash-{doc_id}',
          })
  return pd.DataFrame(rows)


def test_reference_threshold_uses_linear_percentile() -> None:
  values = np.arange(20, dtype=np.float64)
  assert causal.reference_threshold(values, percentile=95) == pytest.approx(18.05)
  with pytest.raises(ValueError, match='finite'):
    causal.reference_threshold([0.0, np.nan])


def test_directional_thresholds_are_complete_and_finite() -> None:
  assert causal.validate_directional_thresholds({
      'forward': 0.03,
      'reverse': 0.05,
  }) == {'forward': 0.03, 'reverse': 0.05}
  with pytest.raises(ValueError, match='exactly'):
    causal.validate_directional_thresholds({'forward': 0.03})
  with pytest.raises(ValueError, match='finite'):
    causal.validate_directional_thresholds({
        'forward': 0.03,
        'reverse': np.nan,
    })


def test_cross_sample_threshold_pair_overrides_reference_p95() -> None:
  manifest = {'truncated_js_percentile_value': 0.1675}
  scalar = causal_worker._crosssample_thresholds(
      argparse.Namespace(forward_threshold=None, reverse_threshold=None),
      manifest,
  )
  assert scalar == {'forward': 0.1675, 'reverse': 0.1675}
  directional = causal_worker._crosssample_thresholds(
      argparse.Namespace(forward_threshold=0.03, reverse_threshold=0.05),
      manifest,
  )
  assert directional == {'forward': 0.03, 'reverse': 0.05}
  with pytest.raises(ValueError, match='must be set together'):
    causal_worker._crosssample_thresholds(
        argparse.Namespace(forward_threshold=0.03, reverse_threshold=None),
        manifest,
    )


def test_fixed_directional_run_selects_audited_reference_prefix() -> None:
  references = [
      {'doc_id': doc_id, 'sample_index': sample_index}
      for doc_id in range(causal.EXPECTED_DOCUMENTS)
      for sample_index in range(3)
  ]
  selected = causal_worker._reference_rows_for_samples(
      references,
      samples_per_document=2,
      allow_audited_prefix=True,
  )
  assert len(selected) == causal.EXPECTED_DOCUMENTS * 2
  assert {sample_index for _, sample_index in selected} == {0, 1}
  with pytest.raises(ValueError, match='sample grid'):
    causal_worker._reference_rows_for_samples(
        references,
        samples_per_document=2,
        allow_audited_prefix=False,
    )
  with pytest.raises(ValueError, match='duplicate'):
    causal_worker._reference_rows_for_samples(
        [*references, references[0]],
        samples_per_document=2,
        allow_audited_prefix=True,
    )


def test_dense_budgets_cover_every_integer_and_unlimited() -> None:
  assert causal.dense_budgets(4) == (0, 1, 2, 3, 4, -1)
  with pytest.raises(ValueError, match='non-negative'):
    causal.dense_budgets(-1)


def test_selected_dense_budgets_preserve_requested_grid() -> None:
  expected = (0, 1, 2, 4, 8, 16, 32, 64, -1)
  assert causal.selected_dense_budgets(expected) == expected
  args = argparse.Namespace(
      budget_mode='selected_dense',
      dense_max_budget=100,
      selected_dense_budgets=expected,
  )
  assert causal_worker._crosssample_budgets(args) == expected
  assert causal_worker._uses_dense_reuse(args)


@pytest.mark.parametrize(
    'budgets, message',
    [
        ((1, 2, -1), 'start with budget zero'),
        ((0, 2, 1, -1), 'strictly increasing'),
        ((0, 1, 2), 'unlimited'),
        ((0, 1, -1, -1), 'exactly one'),
    ],
)
def test_selected_dense_budgets_reject_invalid_grids(
    budgets: tuple[int, ...], message: str
) -> None:
  with pytest.raises(ValueError, match=message):
    causal.selected_dense_budgets(budgets)


def test_legacy_cross_sample_config_reconstructs_exact_old_schema() -> None:
  current = {
      'source_revision': 'b' * 40,
      'resume_artifact_layout': (
          'gzip_jsonl_sample_checkpoints_plus_one_bundle_per_document'
      ),
      'bucket_uploads_per_document': 9,
      'checkpoint_samples': 4,
      'checkpoint_counters': {
          'total_updates': 40,
          'optimizer_step': 40,
          'rollout_step': 20,
          'optimizer_counts': {'optimizer.count.value': 40},
          'validation_method': 'new-audit',
          'checkpoint_metadata_sha256': 'c' * 64,
          'pytree_metadata_sha256': 'd' * 64,
      },
      'unchanged_scientific_field': 0.1675,
  }
  assert causal_worker._legacy_cross_sample_run_config(
      current, 'a' * 40
  ) == {
      'source_revision': 'a' * 40,
      'resume_artifact_layout': 'gzip_jsonl_one_bundle_per_document',
      'bucket_uploads_per_document': 1,
      'checkpoint_counters': {
          'total_updates': 40,
          'optimizer_step': 40,
          'rollout_step': 20,
          'checkpoint_metadata_sha256': 'c' * 64,
          'pytree_metadata_sha256': 'd' * 64,
      },
      'unchanged_scientific_field': 0.1675,
  }


def test_multi_pod_logical_shards_are_disjoint_and_complete() -> None:
  observed = {
      causal_worker._logical_shard_identity(
          local_worker_index=local_worker_index,
          workers_per_pod=16,
          pod_index=pod_index,
          pod_count=3,
      )
      for pod_index in range(3)
      for local_worker_index in range(16)
  }
  assert observed == {(worker_index, 48) for worker_index in range(48)}
  with pytest.raises(ValueError, match='pod index'):
    causal_worker._logical_shard_identity(
        local_worker_index=0,
        workers_per_pod=16,
        pod_index=3,
        pod_count=3,
    )


def test_independent_host_keeps_historical_logical_shard(monkeypatch) -> None:
  monkeypatch.setattr(causal_worker.jax.distributed, 'is_initialized', lambda: False)
  monkeypatch.setattr(causal_worker.jax, 'process_count', lambda: 1)
  args = argparse.Namespace(
      worker_index=7,
      worker_count=16,
      pod_index=2,
      pod_count=3,
      independent_host=True,
      logical_workers_per_pod=None,
      logical_worker_offset=0,
  )
  assert causal_worker._initialize_logical_shard(args) == (7, 7, 16)
  assert (args.worker_index, args.worker_count) == (39, 48)


def test_eight_host_slice_maps_into_half_of_sixteen_worker_pod(
    monkeypatch,
) -> None:
  monkeypatch.setattr(
      causal_worker.checkpoint_lib,
      'initialize_distributed',
      lambda expected, timeout_seconds: 3 if expected == 8 else -1,
  )
  args = argparse.Namespace(
      worker_index=3,
      worker_count=8,
      pod_index=2,
      pod_count=3,
      independent_host=False,
      logical_workers_per_pod=16,
      logical_worker_offset=8,
  )
  assert causal_worker._initialize_logical_shard(args) == (3, 11, 16)
  assert (args.worker_index, args.worker_count) == (43, 48)


def test_logical_worker_window_must_fit() -> None:
  args = argparse.Namespace(
      worker_index=0,
      worker_count=8,
      pod_index=0,
      pod_count=3,
      independent_host=False,
      logical_workers_per_pod=16,
      logical_worker_offset=9,
  )
  with pytest.raises(ValueError, match='offset'):
    causal_worker._initialize_logical_shard(args)


def test_same_layout_resume_changes_only_source_revision() -> None:
  current = {
      'source_revision': 'b' * 40,
      'resume_artifact_layout': (
          'gzip_jsonl_sample_checkpoints_plus_one_bundle_per_document'
      ),
      'bucket_uploads_per_document': 3,
      'unchanged_scientific_field': 0.03,
  }
  assert causal_worker._same_layout_cross_sample_run_config(
      current, 'a' * 40
  ) == {**current, 'source_revision': 'a' * 40}


def test_scientific_config_ignores_only_provenance_and_transport() -> None:
  scientific = {
      'checkpoint_step': 40,
      'samples_per_document': 8,
      'thresholds': {'forward': 0.03, 'reverse': 0.05},
      'budgets': [0, 1, -1],
  }
  per_shard = {
      **scientific,
      'source_revision': 'a' * 40,
      'resume_artifact_layout': 'per_host_document_bundles',
      'bucket_uploads_per_document': 3,
      'checkpoint_samples': 4,
  }
  sample_parallel_config = {
      **scientific,
      'source_revision': 'b' * 40,
      'resume_artifact_layout': 'worker0_shard_commit',
      'bucket_uploads_per_document': 0,
      'execution_layout': 'eight_hosts_one_sample_each',
  }
  assert causal_worker._scientific_cross_sample_run_config(
      per_shard
  ) == causal_worker._scientific_cross_sample_run_config(
      sample_parallel_config
  )
  sample_parallel_config['thresholds'] = {
      'forward': 0.04, 'reverse': 0.05
  }
  assert causal_worker._scientific_cross_sample_run_config(
      per_shard
  ) != causal_worker._scientific_cross_sample_run_config(
      sample_parallel_config
  )


def test_sample_parallel_worker_index_is_its_sample_index(monkeypatch) -> None:
  monkeypatch.setattr(
      sample_parallel.checkpoint_lib,
      'initialize_distributed',
      lambda expected, timeout_seconds: 3 if expected == 8 else -1,
  )
  args = argparse.Namespace(
      worker_index=5,
      worker_count=8,
      samples_per_document=8,
      shared_shard_index=12,
      shared_shard_count=48,
      logical_workers_per_pod=16,
      pod_count=3,
      startup_barrier_timeout_seconds=123,
  )
  assert sample_parallel._initialize_generator(args) == 5
  args.samples_per_document = 4
  with pytest.raises(ValueError, match='one physical worker per sample'):
    sample_parallel._initialize_generator(args)


def test_cross_sample_document_bundle_roundtrip_and_single_publish(tmp_path) -> None:
  budgets = (0, 1, -1)
  config_sha256 = 'a' * 64
  part_paths = []
  for sample_index in range(2):
    for direction in causal.DIRECTIONS:
      path = tmp_path / 'parts' / f'{sample_index}_{direction}.json'
      causal_worker._write_json(path, {
          'config_sha256': config_sha256,
          'doc_id': 7,
          'sample_index': sample_index,
          'direction': direction,
          'rows': [{'budget': budget} for budget in budgets],
      })
      part_paths.append(path)

  local_bundle = tmp_path / 'local' / 'doc_00007.jsonl.gz'
  causal_worker._write_cross_bundle(
      local_bundle,
      config_sha256=config_sha256,
      doc_id=7,
      samples_per_document=2,
      budgets=budgets,
      part_paths=part_paths,
  )
  assert causal_worker._cross_bundle_valid(
      local_bundle,
      config_sha256=config_sha256,
      doc_id=7,
      samples_per_document=2,
      budgets=budgets,
  )
  observed = [
      (part['sample_index'], part['direction'])
      for _, part in causal_worker._iter_cross_bundle_parts(local_bundle)
  ]
  assert observed == [
      (0, 'forward'), (0, 'reverse'), (1, 'forward'), (1, 'reverse')
  ]

  published = tmp_path / 'published' / local_bundle.name
  causal_worker._publish_file_once(local_bundle, published)
  assert published.read_bytes() == local_bundle.read_bytes()
  assert causal_worker._cross_bundle_valid(
      published,
      config_sha256=config_sha256,
      doc_id=7,
      samples_per_document=2,
      budgets=budgets,
  )
  assert not causal_worker._cross_bundle_valid(
      published,
      config_sha256='b' * 64,
      doc_id=7,
      samples_per_document=2,
      budgets=budgets,
  )
  assert causal_worker._cross_bundle_valid(
      published,
      config_sha256='b' * 64,
      doc_id=7,
      samples_per_document=2,
      budgets=budgets,
      compatible_config_sha256s=(config_sha256,),
  )

  published.write_bytes(b'not-a-gzip-stream')
  assert not causal_worker._cross_bundle_valid(
      published,
      config_sha256=config_sha256,
      doc_id=7,
      samples_per_document=2,
      budgets=budgets,
  )


def test_cross_sample_partial_checkpoint_roundtrip_and_restore(tmp_path) -> None:
  assert causal_worker._cross_checkpoint_ranges(10, 4) == (
      (0, 4), (4, 8), (8, 10)
  )
  with pytest.raises(ValueError, match='checkpoint_samples'):
    causal_worker._cross_checkpoint_ranges(10, 0)

  budgets = (0, 1, -1)
  config_sha256 = 'c' * 64
  part_paths = []
  for sample_index in range(4, 8):
    for direction in causal.DIRECTIONS:
      path = tmp_path / 'parts' / f'{sample_index}_{direction}.json'
      causal_worker._write_json(path, {
          'config_sha256': config_sha256,
          'doc_id': 11,
          'sample_index': sample_index,
          'direction': direction,
          'rows': [{'budget': budget} for budget in budgets],
      })
      part_paths.append(path)

  checkpoint = tmp_path / 'checkpoint' / 'samples_004_007.jsonl.gz'
  causal_worker._write_cross_checkpoint(
      checkpoint,
      config_sha256=config_sha256,
      doc_id=11,
      samples_per_document=10,
      sample_start=4,
      sample_end=8,
      budgets=budgets,
      part_paths=part_paths,
  )
  assert causal_worker._cross_checkpoint_valid(
      checkpoint,
      config_sha256=config_sha256,
      doc_id=11,
      samples_per_document=10,
      sample_start=4,
      sample_end=8,
      budgets=budgets,
  )

  restored = causal_worker._restore_cross_checkpoint_parts(
      checkpoint,
      tmp_path / 'restored',
      config_sha256=config_sha256,
      doc_id=11,
      samples_per_document=10,
      sample_start=4,
      sample_end=8,
      budgets=budgets,
  )
  assert len(restored) == 8
  assert all(
      causal_worker._cross_part_valid(
          path,
          config_sha256=config_sha256,
          doc_id=11,
          sample_index=int(path.name.split('_sample_')[1].split('_')[0]),
          direction=path.stem.rsplit('_', maxsplit=1)[1],
          budgets=budgets,
      )
      for path in restored
  )

  checkpoint.write_bytes(b'truncated')
  assert not causal_worker._cross_checkpoint_valid(
      checkpoint,
      config_sha256=config_sha256,
      doc_id=11,
      samples_per_document=10,
      sample_start=4,
      sample_end=8,
      budgets=budgets,
  )


def test_causal_grid_and_clustered_bootstrap_are_deterministic() -> None:
  frame = _frame()
  first = causal.summarize_causal_curves(
      frame,
      resamples=300,
      bootstrap_seed=17,
      expected_documents=3,
      samples_per_document=2,
  )
  second = causal.summarize_causal_curves(
      frame,
      resamples=300,
      bootstrap_seed=17,
      expected_documents=3,
      samples_per_document=2,
  )
  pd.testing.assert_frame_equal(first, second)
  forward_zero = first[
      (first['direction'] == 'forward') & (first['budget'] == 0)
  ].iloc[0]
  reverse_zero = first[
      (first['direction'] == 'reverse') & (first['budget'] == 0)
  ].iloc[0]
  assert forward_zero['relaxed_score_recovery'] == 0.0
  assert reverse_zero['relaxed_score_retention'] == 1.0
  assert len(first) == 2 * len(causal.BUDGETS)


def test_causal_grid_rejects_duplicates_and_missing_conditions() -> None:
  frame = _frame()
  with pytest.raises(ValueError, match='duplicate'):
    causal.validate_causal_rows(
        pd.concat([frame, frame.iloc[:1]], ignore_index=True),
        expected_documents=3,
        samples_per_document=2,
    )
  with pytest.raises(ValueError, match='condition grid'):
    causal.validate_causal_rows(
        frame.iloc[:-1], expected_documents=3, samples_per_document=2
    )


def test_causal_report_writes_complete_artifact_set(tmp_path) -> None:
  parquet = tmp_path / 'causal.parquet'
  _frame(documents=389, samples=4).to_parquet(parquet, index=False)
  output = tmp_path / 'report'
  manifest = causal.build_causal_report(
      parquet,
      output,
      merge_manifest={'kind': 'test-merge'},
      threshold_manifest={
          'percentile': 95.0,
          'samples_per_document': 4,
          'truncated_js_percentile_value': 0.125,
      },
      resamples=32,
      bootstrap_seed=7,
  )
  assert manifest['causal_claims_allowed'] is True
  assert manifest['report_schema_version'] == 2
  assert manifest['figure_axis_spec'] == {
      'x': 'average_sequence_level_effective_resampled_tokens_percent',
      'y': 'average_score_percent',
      'paper_figures': [7, 8],
      'budget_is_axis': False,
  }
  assert set(manifest['artifacts_sha256']) == {
      'causal_curve_summary.csv',
      'causal_report.md',
      'causal_curves.png',
      'causal_curves.pdf',
  }
  assert (output / 'causal_audit_manifest.json').is_file()
  report_text = (output / 'causal_report.md').read_text()
  assert 'effective percentage of resampled tokens' in report_text
  assert 'not used as the plot axis' in report_text


def test_causal_report_uses_manifest_dense_grid_and_sample_count(tmp_path) -> None:
  budgets = causal.dense_budgets(3)
  parquet = tmp_path / 'causal.parquet'
  _frame(documents=389, samples=2, budgets=budgets).to_parquet(
      parquet, index=False
  )
  output = tmp_path / 'report'
  manifest = causal.build_causal_report(
      parquet,
      output,
      merge_manifest={
          'samples_per_document': 2,
          'budgets': list(budgets),
          'config': {
              'samples_per_document': 2,
              'budgets': list(budgets),
          },
      },
      threshold_manifest={
          'percentile': 95.0,
          'samples_per_document': 2,
          'truncated_js_percentile_value': 0.125,
      },
      resamples=8,
      bootstrap_seed=7,
  )
  assert manifest['samples_per_document'] == 2
  assert manifest['budgets'] == list(budgets)
  report_text = (output / 'causal_report.md').read_text()
  assert 'all 2 RNG-paired trajectories' in report_text
  assert 'every integer intervention count from 0 through 3' in report_text


def test_causal_report_records_fixed_directional_thresholds(tmp_path) -> None:
  budgets = (0, 1, -1)
  frame = _frame(documents=389, samples=2, budgets=budgets)
  frame['threshold'] = frame['direction'].map({
      'forward': 0.03,
      'reverse': 0.05,
  })
  parquet = tmp_path / 'causal.parquet'
  frame.to_parquet(parquet, index=False)
  output = tmp_path / 'report'
  manifest = causal.build_causal_report(
      parquet,
      output,
      merge_manifest={
          'samples_per_document': 2,
          'budgets': list(budgets),
          'config': {
              'samples_per_document': 2,
              'budgets': list(budgets),
              'threshold_protocol': 'fixed_directional',
              'thresholds': {'forward': 0.03, 'reverse': 0.05},
          },
      },
      threshold_manifest={
          'percentile': 95.0,
          'samples_per_document': 32,
          'truncated_js_percentile_value': 0.1675,
      },
      resamples=8,
      bootstrap_seed=7,
  )
  assert manifest['report_schema_version'] == 3
  assert manifest['threshold_protocol'] == 'fixed_directional'
  assert manifest['truncated_js_thresholds'] == {
      'forward': 0.03,
      'reverse': 0.05,
  }
  assert manifest['reference_manifest_samples_per_document'] == 32
  assert 'truncated_js_threshold' not in manifest
  report_text = (output / 'causal_report.md').read_text()
  assert 'first 2 samples' in report_text
  assert 'audited 32-sample reference grid' in report_text
  assert '`epsilon_forward=0.03`' in report_text
  assert '`epsilon_reverse=0.05`' in report_text
