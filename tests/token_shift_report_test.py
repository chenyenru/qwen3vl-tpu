from __future__ import annotations

import json

import pandas as pd

from qwen3vl.token_shift import report


def test_quick_report_builds_audited_artifacts(tmp_path) -> None:
  rows = []
  for doc_id in range(389):
    row = {
        'doc_id': doc_id,
        'position': 0,
        'normalized_position': 0.0,
        'js_full': 0.01 + (doc_id % 7) / 1000,
        'js_truncated': 0.02 + (doc_id % 11) / 1000,
        'base_entropy': 1.0 + (doc_id % 10) / 10,
        'grpo_entropy': 1.1 + (doc_id % 10) / 10,
        'question_type': f'type-{doc_id % 3}',
        'full_correct': doc_id < 149,
        'token_id': doc_id % 17,
        'token_text': f'token-{doc_id % 17}',
        'top1_changed': bool(doc_id % 2),
        'nucleus_covered': True,
        'grpo_top1_base_probability': 0.001 + (doc_id % 20) / 100,
    }
    for k in (1, 2, 3, 5, 10, 20):
      row[f'top{k}_overlap'] = 0.5
    for rank in range(1, 4):
      row[f'grpo_top{rank}_base_probability'] = 0.001 * rank
      row[f'grpo_top{rank}_base_rank'] = rank + 2
    rows.append(row)
  parquet = tmp_path / 'tokens.parquet'
  pd.DataFrame(rows).to_parquet(parquet, index=False)
  output = tmp_path / 'report'
  manifest = report.build_quick_report(
      parquet,
      output,
      input_manifest={
          'audit': 'synthetic',
          'base_vs_base_js_max': 0.0,
          'independent_base_copy_js_max': 2.2e-4,
      },
  )
  assert manifest['documents'] == 389
  assert manifest['tokens'] == 389
  assert manifest['causal_claims_allowed'] is False
  for name in (
      'quick_report.md', 'quick_report.png', 'quick_report.pdf',
      'metric_summary.csv', 'question_type_summary.csv',
      'audit_manifest.json',
  ):
    assert (output / name).is_file()
  saved = json.loads((output / 'audit_manifest.json').read_text())
  assert saved == manifest
  assert 'conditioned on' in (output / 'quick_report.md').read_text()


def test_checkpoint_evolution_report_uses_aligned_high_js_positions(
    tmp_path,
) -> None:
  parquets = {}
  manifests = {}
  high_by_step = {
      10: {0, 1},
      20: {1, 2},
      30: {1, 2, 3},
      40: {1, 2, 3, 4},
  }
  for step in report.EVOLUTION_STEPS:
    rows = []
    for doc_id in range(389):
      rows.append({
          'checkpoint_step': step,
          'doc_id': doc_id,
          'source_id': f'source-{doc_id}',
          'trajectory_id': f'trajectory-{doc_id}',
          'position': 0,
          'response_length': 1,
          'token_id': doc_id,
          'prompt_image_sha256': f'hash-{doc_id}',
          'question_type': 'synthetic',
          'full_correct': False,
          'js_full': 0.05,
          'js_truncated': 0.2 if doc_id in high_by_step[step] else 0.01,
          'base_entropy': 0.5,
          'grpo_entropy': 0.6,
          'top1_changed': doc_id in high_by_step[step],
          'nucleus_covered': True,
      })
    path = tmp_path / f'step_{step}.parquet'
    pd.DataFrame(rows).to_parquet(path, index=False)
    parquets[step] = path
    manifests[step] = {
        'checkpoint_step': step,
        'documents': 389,
        'trajectory_input_sha256': 'shared-trajectory',
        'model_identity': {'config': 'shared-model'},
    }

  output = tmp_path / 'evolution'
  manifest = report.build_checkpoint_evolution_report(
      parquets, output, merge_manifests=manifests
  )

  summary = pd.read_csv(output / 'checkpoint_evolution_summary.csv').set_index(
      'checkpoint_step'
  )
  assert summary.loc[10, 'high_js_jaccard_with_step40'] == 1 / 5
  assert summary.loc[20, 'high_js_jaccard_with_step40'] == 2 / 4
  assert summary.loc[30, 'high_js_jaccard_with_step40'] == 3 / 4
  assert summary.loc[40, 'high_js_jaccard_with_step40'] == 1
  assert manifest['checkpoint_steps'] == [10, 20, 30, 40]
  assert manifest['causal_claims_allowed'] is False
  for name in (
      'full_descriptive_report_v1.md', 'checkpoint_evolution.png',
      'checkpoint_evolution.pdf', 'evolution_audit_manifest.json',
  ):
    assert (output / name).is_file()
