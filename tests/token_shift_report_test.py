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
      parquet, output, input_manifest={'audit': 'synthetic'}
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
