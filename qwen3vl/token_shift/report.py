"""Deterministic descriptive report builder for token-shift artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qwen3vl.token_shift.metrics import DEFAULT_TOP_KS


PAPER_URL = 'https://arxiv.org/html/2603.22446'
BASE_ACCURACY = 92 / 389
GRPO_ACCURACY = 149 / 389


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
      digest.update(chunk)
  return digest.hexdigest()


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
  frame.to_csv(path, index=False, lineterminator='\n', float_format='%.10g')


def _metric_summary(tokens: pd.DataFrame) -> pd.DataFrame:
  rows = []
  for metric in ('js_full', 'js_truncated', 'base_entropy', 'grpo_entropy'):
    values = tokens[metric].to_numpy(dtype=np.float64)
    row = {
        'metric': metric,
        'count': len(values),
        'mean': np.mean(values),
        'std': np.std(values),
        'min': np.min(values),
        'p25': np.quantile(values, 0.25),
        'p50': np.quantile(values, 0.50),
        'p75': np.quantile(values, 0.75),
        'p90': np.quantile(values, 0.90),
        'p95': np.quantile(values, 0.95),
        'p99': np.quantile(values, 0.99),
        'max': np.max(values),
    }
    rows.append(row)
  return pd.DataFrame(rows)


def _sparsity_summary(tokens: pd.DataFrame) -> pd.DataFrame:
  values = tokens['js_truncated'].to_numpy(dtype=np.float64)
  rows = []
  for relation, threshold in (
      ('lt', 1e-6), ('lt', 1e-3), ('lt', 1e-2),
      ('gt', 0.03), ('gt', 0.05), ('gt', 0.1),
  ):
    selected = values < threshold if relation == 'lt' else values > threshold
    rows.append({
        'metric': 'js_truncated',
        'relation': relation,
        'threshold': threshold,
        'token_count': int(np.sum(selected)),
        'token_fraction': float(np.mean(selected)),
    })
  return pd.DataFrame(rows)


def _position_summary(tokens: pd.DataFrame) -> pd.DataFrame:
  working = tokens[['doc_id', 'normalized_position', 'js_full', 'js_truncated']].copy()
  working['position_bin'] = np.minimum(
      (working['normalized_position'] * 100).astype(int), 99
  )
  token_weighted = working.groupby('position_bin', sort=True).agg(
      token_count=('doc_id', 'size'),
      trajectory_count=('doc_id', 'nunique'),
      js_full_mean=('js_full', 'mean'),
      js_truncated_mean=('js_truncated', 'mean'),
      js_truncated_p95=('js_truncated', lambda values: values.quantile(0.95)),
  ).reset_index()
  sequence_bins = working.groupby(['doc_id', 'position_bin'], sort=True).agg(
      js_full=('js_full', 'mean'),
      js_truncated=('js_truncated', 'mean'),
  ).reset_index()
  sequence_weighted = sequence_bins.groupby('position_bin', sort=True).agg(
      sequence_balanced_js_full=('js_full', 'mean'),
      sequence_balanced_js_truncated=('js_truncated', 'mean'),
  ).reset_index()
  result = token_weighted.merge(sequence_weighted, on='position_bin', how='left')
  result['position_midpoint'] = (result['position_bin'] + 0.5) / 100
  return result


def _entropy_summary(tokens: pd.DataFrame) -> pd.DataFrame:
  working = tokens[['base_entropy', 'js_full', 'js_truncated']].copy()
  working['entropy_bin'] = pd.qcut(
      working['base_entropy'], q=10, labels=False, duplicates='drop'
  )
  return working.groupby('entropy_bin', sort=True).agg(
      token_count=('base_entropy', 'size'),
      base_entropy_mean=('base_entropy', 'mean'),
      base_entropy_min=('base_entropy', 'min'),
      base_entropy_max=('base_entropy', 'max'),
      js_full_mean=('js_full', 'mean'),
      js_truncated_mean=('js_truncated', 'mean'),
      js_truncated_p95=('js_truncated', lambda values: values.quantile(0.95)),
  ).reset_index()


def _topk_summary(tokens: pd.DataFrame) -> pd.DataFrame:
  return pd.DataFrame([
      {
          'k': k,
          'mean_overlap_fraction': tokens[f'top{k}_overlap'].mean(),
          'exact_set_match_fraction': (
              tokens[f'top{k}_overlap'] >= 1 - 1e-12
          ).mean(),
      }
      for k in DEFAULT_TOP_KS
  ])


def _promotion_summary(tokens: pd.DataFrame) -> pd.DataFrame:
  rows = []
  for rank in range(1, 4):
    probabilities = tokens[f'grpo_top{rank}_base_probability']
    ranks = tokens[f'grpo_top{rank}_base_rank']
    for threshold in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1):
      rows.append({
          'grpo_rank': rank,
          'base_probability_threshold': threshold,
          'fraction_below_threshold': float((probabilities < threshold).mean()),
          'median_base_rank': float(ranks.median()),
          'p95_base_rank': float(ranks.quantile(0.95)),
      })
  return pd.DataFrame(rows)


def _trajectory_summary(tokens: pd.DataFrame) -> pd.DataFrame:
  per_document = tokens.groupby(
      ['doc_id', 'question_type', 'full_correct'], sort=True
  ).agg(
      response_length=('position', 'size'),
      js_full_mean=('js_full', 'mean'),
      js_truncated_mean=('js_truncated', 'mean'),
      js_truncated_p95=('js_truncated', lambda values: values.quantile(0.95)),
      high_js_count=('js_truncated', lambda values: int((values > 0.1).sum())),
      top1_changed_fraction=('top1_changed', 'mean'),
  ).reset_index()
  return per_document


def _question_type_summary(trajectories: pd.DataFrame) -> pd.DataFrame:
  return trajectories.groupby('question_type', sort=True).agg(
      documents=('doc_id', 'size'),
      full_correct_fraction=('full_correct', 'mean'),
      response_length_mean=('response_length', 'mean'),
      js_full_mean=('js_full_mean', 'mean'),
      js_truncated_mean=('js_truncated_mean', 'mean'),
      high_js_tokens_mean=('high_js_count', 'mean'),
  ).reset_index()


def _token_identity_summary(tokens: pd.DataFrame) -> pd.DataFrame:
  return tokens.groupby(['token_id', 'token_text'], sort=False).agg(
      count=('token_id', 'size'),
      js_truncated_mean=('js_truncated', 'mean'),
      js_truncated_p95=('js_truncated', lambda values: values.quantile(0.95)),
      high_js_count=('js_truncated', lambda values: int((values > 0.1).sum())),
      top1_changed_fraction=('top1_changed', 'mean'),
  ).reset_index().sort_values(
      ['high_js_count', 'js_truncated_mean', 'count'], ascending=False
  ).head(200)


def _plot(
    tokens: pd.DataFrame,
    position: pd.DataFrame,
    entropy: pd.DataFrame,
    topk: pd.DataFrame,
    question_types: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> None:
  figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
  axes[0, 0].hist(
      tokens['js_truncated'], bins=80, range=(0, math.log(2)), color='#3366aa'
  )
  axes[0, 0].set_yscale('log')
  axes[0, 0].set(title='Truncated JS distribution', xlabel='JS (nats)', ylabel='Tokens')
  axes[0, 1].plot(
      position['position_midpoint'], position['js_truncated_mean'],
      label='token weighted'
  )
  axes[0, 1].plot(
      position['position_midpoint'],
      position['sequence_balanced_js_truncated'],
      label='sequence balanced', alpha=0.85
  )
  axes[0, 1].set(title='Shift over response position', xlabel='Normalized position', ylabel='Mean JS')
  axes[0, 1].legend()
  axes[0, 2].plot(
      entropy['base_entropy_mean'], entropy['js_truncated_mean'], marker='o'
  )
  axes[0, 2].set(title='Base entropy vs shift', xlabel='Base entropy (nats)', ylabel='Mean JS')
  axes[1, 0].bar(topk['k'].astype(str), topk['mean_overlap_fraction'], color='#dd8844')
  axes[1, 0].set(title='Base/GRPO top-k overlap', xlabel='k', ylabel='Mean overlap fraction', ylim=(0, 1))
  probabilities = np.sort(np.maximum(
      tokens['grpo_top1_base_probability'].to_numpy(dtype=np.float64),
      np.finfo(np.float64).tiny,
  ))
  axes[1, 1].plot(probabilities, np.arange(1, len(probabilities) + 1) / len(probabilities))
  axes[1, 1].set_xscale('log')
  axes[1, 1].set(title='Base probability of GRPO top-1', xlabel='Base probability', ylabel='CDF')
  largest = question_types.nlargest(12, 'documents').sort_values('documents')
  axes[1, 2].barh(largest['question_type'], largest['js_truncated_mean'], color='#55a868')
  axes[1, 2].set(title='Shift by question type', xlabel='Mean JS')
  figure.suptitle('ChartQAPro base vs LR 3e-5 GRPO checkpoint 40', fontsize=15)
  fixed_metadata = {
      'Title': 'ChartQAPro base vs GRPO token shifts',
      'Author': 'qwen3vl-token-shift',
      'CreationDate': None,
      'ModDate': None,
  }
  figure.savefig(png_path, dpi=180, metadata={'Software': 'qwen3vl-token-shift'})
  figure.savefig(pdf_path, metadata=fixed_metadata)
  plt.close(figure)


def build_quick_report(
    token_parquet: Path,
    output_dir: Path,
    *,
    input_manifest: dict[str, Any],
) -> dict[str, Any]:
  """Build all quick-report tables, figures, Markdown, and hash manifest."""
  output_dir.mkdir(parents=True, exist_ok=True)
  tokens = pd.read_parquet(token_parquet).sort_values(
      ['doc_id', 'position'], kind='stable'
  ).reset_index(drop=True)
  required = {
      'doc_id', 'position', 'normalized_position', 'js_full', 'js_truncated',
      'base_entropy', 'grpo_entropy', 'question_type', 'full_correct',
      'token_id', 'token_text', 'top1_changed',
  }
  missing = sorted(required - set(tokens.columns))
  if missing:
    raise ValueError(f'per-token Parquet is missing columns: {missing}.')
  if len(tokens) == 0 or tokens['doc_id'].nunique() != 389:
    raise ValueError('quick report requires all 389 ChartQAPro trajectories.')
  numeric = tokens.select_dtypes(include=[np.number])
  if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
    raise ValueError('per-token metrics contain a non-finite numeric value.')
  if not tokens['nucleus_covered'].all():
    raise ValueError('at least one token failed the nucleus-coverage assertion.')

  tables = {
      'metric_summary.csv': _metric_summary(tokens),
      'sparsity_summary.csv': _sparsity_summary(tokens),
      'position_summary.csv': _position_summary(tokens),
      'entropy_summary.csv': _entropy_summary(tokens),
      'topk_overlap_summary.csv': _topk_summary(tokens),
      'promotion_summary.csv': _promotion_summary(tokens),
  }
  trajectories = _trajectory_summary(tokens)
  tables['trajectory_summary.csv'] = trajectories
  tables['question_type_summary.csv'] = _question_type_summary(trajectories)
  tables['token_identity_summary.csv'] = _token_identity_summary(tokens)
  for filename, frame in tables.items():
    _write_csv(frame, output_dir / filename)

  metric = tables['metric_summary.csv'].set_index('metric')
  sparsity = tables['sparsity_summary.csv']
  high_js = float(sparsity.loc[
      (sparsity['relation'] == 'gt') & (sparsity['threshold'] == 0.1),
      'token_fraction',
  ].iloc[0])
  report = f"""# ChartQAPro base-vs-GRPO token-shift quick report

This is a descriptive same-prefix analysis following [Sparse but Critical]({PAPER_URL}). Both next-token distributions are conditioned on the existing LR `3e-5` checkpoint-40 greedy trajectory. It does **not** establish causal recovery; that claim is reserved for the sampled cross-sampling phase.

## Accuracy context

- Base full-correct accuracy: `{BASE_ACCURACY:.2%}` (`92/389`).
- Checkpoint-40 full-correct accuracy: `{GRPO_ACCURACY:.2%}` (`149/389`).
- Paired improvement: `{GRPO_ACCURACY - BASE_ACCURACY:+.2%}`.

## Token-level result

- Documents: `389`; scored completion tokens: `{len(tokens):,}`.
- Mean/median truncated JS: `{metric.loc['js_truncated', 'mean']:.6f}` / `{metric.loc['js_truncated', 'p50']:.6f}` nats.
- 95th/99th percentile truncated JS: `{metric.loc['js_truncated', 'p95']:.6f}` / `{metric.loc['js_truncated', 'p99']:.6f}` nats.
- Fraction of positions with truncated `JS > 0.1`: `{high_js:.2%}`.
- Top-1 identity changed at `{tokens['top1_changed'].mean():.2%}` of positions.
- Mean response length: `{trajectories['response_length'].mean():.1f}` tokens; median `{trajectories['response_length'].median():.0f}`.

The CSV tables contain token- and sequence-balanced position summaries, entropy bins, top-k overlap, exact base ranks for GRPO's top three tokens, base-probability promotion CDF inputs, correctness splits, question-type splits, and token-identity summaries. The raw per-token table remains the authoritative analysis source.
"""
  (output_dir / 'quick_report.md').write_text(report, encoding='utf-8')
  _plot(
      tokens,
      tables['position_summary.csv'],
      tables['entropy_summary.csv'],
      tables['topk_overlap_summary.csv'],
      tables['question_type_summary.csv'],
      output_dir / 'quick_report.png',
      output_dir / 'quick_report.pdf',
  )
  artifact_names = [
      'quick_report.md', 'quick_report.png', 'quick_report.pdf', *tables
  ]
  manifest = {
      'report_schema_version': 1,
      'report_kind': 'chartqapro_quick_descriptive',
      'conditioning': 'lr3e5_checkpoint_40_greedy_trajectories',
      'causal_claims_allowed': False,
      'documents': int(tokens['doc_id'].nunique()),
      'tokens': int(len(tokens)),
      'base_accuracy': BASE_ACCURACY,
      'grpo_accuracy': GRPO_ACCURACY,
      'input_token_parquet': str(token_parquet),
      'input_token_parquet_sha256': _sha256(token_parquet),
      'input_manifest': input_manifest,
      'artifacts_sha256': {
          name: _sha256(output_dir / name) for name in sorted(artifact_names)
      },
  }
  manifest_path = output_dir / 'audit_manifest.json'
  manifest_path.write_text(
      json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n',
      encoding='utf-8',
  )
  return manifest
