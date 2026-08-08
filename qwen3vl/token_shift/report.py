"""Deterministic descriptive report builder for token-shift artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow

from qwen3vl.token_shift.metrics import DEFAULT_TOP_KS


PAPER_URL = 'https://arxiv.org/html/2603.22446'
BASE_ACCURACY = 92 / 389
GRPO_ACCURACY = 149 / 389
EVOLUTION_STEPS = (10, 20, 30, 40)


def _quick_report_config(task: str) -> dict[str, Any]:
  if task == 'chartqapro':
    return {
        'task': task,
        'task_label': 'ChartQAPro',
        'source_documents': 389,
        'trajectories': 389,
        'conditioning': 'lr3e5_checkpoint_40_greedy_trajectories',
        'conditioning_text': (
            'the existing LR `3e-5` checkpoint-40 greedy trajectories'
        ),
        'checkpoint_label': 'Checkpoint 40',
        'base_relaxed_accuracy': BASE_ACCURACY,
        'grpo_relaxed_accuracy': GRPO_ACCURACY,
        'base_strict_accuracy': BASE_ACCURACY,
        'grpo_strict_accuracy': GRPO_ACCURACY,
        'figure_title': 'ChartQAPro base vs LR 3e-5 GRPO checkpoint 40',
        'report_kind': 'chartqapro_quick_descriptive',
    }
  if task == 'chartqa':
    return {
        'task': task,
        'task_label': 'ChartQA',
        'source_documents': 2500,
        'trajectories': 10000,
        'conditioning': (
            'checkpoint_222_temperature1_top_p0.95_four_samples'
        ),
        'conditioning_text': (
            'the existing checkpoint-222 temperature-1, top-p-0.95 '
            'four-sample trajectories'
        ),
        'checkpoint_label': 'Checkpoint 222',
        'base_relaxed_accuracy': 0.8327,
        'grpo_relaxed_accuracy': 0.8477,
        'base_strict_accuracy': 0.8050,
        'grpo_strict_accuracy': 0.8223,
        'figure_title': 'ChartQA base vs GRPO checkpoint 222',
        'report_kind': 'chartqa_quick_descriptive',
    }
  raise ValueError(f'unsupported report task {task!r}.')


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
    *,
    config: Mapping[str, Any],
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
  figure.suptitle(str(config['figure_title']), fontsize=15)
  fixed_metadata = {
      'Title': f'{config["task_label"]} base vs GRPO token shifts',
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
  task = str(input_manifest.get('task', 'chartqapro'))
  config = _quick_report_config(task)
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
  if len(tokens) == 0 or tokens['doc_id'].nunique() != config['trajectories']:
    raise ValueError(
        f'quick report requires all {config["trajectories"]} '
        f'{config["task_label"]} trajectories.'
    )
  if 'task' in tokens and set(tokens['task'].astype(str).unique()) != {task}:
    raise ValueError('per-token task labels differ from the merge manifest.')
  source_document_column = (
      'source_doc_id' if 'source_doc_id' in tokens else 'doc_id'
  )
  if tokens[source_document_column].nunique() != config['source_documents']:
    raise ValueError('per-token metrics omit source documents.')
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
  if task == 'chartqa':
    accuracy_context = f"""- Base relaxed/strict pass@1: `{config['base_relaxed_accuracy']:.2%}` / `{config['base_strict_accuracy']:.2%}`.
- Checkpoint-222 relaxed/strict pass@1: `{config['grpo_relaxed_accuracy']:.2%}` / `{config['grpo_strict_accuracy']:.2%}`.
- Paired relaxed/strict improvement: `{config['grpo_relaxed_accuracy'] - config['base_relaxed_accuracy']:+.2%}` / `{config['grpo_strict_accuracy'] - config['base_strict_accuracy']:+.2%}`."""
  else:
    accuracy_context = f"""- Base full-correct accuracy: `{config['base_strict_accuracy']:.2%}` (`92/389`).
- Checkpoint-40 full-correct accuracy: `{config['grpo_strict_accuracy']:.2%}` (`149/389`).
- Paired improvement: `{config['grpo_strict_accuracy'] - config['base_strict_accuracy']:+.2%}`."""
  report = f"""# {config['task_label']} base-vs-GRPO token-shift quick report

This is a descriptive same-prefix analysis following [Sparse but Critical]({PAPER_URL}). Both next-token distributions are conditioned on {config['conditioning_text']}. It does **not** establish causal recovery; that claim is reserved for the sampled cross-sampling phase.

## Accuracy context

{accuracy_context}

## Token-level result

- Source documents: `{config['source_documents']:,}`; fixed trajectories: `{config['trajectories']:,}`; scored completion tokens: `{len(tokens):,}`.
- Mean/median truncated JS: `{metric.loc['js_truncated', 'mean']:.6f}` / `{metric.loc['js_truncated', 'p50']:.6f}` nats.
- 95th/99th percentile truncated JS: `{metric.loc['js_truncated', 'p95']:.6f}` / `{metric.loc['js_truncated', 'p99']:.6f}` nats.
- Fraction of positions with truncated `JS > 0.1`: `{high_js:.2%}`.
- Top-1 identity changed at `{tokens['top1_changed'].mean():.2%}` of positions.
- Mean response length: `{trajectories['response_length'].mean():.1f}` tokens; median `{trajectories['response_length'].median():.0f}`.
- Base-vs-itself identity-control maximum JS: `{input_manifest['base_vs_base_js_max']:.3g}`; independent base-copy TPU/BF16 control maximum: `{input_manifest['independent_base_copy_js_max']:.3g}`.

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
      config=config,
  )
  artifact_names = [
      'quick_report.md', 'quick_report.png', 'quick_report.pdf', *tables
  ]
  manifest = {
      'report_schema_version': 1,
      'report_kind': config['report_kind'],
      'task': task,
      'conditioning': config['conditioning'],
      'causal_claims_allowed': False,
      'documents': int(tokens[source_document_column].nunique()),
      'trajectories': int(tokens['doc_id'].nunique()),
      'tokens': int(len(tokens)),
      'base_accuracy': config['base_strict_accuracy'],
      'grpo_accuracy': config['grpo_strict_accuracy'],
      'accuracy_context': {
          'base_relaxed': config['base_relaxed_accuracy'],
          'grpo_relaxed': config['grpo_relaxed_accuracy'],
          'base_strict': config['base_strict_accuracy'],
          'grpo_strict': config['grpo_strict_accuracy'],
      },
      'report_dependencies': {
          'matplotlib': matplotlib.__version__,
          'pandas': pd.__version__,
          'pyarrow': pyarrow.__version__,
      },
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


def _validate_evolution_inputs(
    checkpoint_parquets: Mapping[int, Path],
    merge_manifests: Mapping[int, Mapping[str, Any]],
) -> dict[int, pd.DataFrame]:
  if tuple(sorted(checkpoint_parquets)) != EVOLUTION_STEPS:
    raise ValueError(f'evolution requires checkpoints {EVOLUTION_STEPS}.')
  if tuple(sorted(merge_manifests)) != EVOLUTION_STEPS:
    raise ValueError(f'evolution requires manifests {EVOLUTION_STEPS}.')
  frames = {}
  alignment_columns = [
      'doc_id', 'source_id', 'trajectory_id', 'position', 'response_length',
      'token_id', 'prompt_image_sha256', 'question_type', 'full_correct',
  ]
  reference_alignment = None
  trajectory_hashes = set()
  model_identities = set()
  for step in EVOLUTION_STEPS:
    manifest = merge_manifests[step]
    if int(manifest.get('checkpoint_step', -1)) != step:
      raise ValueError(f'checkpoint {step} has a mismatched merge manifest.')
    if int(manifest.get('documents', -1)) != 389:
      raise ValueError(f'checkpoint {step} does not cover 389 documents.')
    trajectory_hashes.add(str(manifest.get('trajectory_input_sha256')))
    model_identities.add(json.dumps(
        manifest.get('model_identity'), sort_keys=True
    ))
    frame = pd.read_parquet(checkpoint_parquets[step]).sort_values(
        ['doc_id', 'position'], kind='stable'
    ).reset_index(drop=True)
    missing = sorted(set(alignment_columns + [
        'checkpoint_step', 'js_full', 'js_truncated', 'base_entropy',
        'grpo_entropy', 'top1_changed', 'nucleus_covered',
    ]) - set(frame.columns))
    if missing:
      raise ValueError(f'checkpoint {step} is missing columns: {missing}.')
    if frame['doc_id'].nunique() != 389:
      raise ValueError(f'checkpoint {step} token rows omit documents.')
    if set(frame['checkpoint_step'].unique().tolist()) != {step}:
      raise ValueError(f'checkpoint {step} token rows have wrong step labels.')
    if not frame['nucleus_covered'].all():
      raise ValueError(f'checkpoint {step} has an uncovered top-p nucleus.')
    numeric = frame.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
      raise ValueError(f'checkpoint {step} has a non-finite token metric.')
    alignment = frame[alignment_columns]
    if reference_alignment is None:
      reference_alignment = alignment
    elif not reference_alignment.equals(alignment):
      raise ValueError(
          f'checkpoint {step} is not aligned to the same exact trajectories.'
      )
    frames[step] = frame
  if len(trajectory_hashes) != 1 or len(model_identities) != 1:
    raise ValueError('evolution inputs do not share trajectory/model identity.')
  return frames


def _evolution_summary(frames: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
  reference_high = frames[40]['js_truncated'].to_numpy(dtype=np.float64) > 0.1
  rows = []
  for step in EVOLUTION_STEPS:
    frame = frames[step]
    truncated = frame['js_truncated'].to_numpy(dtype=np.float64)
    full = frame['js_full'].to_numpy(dtype=np.float64)
    high = truncated > 0.1
    intersection = int(np.sum(high & reference_high))
    union = int(np.sum(high | reference_high))
    high_count = int(np.sum(high))
    reference_count = int(np.sum(reference_high))
    rows.append({
        'checkpoint_step': step,
        'tokens': len(frame),
        'js_full_mean': float(np.mean(full)),
        'js_full_p95': float(np.quantile(full, 0.95)),
        'js_truncated_mean': float(np.mean(truncated)),
        'js_truncated_p50': float(np.quantile(truncated, 0.50)),
        'js_truncated_p90': float(np.quantile(truncated, 0.90)),
        'js_truncated_p95': float(np.quantile(truncated, 0.95)),
        'js_truncated_p99': float(np.quantile(truncated, 0.99)),
        'js_gt_0_1_count': high_count,
        'js_gt_0_1_fraction': float(np.mean(high)),
        'top1_changed_fraction': float(frame['top1_changed'].mean()),
        'high_js_intersection_with_step40': intersection,
        'high_js_union_with_step40': union,
        'high_js_jaccard_with_step40': intersection / union if union else 1.0,
        'step40_high_js_coverage': (
            intersection / reference_count if reference_count else 1.0
        ),
        'current_high_js_retained_at_step40': (
            intersection / high_count if high_count else 1.0
        ),
    })
  return pd.DataFrame(rows)


def _plot_evolution(
    summary: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> None:
  figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
  steps = summary['checkpoint_step']
  for percentile in ('p90', 'p95', 'p99'):
    axes[0].plot(
        steps, summary[f'js_truncated_{percentile}'], marker='o',
        label=percentile,
    )
  axes[0].set(
      title='Truncated-JS percentile evolution', xlabel='Checkpoint update',
      ylabel='JS (nats)', xticks=EVOLUTION_STEPS,
  )
  axes[0].legend()
  axes[1].plot(
      steps, summary['js_gt_0_1_fraction'], marker='o', color='#3366aa'
  )
  axes[1].set(
      title='Sparse high-shift positions', xlabel='Checkpoint update',
      ylabel='Fraction with JS > 0.1', xticks=EVOLUTION_STEPS, ylim=(0, None),
  )
  axes[2].bar(
      steps.astype(str), summary['high_js_jaccard_with_step40'],
      color='#55a868',
  )
  axes[2].set(
      title='Overlap with checkpoint 40', xlabel='Checkpoint update',
      ylabel='Jaccard of JS > 0.1 positions', ylim=(0, 1.05),
  )
  figure.suptitle(
      'ChartQAPro LR 3e-5 checkpoint evolution on checkpoint-40 trajectories',
      fontsize=14,
  )
  metadata = {
      'Title': 'ChartQAPro token-shift checkpoint evolution',
      'Author': 'qwen3vl-token-shift',
      'CreationDate': None,
      'ModDate': None,
  }
  figure.savefig(png_path, dpi=180, metadata={'Software': 'qwen3vl-token-shift'})
  figure.savefig(pdf_path, metadata=metadata)
  plt.close(figure)


def build_checkpoint_evolution_report(
    checkpoint_parquets: Mapping[int, Path],
    output_dir: Path,
    *,
    merge_manifests: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
  """Build the versioned full descriptive checkpoint-evolution report."""
  output_dir.mkdir(parents=True, exist_ok=True)
  frames = _validate_evolution_inputs(checkpoint_parquets, merge_manifests)
  summary = _evolution_summary(frames)
  summary_name = 'checkpoint_evolution_summary.csv'
  _write_csv(summary, output_dir / summary_name)
  rows = []
  for row in summary.itertuples(index=False):
    rows.append(
        f'| {row.checkpoint_step} | {row.js_truncated_mean:.6f} | '
        f'{row.js_truncated_p95:.6f} | {row.js_truncated_p99:.6f} | '
        f'{row.js_gt_0_1_fraction:.2%} | '
        f'{row.high_js_jaccard_with_step40:.3f} |'
    )
  markdown = f"""# ChartQAPro token-shift full descriptive report v1

This version appends checkpoint evolution to the audited base-vs-final quick report, following [Sparse but Critical]({PAPER_URL}). Every distribution is teacher-forced on the same existing LR `3e-5` checkpoint-40 greedy trajectories. This is descriptive and **does not** make a causal recovery claim.

## Accuracy context

- Base full-correct accuracy: `{BASE_ACCURACY:.2%}` (`92/389`).
- Checkpoint-40 full-correct accuracy: `{GRPO_ACCURACY:.2%}` (`149/389`).
- Paired improvement: `{GRPO_ACCURACY - BASE_ACCURACY:+.2%}`.

## Base-vs-final result

Checkpoint 40 has mean/median truncated JS `{summary.loc[summary.checkpoint_step == 40, 'js_truncated_mean'].iloc[0]:.6f}` / `{summary.loc[summary.checkpoint_step == 40, 'js_truncated_p50'].iloc[0]:.6f}` nats. Its p95/p99 are `{summary.loc[summary.checkpoint_step == 40, 'js_truncated_p95'].iloc[0]:.6f}` / `{summary.loc[summary.checkpoint_step == 40, 'js_truncated_p99'].iloc[0]:.6f}`, and `{summary.loc[summary.checkpoint_step == 40, 'js_gt_0_1_fraction'].iloc[0]:.2%}` of positions exceed JS 0.1.

## Checkpoint evolution

| checkpoint | mean JS | p95 JS | p99 JS | JS > 0.1 | Jaccard with step 40 |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The summary CSV also reports p50/p90, full-distribution JS, top-1 changes, intersection/union counts, coverage of checkpoint-40 high-shift positions, and retention of each earlier checkpoint's high-shift positions at checkpoint 40. The aligned per-token Parquets remain authoritative.
"""
  markdown_name = 'full_descriptive_report_v1.md'
  png_name = 'checkpoint_evolution.png'
  pdf_name = 'checkpoint_evolution.pdf'
  (output_dir / markdown_name).write_text(markdown, encoding='utf-8')
  _plot_evolution(summary, output_dir / png_name, output_dir / pdf_name)
  artifact_names = (summary_name, markdown_name, png_name, pdf_name)
  manifest = {
      'report_schema_version': 1,
      'report_kind': 'chartqapro_full_descriptive_checkpoint_evolution',
      'report_version': 1,
      'conditioning': 'lr3e5_checkpoint_40_greedy_trajectories',
      'causal_claims_allowed': False,
      'checkpoint_steps': list(EVOLUTION_STEPS),
      'documents': 389,
      'tokens_per_checkpoint': int(len(frames[40])),
      'base_accuracy': BASE_ACCURACY,
      'grpo_accuracy': GRPO_ACCURACY,
      'input_parquet_sha256': {
          str(step): _sha256(checkpoint_parquets[step])
          for step in EVOLUTION_STEPS
      },
      'input_merge_manifest_sha256': {
          str(step): hashlib.sha256(
              (json.dumps(
                  merge_manifests[step], sort_keys=True, allow_nan=False
              ) + '\n').encode()
          ).hexdigest()
          for step in EVOLUTION_STEPS
      },
      'artifacts_sha256': {
          name: _sha256(output_dir / name) for name in artifact_names
      },
  }
  manifest_path = output_dir / 'evolution_audit_manifest.json'
  manifest_path.write_text(
      json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n',
      encoding='utf-8',
  )
  return manifest
