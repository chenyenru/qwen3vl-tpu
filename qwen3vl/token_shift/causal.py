"""Aggregation and reporting for ChartQAPro cross-sampling experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, -1)
DIRECTIONS = ('forward', 'reverse')
REFERENCE_SAMPLES_PER_DOCUMENT = 4
PAPER_REFERENCE_SAMPLES_PER_DOCUMENT = 32
EXPECTED_DOCUMENTS = 389
PAPER_URL = 'https://arxiv.org/html/2603.22446'


def budget_label(budget: int) -> str:
  if budget == -1:
    return 'unlimited'
  if budget < 0:
    raise ValueError('only -1 denotes an unlimited intervention budget.')
  return str(budget)


def budget_sort_key(label: str) -> int:
  return 10**9 if label == 'unlimited' else int(label)


def dense_budgets(max_budget: int) -> tuple[int, ...]:
  """Return every paper-style intervention count plus the switched endpoint."""
  if max_budget < 0:
    raise ValueError('dense maximum intervention budget must be non-negative.')
  return (*range(max_budget + 1), -1)


def selected_dense_budgets(values: Sequence[int]) -> tuple[int, ...]:
  """Validate selected branch budgets plus the unlimited trunk endpoint."""
  budgets = tuple(int(value) for value in values)
  if not budgets or budgets[-1] != -1 or -1 in budgets[:-1]:
    raise ValueError(
        'selected dense budgets must end with exactly one unlimited (-1) '
        'endpoint.'
    )
  finite = budgets[:-1]
  if not finite or finite[0] != 0:
    raise ValueError('selected dense budgets must start with budget zero.')
  if any(value < 0 for value in finite):
    raise ValueError('selected finite budgets must be non-negative.')
  if tuple(sorted(set(finite))) != finite:
    raise ValueError(
        'selected finite budgets must be unique and strictly increasing.'
    )
  return budgets


def reference_threshold(
    values: Sequence[float] | np.ndarray, *, percentile: float = 95.0
) -> float:
  observed = np.asarray(values, dtype=np.float64)
  if observed.ndim != 1 or observed.size == 0:
    raise ValueError('reference JS values must be a non-empty vector.')
  if not np.isfinite(observed).all():
    raise ValueError('reference JS values must all be finite.')
  if not 0.0 <= percentile <= 100.0:
    raise ValueError('percentile must be in [0, 100].')
  return float(np.percentile(observed, percentile, method='linear'))


def validate_directional_thresholds(
    values: Mapping[str, Any],
) -> dict[str, float]:
  """Normalize and fail closed on one JS threshold per causal direction."""
  if set(values) != set(DIRECTIONS):
    raise ValueError(
        f'directional thresholds must contain exactly {list(DIRECTIONS)}.'
    )
  thresholds = {direction: float(values[direction]) for direction in DIRECTIONS}
  if any(
      not np.isfinite(threshold) or threshold < 0.0
      for threshold in thresholds.values()
  ):
    raise ValueError('directional thresholds must be finite and non-negative.')
  return thresholds


def validate_causal_rows(
    frame: pd.DataFrame,
    *,
    expected_documents: int = EXPECTED_DOCUMENTS,
    samples_per_document: int = REFERENCE_SAMPLES_PER_DOCUMENT,
    budgets: Sequence[int] = BUDGETS,
) -> pd.DataFrame:
  """Fail closed on the complete document/sample/condition Cartesian set."""
  required = {
      'doc_id', 'source_id', 'sample_index', 'direction', 'budget',
      'budget_label', 'relaxed_score', 'full_correct', 'decision_count',
      'intervention_count', 'effective_count', 'response_length',
      'prompt_image_sha256',
  }
  missing = sorted(required - set(frame.columns))
  if missing:
    raise ValueError(f'causal rows are missing columns: {missing}.')
  normalized = frame.copy()
  if normalized.duplicated(
      ['doc_id', 'sample_index', 'direction', 'budget']
  ).any():
    raise ValueError('causal rows contain duplicate experimental conditions.')
  expected_doc_ids = list(range(expected_documents))
  if sorted(normalized['doc_id'].astype(int).unique().tolist()) != expected_doc_ids:
    raise ValueError('causal rows do not cover every document exactly.')
  expected_conditions = {
      (doc_id, sample_index, direction, int(budget))
      for doc_id in expected_doc_ids
      for sample_index in range(samples_per_document)
      for direction in DIRECTIONS
      for budget in budgets
  }
  observed_conditions = set(zip(
      normalized['doc_id'].astype(int),
      normalized['sample_index'].astype(int),
      normalized['direction'].astype(str),
      normalized['budget'].astype(int),
  ))
  if observed_conditions != expected_conditions:
    missing_count = len(expected_conditions - observed_conditions)
    extra_count = len(observed_conditions - expected_conditions)
    raise ValueError(
        'causal condition grid changed: '
        f'missing={missing_count} extra={extra_count}.'
    )
  expected_labels = normalized['budget'].map(
      lambda value: budget_label(int(value))
  )
  if not (normalized['budget_label'].astype(str) == expected_labels).all():
    raise ValueError('budget labels do not match integer budgets.')
  numeric = normalized.select_dtypes(include=[np.number])
  if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
    raise ValueError('causal rows contain non-finite numeric values.')
  if (
      (normalized['decision_count'] <= 0).any()
      or (normalized['intervention_count'] < 0).any()
      or (normalized['effective_count'] < 0).any()
      or (
          normalized['effective_count'] > normalized['intervention_count']
      ).any()
      or (
          normalized['intervention_count'] > normalized['decision_count']
      ).any()
  ):
    raise ValueError('causal intervention counts violate token invariants.')
  return normalized


def _condition_order(budgets: Sequence[int]) -> list[tuple[str, int]]:
  return [
      (direction, int(budget))
      for direction in DIRECTIONS
      for budget in budgets
  ]


def _document_matrix(
    frame: pd.DataFrame,
    value_column: str,
    conditions: Sequence[tuple[str, int]],
) -> np.ndarray:
  grouped = frame.groupby(
      ['doc_id', 'direction', 'budget'], sort=True
  )[value_column].mean()
  columns = []
  for direction, budget in conditions:
    values = grouped.xs(
        (direction, budget), level=('direction', 'budget')
    ).sort_index()
    columns.append(values.to_numpy(dtype=np.float64))
  result = np.column_stack(columns)
  if result.shape[0] != frame['doc_id'].nunique():
    raise ValueError('document clustering matrix lost document rows.')
  return result


def _bootstrap_means(
    document_values: np.ndarray,
    *,
    resamples: int,
    seed: int,
    batch_size: int = 512,
) -> np.ndarray:
  if resamples <= 0:
    raise ValueError('bootstrap resamples must be positive.')
  if document_values.ndim != 2 or document_values.shape[0] == 0:
    raise ValueError('bootstrap input must be a non-empty document matrix.')
  rng = np.random.Generator(np.random.PCG64(seed))
  documents, conditions = document_values.shape
  result = np.empty((resamples, conditions), dtype=np.float64)
  for start in range(0, resamples, batch_size):
    stop = min(start + batch_size, resamples)
    indices = rng.integers(
        0, documents, size=(stop - start, documents), dtype=np.int32
    )
    result[start:stop] = document_values[indices].mean(axis=1)
  return result


def summarize_causal_curves(
    frame: pd.DataFrame,
    *,
    resamples: int = 100_000,
    bootstrap_seed: int = 42,
    expected_documents: int = EXPECTED_DOCUMENTS,
    samples_per_document: int = REFERENCE_SAMPLES_PER_DOCUMENT,
    budgets: Sequence[int] = BUDGETS,
) -> pd.DataFrame:
  """Return paired document-clustered estimates and percentile CIs."""
  frame = validate_causal_rows(
      frame,
      expected_documents=expected_documents,
      samples_per_document=samples_per_document,
      budgets=budgets,
  )
  frame = frame.copy()
  frame['full_correct_float'] = frame['full_correct'].astype(float)
  frame['intervention_fraction'] = (
      frame['intervention_count'] / frame['decision_count']
  )
  frame['effective_fraction'] = (
      frame['effective_count'] / frame['decision_count']
  )
  conditions = _condition_order(budgets)
  condition_index = {condition: index for index, condition in enumerate(conditions)}
  base_index = condition_index[('forward', 0)]
  grpo_index = condition_index[('reverse', 0)]

  metric_columns = {
      'relaxed_score': 'relaxed_score',
      'full_correct_accuracy': 'full_correct_float',
      'intervention_fraction': 'intervention_fraction',
      'effective_fraction': 'effective_fraction',
  }
  estimates: dict[str, np.ndarray] = {}
  bootstrap: dict[str, np.ndarray] = {}
  for output_name, input_name in metric_columns.items():
    matrix = _document_matrix(frame, input_name, conditions)
    estimates[output_name] = matrix.mean(axis=0)
    bootstrap[output_name] = _bootstrap_means(
        matrix,
        resamples=resamples,
        seed=bootstrap_seed,
    )

  rows = []
  for index, (direction, budget) in enumerate(conditions):
    row: dict[str, Any] = {
        'direction': direction,
        'budget': budget,
        'budget_label': budget_label(budget),
        'documents': expected_documents,
        'samples_per_document': samples_per_document,
        'trajectories': expected_documents * samples_per_document,
    }
    for metric_name in metric_columns:
      point = estimates[metric_name][index]
      low, high = np.percentile(
          bootstrap[metric_name][:, index], [2.5, 97.5], method='linear'
      )
      row[metric_name] = float(point)
      row[f'{metric_name}_ci_low'] = float(low)
      row[f'{metric_name}_ci_high'] = float(high)

    for metric_name in ('relaxed_score', 'full_correct_accuracy'):
      base = estimates[metric_name][base_index]
      grpo = estimates[metric_name][grpo_index]
      denominator = grpo - base
      if abs(denominator) <= 1e-12:
        raise ValueError(
            f'{metric_name} base and GRPO endpoints are indistinguishable.'
        )
      point = (estimates[metric_name][index] - base) / denominator
      boot_denominator = (
          bootstrap[metric_name][:, grpo_index]
          - bootstrap[metric_name][:, base_index]
      )
      finite = np.abs(boot_denominator) > 1e-12
      if finite.mean() < 0.999:
        raise ValueError(
            f'{metric_name} bootstrap endpoint denominator is unstable.'
        )
      normalized = (
          bootstrap[metric_name][finite, index]
          - bootstrap[metric_name][finite, base_index]
      ) / boot_denominator[finite]
      low, high = np.percentile(
          normalized, [2.5, 97.5], method='linear'
      )
      prefix = (
          f'{metric_name}_recovery'
          if direction == 'forward'
          else f'{metric_name}_retention'
      )
      row[prefix] = float(point)
      row[f'{prefix}_ci_low'] = float(low)
      row[f'{prefix}_ci_high'] = float(high)
    rows.append(row)
  return pd.DataFrame(rows)


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
      digest.update(chunk)
  return digest.hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
  temporary = path.with_suffix(path.suffix + '.tmp')
  with temporary.open('w', encoding='utf-8') as stream:
    json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
    stream.write('\n')
  temporary.replace(path)


def build_causal_report(
    causal_parquet: Path,
    output_dir: Path,
    *,
    merge_manifest: Mapping[str, Any],
    threshold_manifest: Mapping[str, Any],
    resamples: int = 100_000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
  """Build CSV/Markdown/PNG/PDF causal recovery and retention artifacts."""
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  output_dir.mkdir(parents=True, exist_ok=True)
  frame = pd.read_parquet(causal_parquet)
  config = merge_manifest.get('config', {})
  samples_per_document = int(
      merge_manifest.get(
          'samples_per_document',
          config.get('samples_per_document', REFERENCE_SAMPLES_PER_DOCUMENT),
      )
  )
  budgets = tuple(int(value) for value in merge_manifest.get(
      'budgets', config.get('budgets', BUDGETS)
  ))
  if not budgets or budgets[0] != 0 or budgets[-1] != -1:
    raise ValueError('causal report budgets must start at zero and end unlimited.')
  if len(set(budgets)) != len(budgets):
    raise ValueError('causal report budgets must be unique.')
  configured_thresholds = config.get('thresholds')
  if configured_thresholds is None:
    scalar_threshold = float(config.get(
        'threshold', threshold_manifest['truncated_js_percentile_value']
    ))
    thresholds = validate_directional_thresholds({
        direction: scalar_threshold for direction in DIRECTIONS
    })
  else:
    thresholds = validate_directional_thresholds(configured_thresholds)
  directional_threshold_protocol = (
      config.get('threshold_protocol') == 'fixed_directional'
      or thresholds['forward'] != thresholds['reverse']
  )
  threshold_samples = int(threshold_manifest.get(
      'samples_per_document', REFERENCE_SAMPLES_PER_DOCUMENT
  ))
  if (
      threshold_samples < samples_per_document
      if directional_threshold_protocol
      else threshold_samples != samples_per_document
  ):
    raise ValueError('causal and threshold manifests disagree on sample count.')
  summary = summarize_causal_curves(
      frame,
      resamples=resamples,
      bootstrap_seed=bootstrap_seed,
      samples_per_document=samples_per_document,
      budgets=budgets,
  )
  summary_path = output_dir / 'causal_curve_summary.csv'
  summary.to_csv(summary_path, index=False, float_format='%.12g')

  endpoint_rows = summary[
      ((summary['direction'] == 'forward') & (summary['budget'] == 0))
      | ((summary['direction'] == 'reverse') & (summary['budget'] == 0))
  ]
  base = endpoint_rows[endpoint_rows['direction'] == 'forward'].iloc[0]
  grpo = endpoint_rows[endpoint_rows['direction'] == 'reverse'].iloc[0]
  if 'threshold' in frame.columns:
    for direction, threshold in thresholds.items():
      observed = frame.loc[
          frame['direction'] == direction, 'threshold'
      ].to_numpy(dtype=np.float64)
      if observed.size == 0 or not np.all(observed == threshold):
        raise ValueError(
            f'causal rows disagree with the {direction} threshold.'
        )

  table_columns = [
      'direction', 'budget_label', 'relaxed_score',
      'full_correct_accuracy', 'intervention_fraction', 'effective_fraction',
  ]
  table = summary[table_columns].copy()
  for column in table_columns[2:]:
    table[column] = table[column].map(lambda value: f'{100 * value:.2f}%')
  budget_protocol = (
      f'every integer intervention count from 0 through {budgets[-2]}, plus '
      'the unlimited endpoint'
      if budgets == dense_budgets(budgets[-2])
      else ', '.join(budget_label(value) for value in budgets)
  )
  dense_coverage = merge_manifest.get('dense_budget_coverage')
  coverage_note = ''
  if dense_coverage is not None:
    coverage_note = (
        ' The largest finite budget saturates '
        f'`{100 * float(dense_coverage["saturated_fraction"]):.2f}%` of '
        'unlimited trajectories; the unlimited endpoint is reported separately '
        'rather than being conflated with the finite cap.'
    )
  if directional_threshold_protocol:
    threshold_protocol = (
        'The fixed directional switch thresholds are '
        f'`epsilon_forward={thresholds["forward"]:.12g}` and '
        f'`epsilon_reverse={thresholds["reverse"]:.12g}`. The reference '
        'manifest p95 is retained only as provenance and is not used as the '
        'switching threshold.'
    )
  else:
    threshold_protocol = (
        'The switch threshold is the reference-trajectory 95th percentile '
        'of truncated JS: '
        f'`{thresholds["forward"]:.12g}`.'
    )
  reference_sample_note = ''
  if threshold_samples != samples_per_document:
    reference_sample_note = (
        f' It uses the zero-based first {samples_per_document} samples from '
        f'the complete audited {threshold_samples}-sample reference grid.'
    )
  markdown = f"""# ChartQAPro base-vs-GRPO causal cross-sampling report

This is the paper-style causal phase following [Sparse but Critical]({PAPER_URL}). It uses {samples_per_document} temperature-1, top-p-0.7 reference samples per held-out document, independently truncated and renormalized distributions, and online forward/reverse cross-sampling.{reference_sample_note} {threshold_protocol}

All uncertainty intervals are 95% percentile intervals from `{resamples:,}` paired bootstrap resamples clustered by the 389 source documents. Each resampled document carries all {samples_per_document} RNG-paired trajectories and all intervention budgets. The evaluated budget grid is {budget_protocol}.{coverage_note}

## Sampled endpoints

- Base primary (forward budget 0): relaxed score `{100 * base['relaxed_score']:.2f}%`; full-correct accuracy `{100 * base['full_correct_accuracy']:.2f}%`.
- Checkpoint-40 primary (reverse budget 0): relaxed score `{100 * grpo['relaxed_score']:.2f}%`; full-correct accuracy `{100 * grpo['full_correct_accuracy']:.2f}%`.
- These sampled endpoints are distinct from the deterministic greedy quick-report accuracies (base `23.65%`, checkpoint 40 `38.30%`).

## Curves

{table.to_markdown(index=False)}

Intervention fractions count all valid next-token decisions, including a decision that emits a stop token. Effective fractions exclude identity swaps where the independently sampled base and GRPO tokens agree.

The primary figure follows the paper's axes: the x-axis is the average
sequence-level effective percentage of resampled tokens, and the y-axis is
the average score in percentage points. Intervention budgets remain available
in the table and summary CSV, but are not used as the plot axis.
"""
  report_path = output_dir / 'causal_report.md'
  report_path.write_text(markdown, encoding='utf-8')

  figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
  metric_rows = (
      ('relaxed_score', 'Average Official Relaxed Score'),
      ('full_correct_accuracy', 'Average Full-Correct Accuracy'),
  )
  direction_columns = (
      ('forward', 'Forward Cross-Sampling', 'Base with GRPO Resampling'),
      ('reverse', 'Reverse Cross-Sampling', 'GRPO with Base Resampling'),
  )
  endpoint_lines = {
      'relaxed_score': (
          100 * float(base['relaxed_score']),
          100 * float(grpo['relaxed_score']),
      ),
      'full_correct_accuracy': (
          100 * float(base['full_correct_accuracy']),
          100 * float(grpo['full_correct_accuracy']),
      ),
  }
  for row_index, (metric, y_label) in enumerate(metric_rows):
    base_endpoint, grpo_endpoint = endpoint_lines[metric]
    for column_index, (direction, title, curve_label) in enumerate(
        direction_columns
    ):
      axis = axes[row_index, column_index]
      subset = summary[
          summary['direction'] == direction
      ].set_index('budget').loc[list(budgets)]
      # The paper plots sequence-level effective resampling percentage rather
      # than the maximum intervention count.  Both axes use percentage-point
      # units, matching Figures 7 and 8 while retaining our clustered CIs.
      x_values = 100 * subset['effective_fraction'].to_numpy(dtype=np.float64)
      values = 100 * subset[metric].to_numpy(dtype=np.float64)
      low = 100 * subset[f'{metric}_ci_low'].to_numpy(dtype=np.float64)
      high = 100 * subset[f'{metric}_ci_high'].to_numpy(dtype=np.float64)
      axis.plot(
          x_values, values, marker='o', linewidth=2.0,
          label=curve_label, color='#1f77b4',
      )
      axis.fill_between(
          x_values, low, high, alpha=0.16, color='#1f77b4',
          label='95% clustered bootstrap CI',
      )
      axis.axhline(
          base_endpoint, color='red', linewidth=2.0, linestyle=':',
          label=f'Base: {base_endpoint:.2f}%',
      )
      axis.axhline(
          grpo_endpoint, color='green', linewidth=2.0, linestyle='--',
          label=f'Checkpoint 40: {grpo_endpoint:.2f}%',
      )
      axis.set_title(title)
      axis.set_xlabel('Average Effective Percentage of Resampled Tokens')
      axis.set_ylabel(
          f'{y_label}\n({samples_per_document} samples per chart) [%]'
      )
      axis.set_xlim(left=0.0)
      axis.grid(alpha=0.30)
      axis.legend(fontsize=8, loc='best')
  figure.suptitle(
      'ChartQAPro Base-vs-GRPO Cross-Sampling', fontsize=15
  )
  png_path = output_dir / 'causal_curves.png'
  pdf_path = output_dir / 'causal_curves.pdf'
  figure.savefig(png_path, dpi=180)
  figure.savefig(
      pdf_path,
      metadata={'CreationDate': None, 'ModDate': None, 'Creator': 'qwen3vl'},
  )
  plt.close(figure)

  manifest = {
      'report_schema_version': 3 if directional_threshold_protocol else 2,
      'report_kind': 'chartqapro_paper_style_causal_cross_sampling',
      'causal_claims_allowed': True,
      'documents': EXPECTED_DOCUMENTS,
      'samples_per_document': samples_per_document,
      'reference_manifest_samples_per_document': threshold_samples,
      'budgets': list(budgets),
      'bootstrap_resamples': resamples,
      'bootstrap_seed': bootstrap_seed,
      'threshold_protocol': (
          'fixed_directional'
          if directional_threshold_protocol else 'reference_percentile'
      ),
      'reference_threshold_percentile': threshold_manifest['percentile'],
      'truncated_js_thresholds': thresholds,
      'figure_axis_spec': {
          'x': 'average_sequence_level_effective_resampled_tokens_percent',
          'y': 'average_score_percent',
          'paper_figures': [7, 8],
          'budget_is_axis': False,
      },
      'merge_manifest': dict(merge_manifest),
      'threshold_manifest': dict(threshold_manifest),
      'input_parquet_sha256': _sha256(causal_parquet),
      'artifacts_sha256': {
          path.name: _sha256(path)
          for path in (summary_path, report_path, png_path, pdf_path)
      },
  }
  if not directional_threshold_protocol:
    # Retain the audited v2 scalar fields for legacy report consumers.
    manifest['threshold_percentile'] = threshold_manifest['percentile']
    manifest['truncated_js_threshold'] = thresholds['forward']
  manifest_path = output_dir / 'causal_audit_manifest.json'
  _write_json(manifest_path, manifest)
  return manifest
