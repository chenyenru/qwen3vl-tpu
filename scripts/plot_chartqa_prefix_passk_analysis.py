#!/usr/bin/env python3
"""Plot corrected ChartQA prefix-any pass@k curves and their differences."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
import numpy as np


PASS_KS = (1, 3, 5, 10, 16, 32, 64)


def _load(paths: list[Path]) -> tuple[list[int], dict[int, dict[str, float]]]:
  rows = []
  for path in paths:
    with path.open(encoding='utf-8') as f:
      file_rows = list(csv.DictReader(f))
    if not file_rows:
      raise ValueError(f'{path} is empty')
    rows.extend(file_rows)
  rows.sort(key=lambda row: int(row['checkpoint_step']))
  steps = [int(row['checkpoint_step']) for row in rows]
  if len(steps) != len(set(steps)):
    raise ValueError(f'duplicate checkpoint steps across CSV inputs: {steps}')
  required = {
      *(f'pass@{k}' for k in PASS_KS),
      *(f'train_strict_pass@{k}' for k in PASS_KS),
      *(f'human_pass@{k}' for k in PASS_KS),
      *(f'augmented_pass@{k}' for k in PASS_KS),
      *(f'human_train_strict_pass@{k}' for k in PASS_KS),
      *(f'augmented_train_strict_pass@{k}' for k in PASS_KS),
  }
  missing = sorted(required.difference(rows[0]))
  if missing:
    raise ValueError(f'{path} is missing columns: {missing}')
  return steps, {
      int(row['checkpoint_step']): {
          key: float(value)
          for key, value in row.items()
          if key not in ('checkpoint_step', 'num_documents', 'num_completions')
      }
      for row in rows
  }


def _style_curve_axis(axis, title: str) -> None:
  axis.set_xscale('log', base=2)
  axis.set_xticks(PASS_KS, labels=[str(k) for k in PASS_KS])
  axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
  axis.grid(True, color='#d9d9d9', linewidth=0.8, alpha=0.8)
  axis.set_title(title, loc='left', fontweight='bold')
  axis.set_xlabel('Number of candidates, k')
  axis.set_ylabel('Questions solved')


def _annotated_delta_heatmap(
    axis,
    matrix: np.ndarray,
    steps: list[int],
    title: str,
    norm: TwoSlopeNorm,
):
  image = axis.imshow(
      matrix * 100,
      aspect='auto',
      interpolation='nearest',
      cmap='RdBu',
      norm=norm,
  )
  axis.set_title(title, loc='left', fontweight='bold')
  axis.set_xticks(range(len(PASS_KS)), labels=[str(k) for k in PASS_KS])
  axis.set_yticks(
      range(len(steps)),
      labels=['Base' if step == 0 else str(step) for step in steps],
  )
  axis.set_xlabel('Number of candidates, k')
  axis.set_ylabel('Optimizer update')
  for row in range(matrix.shape[0]):
    for column in range(matrix.shape[1]):
      value = matrix[row, column] * 100
      axis.text(
          column,
          row,
          f'{value:+.1f}',
          ha='center',
          va='center',
          fontsize=8.5,
          color='white' if abs(value) > 0.62 * norm.vmax else '#202020',
      )
  return image


def _save(fig, output: Path) -> None:
  output.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(output, dpi=220, bbox_inches='tight', facecolor='white')
  fig.savefig(output.with_suffix('.svg'), bbox_inches='tight', facecolor='white')


def _plot_overall(
    steps: list[int], metrics: dict[int, dict[str, float]], output: Path
) -> None:
  colors = plt.colormaps['viridis'](np.linspace(0.04, 0.96, len(steps)))
  fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))
  for axis, key_template, title in (
      (axes[0, 0], 'pass@{}', 'A  Relaxed scoring (±5%)'),
      (axes[0, 1], 'train_strict_pass@{}', 'B  Strict scoring (±1%)'),
  ):
    for color, step in zip(colors, steps):
      values = [metrics[step][key_template.format(k)] for k in PASS_KS]
      axis.plot(
          PASS_KS,
          values,
          marker='o',
          markersize=4.5,
          linewidth=2,
          color=color,
          label=str(step),
      )
    _style_curve_axis(axis, title)

  baseline = steps[0]
  baseline_name = 'base model' if baseline == 0 else f'update {baseline}'
  relaxed = np.asarray([
      [metrics[step][f'pass@{k}'] for k in PASS_KS] for step in steps
  ])
  strict = np.asarray([
      [metrics[step][f'train_strict_pass@{k}'] for k in PASS_KS]
      for step in steps
  ])
  relaxed_delta = relaxed - relaxed[0]
  strict_delta = strict - strict[0]
  limit = 100 * max(np.abs(relaxed_delta).max(), np.abs(strict_delta).max())
  norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
  image = _annotated_delta_heatmap(
      axes[1, 0],
      relaxed_delta,
      steps,
      f'C  Relaxed change vs. {baseline_name} (percentage points)',
      norm,
  )
  _annotated_delta_heatmap(
      axes[1, 1],
      strict_delta,
      steps,
      f'D  Strict change vs. {baseline_name} (percentage points)',
      norm,
  )
  colorbar_axis = fig.add_axes((0.925, 0.085, 0.014, 0.31))
  colorbar = fig.colorbar(image, cax=colorbar_axis)
  colorbar.set_label(f'Change from {baseline_name} (percentage points)')
  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(
      handles,
      ['Base' if step == 0 else str(step) for step in steps],
      title='Optimizer update',
      loc='upper center',
      bbox_to_anchor=(0.5, 0.935),
      ncol=len(steps),
      frameon=False,
  )
  fig.suptitle(
      'ChartQA empirical prefix-any pass@k: base vs. GRPO checkpoints',
      fontsize=17,
      fontweight='bold',
      y=0.985,
  )
  fig.text(
      0.5,
      0.012,
      'Each point asks whether any of the first k ordered candidates is '
      'correct; 2,500 questions per checkpoint.',
      ha='center',
      fontsize=10,
      color='#4a4a4a',
  )
  fig.subplots_adjust(
      top=0.86, right=0.90, bottom=0.07, hspace=0.34, wspace=0.22
  )
  _save(fig, output)
  plt.close(fig)


def _plot_split_gap(
    steps: list[int], metrics: dict[int, dict[str, float]], output: Path
) -> None:
  relaxed_gap = np.asarray([
      [
          metrics[step][f'augmented_pass@{k}']
          - metrics[step][f'human_pass@{k}']
          for k in PASS_KS
      ]
      for step in steps
  ])
  strict_gap = np.asarray([
      [
          metrics[step][f'augmented_train_strict_pass@{k}']
          - metrics[step][f'human_train_strict_pass@{k}']
          for k in PASS_KS
      ]
      for step in steps
  ])
  lower = 100 * min(relaxed_gap.min(), strict_gap.min())
  upper = 100 * max(relaxed_gap.max(), strict_gap.max())
  fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout='constrained')
  images = []
  for axis, matrix, title in (
      (axes[0], relaxed_gap, 'Relaxed: augmented minus human'),
      (axes[1], strict_gap, 'Strict: augmented minus human'),
  ):
    image = axis.imshow(
        matrix * 100,
        aspect='auto',
        interpolation='nearest',
        cmap='magma',
        vmin=lower,
        vmax=upper,
    )
    images.append(image)
    axis.set_title(title, loc='left', fontweight='bold')
    axis.set_xticks(range(len(PASS_KS)), labels=[str(k) for k in PASS_KS])
    axis.set_yticks(
        range(len(steps)),
        labels=['Base' if step == 0 else str(step) for step in steps],
    )
    axis.set_xlabel('Number of candidates, k')
    axis.set_ylabel('Optimizer update')
    for row in range(matrix.shape[0]):
      for column in range(matrix.shape[1]):
        value = matrix[row, column] * 100
        axis.text(
            column,
            row,
            f'{value:.1f}',
            ha='center',
            va='center',
            fontsize=9,
            color='white' if value < (lower + upper) / 2 else '#181818',
        )
  colorbar = fig.colorbar(images[0], ax=axes, shrink=0.9, pad=0.025)
  colorbar.set_label('Augmented advantage (percentage points)')
  fig.suptitle(
      'ChartQA split gap under empirical prefix-any pass@k',
      fontsize=17,
      fontweight='bold',
  )
  _save(fig, output)
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--csv',
      action='append',
      type=Path,
      required=True,
      help='Metrics CSV; repeat to combine a separate base-model evaluation.',
  )
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--split-output', type=Path)
  args = parser.parse_args()
  steps, metrics = _load(args.csv)
  split_output = args.split_output or args.output.with_name(
      f'{args.output.stem}_split_gap{args.output.suffix}'
  )
  _plot_overall(steps, metrics, args.output)
  _plot_split_gap(steps, metrics, split_output)
  print(args.output)
  print(args.output.with_suffix('.svg'))
  print(split_output)
  print(split_output.with_suffix('.svg'))


if __name__ == '__main__':
  main()
