#!/usr/bin/env python3
"""Plot relaxed and strict ChartQA pass@k curves across checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


PASS_KS = (1, 3, 5, 10, 16, 32, 64)
METRIC_SEMANTICS = 'codex_unbiased_v1'


def _parse_steps(value: str) -> list[int]:
  steps = [int(part.strip()) for part in value.split(',') if part.strip()]
  if not steps:
    raise argparse.ArgumentTypeError('at least one checkpoint step is required')
  return steps


def _load_metrics(results_root: Path, step: int) -> dict[str, float]:
  step_dir = results_root / f'step_{step:04d}'
  corrected_path = step_dir / 'merged_results_codex_unbiased_v1.json'
  path = (
      corrected_path
      if corrected_path.is_file()
      else step_dir / 'merged_results.json'
  )
  with path.open(encoding='utf-8') as f:
    result = json.load(f)
  if result.get('checkpoint_step') != step:
    raise ValueError(
        f'{path} reports checkpoint_step={result.get("checkpoint_step")}, '
        f'expected {step}'
    )
  if result.get('metric_semantics') != METRIC_SEMANTICS:
    raise ValueError(
        f'{path} uses metric_semantics={result.get("metric_semantics")!r}; '
        f'expected {METRIC_SEMANTICS!r}'
    )
  if result.get('num_documents') != 2500 or result.get('num_completions') != 160000:
    raise ValueError(f'{path} does not contain a complete pass@64 evaluation')
  metrics = result['metrics']
  required = {
      *(f'pass@{k}' for k in PASS_KS),
      *(f'train_strict_pass@{k}' for k in PASS_KS),
  }
  missing = sorted(required.difference(metrics))
  if missing:
    raise ValueError(f'{path} is missing metrics: {missing}')
  return metrics


def _parse_step_root(value: str) -> tuple[int, Path]:
  step_text, separator, path_text = value.partition('=')
  if not separator or not step_text.strip() or not path_text.strip():
    raise argparse.ArgumentTypeError('step root must have the form STEP=PATH')
  try:
    step = int(step_text)
  except ValueError as error:
    raise argparse.ArgumentTypeError(f'invalid step in {value!r}') from error
  return step, Path(path_text).expanduser()


def _step_label(step: int) -> str:
  return 'Base (update 0)' if step == 0 else f'Update {step}'


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--results-root', type=Path, required=True)
  parser.add_argument(
      '--step-root',
      action='append',
      type=_parse_step_root,
      default=[],
      metavar='STEP=PATH',
      help='Read one step from a different result root, e.g. step 0.',
  )
  parser.add_argument(
      '--steps',
      type=_parse_steps,
      default=_parse_steps('224,448,672,896,1120,1344,1568,1760'),
  )
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument(
      '--heatmap-output',
      type=Path,
      help='Defaults to OUTPUT with "_heatmap" appended to its stem.',
  )
  args = parser.parse_args()

  root_overrides = dict(args.step_root)
  by_step = {
      step: _load_metrics(root_overrides.get(step, args.results_root), step)
      for step in args.steps
  }
  colors = plt.colormaps['viridis'](
      [index / max(len(args.steps) - 1, 1) for index in range(len(args.steps))]
  )

  plt.rcParams.update({
      'axes.spines.top': False,
      'axes.spines.right': False,
      'axes.titleweight': 'bold',
      'font.size': 11,
  })
  fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), sharex=True)
  panels = (
      ('pass@{}', 'Relaxed ChartQA (±5%)'),
      ('train_strict_pass@{}', 'Training-strict ChartQA (±1%)'),
  )

  all_handles = []
  for axis, (key_template, title) in zip(axes, panels):
    values_for_limits = []
    for color, step in zip(colors, args.steps):
      values = [by_step[step][key_template.format(k)] for k in PASS_KS]
      values_for_limits.extend(values)
      (line,) = axis.plot(
          PASS_KS,
          values,
          color=color,
          marker='o',
          markersize=5,
          linewidth=2,
          label=_step_label(step),
      )
      if axis is axes[0]:
        all_handles.append(line)

    lower = min(values_for_limits)
    upper = max(values_for_limits)
    padding = max((upper - lower) * 0.12, 0.01)
    axis.set_ylim(max(0, lower - padding), min(1, upper + padding))
    axis.set_xscale('log', base=2)
    axis.set_xticks(PASS_KS, labels=[str(k) for k in PASS_KS])
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.grid(True, which='major', color='#d8d8d8', linewidth=0.8, alpha=0.8)
    axis.set_title(title, pad=12)
    axis.set_xlabel('k (sampled completions per question)')
  axes[0].set_ylabel('Pass rate')

  fig.suptitle(
      'Qwen3-VL-8B: base model vs. GRPO ChartQA pass@k',
      fontsize=16,
      fontweight='bold',
      y=0.98,
  )
  fig.legend(
      handles=all_handles,
      labels=[handle.get_label() for handle in all_handles],
      loc='lower center',
      ncol=4,
      frameon=False,
      bbox_to_anchor=(0.5, 0.01),
  )
  fig.tight_layout(rect=(0, 0.10, 1, 0.94))

  args.output.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.output, dpi=180, bbox_inches='tight')
  svg_path = args.output.with_suffix('.svg')
  fig.savefig(svg_path, bbox_inches='tight')
  print(args.output)
  print(svg_path)

  heatmap_output = args.heatmap_output or args.output.with_name(
      f'{args.output.stem}_heatmap{args.output.suffix}'
  )
  relaxed = np.asarray([
      [by_step[step][f'pass@{k}'] for step in args.steps] for k in PASS_KS
  ])
  strict = np.asarray([
      [by_step[step][f'train_strict_pass@{k}'] for step in args.steps]
      for k in PASS_KS
  ])
  color_min = float(min(relaxed.min(), strict.min()))
  color_max = float(max(relaxed.max(), strict.max()))

  heatmap_fig, heatmap_axes = plt.subplots(
      1, 2, figsize=(16, 7.6), sharex=True, sharey=True, layout='constrained'
  )
  heatmap_panels = (
      (relaxed, 'Relaxed ChartQA (±5%)'),
      (strict, 'Training-strict ChartQA (±1%)'),
  )
  image = None
  for axis, (matrix, title) in zip(heatmap_axes, heatmap_panels):
    image = axis.imshow(
        matrix,
        origin='lower',
        aspect='auto',
        interpolation='nearest',
        cmap='viridis',
        vmin=color_min,
        vmax=color_max,
    )
    axis.set_title(title, pad=12)
    axis.set_xlabel('Optimizer update')
    axis.set_xticks(
        range(len(args.steps)),
        labels=['Base' if step == 0 else str(step) for step in args.steps],
    )
    axis.set_yticks(range(len(PASS_KS)), labels=[str(k) for k in PASS_KS])
    axis.tick_params(axis='x', rotation=45)
    for row in range(matrix.shape[0]):
      for column in range(matrix.shape[1]):
        value = float(matrix[row, column])
        normalized = (value - color_min) / (color_max - color_min)
        axis.text(
            column,
            row,
            f'{100 * value:.1f}',
            ha='center',
            va='center',
            color='black' if normalized > 0.58 else 'white',
            fontsize=9,
            fontweight='bold',
        )
  heatmap_axes[0].set_ylabel('k (sampled completions per question)')
  heatmap_fig.suptitle(
      'Qwen3-VL-8B: base model vs. GRPO pass@k across training',
      fontsize=16,
      fontweight='bold',
      y=1.04,
  )
  assert image is not None
  colorbar = heatmap_fig.colorbar(
      image,
      ax=heatmap_axes,
      location='right',
      fraction=0.035,
      pad=0.03,
  )
  colorbar.set_label('Pass rate')
  colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
  heatmap_output.parent.mkdir(parents=True, exist_ok=True)
  heatmap_fig.savefig(heatmap_output, dpi=180, bbox_inches='tight')
  heatmap_svg_path = heatmap_output.with_suffix('.svg')
  heatmap_fig.savefig(heatmap_svg_path, bbox_inches='tight')
  print(heatmap_output)
  print(heatmap_svg_path)


if __name__ == '__main__':
  main()
