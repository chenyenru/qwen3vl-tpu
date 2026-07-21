#!/usr/bin/env python3
"""Rescore stored ChartQA candidates with empirical prefix-any pass@k."""

from __future__ import annotations

import argparse
from concurrent import futures
import csv
import json
from pathlib import Path
from typing import Any

from qwen3vl import chartqa_passk


def _read_shard(path: Path, checkpoint_step: int, num_candidates: int) -> list[dict]:
  documents = []
  with path.open(encoding='utf-8') as f:
    for line in f:
      if not line.strip():
        continue
      stored = json.loads(line)
      if int(stored['checkpoint_step']) != checkpoint_step:
        raise ValueError(
            f'{path}: checkpoint {stored["checkpoint_step"]} != '
            f'{checkpoint_step}'
        )
      candidates = stored['candidates']
      if len(candidates) != num_candidates:
        raise ValueError(
            f'{path}: doc {stored["doc_id"]} has {len(candidates)} candidates'
        )
      candidate_indices = [int(row['candidate_index']) for row in candidates]
      if candidate_indices != list(range(num_candidates)):
        raise ValueError(
            f'{path}: doc {stored["doc_id"]} candidate order is invalid'
        )
      rescored = chartqa_passk.rescore_document(stored)
      # Retain only fields consumed by aggregate_documents. Avoid keeping the
      # generated text and token arrays for all 160,000 candidates in memory.
      documents.append({
          'doc_id': int(rescored['doc_id']),
          'split': rescored['split'],
          'metrics': rescored['metrics'],
          'candidates': [
              {
                  'token_count': int(row['token_count']),
                  'terminated': bool(row['terminated']),
                  'truncated': bool(row['truncated']),
              }
              for row in candidates
          ],
      })
  return documents


def _write_json(path: Path, value: Any) -> None:
  temporary = path.with_suffix(path.suffix + '.tmp')
  with temporary.open('w', encoding='utf-8') as f:
    json.dump(value, f, indent=2, sort_keys=True)
    f.write('\n')
  temporary.replace(path)


def _rescore_step(
    root: Path, checkpoint_step: int, num_candidates: int, read_workers: int
) -> dict:
  step_dir = root / f'step_{checkpoint_step:04d}'
  result_paths = sorted(step_dir.glob('shard_*/results.jsonl'))
  if not result_paths:
    raise FileNotFoundError(f'no shard results found under {step_dir}')
  with futures.ThreadPoolExecutor(max_workers=read_workers) as pool:
    shard_documents = list(pool.map(
        lambda path: _read_shard(path, checkpoint_step, num_candidates),
        result_paths,
    ))
  documents = [document for shard in shard_documents for document in shard]
  aggregate = chartqa_passk.aggregate_documents(documents)
  aggregate.update({
      'checkpoint_step': checkpoint_step,
      'doc_ids': sorted(int(document['doc_id']) for document in documents),
      'metric_semantics': chartqa_passk.METRIC_SEMANTICS,
      'num_candidates': num_candidates,
      'num_shards': len(result_paths),
      'source_root': str(root),
  })
  if aggregate['doc_ids'] != list(range(aggregate['num_documents'])):
    raise ValueError(
        f'step {checkpoint_step}: document IDs are not exactly contiguous'
    )
  expected_completions = aggregate['num_documents'] * num_candidates
  if aggregate['num_completions'] != expected_completions:
    raise ValueError(
        f'step {checkpoint_step}: {aggregate["num_completions"]} completions '
        f'!= {expected_completions}'
    )
  _write_json(step_dir / 'merged_results_prefix_any_v1.json', aggregate)
  return aggregate


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  parser.add_argument(
      '--steps', default='224,448,672,896,1120,1344,1568,1760'
  )
  parser.add_argument('--num-candidates', type=int, default=64)
  parser.add_argument('--read-workers', type=int, default=16)
  parser.add_argument('--csv-output', type=Path, required=True)
  return parser.parse_args()


def main() -> None:
  args = _parse_args()
  steps = [int(value) for value in args.steps.split(',') if value]
  results = [
      _rescore_step(
          args.root, step, args.num_candidates, args.read_workers
      )
      for step in steps
  ]
  metric_keys = [
      *(f'pass@{k}' for k in chartqa_passk.PASS_K_VALUES),
      *(f'train_strict_pass@{k}' for k in chartqa_passk.PASS_K_VALUES),
  ]
  split_metric_keys = [
      f'{split}_{metric}'
      for split in ('human', 'augmented')
      for metric in metric_keys
  ]
  args.csv_output.parent.mkdir(parents=True, exist_ok=True)
  with args.csv_output.open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            'checkpoint_step',
            'num_documents',
            'num_completions',
            *metric_keys,
            *split_metric_keys,
        ],
    )
    writer.writeheader()
    for result in results:
      row = {
          'checkpoint_step': result['checkpoint_step'],
          'num_documents': result['num_documents'],
          'num_completions': result['num_completions'],
          **{key: result['metrics'][key] for key in metric_keys},
      }
      for split in ('human', 'augmented'):
        row.update({
            f'{split}_{key}': result['split_metrics'][split][key]
            for key in metric_keys
        })
      writer.writerow(row)


if __name__ == '__main__':
  main()
