"""Pure helpers for resumable vanilla ChartQA pass@k evaluation.

The hardware evaluator lives in ``scripts/eval_chartqa_vanilla_passk.py``.
This module intentionally contains only deterministic, CPU-testable logic:
shard ownership, candidate seeds, answer scoring, token trimming, and metric
aggregation.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

import numpy as np

from qwen3vl.reward_fn import chartqa as chartqa_reward


PASS_K_VALUES = (1, 3, 5, 10, 16, 32, 64)
METRIC_SEMANTICS = 'codex_unbiased_v1'


def shard_doc_ids(num_docs: int, total_shards: int, shard_id: int) -> list[int]:
  """Returns stable round-robin document ids for one logical shard."""
  if num_docs < 0:
    raise ValueError(f'num_docs must be non-negative; got {num_docs}.')
  if total_shards < 1:
    raise ValueError(f'total_shards must be positive; got {total_shards}.')
  if not 0 <= shard_id < total_shards:
    raise ValueError(
        f'shard_id must be in [0, {total_shards}); got {shard_id}.'
    )
  return list(range(shard_id, num_docs, total_shards))


def worker_shard_ids(
    total_shards: int, worker_index: int, worker_count: int
) -> list[int]:
  """Returns the logical shards owned by one standalone TPU worker."""
  if worker_count < 1:
    raise ValueError(f'worker_count must be positive; got {worker_count}.')
  if not 0 <= worker_index < worker_count:
    raise ValueError(
        f'worker_index must be in [0, {worker_count}); got {worker_index}.'
    )
  return list(range(worker_index, total_shards, worker_count))


def candidate_seed(checkpoint_step: int, doc_id: int, candidate_index: int) -> int:
  """Builds a stable uint32 seed independent of workers and retry order."""
  payload = f'{checkpoint_step}:{doc_id}:{candidate_index}'.encode('ascii')
  digest = hashlib.blake2s(payload, digest_size=4).digest()
  return int.from_bytes(digest, byteorder='little', signed=False)


def trim_completion_tokens(
    token_row: Sequence[int], pad_id: int, eos_id: int
) -> tuple[list[int], bool]:
  """Trims at first EOS/pad and reports whether EOS was observed.

  This mirrors Tunix's completion debug/length convention while retaining the
  raw sampler row separately in the evaluation record.
  """
  trimmed = []
  terminated = False
  for token in np.asarray(token_row, dtype=np.int64).reshape(-1):
    value = int(token)
    if value == eos_id:
      terminated = True
      break
    if value == pad_id:
      break
    trimmed.append(value)
  return trimmed, terminated


def right_pad_completion_tokens(
    token_row: Sequence[int], target_length: int, pad_id: int
) -> list[int]:
  """Right-pads a completion exactly as Tunix does for metric tensors."""
  values = [int(x) for x in np.asarray(token_row).reshape(-1)]
  if len(values) > target_length:
    raise ValueError(
        f'completion length {len(values)} exceeds target {target_length}.'
    )
  return values + [int(pad_id)] * (target_length - len(values))


def score_completions(
    completions: Sequence[str], labels: Sequence[str]
) -> tuple[list[bool], list[bool]]:
  """Returns canonical ChartQA (5%) and training-strict (1%) correctness."""
  repeated_labels = [list(labels)] * len(completions)
  prompts = [''] * len(completions)
  standard = chartqa_reward.check_answer(
      prompts=prompts,
      completions=list(completions),
      label=repeated_labels,
      rel_tol=0.05,
  )
  strict = chartqa_reward.check_answer(
      prompts=prompts,
      completions=list(completions),
      label=repeated_labels,
      rel_tol=0.01,
  )
  return [bool(x) for x in standard], [bool(x) for x in strict]


def calculate_pass_at_k(correct: Sequence[bool], k: int) -> float:
  """Returns the Codex/HumanEval unbiased pass@k estimate.

  Given ``n`` sampled candidates and ``c`` correct candidates, this computes
  ``1 - C(n - c, k) / C(n, k)`` using the numerically stable product form from
  Chen et al., *Evaluating Large Language Models Trained on Code*.
  """
  n = len(correct)
  if not 1 <= k <= n:
    raise ValueError(f'k must be in [1, {n}]; got {k}.')
  c = sum(bool(value) for value in correct)
  if n - c < k:
    return 1.0
  return 1.0 - math.prod(
      1.0 - k / denominator
      for denominator in range(n - c + 1, n + 1)
  )


def document_metrics(
    standard_correct: Sequence[bool], strict_correct: Sequence[bool]
) -> dict[str, float]:
  """Builds pass@k metrics for one ChartQA document."""
  if len(standard_correct) != len(strict_correct):
    raise ValueError('standard and strict candidate counts differ.')
  n = len(standard_correct)
  if n < 1:
    raise ValueError('at least one completion is required.')
  relaxed_pass1 = calculate_pass_at_k(standard_correct, 1)
  strict_pass1 = calculate_pass_at_k(strict_correct, 1)
  metrics = {
      'relaxed_overall': relaxed_pass1,
      'train_strict_overall': strict_pass1,
  }
  for k in PASS_K_VALUES:
    if k <= n:
      metrics[f'pass@{k}'] = calculate_pass_at_k(standard_correct, k)
      metrics[f'train_strict_pass@{k}'] = calculate_pass_at_k(
          strict_correct, k
      )
  return metrics


def rescore_document(document: dict) -> dict:
  """Recomputes a stored document's metrics from its candidate outcomes."""
  candidates = document.get('candidates', ())
  if not candidates:
    raise ValueError('stored document has no candidates to rescore.')
  standard_correct = [
      bool(candidate['standard_correct']) for candidate in candidates
  ]
  strict_correct = [
      bool(candidate['train_strict_correct']) for candidate in candidates
  ]
  rescored = dict(document)
  rescored['metrics'] = document_metrics(standard_correct, strict_correct)
  return rescored


def aggregate_documents(documents: Iterable[dict]) -> dict:
  """Aggregates document-level values without averaging shard averages."""
  documents = list(documents)
  if not documents:
    raise ValueError('cannot aggregate an empty document collection.')

  metric_keys = sorted(documents[0]['metrics'])
  split_names = ('human', 'augmented')
  sums = {key: 0.0 for key in metric_keys}
  split_sums = {
      split: {key: 0.0 for key in metric_keys} for split in split_names
  }
  split_counts = {split: 0 for split in split_names}
  completion_count = 0
  completion_tokens = 0
  terminated_count = 0
  truncated_count = 0

  seen_doc_ids = set()
  for doc in documents:
    doc_id = int(doc['doc_id'])
    if doc_id in seen_doc_ids:
      raise ValueError(f'duplicate doc_id {doc_id}.')
    seen_doc_ids.add(doc_id)
    if sorted(doc['metrics']) != metric_keys:
      raise ValueError(f'metric keys differ for doc_id {doc_id}.')
    split = str(doc['split'])
    if split not in split_sums:
      raise ValueError(f'unknown ChartQA split {split!r}.')
    split_counts[split] += 1
    for key in metric_keys:
      value = float(doc['metrics'][key])
      if not math.isfinite(value):
        raise ValueError(f'non-finite metric {key} for doc_id {doc_id}.')
      sums[key] += value
      split_sums[split][key] += value
    for candidate in doc['candidates']:
      completion_count += 1
      completion_tokens += int(candidate['token_count'])
      terminated_count += int(bool(candidate['terminated']))
      truncated_count += int(bool(candidate['truncated']))

  count = len(documents)
  result = {
      'num_documents': count,
      'num_completions': completion_count,
      'completion_tokens': completion_tokens,
      'terminated_completions': terminated_count,
      'truncated_completions': truncated_count,
      'metrics': {key: sums[key] / count for key in metric_keys},
      'split_counts': split_counts,
      'split_metrics': {},
  }
  for split in split_names:
    split_count = split_counts[split]
    result['split_metrics'][split] = {
        key: (
            split_sums[split][key] / split_count
            if split_count
            else None
        )
        for key in metric_keys
    }
  return result


def merge_aggregate_summaries(summaries: Iterable[dict]) -> dict:
  """Merges shard summaries using document-count-weighted reductions."""
  summaries = list(summaries)
  if not summaries:
    raise ValueError('cannot merge an empty summary collection.')
  metric_keys = sorted(summaries[0]['metrics'])
  seen_doc_ids = set()
  total_docs = 0
  metric_sums = {key: 0.0 for key in metric_keys}
  split_counts = {'human': 0, 'augmented': 0}
  split_metric_sums = {
      split: {key: 0.0 for key in metric_keys} for split in split_counts
  }
  totals = {
      'num_completions': 0,
      'completion_tokens': 0,
      'terminated_completions': 0,
      'truncated_completions': 0,
  }
  for summary in summaries:
    if sorted(summary['metrics']) != metric_keys:
      raise ValueError('shard metric keys differ.')
    doc_ids = {int(x) for x in summary['doc_ids']}
    duplicate = seen_doc_ids.intersection(doc_ids)
    if duplicate:
      raise ValueError(f'duplicate doc ids across shards: {sorted(duplicate)}')
    seen_doc_ids.update(doc_ids)
    doc_count = int(summary['num_documents'])
    if doc_count != len(doc_ids):
      raise ValueError(
          f'summary doc count {doc_count} != doc_ids count {len(doc_ids)}.'
      )
    total_docs += doc_count
    for key in metric_keys:
      metric_sums[key] += float(summary['metrics'][key]) * doc_count
    for split in split_counts:
      split_count = int(summary['split_counts'][split])
      split_counts[split] += split_count
      for key in metric_keys:
        value = summary['split_metrics'][split][key]
        if split_count and value is None:
          raise ValueError(f'missing {split} metric {key}.')
        if value is not None:
          split_metric_sums[split][key] += float(value) * split_count
    for key in totals:
      totals[key] += int(summary[key])

  if total_docs < 1:
    raise ValueError('merged summaries contain no documents.')
  result = {
      'num_documents': total_docs,
      'doc_ids': sorted(seen_doc_ids),
      'metrics': {
          key: metric_sums[key] / total_docs for key in metric_keys
      },
      'split_counts': split_counts,
      'split_metrics': {},
      **totals,
  }
  for split, split_count in split_counts.items():
    result['split_metrics'][split] = {
        key: (
            split_metric_sums[split][key] / split_count
            if split_count
            else None
        )
        for key in metric_keys
    }
  return result
