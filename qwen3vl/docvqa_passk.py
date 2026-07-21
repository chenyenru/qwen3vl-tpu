"""Deterministic helpers for resumable DocVQA ANLS/pass@k evaluation."""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

from qwen3vl import chartqa_passk


PASS_K_VALUES = chartqa_passk.PASS_K_VALUES
METRIC_SEMANTICS = 'docvqa_codex_unbiased_v1'

# Sharding, retry-stable trajectory identifiers, and Tunix-compatible token
# accounting are task-independent.
shard_doc_ids = chartqa_passk.shard_doc_ids
worker_shard_ids = chartqa_passk.worker_shard_ids
candidate_seed = chartqa_passk.candidate_seed
trim_completion_tokens = chartqa_passk.trim_completion_tokens
right_pad_completion_tokens = chartqa_passk.right_pad_completion_tokens


def extract_answer(response: str) -> str:
  """Extracts the final answer using the lmms-eval DocVQA convention."""
  response = str(response)
  matches = re.findall(r'<answer>(.*?)</answer>', response, flags=re.DOTALL)
  if matches:
    return matches[-1].strip()
  if '</think>' in response:
    return response.rsplit('</think>', 1)[-1].strip()
  return response.strip()


def levenshtein_distance(left: str, right: str) -> int:
  """Computes edit distance with O(min(len(left), len(right))) memory."""
  if len(left) > len(right):
    left, right = right, left
  distances = list(range(len(left) + 1))
  for row, right_char in enumerate(right, start=1):
    next_distances = [row]
    for column, left_char in enumerate(left, start=1):
      substitution = distances[column - 1] + (left_char != right_char)
      next_distances.append(min(
          substitution,
          distances[column] + 1,
          next_distances[-1] + 1,
      ))
    distances = next_distances
  return distances[-1]


def _normalize_answer(value: str) -> str:
  return ' '.join(str(value).strip().lower().split())


def anls_score(
    completion: str, references: Sequence[str], threshold: float = 0.5
) -> float:
  """Returns official thresholded ANLS against the best reference answer."""
  if not references:
    raise ValueError('DocVQA requires at least one reference answer.')
  prediction = _normalize_answer(extract_answer(completion))
  similarities = []
  for reference in references:
    normalized_reference = _normalize_answer(reference)
    length = max(len(normalized_reference), len(prediction))
    similarity = (
        1.0
        if length == 0
        else 1.0 - levenshtein_distance(normalized_reference, prediction) / length
    )
    similarities.append(similarity)
  score = max(similarities)
  return float(score if score >= threshold else 0.0)


def expected_best_at_k(scores: Sequence[float], k: int) -> float:
  """Returns the mean best ANLS over all size-``k`` candidate subsets."""
  values = sorted(float(score) for score in scores)
  n = len(values)
  if not 1 <= k <= n:
    raise ValueError(f'k must be in [1, {n}]; got {k}.')
  subset_count = math.comb(n, k)
  return sum(
      value * math.comb(index, k - 1) / subset_count
      for index, value in enumerate(values)
      if index >= k - 1
  )


def document_metrics(scores: Sequence[float]) -> dict[str, float]:
  """Builds order-invariant ANLS and Codex/HumanEval pass@k metrics."""
  if not scores:
    raise ValueError('at least one completion is required.')
  values = [float(score) for score in scores]
  metrics = {'anls': sum(values) / len(values)}
  correct = [score > 0.0 for score in values]
  for k in PASS_K_VALUES:
    if k <= len(values):
      metrics[f'anls@{k}'] = expected_best_at_k(values, k)
      metrics[f'pass@{k}'] = chartqa_passk.calculate_pass_at_k(correct, k)
  return metrics


def rescore_document(document: dict) -> dict:
  references = document.get('answers') or document.get('labels') or ()
  rescored = dict(document)
  candidates = []
  scores = []
  for candidate in document.get('candidates', ()):
    candidate = dict(candidate)
    score = anls_score(candidate['text'], references)
    candidate['parsed_answer'] = extract_answer(candidate['text'])
    candidate['anls_score'] = score
    candidate['correct'] = score > 0.0
    candidates.append(candidate)
    scores.append(score)
  if not candidates:
    raise ValueError('stored document has no candidates to rescore.')
  rescored['candidates'] = candidates
  rescored['metrics'] = document_metrics(scores)
  return rescored


def aggregate_documents(documents: Iterable[dict]) -> dict:
  documents = list(documents)
  if not documents:
    raise ValueError('cannot aggregate an empty document collection.')
  metric_keys = sorted(documents[0]['metrics'])
  metric_sums = {key: 0.0 for key in metric_keys}
  totals = {
      'num_completions': 0,
      'completion_tokens': 0,
      'terminated_completions': 0,
      'truncated_completions': 0,
  }
  seen = set()
  for document in documents:
    doc_id = int(document['doc_id'])
    if doc_id in seen:
      raise ValueError(f'duplicate doc_id {doc_id}.')
    seen.add(doc_id)
    if sorted(document['metrics']) != metric_keys:
      raise ValueError(f'metric keys differ for doc_id {doc_id}.')
    for key in metric_keys:
      value = float(document['metrics'][key])
      if not math.isfinite(value):
        raise ValueError(f'non-finite metric {key} for doc_id {doc_id}.')
      metric_sums[key] += value
    for candidate in document['candidates']:
      totals['num_completions'] += 1
      totals['completion_tokens'] += int(candidate['token_count'])
      totals['terminated_completions'] += int(bool(candidate['terminated']))
      totals['truncated_completions'] += int(bool(candidate['truncated']))
  count = len(documents)
  return {
      'num_documents': count,
      'metrics': {key: metric_sums[key] / count for key in metric_keys},
      **totals,
  }


def merge_aggregate_summaries(summaries: Iterable[dict]) -> dict:
  summaries = list(summaries)
  if not summaries:
    raise ValueError('cannot merge an empty summary collection.')
  metric_keys = sorted(summaries[0]['metrics'])
  metric_sums = {key: 0.0 for key in metric_keys}
  totals = {
      'num_completions': 0,
      'completion_tokens': 0,
      'terminated_completions': 0,
      'truncated_completions': 0,
  }
  seen = set()
  total_docs = 0
  for summary in summaries:
    if sorted(summary['metrics']) != metric_keys:
      raise ValueError('shard metric keys differ.')
    doc_ids = {int(value) for value in summary['doc_ids']}
    duplicate = seen.intersection(doc_ids)
    if duplicate:
      raise ValueError(f'duplicate doc ids across shards: {sorted(duplicate)}')
    seen.update(doc_ids)
    count = int(summary['num_documents'])
    if count != len(doc_ids):
      raise ValueError(f'summary doc count {count} != doc_ids count {len(doc_ids)}.')
    total_docs += count
    for key in metric_keys:
      metric_sums[key] += float(summary['metrics'][key]) * count
    for key in totals:
      totals[key] += int(summary[key])
  if total_docs < 1:
    raise ValueError('merged summaries contain no documents.')
  return {
      'num_documents': total_docs,
      'doc_ids': sorted(seen),
      'metrics': {key: metric_sums[key] / total_docs for key in metric_keys},
      **totals,
  }
