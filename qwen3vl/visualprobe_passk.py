"""Pure helpers for resumable VisualProbe generation before judge scoring."""

from __future__ import annotations

from typing import Any, Iterable

from qwen3vl import chartqa_passk


METRIC_SEMANTICS = 'vero_visualprobe_hard_reasoning_unjudged_v1'

shard_doc_ids = chartqa_passk.shard_doc_ids
worker_shard_ids = chartqa_passk.worker_shard_ids
candidate_seed = chartqa_passk.candidate_seed
trim_completion_tokens = chartqa_passk.trim_completion_tokens
right_pad_completion_tokens = chartqa_passk.right_pad_completion_tokens


def extract_answer(completion: str) -> str:
  return chartqa_passk.extract_lmms_final_answer(completion)


def document_metrics() -> dict[str, float]:
  """VisualProbe's semantic judge is deliberately a separate phase."""
  return {}


def aggregate_documents(documents: Iterable[dict[str, Any]]) -> dict[str, Any]:
  return chartqa_passk.aggregate_documents(documents)


def merge_aggregate_summaries(
    summaries: Iterable[dict[str, Any]],
) -> dict[str, Any]:
  return chartqa_passk.merge_aggregate_summaries(summaries)
