"""Pure helpers for VERO-compatible ChartQAPro evaluation.

The prompt, final-answer extraction, and relaxed scorer are imported from the
pinned VERO evaluator so training, held-out accuracy, token-shift analysis,
and cross-sampling use one task contract.
"""

from __future__ import annotations

import math
from typing import Sequence

from lmms_eval.tasks.chartqa_pro import utils as chartqapro_utils

from qwen3vl import chartqa_passk


PASS_K_VALUES = chartqa_passk.PASS_K_VALUES
METRIC_SEMANTICS = 'vero_chartqapro_reasoning_samplingq3_relaxed_v1'

shard_doc_ids = chartqa_passk.shard_doc_ids
worker_shard_ids = chartqa_passk.worker_shard_ids
candidate_seed = chartqa_passk.candidate_seed
trim_completion_tokens = chartqa_passk.trim_completion_tokens
right_pad_completion_tokens = chartqa_passk.right_pad_completion_tokens
calculate_pass_at_k = chartqa_passk.calculate_pass_at_k
aggregate_documents = chartqa_passk.aggregate_documents
merge_aggregate_summaries = chartqa_passk.merge_aggregate_summaries


def render_question(document: dict) -> str:
  """Render the exact VERO reasoning prompt for one task document."""
  return chartqapro_utils.chartqa_pro_doc_to_text_alt(
      document, {'pre_prompt': '', 'post_prompt': ''}
  )


def render_prompt(processor, question: str) -> str:
  """Render the user-only Qwen chat prompt used by the held-out evaluation."""
  return processor.apply_chat_template(
      [{
          'role': 'user',
          'content': [
              {'type': 'image'},
              {'type': 'text', 'text': question},
          ],
      }],
      tokenize=False,
      add_generation_prompt=True,
  )


def score_completion(completion: str, document: dict) -> tuple[str, float]:
  """Extract VERO's final answer and return its relaxed task score."""
  from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer

  parsed_answer = extract_final_answer(completion)
  score = chartqapro_utils.relaxed_correctness(
      parsed_answer, document['Answer'], doc=document
  )
  return parsed_answer, float(score)


def document_metrics(scores: Sequence[float]) -> dict[str, float]:
  """Build relaxed accuracy and full-correct pass@k metrics."""
  if not scores:
    raise ValueError('at least one ChartQAPro completion is required.')
  relaxed_scores = [float(score) for score in scores]
  correct = [
      math.isclose(score, 1.0, rel_tol=1e-9, abs_tol=1e-9)
      for score in relaxed_scores
  ]
  result = {'relaxed_overall': sum(relaxed_scores) / len(relaxed_scores)}
  for k in PASS_K_VALUES:
    if k <= len(correct):
      result[f'pass@{k}'] = calculate_pass_at_k(correct, k)
  return result
