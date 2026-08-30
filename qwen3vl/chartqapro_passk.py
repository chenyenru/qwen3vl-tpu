"""Pure helpers for VERO-compatible ChartQAPro evaluation.

The prompt, final-answer extraction, and relaxed scorer are imported from the
pinned VERO evaluator so training, held-out accuracy, token-shift analysis,
and cross-sampling use one task contract.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
from typing import Any, Optional, Sequence

from math_verify import parse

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
_RATIO_RE = re.compile(r'^\s*([^:]+?)\s*:\s*([^:]+?)\s*$')
_PROMPT_DIR = (
    Path(__file__).resolve().parents[1]
    / 'vendor/tpu-vero-eval/lmms_eval/tasks/chartqa_pro/'
    'chartqa_pro_prompts_alt'
)


def _prompt(name: str) -> str:
  return (_PROMPT_DIR / name).read_text(encoding='utf-8')


def render_question(document: dict) -> str:
  """Render the exact VERO reasoning prompt for one task document."""
  question = document['Question']
  question_type = document['Question Type']
  if question_type == 'Factoid':
    question = question[0] if isinstance(question, list) else question
    return _prompt('Factoid.txt').replace('<question>', question)
  if question_type == 'Multi Choice':
    question = question[0] if isinstance(question, list) else question
    return _prompt('Multi_Choice.txt').replace('<question>', question)
  if question_type == 'Hypothetical':
    question = question[0] if isinstance(question, list) else question
    return _prompt('Hypothetical.txt').replace('<question>', question)
  if question_type == 'Fact Checking':
    question = question[0] if isinstance(question, list) else question
    return _prompt('Fact_Checking.txt').replace('<question>', question)
  if question_type == 'Conversational':
    questions = question if isinstance(question, list) else [question]
    answers = document['Answer']
    history_answers = answers[:-1] if isinstance(answers, list) else []
    conversation = ''.join(
        f'Question: {old_question}\n\nAnswer: {old_answer}'
        for old_question, old_answer in zip(questions[:-1], history_answers)
    )
    return (
        _prompt('Conversational.txt')
        .replace('<conversation>', conversation)
        .replace('<question>', questions[-1])
    )
  raise ValueError(f'Unknown question type: {question_type}')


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
  parsed_answer = chartqa_passk.extract_lmms_final_answer(completion)
  score = relaxed_correctness(parsed_answer, document['Answer'], doc=document)
  return parsed_answer, float(score)


def _normalize_text(value: Any) -> str:
  if value is None:
    return ''
  return str(value).strip().strip('.').strip('\n').strip()


def _fix_list_format(item: str) -> Any:
  if not isinstance(item, str):
    return item
  stripped = item.strip()
  if not (stripped.startswith('[') and stripped.endswith(']')):
    return item
  try:
    return ast.literal_eval(stripped)
  except (SyntaxError, ValueError):
    pass
  content = stripped[1:-1].strip()
  if not content:
    return []
  parts = []
  current = []
  depth = 0
  for char in content:
    if char == ',' and depth == 0:
      piece = ''.join(current).strip()
      if piece:
        parts.append(piece)
      current = []
      continue
    current.append(char)
    depth += int(char == '[')
    if char == ']' and depth > 0:
      depth -= 1
  piece = ''.join(current).strip()
  if piece:
    parts.append(piece)
  quoted = [
      piece
      if (
          (piece.startswith("'") and piece.endswith("'"))
          or (piece.startswith('"') and piece.endswith('"'))
      )
      else repr(piece)
      for piece in parts
  ]
  try:
    return ast.literal_eval(f"[{', '.join(quoted)}]")
  except (SyntaxError, ValueError):
    return item


def _parse_to_list(text: str) -> Optional[list[str]]:
  if not isinstance(text, str) or not text.strip():
    return None
  try:
    parsed = ast.literal_eval(text.strip())
  except Exception:
    return None
  if isinstance(parsed, list):
    return [_normalize_text(entry) for entry in parsed]
  return None


def _to_float(text: Any) -> Optional[float]:
  def parse_candidates(value: str) -> Optional[float]:
    raw = value.strip()
    candidates = [raw] if raw else []
    if raw.endswith(r'\%'):
      candidates.append(raw[:-2].strip())
    if raw.endswith('%'):
      candidates.append(raw[:-1].strip())
    for candidate in candidates:
      try:
        parsed = parse(candidate)
        if parsed:
          return float(parsed[0])
      except Exception:
        continue
    return None

  if isinstance(text, (int, float)):
    return float(text)
  if text is None:
    return None
  value = str(text).strip()
  parsed = parse_candidates(value)
  if parsed is not None:
    return parsed
  ratio = _RATIO_RE.fullmatch(value)
  if ratio:
    left = parse_candidates(ratio.group(1))
    right = parse_candidates(ratio.group(2))
    if left is not None and right not in (None, 0.0):
      return left / right
  return None


def _levenshtein(left: str, right: str) -> int:
  if len(left) < len(right):
    left, right = right, left
  previous = list(range(len(right) + 1))
  for left_index, left_char in enumerate(left, start=1):
    current = [left_index]
    for right_index, right_char in enumerate(right, start=1):
      current.append(min(
          current[-1] + 1,
          previous[right_index] + 1,
          previous[right_index - 1] + (left_char != right_char),
      ))
    previous = current
  return previous[-1]


def _anls_score(prediction: str, gold_labels: Sequence[str]) -> float:
  prediction = ' '.join(_normalize_text(prediction).lower().split())
  best = 0.0
  for gold in gold_labels:
    gold = ' '.join(_normalize_text(gold).lower().split())
    denominator = max(len(gold), len(prediction))
    score = (
        1.0 if denominator == 0
        else 1.0 - _levenshtein(gold, prediction) / denominator
    )
    best = max(best, score)
  return best if best >= 0.5 else 0.0


def _evaluate_single_answer(target: str, prediction: str) -> float:
  target = _normalize_text(target)
  prediction = _normalize_text(prediction)
  target_float = _to_float(target)
  prediction_float = _to_float(prediction)
  if target_float is None or prediction_float is None:
    return _anls_score(prediction, [target])

  def within(value: float, reference: float) -> bool:
    if reference == 0.0:
      return value == 0.0
    return abs(value - reference) / abs(reference) <= 0.05

  prediction_percent = prediction.endswith(('%', r'\%'))
  target_percent = target.endswith(('%', r'\%'))
  if within(prediction_float, target_float):
    return 1.0
  if prediction_percent and not target_percent:
    if within(prediction_float * 100.0, target_float):
      return 1.0
    if within(prediction_float / 100.0, target_float):
      return 1.0
  if target_percent and not prediction_percent:
    if within(prediction_float, target_float * 100.0):
      return 1.0
    if within(prediction_float, target_float / 100.0):
      return 1.0
  return 1.0 if within(prediction_float, target_float) else 0.0


def _as_list(value: Any) -> list[str]:
  if isinstance(value, list):
    return [_normalize_text(item) for item in value]
  if isinstance(value, str):
    fixed = _fix_list_format(value)
    if isinstance(fixed, list):
      return [_normalize_text(item) for item in fixed]
    parsed = _parse_to_list(str(fixed))
    if parsed is not None:
      return parsed
  return [_normalize_text(value)]


def relaxed_correctness(prediction, target, doc=None) -> float:
  answer_field = doc['Answer'] if isinstance(doc, dict) and 'Answer' in doc else target
  target_value = answer_field[-1] if isinstance(answer_field, list) and answer_field else answer_field
  question_type = doc.get('Question Type') if isinstance(doc, dict) else None
  targets = _as_list(target_value)
  predictions = _as_list(prediction)
  raw_years = doc.get('Year', []) if isinstance(doc, dict) else []
  years = [raw_years] if isinstance(raw_years, str) else list(raw_years or [])
  flattened_years = []
  for value in years:
    flattened_years.extend(value if isinstance(value, list) else [value])
  years = [str(value).strip().upper() for value in flattened_years]
  if question_type == 'Conversational' and years:
    years = years[-1:]
  if not years:
    years = ['NO'] * len(targets)
  elif len(years) < len(targets):
    years = (years * math.ceil(len(targets) / len(years)))[:len(targets)]
  else:
    years = years[:len(targets)]
  scores = []
  for index in range(max(len(targets), len(predictions))):
    if index >= len(targets) or index >= len(predictions):
      scores.append(0.0)
    elif (
        years[index] == 'YES'
        or question_type in {'Fact Checking', 'Multi Choice'}
    ):
      scores.append(float(targets[index].lower() == predictions[index].lower()))
    else:
      scores.append(_evaluate_single_answer(targets[index], predictions[index]))
  return sum(scores) / len(scores) if scores else 0.0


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
