# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""VERO rewards for free-response Chart/OCR examples.

This module implements the ``numeric`` and ``string_match`` paths from VERO's
``math_verify_reward_type_boxed.py``.  The public ``score`` function returns
the two *unweighted* reward components.  The caller remains responsible for
mixing accuracy and format rewards and for applying an overlong penalty.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

import sympy
from math_verify import parse, verify
from math_verify.errors import TimeoutException
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig


_PARSE_TIMEOUT_SECONDS = 3
_VERIFY_TIMEOUT_SECONDS = 3
_SUPPORTED_REWARD_TYPES = frozenset({'numeric', 'string_match'})

_FORMAT_PATTERN = re.compile(
    r'<think>(?:(?!<think>|</think>).)*</think>\s*'
    r'<answer>.*?</answer>\s*\Z',
    re.DOTALL,
)
_THINK_PATTERN = re.compile(
    r'<think>(?P<think>(?:(?!<think>|</think>).)*)</think>', re.DOTALL
)
_ANSWER_PATTERN = re.compile(r'<answer>(.*?)</answer>', re.DOTALL)
_NUMERIC_EXTRACTION_TARGETS = (
    LatexExtractionConfig(boxed_match_priority=0),
    ExprExtractionConfig(),
)

_NON_ALNUM_PATTERN = re.compile(r'[\W_]+')
_WHITESPACE_PATTERN = re.compile(r'\s+')
_THOUSANDS_SEP_PATTERN = re.compile(r'(?<=\d),(?=\d{3}\b)')
_TRAILING_DECIMAL_PATTERN = re.compile(r'\b(\d+)\.0+\b(?!\.)')
_ARTICLES = frozenset({'a', 'an', 'the'})
_PUNCT_TRANSLATION = str.maketrans({
    '\u2018': "'",
    '\u2019': "'",
    '\u201c': '"',
    '\u201d': '"',
    '\u2013': '-',
    '\u2014': '-',
    '\u2026': '...',
    '\u00a0': ' ',
})


def _validate_reward_type(reward_type: str) -> str:
  normalized = str(reward_type).strip().lower()
  if normalized not in _SUPPORTED_REWARD_TYPES:
    raise ValueError(
        'VERO free-response reward_type must be one of '
        f'{sorted(_SUPPORTED_REWARD_TYPES)}, got {reward_type!r}.'
    )
  return normalized


def _has_single_tag_pair(text: str, open_tag: str, close_tag: str) -> bool:
  return text.count(open_tag) == 1 and text.count(close_tag) == 1


def _extract_answer(completion: str) -> str:
  match = _ANSWER_PATTERN.search(completion)
  return match.group(1).strip() if match else completion.strip()


def _strip_tex_text_wrapper(text: str) -> str:
  """Strip one balanced, all-enclosing ``\\text{...}`` wrapper."""
  if not text:
    return text
  stripped = text.lstrip()
  if not stripped.startswith(r'\text'):
    return text
  position = len(r'\text')
  while position < len(stripped) and stripped[position].isspace():
    position += 1
  if position >= len(stripped) or stripped[position] != '{':
    return text
  position += 1
  depth = 1
  content_start = position
  while position < len(stripped) and depth > 0:
    if stripped[position] == '{':
      depth += 1
    elif stripped[position] == '}':
      depth -= 1
    position += 1
  if depth != 0 or stripped[position:].strip():
    return text
  return stripped[content_start : position - 1].strip()


def _extract_boxed_contents(text: str) -> list[str]:
  """Return balanced ``\\boxed{...}`` payloads, including empty payloads."""
  contents: list[str] = []
  position = 0
  while True:
    start = text.find(r'\boxed', position)
    if start < 0:
      return contents
    cursor = start + len(r'\boxed')
    while cursor < len(text) and text[cursor].isspace():
      cursor += 1
    if cursor >= len(text) or text[cursor] != '{':
      position = cursor
      continue

    cursor += 1
    depth = 1
    content_start = cursor
    while cursor < len(text) and depth > 0:
      if text[cursor] == '{':
        depth += 1
      elif text[cursor] == '}':
        depth -= 1
      cursor += 1
    if depth != 0:
      return contents

    content = text[content_start : cursor - 1].strip()
    contents.append(_strip_tex_text_wrapper(content))
    position = cursor


def _extract_last_boxed_bracket_content(text: str) -> str | None:
  """Recover the last malformed ``\\boxed[...]`` payload like VERO."""
  position = 0
  last_content = None
  while True:
    start = text.find(r'\boxed', position)
    if start < 0:
      return last_content
    cursor = start + len(r'\boxed')
    while cursor < len(text) and text[cursor].isspace():
      cursor += 1
    if cursor >= len(text):
      return last_content
    if text[cursor] != '[':
      position = cursor + 1
      continue

    cursor += 1
    depth = 1
    content_start = cursor
    while cursor < len(text) and depth > 0:
      if text[cursor] == '[':
        depth += 1
      elif text[cursor] == ']':
        depth -= 1
      cursor += 1
    if depth != 0:
      return last_content
    last_content = text[content_start : cursor - 1].strip()
    position = cursor


def normalize_text_for_match(text: Any) -> str:
  """Apply VERO's exact string-match normalization."""
  normalized = unicodedata.normalize('NFKC', str(text))
  normalized = unicodedata.normalize('NFD', normalized)
  normalized = ''.join(
      character
      for character in normalized
      if unicodedata.category(character) != 'Mn'
  )
  normalized = normalized.translate(_PUNCT_TRANSLATION)
  normalized = _THOUSANDS_SEP_PATTERN.sub('', normalized)
  normalized = _TRAILING_DECIMAL_PATTERN.sub(r'\1', normalized)
  normalized = normalized.lower()
  normalized = _NON_ALNUM_PATTERN.sub(' ', normalized)
  normalized = _WHITESPACE_PATTERN.sub(' ', normalized).strip()

  tokens = normalized.split()
  if not tokens:
    return normalized
  kept = [token for token in tokens if token not in _ARTICLES]
  if not kept or not any(len(token) > 1 for token in kept):
    return normalized
  return ' '.join(kept)


def _format_reward(completion: str, reward_type: str) -> float:
  _validate_reward_type(reward_type)
  if not completion:
    return 0.0
  if not _has_single_tag_pair(completion, '<think>', '</think>'):
    return 0.0
  if not _has_single_tag_pair(completion, '<answer>', '</answer>'):
    return 0.0
  if _FORMAT_PATTERN.fullmatch(completion) is None:
    return 0.0

  think_match = _THINK_PATTERN.search(completion)
  if think_match is None or not think_match.group('think').strip():
    return 0.0
  answer = _extract_answer(completion)
  if not answer:
    return 0.0

  boxed_values = _extract_boxed_contents(answer)
  if len(boxed_values) == 1 and boxed_values[0]:
    return 1.0
  return 0.5


def _answer_payload(completion: str) -> str:
  answer = _extract_answer(completion).strip()
  boxed_values = _extract_boxed_contents(answer)
  if boxed_values and boxed_values[-1]:
    return boxed_values[-1].strip()
  if r'\boxed' in answer:
    malformed = _extract_last_boxed_bracket_content(answer)
    if malformed:
      return malformed
  return answer


def _string_match(gold: str, prediction: str) -> float:
  normalized_gold = normalize_text_for_match(gold)
  normalized_prediction = normalize_text_for_match(prediction)
  if not normalized_gold or not normalized_prediction:
    return 0.0
  return float(normalized_gold == normalized_prediction)


def _coerce_float(value: Any) -> float | None:
  try:
    return float(value)
  except Exception:
    pass
  try:
    expression = sympy.sympify(value)
    if expression.is_real or expression.is_number:
      return float(expression.evalf())
  except Exception:
    pass
  return None


def _numeric_candidates(text: str) -> list[float]:
  candidates: list[float] = []
  direct = _coerce_float(text)
  if direct is not None:
    candidates.append(direct)

  try:
    parsed = parse(
        text,
        extraction_config=_NUMERIC_EXTRACTION_TARGETS,
        parsing_timeout=_PARSE_TIMEOUT_SECONDS,
    )
  except TimeoutException:
    parsed = None
  except Exception:
    # math_verify is intentionally best-effort.  A direct numeric parse above
    # can still make a tolerance comparison valid when symbolic parsing fails.
    parsed = None
  if parsed is None:
    parsed_values: list[Any] = []
  elif isinstance(parsed, (list, tuple, set)):
    parsed_values = list(parsed)
  else:
    parsed_values = [parsed]

  for value in parsed_values:
    coerced = _coerce_float(value)
    if coerced is not None:
      candidates.append(coerced)
  unique: list[float] = []
  for candidate in candidates:
    if not any(abs(candidate - existing) <= 1e-12 for existing in unique):
      unique.append(candidate)
  return unique


def _numeric_match(
    gold: str, prediction: str, tolerance: float | None
) -> float:
  if tolerance is not None:
    try:
      relative_tolerance = float(tolerance)
    except (TypeError, ValueError, OverflowError):
      return 0.0
    if relative_tolerance < 0:
      return 0.0

    gold_candidates = _numeric_candidates(gold)
    prediction_candidates = _numeric_candidates(prediction)
    if not gold_candidates or not prediction_candidates:
      return 0.0
    for gold_value in gold_candidates:
      for prediction_value in prediction_candidates:
        difference = abs(gold_value - prediction_value)
        if abs(gold_value) <= 1e-12:
          if difference <= relative_tolerance:
            return 1.0
        elif difference <= relative_tolerance * abs(gold_value):
          return 1.0
    return 0.0

  try:
    gold_parsed = parse(
        gold,
        extraction_config=_NUMERIC_EXTRACTION_TARGETS,
        parsing_timeout=_PARSE_TIMEOUT_SECONDS,
    )
    prediction_parsed = parse(
        prediction,
        extraction_config=_NUMERIC_EXTRACTION_TARGETS,
        parsing_timeout=_PARSE_TIMEOUT_SECONDS,
    )
  except TimeoutException:
    return 0.0
  except Exception:
    return 0.0
  if gold_parsed is None or prediction_parsed is None:
    return 0.0
  try:
    matched = verify(
        gold_parsed,
        prediction_parsed,
        float_rounding=6,
        strict=True,
        allow_set_relation_comp=False,
        timeout_seconds=_VERIFY_TIMEOUT_SECONDS,
    )
  except TimeoutException:
    return 0.0
  except Exception:
    return 0.0
  return float(bool(matched))


def _normalize_tolerance(value: Any) -> float | None:
  """Mirror VERO's extra-info tolerance extraction."""
  if value is None:
    return None
  try:
    tolerance = float(value)
  except (TypeError, ValueError):
    return None
  if tolerance < 0:
    return None
  return tolerance


def _accuracy_reward(
    completion: str,
    label: Any,
    reward_type: str,
    tolerance: float | None,
) -> float:
  reward_type = _validate_reward_type(reward_type)
  prediction = _answer_payload(completion)
  if not prediction:
    return 0.0
  candidates = label if isinstance(label, (list, tuple)) else (label,)
  for candidate in candidates:
    truth = str(candidate).strip()
    if reward_type == 'string_match':
      matched = _string_match(truth, prediction)
    else:
      matched = _numeric_match(truth, prediction, tolerance)
    if matched:
      return 1.0
  return 0.0


def score(
    completions: Sequence[str],
    labels: Sequence[Any],
    reward_types: Sequence[str],
    tolerances: Sequence[float | None] | None = None,
) -> tuple[list[float], list[float]]:
  """Return VERO's raw accuracy and format rewards for a batch.

  Accuracy is evaluated on the final balanced ``\\boxed{...}`` payload (or
  the answer body when no box is present).  As in VERO, an invalid tag format
  gates accuracy to zero, while a structurally valid response with a missing,
  empty, or repeated box receives format reward ``0.5``.

  Args:
    completions: Model completions containing the VERO response markup.
    labels: Ground-truth values, one per completion.  Each value may also be
      a list or tuple of acceptable answers; an empty collection scores zero.
    reward_types: Per-example ``numeric`` or ``string_match`` discriminator.
    tolerances: Optional per-example numeric relative tolerance.  Near-zero
      gold values use the same value as an absolute tolerance.  A value is
      ignored for ``string_match`` examples.

  Returns:
    ``(accuracy_rewards, format_rewards)`` as unweighted Python lists.

  Raises:
    ValueError: If input lengths differ or a reward type is unsupported.
  """
  count = len(completions)
  if len(labels) != count or len(reward_types) != count:
    raise ValueError(
        'VERO reward inputs must have equal lengths: '
        f'completions={count}, labels={len(labels)}, '
        f'reward_types={len(reward_types)}.'
    )
  if tolerances is None:
    tolerance_values: Sequence[float | None] = (None,) * count
  else:
    if len(tolerances) != count:
      raise ValueError(
          'VERO tolerances must match completions: '
          f'tolerances={len(tolerances)}, completions={count}.'
      )
    tolerance_values = tolerances

  accuracy_rewards: list[float] = []
  format_rewards: list[float] = []
  for completion, label, reward_type, tolerance in zip(
      completions, labels, reward_types, tolerance_values
  ):
    completion = str(completion)
    normalized_type = _validate_reward_type(reward_type)
    formatting = _format_reward(completion, normalized_type)
    accuracy = _accuracy_reward(
        completion,
        label,
        normalized_type,
        _normalize_tolerance(tolerance),
    )
    if formatting == 0.0:
      accuracy = 0.0
    accuracy_rewards.append(accuracy)
    format_rewards.append(formatting)
  return accuracy_rewards, format_rewards
