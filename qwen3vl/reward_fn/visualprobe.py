"""VisualProbe (Mini-o3) answer/format reward.

VisualProbe answers are short free-form phrases ("blue", "2 o'clock",
"YE OLDE.") and sometimes read-off words or symbols ("THE", "A", "&").
Mini-o3 grades them with an LLM judge; this rule-based scorer is stricter:
the last ``\\boxed{}`` must equal the label after lower-casing and dropping
punctuation, apostrophes, articles and extra whitespace. Labels left empty by
that ("THE", "&") are compared literally instead: lower case, without LaTeX
escapes, extra whitespace or a final period.
"""
from __future__ import annotations

import re


INSTRUCTION = (
    'Look closely at the image. Reason inside <think>...</think> tags, then '
    'put the final short answer inside \\boxed{}.'
)
SCORER_SEMANTICS = 'visualprobe-normalized-exact-literal-if-empty-last-boxed-v3'

_ARTICLES = frozenset(('a', 'an', 'the'))


def last_boxed(text: str) -> str | None:
  """Return the content of the last balanced ``\\boxed{...}``, if any."""
  found = None
  start = 0
  while (index := text.find('\\boxed{', start)) != -1:
    position = index + len('\\boxed{')
    depth = 1
    while position < len(text) and depth:
      depth += {'{': 1, '}': -1}.get(text[position], 0)
      position += 1
    if depth:
      break
    found = text[index + len('\\boxed{'):position - 1]
    start = position
  return found


def _unwrap(text: str) -> str:
  return re.sub(r'\\text\{([^{}]*)\}', r'\1', text)


def normalize(text: str) -> str:
  text = _unwrap(text).lower()
  text = re.sub(r"['\u2019`]", '', text)
  text = re.sub(r'[^\w\s]', ' ', text)
  return ' '.join(word for word in text.split() if word not in _ARTICLES)


def literal(text: str) -> str:
  """Lower case without LaTeX escapes, extra whitespace or a final period."""
  text = re.sub(r'\\(?=[^\w\s])', '', _unwrap(text)).lower()
  return ' '.join(text.split()).rstrip('.').rstrip()


def format_reward(text: str) -> float:
  return float(re.fullmatch(r'<think>.*</think>.*\\boxed\{.*\}.*', text,
                            flags=re.DOTALL) is not None)


def answer_reward(text: str, answer: str) -> float:
  predicted = last_boxed(text)
  if predicted is None:
    return 0.0
  expected = normalize(answer)
  if expected:
    return float(normalize(predicted) == expected)
  # Labels such as "THE", "A" or "&" normalize to nothing.
  exact = literal(predicted)
  return float(bool(exact) and exact == literal(answer))


def score(completions, labels):
  """Answer and format rewards for one batch."""
  if len(completions) != len(labels):
    raise ValueError('completion/label cardinality mismatch')
  accuracy, formatting = [], []
  for text, answers in zip(completions, labels, strict=True):
    if len(answers) != 1:
      raise ValueError('VisualProbe requires exactly one ground-truth answer')
    accuracy.append(answer_reward(text, str(answers[0])))
    formatting.append(format_reward(text))
  return accuracy, formatting
