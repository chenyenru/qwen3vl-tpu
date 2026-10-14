"""Geo3K v3 reward for verl (reward.custom_reward_function).

Same rules as the TPU run (qwen3vl/reward_fn/geo3k.py, protocol 'reward'):

* training: an answer is correct only if the completion has exactly one
  ``\\boxed{`` and mathruler grades its content equal to the label;
* held-out (split == 'test'): the lenient rule, last ``\\boxed{}`` graded by
  mathruler, any number of boxes;
* format: ``<think>...</think>`` followed by a ``\\boxed{...}``;
* score = 0.9 * correct + 0.1 * format. verl's ``dapo`` reward manager adds
  the overlong penalty min(-(L - 3072) / 1024, 0) on top (run.sh).

Report held-out accuracy from ``acc`` (verl logs it as
val-core/hiyouga/geometry3k/acc/mean@1). ``score`` is accuracy plus format;
verl's ``reward`` adds the overlong penalty to it.
"""

import re

from mathruler.grader import extract_boxed_content, grade_answer

ANSWER_WEIGHT, FORMAT_WEIGHT = 0.9, 0.1
_FORMAT = re.compile(r'<think>.*</think>.*\\boxed\{.*\}.*', flags=re.DOTALL)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
  split = (extra_info or {}).get('split', 'train')
  extracted = extract_boxed_content(solution_str)
  correct = float(grade_answer(extracted, str(ground_truth)))
  boxes = solution_str.count('\\boxed{')
  if split == 'train' and boxes != 1:
    correct = 0.0
  formatted = float(_FORMAT.fullmatch(solution_str) is not None)
  return {
      'score': ANSWER_WEIGHT * correct + FORMAT_WEIGHT * formatted,
      'acc': correct,
      'format': formatted,
      'boxed_count': float(boxes),
      'extraction_failed': float(not extracted or extracted == 'None'),
  }
