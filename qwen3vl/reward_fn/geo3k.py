"""Geometry3K answer/format reward matching VERL's Geo3K example.

Reference: verl/utils/reward_score/geo3k.py (Apache-2.0, ByteDance).
"""
from __future__ import annotations

import re


INSTRUCTION = (
    'Reason through the geometry problem inside <think>...</think> tags, '
    'then put the final answer inside \\boxed{}.'
)


def format_reward(text: str) -> float:
    return float(re.fullmatch(r'<think>.*</think>.*\\boxed\{.*\}.*', text,
                              flags=re.DOTALL) is not None)


def answer_reward(text: str, answer: str) -> float:
    # Fail closed if the matching math grader is not installed.
    from mathruler.grader import extract_boxed_content, grade_answer
    return float(grade_answer(extract_boxed_content(text), answer))


def boxed_count(text: str) -> int:
  return text.count('\\boxed{')


def score(completions, labels, *, single_boxed: bool = False):
    """Answer and format rewards.

    ``single_boxed`` (training only): an answer counts as correct only when
    the completion contains exactly one ``\\boxed{`` -- repeating the final
    answer, or several candidate answers, scores as wrong. Held-out
    evaluation keeps the lenient last-``\\boxed`` rule (answer_reward).
    """
    if len(completions) != len(labels):
        raise ValueError('completion/label cardinality mismatch')
    accuracy, formatting = [], []
    for text, answers in zip(completions, labels, strict=True):
        if len(answers) != 1:
            raise ValueError('Geo3K requires exactly one ground-truth answer')
        correct = answer_reward(text, str(answers[0]))
        if single_boxed and boxed_count(text) != 1:
          correct = 0.0
        accuracy.append(correct)
        formatting.append(format_reward(text))
    return accuracy, formatting
