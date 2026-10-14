"""experiments/geo3k-v3-verl/reward.py scores exactly like the TPU Geo3K reward."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from qwen3vl.grpo import data as data_lib
from qwen3vl.reward_fn import geo3k

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'verl_v3_reward', ROOT / 'experiments/geo3k-v3-verl/reward.py')
verl_reward = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verl_reward)

COMPLETIONS = [
    '<think>3 + 4 = 7</think> The answer is \\boxed{7}.',
    '<think>a</think>\\boxed{7} so \\boxed{7}',            # two boxes
    '\\boxed{7}',                                            # no think
    '<think>x</think> \\boxed{\\frac{14}{2}}',
    '<think>x</think> \\boxed{8}',
    '<think>no box</think> 7',
    '<think>x</think> \\boxed{2\\sqrt{3}}',
    '<think>x</think> \\boxed{3.5}',
    '',
]
LABELS = ['7', '7', '7', '7', '7', '7', '2\\sqrt{3}', '\\frac{7}{2}', '7']


@pytest.mark.parametrize('split', ['train', 'test'])
def test_score_matches_tpu_reward(split):
  got = [verl_reward.compute_score('hiyouga/geometry3k', text, label,
                                   extra_info={'split': split})
         for text, label in zip(COMPLETIONS, LABELS)]
  accuracy, formatting = geo3k.score(
      COMPLETIONS, [[label] for label in LABELS], single_boxed=split == 'train')
  np.testing.assert_array_equal([g['acc'] for g in got], accuracy)
  np.testing.assert_array_equal([g['format'] for g in got], formatting)
  # Training: the trainer's alpha = 0.1 mixture (DAPO overlong is added by verl).
  _, _, _, _, total = data_lib.score_completions(
      [''] * len(LABELS), COMPLETIONS, [[label] for label in LABELS], 0.1,
      dataset_task='geo3k', geo3k_single_boxed=split == 'train')
  np.testing.assert_allclose([g['score'] for g in got], total, rtol=0, atol=1e-6)
  if split == 'test':
    # Held-out keeps the lenient last-box rule: two boxes still count.
    assert got[1]['acc'] == 1.0
  else:
    assert got[1]['acc'] == 0.0


def test_held_out_extraction_failures_match_tpu_rule():
  from mathruler.grader import extract_boxed_content
  for text in COMPLETIONS:
    answer = extract_boxed_content(text)
    want = not answer or answer == 'None'
    got = verl_reward.compute_score('hiyouga/geometry3k', text, '7',
                                    extra_info={'split': 'test'})
    assert got['extraction_failed'] == float(want)
