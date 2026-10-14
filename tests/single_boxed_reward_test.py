"""Tests for the Geo3K single-boxed training reward (training.geo3k_single_boxed)."""

import pytest
from pathlib import Path

from qwen3vl.grpo import config as config_lib
from qwen3vl.reward_fn import geo3k

ONE = 'The chord is 48.\nFinal answer: \\boxed{48}'
REPEATED = ONE + '\n---\nFinal Answer: \\boxed{48}\n---\nFinal Answer: \\boxed{48}'
CHANGED_MIND = 'Maybe \\boxed{24}. No wait, it is \\boxed{48}.'
NONE = 'The chord is 48.'


def test_lenient_scoring_is_unchanged() -> None:
  acc, _ = geo3k.score([ONE, REPEATED, CHANGED_MIND, NONE], [['48']] * 4)
  assert acc == [1.0, 1.0, 1.0, 0.0]


def test_single_boxed_rejects_repeats_and_multiple_answers() -> None:
  acc, _ = geo3k.score(
      [ONE, REPEATED, CHANGED_MIND, NONE], [['48']] * 4, single_boxed=True
  )
  assert acc == [1.0, 0.0, 0.0, 0.0]


def test_single_boxed_wrong_answer_stays_wrong() -> None:
  acc, _ = geo3k.score(['\\boxed{24}'], [['48']], single_boxed=True)
  assert acc == [0.0]


def test_heldout_answer_reward_is_lenient() -> None:
  assert geo3k.answer_reward(REPEATED, '48') == 1.0


def test_config_flag() -> None:
  base = str(Path(__file__).resolve().parents[1] / 'config/grpo/geo3k-8b.yaml')
  off = config_lib.load_config(
      ['--config', base, '--set', 'training.geo3k_single_boxed=false']
  )
  assert off.geo3k_single_boxed is False
  cfg = config_lib.load_config(['--config', base])  # the Geo3K recipe enables it
  assert cfg.geo3k_single_boxed is True
  assert cfg.to_dict()['training']['geo3k_single_boxed'] is True
