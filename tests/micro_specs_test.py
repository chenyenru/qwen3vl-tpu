"""CPU tests for runner._completion_micro_specs (completion micro-batch row assignment)."""

import numpy as np
import pytest

from qwen3vl.grpo import runner


def _original(lo, hi, size, lengths, sort_by_length):
  """The range-based construction this helper replaced (runner.py before 2026-10-12)."""
  specs = [(a, min(a + size, hi)) for a in range(lo, hi, size)]
  if sort_by_length and len({b - a for a, b in specs}) == 1:
    specs.sort(key=lambda spec: (-max(lengths[spec[0]:spec[1]]), spec[0]))
  return [list(range(a, b)) for a, b in specs]


@pytest.mark.parametrize('sort_by_length', [False, True])
def test_micro_batch_one_is_unchanged(sort_by_length) -> None:
  lengths = list(np.random.default_rng(0).integers(1, 4096, 200))
  for lo, hi in ((0, 96), (96, 192), (5, 17)):
    assert runner._completion_micro_specs(
        lo, hi, 1, lengths, sort_by_length=sort_by_length
    ) == _original(lo, hi, 1, lengths, sort_by_length)


def test_unsorted_multi_row_keeps_consecutive_rows() -> None:
  lengths = list(range(20))
  assert runner._completion_micro_specs(4, 12, 2, lengths, sort_by_length=False) == (
      _original(4, 12, 2, lengths, False))


def test_sorted_micro_batch_two_pairs_similar_lengths() -> None:
  rng = np.random.default_rng(1)
  lengths = [int(x) for x in rng.integers(1, 4097, 192)]
  specs = runner._completion_micro_specs(96, 192, 2, lengths, sort_by_length=True)
  rows = sorted(row for spec in specs for row in spec)
  assert rows == list(range(96, 192))  # a partition of the logical batch
  assert all(len(spec) == 2 for spec in specs)
  maxima = [max(lengths[r] for r in spec) for spec in specs]
  assert maxima == sorted(maxima, reverse=True)  # longest first
  # Pairing by length: each pair's partner is its neighbour in sorted order.
  ordered = sorted(range(96, 192), key=lambda r: (-lengths[r], r))
  assert [list(spec) for spec in specs] == [ordered[i:i + 2] for i in range(0, 96, 2)]
  # Less padding than consecutive pairs.
  consecutive = _original(96, 192, 2, lengths, True)
  waste = lambda ss: sum(2 * max(lengths[r] for r in s) - sum(lengths[r] for r in s) for s in ss)
  assert waste(specs) < waste(consecutive)


def test_partial_tail_keeps_its_place() -> None:
  lengths = [5, 9, 1, 7, 3]
  specs = runner._completion_micro_specs(0, 5, 2, lengths, sort_by_length=True)
  assert specs == [[1, 3], [0, 4], [2]]
