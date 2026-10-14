"""Held-out evaluation scheduling, sharding and aggregation (no TPU)."""

import numpy as np
import pytest

from qwen3vl.grpo import heldout_eval


@pytest.mark.parametrize('previous,current,due', [
    (None, 0, True), (None, 48, True), (None, 50, False),
    (15, 16, True), (16, 17, False), (14, 18, True), (17, 31, False),
    (380, 384, True),
    # Resume at 18 with 3 updates per rollout: the eval at the 16 boundary
    # (crossed by 15 -> 18) runs again.
    (15, 18, True),
])
def test_is_due_every_16_and_at_the_end(previous, current, due):
  assert heldout_eval.is_due(
      16, current, previous_step=previous, max_steps=384
  ) is due


def test_disabled_evaluation_is_never_due():
  assert not heldout_eval.is_due(0, 0, previous_step=None, max_steps=10)


@pytest.mark.parametrize('hosts', [1, 4, 8, 16])
def test_host_shards_cover_every_example_once(hosts):
  total = 601
  shards = [heldout_eval.host_shard(total, hosts, rank) for rank in range(hosts)]
  sizes = {len(shard) for shard in shards}
  assert len(sizes) == 1
  assert sizes.pop() % heldout_eval.EVAL_CHUNK_ROWS == 0
  real = [p for shard in shards for p in shard if p < total]
  assert sorted(real) == list(range(total))


def test_eight_hosts_match_the_v3_layout():
  assert heldout_eval.host_shard(601, 8, 1) == list(range(76, 152))


def test_summarize_counts_adds_hosts():
  counts = np.asarray([[76, 50, 0, 2, 1], [75, 40, 1, 0, 3]])
  summary = heldout_eval.summarize_counts(counts)
  assert summary['total'] == 151 and summary['correct'] == 90
  assert summary['truncated'] == 2 and summary['extraction_failures'] == 4
  assert summary['accuracy'] == pytest.approx(90 / 151)
