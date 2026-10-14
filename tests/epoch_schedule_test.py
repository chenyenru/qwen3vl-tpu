"""Exact-epoch prompt schedule and zero-weight padding (used by Geo3K)."""

from __future__ import annotations

from qwen3vl.grpo import data as data_lib


def test_exact_epoch_schedule_covers_every_row_and_only_pads_final_batch(
) -> None:
  rows = [{'value': index} for index in range(5)]
  sources = [
      data_lib.EpochDataSource(
          rows,
          train_epochs=3,
          local_num_prompts=2,
          process_count=2,
          process_index=process_index,
          shuffle_seed=42,
      )
      for process_index in range(2)
  ]
  assert [len(source) for source in sources] == [8, 8]

  rollout_major = [
      sources[process_index][rollout * 2 + local_offset]
      for rollout in range(4)
      for process_index in range(2)
      for local_offset in range(2)
  ]
  real = [row for row in rollout_major if row['sample_weight'] == 1.0]
  padding = [row for row in rollout_major if row['sample_weight'] == 0.0]
  assert len(real) == 15
  assert len(padding) == 1
  assert padding[0]['epoch'] == -1
  for epoch in range(3):
    assert {
        row['source_index'] for row in real if row['epoch'] == epoch
    } == set(range(5))

  replay = data_lib.EpochDataSource(
      rows,
      train_epochs=3,
      local_num_prompts=2,
      process_count=2,
      process_index=0,
      shuffle_seed=42,
  )
  assert [replay[index] for index in range(len(replay))] == [
      sources[0][index] for index in range(len(sources[0]))
  ]


def test_epoch_schedule_counts_pad_only_the_final_global_batch() -> None:
  counts = data_lib.epoch_schedule_counts(
      num_records=1532, train_epochs=9, local_num_prompts=4, process_count=8
  )
  assert counts == {
      'real_samples': 13_788,
      'global_batch': 32,
      'rollouts': 431,
      'padded_samples': 4,
      'local_slots': 1_724,
  }
