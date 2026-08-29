"""Regression tests for deterministic multihost GRPO prompt sampling."""

from __future__ import annotations

import itertools

from grain import python as grain
import pytest

from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib


_NUM_RECORDS = 1559
_PROCESS_COUNT = 16
_LOCAL_PROMPTS = 16


def _sampler(process_index: int, seed: int | None) -> grain.IndexSampler:
  return data_lib.create_dataset_sampler(
      num_records=_NUM_RECORDS,
      shard_options=grain.ShardOptions(
          shard_index=process_index,
          shard_count=_PROCESS_COUNT,
          drop_remainder=True,
      ),
      shuffle_seed=seed,
  )


def _record_keys(
    sampler: grain.IndexSampler, process_index: int, count: int
) -> list[int]:
  # Grain assigns global sampler indices to a process as
  # process_index + local_index * process_count.
  return [
      int(sampler[process_index + local_index * _PROCESS_COUNT].record_key)
      for local_index in range(count)
  ]


def _global_rollout(sequences: list[list[int]], rollout: int) -> set[int]:
  start = rollout * _LOCAL_PROMPTS
  end = start + _LOCAL_PROMPTS
  return {
      record_key
      for sequence in sequences
      for record_key in sequence[start:end]
  }


def test_seeded_multihost_sampler_is_disjoint_and_reshuffles_each_epoch(
) -> None:
  records_per_process = _NUM_RECORDS // _PROCESS_COUNT
  two_epochs = 2 * records_per_process
  sequences = [
      _record_keys(
          _sampler(process_index, 42), process_index, two_epochs
      )
      for process_index in range(_PROCESS_COUNT)
  ]

  first_epoch_sets = [
      set(sequence[:records_per_process]) for sequence in sequences
  ]
  second_epoch_sets = [
      set(sequence[records_per_process:two_epochs])
      for sequence in sequences
  ]
  assert set().union(*first_epoch_sets) == set(range(1552))
  assert sum(map(len, first_epoch_sets)) == 1552
  assert second_epoch_sets == first_epoch_sets
  assert all(len(epoch) == records_per_process for epoch in second_epoch_sets)
  assert all(
      first_epoch_sets[left].isdisjoint(first_epoch_sets[right])
      for left in range(_PROCESS_COUNT)
      for right in range(left + 1, _PROCESS_COUNT)
  )
  relative_permutations = [
      tuple(
          record_key - process_index * records_per_process
          for record_key in sequence[:records_per_process]
      )
      for process_index, sequence in enumerate(sequences)
  ]
  assert len(set(relative_permutations)) == 1

  worker_zero = sequences[0]
  assert worker_zero[:records_per_process] != list(range(records_per_process))
  assert (
      worker_zero[:records_per_process]
      != worker_zero[records_per_process:2 * records_per_process]
  )
  assert sequences == [
      _record_keys(
          _sampler(process_index, 42), process_index, two_epochs
      )
      for process_index in range(_PROCESS_COUNT)
  ]


def test_seeded_sampler_breaks_the_six_rollout_overlap_regression() -> None:
  unshuffled = [
      _record_keys(_sampler(process_index, None), process_index, 130)
      for process_index in range(_PROCESS_COUNT)
  ]
  shuffled = [
      _record_keys(_sampler(process_index, 42), process_index, 130)
      for process_index in range(_PROCESS_COUNT)
  ]

  unshuffled_overlap = len(
      _global_rollout(unshuffled, 0) & _global_rollout(unshuffled, 6)
  )
  shuffled_overlap = len(
      _global_rollout(shuffled, 0) & _global_rollout(shuffled, 6)
  )
  assert unshuffled_overlap == 240
  assert shuffled_overlap < 128


def test_seeded_sampler_replays_resume_fast_forward_exactly() -> None:
  skipped_local_prompts = 30 * _LOCAL_PROMPTS
  uninterrupted_loader = grain.DataLoader(
      data_source=list(range(_NUM_RECORDS)),
      sampler=_sampler(0, 42),
      worker_count=0,
  )
  uninterrupted = list(itertools.islice(
      iter(uninterrupted_loader),
      skipped_local_prompts,
      skipped_local_prompts + _LOCAL_PROMPTS,
  ))

  resumed_loader = grain.DataLoader(
      data_source=list(range(_NUM_RECORDS)),
      sampler=_sampler(0, 42),
      worker_count=0,
  )
  resumed_iterator = iter(resumed_loader)
  for _ in range(skipped_local_prompts):
    next(resumed_iterator)
  resumed = list(itertools.islice(resumed_iterator, _LOCAL_PROMPTS))
  assert resumed == uninterrupted

  different_seed_loader = grain.DataLoader(
      data_source=list(range(_NUM_RECORDS)),
      sampler=_sampler(0, 43),
      worker_count=0,
  )
  different_seed = list(itertools.islice(
      iter(different_seed_loader),
      skipped_local_prompts,
      skipped_local_prompts + _LOCAL_PROMPTS,
  ))
  assert different_seed != uninterrupted


def test_data_shuffle_seed_is_optional_and_uint32_bounded() -> None:
  assert config_lib.TrainerConfig.from_env({}).data_shuffle_seed is None
  assert config_lib.TrainerConfig.from_env({
      'QWEN3VL_DATA_SHUFFLE_SEED': '0',
  }).data_shuffle_seed == 0
  assert config_lib.TrainerConfig.from_env({
      'QWEN3VL_DATA_SHUFFLE_SEED': '42',
  }).data_shuffle_seed == 42
  assert config_lib.TrainerConfig.from_env({
      'QWEN3VL_DATA_SHUFFLE_SEED': str(2**32 - 1),
  }).data_shuffle_seed == 2**32 - 1

  for value in ('-1', str(2**32)):
    with pytest.raises(ValueError, match='unsigned 32-bit integer'):
      config_lib.TrainerConfig.from_env({
          'QWEN3VL_DATA_SHUFFLE_SEED': value,
      })
