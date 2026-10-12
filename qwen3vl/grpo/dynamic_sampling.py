"""Dynamic sampling with a fixed generation budget (``rollout.dynamic_sampling_rounds``).

Each rollout generates ``rounds * prompts_per_process`` prompt groups per host and
keeps exactly ``prompts_per_process`` of them, so every host trains on the same
shapes as without dynamic sampling. Groups whose total reward varies across their
generations are preferred (in generation order); zero-variance groups, which have
zero group-relative advantage, fill any shortfall. The kept groups stay in their
original relative order. Data consumption is fixed per rollout, so resume
fast-forwarding stays deterministic.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import numpy as np


def informative_groups(rewards: np.ndarray, num_generations: int) -> np.ndarray:
  """Boolean [groups]: True where a group's rewards are not all identical."""
  grouped = np.asarray(rewards, dtype=np.float64).reshape(-1, num_generations)
  return grouped.max(axis=-1) != grouped.min(axis=-1)


def select_groups(
    rewards: np.ndarray, num_generations: int, keep: int
) -> tuple[np.ndarray, dict[str, int]]:
  """Return sorted kept group indices and counts.

  Takes informative groups in generation order up to ``keep``; fills any
  shortfall with the earliest zero-variance groups.
  """
  informative = informative_groups(rewards, num_generations)
  generated = informative.size
  if keep > generated:
    raise ValueError(f'cannot keep {keep} of {generated} generated groups')
  informative_idx = np.flatnonzero(informative)
  zero_idx = np.flatnonzero(~informative)
  chosen = informative_idx[:keep]
  filled = keep - chosen.size
  if filled:
    chosen = np.concatenate([chosen, zero_idx[:filled]])
  chosen = np.sort(chosen)
  return chosen, {
      'generated_groups': int(generated),
      'informative_groups': int(informative_idx.size),
      'kept_informative_groups': int(keep - filled),
      'filled_zero_variance_groups': int(filled),
      'discarded_groups': int(generated - keep),
  }


def completion_indices(groups: np.ndarray, num_generations: int) -> np.ndarray:
  groups = np.asarray(groups, dtype=np.int64)
  return (groups[:, None] * num_generations + np.arange(num_generations)).reshape(-1)


def take(values: Any, indices: np.ndarray) -> Any:
  """Index a per-item list/tuple/array (None passes through)."""
  if values is None:
    return None
  if isinstance(values, np.ndarray):
    return values[indices]
  if isinstance(values, (list, tuple)):
    return type(values)(values[int(i)] for i in indices)
  raise TypeError(f'cannot select from {type(values).__name__}')


def subset_rollout_output(output: Any, indices: np.ndarray, total: int) -> Any:
  """Copy a RolloutOutput keeping the completions at ``indices``.

  Every field (and the optional ``terminated`` attribute) whose leading
  dimension equals ``total`` is subset; scalars such as ``prompt_seq_len``
  are kept.
  """
  updates = {}
  for field in dataclasses.fields(output):
    value = getattr(output, field.name)
    if _per_completion(value, total):
      updates[field.name] = take(value, indices)
  result = dataclasses.replace(output, **updates)
  terminated = getattr(output, 'terminated', None)
  if terminated is not None and 'terminated' not in updates:
    if not _per_completion(terminated, total):
      raise ValueError('rollout terminated flags do not match the completions')
    try:
      object.__setattr__(result, 'terminated', take(terminated, indices))
    except AttributeError as error:
      raise TypeError('cannot subset rollout terminated flags') from error
  return result


def _per_completion(value: Any, total: int) -> bool:
  if isinstance(value, np.ndarray):
    return value.ndim >= 1 and value.shape[0] == total
  if isinstance(value, (list, tuple)):
    return len(value) == total
  if hasattr(value, 'shape') and getattr(value, 'ndim', 0) >= 1:
    raise TypeError(
        'per-completion device arrays must be drained to host before selection'
    )
  return False


def generated_metrics(
    *,
    raw_answer_rewards: np.ndarray,
    rewards: np.ndarray,
    completion_lengths: np.ndarray,
    terminated: np.ndarray,
    num_generations: int,
    selection_counts: Sequence[dict[str, int]],
) -> dict[str, float]:
  """W&B metrics over every generated completion (comparable to no-DS runs)."""
  raw_answer_rewards = np.asarray(raw_answer_rewards, dtype=np.float64).reshape(-1)
  rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
  generated = sum(c['generated_groups'] for c in selection_counts)
  informative = sum(c['informative_groups'] for c in selection_counts)
  filled = sum(c['filled_zero_variance_groups'] for c in selection_counts)
  kept = sum(
      c['kept_informative_groups'] + c['filled_zero_variance_groups']
      for c in selection_counts
  )
  return {
      'dynamic_sampling/generated_groups': float(generated),
      'dynamic_sampling/informative_groups': float(informative),
      'dynamic_sampling/informative_fraction': informative / max(generated, 1),
      'dynamic_sampling/answer_informative_fraction': float(
          informative_groups(raw_answer_rewards, num_generations).mean()
      ),
      'dynamic_sampling/kept_groups': float(kept),
      'dynamic_sampling/filled_zero_variance_groups': float(filled),
      'dynamic_sampling/filled_fraction': filled / max(kept, 1),
      'dynamic_sampling/generated/answer_raw_mean': float(raw_answer_rewards.mean()),
      'dynamic_sampling/generated/reward_mean': float(rewards.mean()),
      'dynamic_sampling/generated/length_mean': float(
          np.mean(completion_lengths)
      ),
      'dynamic_sampling/generated/truncation_ratio': float(
          1.0 - np.mean(np.asarray(terminated, dtype=np.float64))
      ),
  }
