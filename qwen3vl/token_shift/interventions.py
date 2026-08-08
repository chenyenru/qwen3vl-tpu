"""Deterministic cross-sampling decisions and seed contracts."""

from __future__ import annotations

import hashlib
from typing import Literal

import numpy as np


Policy = Literal['base', 'grpo']


def trajectory_seed(
    policy: Policy, doc_id: int, sample_index: int, *, namespace: str
) -> int:
  """Stable uint32 seed independent of worker assignment and retry order."""
  if policy not in ('base', 'grpo'):
    raise ValueError(f'unsupported policy {policy!r}.')
  if doc_id < 0 or sample_index < 0:
    raise ValueError('doc_id and sample_index must be non-negative.')
  payload = f'{namespace}:{policy}:{doc_id}:{sample_index}'.encode('utf-8')
  return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), 'big')


def choose_policy(
    *,
    primary: Policy,
    divergence: float,
    threshold: float,
    interventions_used: int,
    budget: int | None,
    active: bool = True,
) -> tuple[Policy, int, bool]:
  """Apply the paper's threshold-crossing intervention-budget rule."""
  if primary not in ('base', 'grpo'):
    raise ValueError(f'unsupported primary policy {primary!r}.')
  if budget is not None and budget < 0:
    raise ValueError('budget must be non-negative or None for unlimited.')
  if interventions_used < 0:
    raise ValueError('interventions_used must be non-negative.')
  if not np.isfinite(divergence) or not np.isfinite(threshold):
    raise ValueError('divergence and threshold must be finite.')
  may_intervene = budget is None or interventions_used < budget
  triggered = bool(active and divergence > threshold and may_intervene)
  if not triggered:
    return primary, interventions_used, False
  intervention: Policy = 'grpo' if primary == 'base' else 'base'
  return intervention, interventions_used + 1, True


def select_sample(
    *,
    primary: Policy,
    selected_policy: Policy,
    base_sample: int,
    grpo_sample: int,
) -> tuple[int, bool]:
  """Select one counterfactual sample and mark identity (no-op) swaps."""
  del primary  # Kept in the API to make call sites self-documenting.
  if selected_policy == 'base':
    selected = int(base_sample)
  elif selected_policy == 'grpo':
    selected = int(grpo_sample)
  else:
    raise ValueError(f'unsupported selected policy {selected_policy!r}.')
  return selected, int(base_sample) != int(grpo_sample)
