"""Distribution metrics used by the token-shift evaluation.

The NumPy functions are the executable specification used by unit tests and
independent report audits.  The JAX function implements the same operations
inside the TPU decode loop without retaining full-vocabulary logits.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


DEFAULT_TOP_KS = (1, 2, 3, 5, 10, 20)
DEFAULT_RANK_COUNT = 3
LOG_TWO = float(np.log(2.0))


def _validate_top_p(top_p: float) -> None:
  if not 0.0 < top_p <= 1.0:
    raise ValueError(f'top_p must be in (0, 1]; got {top_p}.')


def _stable_order(values: np.ndarray) -> np.ndarray:
  """Sort descending by value and ascending by token ID for ties."""
  token_ids = np.arange(values.size, dtype=np.int64)
  return np.lexsort((token_ids, -values))


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
  logits = np.asarray(logits, dtype=np.float64)
  if logits.ndim != 1 or not np.all(np.isfinite(logits)):
    raise ValueError('logits must be one finite vector.')
  shifted = logits - np.max(logits)
  probabilities = np.exp(shifted)
  return probabilities / np.sum(probabilities)


def nucleus_distribution_numpy(
    probabilities: np.ndarray,
    *,
    top_p: float,
    candidate_cap: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Independently truncate and renormalize one stable top-p distribution.

  The boundary token that first brings cumulative mass to ``top_p`` is kept.
  ``candidate_cap`` is an audit assertion, not an approximation: failure to
  cover the requested mass raises instead of silently changing the nucleus.
  """
  _validate_top_p(top_p)
  probabilities = np.asarray(probabilities, dtype=np.float64)
  if probabilities.ndim != 1:
    raise ValueError('probabilities must be one vector.')
  if (
      not np.all(np.isfinite(probabilities))
      or np.any(probabilities < 0)
      or not np.isclose(np.sum(probabilities), 1.0, atol=1e-10, rtol=1e-10)
  ):
    raise ValueError('probabilities must be finite, non-negative, and sum to 1.')
  vocabulary_size = probabilities.size
  if candidate_cap is None:
    candidate_cap = vocabulary_size
  if not 1 <= candidate_cap <= vocabulary_size:
    raise ValueError(
        f'candidate_cap must be in [1, {vocabulary_size}]; got {candidate_cap}.'
    )
  order = _stable_order(probabilities)
  candidates = order[:candidate_cap]
  candidate_probabilities = probabilities[candidates]
  covered_mass = float(np.sum(candidate_probabilities))
  if covered_mass + 1e-12 < top_p:
    raise ValueError(
        f'nucleus candidate cap {candidate_cap} covers only {covered_mass:.12g} '
        f'probability mass, below top_p={top_p}.'
    )
  cumulative = np.cumsum(candidate_probabilities)
  count = int(np.searchsorted(cumulative, top_p, side='left')) + 1
  kept = candidates[:count]
  kept_mass = float(np.sum(probabilities[kept]))
  truncated = np.zeros_like(probabilities)
  truncated[kept] = probabilities[kept] / kept_mass
  return truncated, {
      'candidate_cap': int(candidate_cap),
      'candidate_covered_mass': covered_mass,
      'nucleus_size': count,
      'nucleus_pre_normalization_mass': kept_mass,
  }


def entropy_numpy(probabilities: np.ndarray) -> float:
  probabilities = np.asarray(probabilities, dtype=np.float64)
  positive = probabilities > 0
  return float(-np.sum(probabilities[positive] * np.log(probabilities[positive])))


def js_divergence_numpy(first: np.ndarray, second: np.ndarray) -> float:
  first = np.asarray(first, dtype=np.float64)
  second = np.asarray(second, dtype=np.float64)
  if first.shape != second.shape:
    raise ValueError('JS inputs must have the same shape.')
  mixture = 0.5 * (first + second)

  def kl(distribution: np.ndarray) -> float:
    positive = distribution > 0
    return float(np.sum(
        distribution[positive]
        * (np.log(distribution[positive]) - np.log(mixture[positive]))
    ))

  value = 0.5 * (kl(first) + kl(second))
  if value < 0 and value > -1e-12:
    value = 0.0
  if not -1e-12 <= value <= LOG_TWO + 1e-12:
    raise FloatingPointError(f'JS divergence is outside [0, log(2)]: {value}.')
  return float(value)


def stable_rank_numpy(logits: np.ndarray, token_id: int) -> int:
  """One-indexed rank with lower token ID winning exact logit ties."""
  logits = np.asarray(logits)
  if not 0 <= token_id < logits.size:
    raise ValueError(f'token_id {token_id} is outside the vocabulary.')
  target = logits[token_id]
  token_ids = np.arange(logits.size)
  return int(1 + np.count_nonzero(
      (logits > target) | ((logits == target) & (token_ids < token_id))
  ))


def distribution_metrics_numpy(
    base_logits: np.ndarray,
    grpo_logits: np.ndarray,
    *,
    target_token_id: int,
    top_p: float = 0.7,
    candidate_cap: int | None = None,
    top_ks: Sequence[int] = DEFAULT_TOP_KS,
    rank_count: int = DEFAULT_RANK_COUNT,
) -> dict[str, Any]:
  """Compute the paper-style metrics for one shared-prefix token position."""
  base_logits = np.asarray(base_logits, dtype=np.float64)
  grpo_logits = np.asarray(grpo_logits, dtype=np.float64)
  if base_logits.shape != grpo_logits.shape or base_logits.ndim != 1:
    raise ValueError('base and GRPO logits must be same-shaped vectors.')
  vocabulary_size = base_logits.size
  if not 0 <= target_token_id < vocabulary_size:
    raise ValueError('target_token_id is outside the vocabulary.')
  top_ks = tuple(int(k) for k in top_ks)
  if not top_ks or any(k < 1 or k > vocabulary_size for k in top_ks):
    raise ValueError('top_ks must contain valid positive vocabulary ranks.')
  if not 1 <= rank_count <= vocabulary_size:
    raise ValueError('rank_count must be a valid positive vocabulary rank.')

  base_probabilities = softmax_numpy(base_logits)
  grpo_probabilities = softmax_numpy(grpo_logits)
  base_truncated, base_nucleus = nucleus_distribution_numpy(
      base_probabilities, top_p=top_p, candidate_cap=candidate_cap
  )
  grpo_truncated, grpo_nucleus = nucleus_distribution_numpy(
      grpo_probabilities, top_p=top_p, candidate_cap=candidate_cap
  )
  base_order = _stable_order(base_logits)
  grpo_order = _stable_order(grpo_logits)
  promoted = grpo_order[:rank_count]

  return {
      'js_full': js_divergence_numpy(base_probabilities, grpo_probabilities),
      'js_truncated': js_divergence_numpy(base_truncated, grpo_truncated),
      'base_entropy': entropy_numpy(base_probabilities),
      'grpo_entropy': entropy_numpy(grpo_probabilities),
      'base_nucleus_size': base_nucleus['nucleus_size'],
      'grpo_nucleus_size': grpo_nucleus['nucleus_size'],
      'base_candidate_covered_mass': base_nucleus['candidate_covered_mass'],
      'grpo_candidate_covered_mass': grpo_nucleus['candidate_covered_mass'],
      'base_top1_token_id': int(base_order[0]),
      'grpo_top1_token_id': int(grpo_order[0]),
      'top1_changed': bool(base_order[0] != grpo_order[0]),
      'target_base_probability': float(base_probabilities[target_token_id]),
      'target_grpo_probability': float(grpo_probabilities[target_token_id]),
      'target_base_logprob': float(np.log(base_probabilities[target_token_id])),
      'target_grpo_logprob': float(np.log(grpo_probabilities[target_token_id])),
      'target_base_rank': stable_rank_numpy(base_logits, target_token_id),
      'target_grpo_rank': stable_rank_numpy(grpo_logits, target_token_id),
      'grpo_top_token_ids': promoted.astype(np.int32),
      'grpo_top_base_probabilities': base_probabilities[promoted].astype(np.float64),
      'grpo_top_base_ranks': np.asarray(
          [stable_rank_numpy(base_logits, int(token_id)) for token_id in promoted],
          dtype=np.int32,
      ),
      'topk_overlap': np.asarray([
          len(set(base_order[:k].tolist()) & set(grpo_order[:k].tolist())) / k
          for k in top_ks
      ], dtype=np.float64),
  }


def _jax_stable_ranks(logits: jax.Array, token_ids: jax.Array) -> jax.Array:
  """Vectorized stable, one-indexed ranks for ``[B,R]`` token IDs."""
  vocabulary_ids = jnp.arange(logits.shape[-1], dtype=token_ids.dtype)
  target_logits = jnp.take_along_axis(logits, token_ids, axis=-1)
  precedes = (logits[:, None, :] > target_logits[:, :, None]) | (
      (logits[:, None, :] == target_logits[:, :, None])
      & (vocabulary_ids[None, None, :] < token_ids[:, :, None])
  )
  return 1 + jnp.sum(precedes, axis=-1, dtype=jnp.int32)


def _jax_nucleus(
    probabilities: jax.Array,
    *,
    top_p: float,
    candidate_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Return dense normalized nuclei plus coverage and nucleus size."""
  candidate_probabilities, candidate_ids = jax.lax.top_k(
      probabilities, candidate_cap
  )
  cumulative = jnp.cumsum(candidate_probabilities, axis=-1)
  # Keep the boundary token: cumulative mass *before* it is below top_p.
  keep = (cumulative - candidate_probabilities) < top_p
  kept = jnp.where(keep, candidate_probabilities, 0.0)
  kept_mass = jnp.sum(kept, axis=-1, keepdims=True)
  kept = kept / kept_mass
  dense = jnp.zeros_like(probabilities).at[
      jnp.arange(probabilities.shape[0])[:, None], candidate_ids
  ].set(kept)
  coverage = jnp.sum(candidate_probabilities, axis=-1)
  nucleus_size = jnp.sum(keep, axis=-1, dtype=jnp.int32)
  return dense, coverage, nucleus_size, candidate_ids


def _jax_entropy(probabilities: jax.Array) -> jax.Array:
  safe = jnp.where(probabilities > 0, probabilities, 1.0)
  return -jnp.sum(jnp.where(
      probabilities > 0, probabilities * jnp.log(safe), 0.0
  ), axis=-1)


def _jax_js(first: jax.Array, second: jax.Array) -> jax.Array:
  mixture = 0.5 * (first + second)

  def kl(distribution: jax.Array) -> jax.Array:
    safe_distribution = jnp.where(distribution > 0, distribution, 1.0)
    safe_mixture = jnp.where(mixture > 0, mixture, 1.0)
    return jnp.sum(jnp.where(
        distribution > 0,
        distribution * (jnp.log(safe_distribution) - jnp.log(safe_mixture)),
        0.0,
    ), axis=-1)

  return jnp.clip(0.5 * (kl(first) + kl(second)), 0.0, LOG_TWO)


def distribution_metrics_jax(
    base_logits: jax.Array,
    grpo_logits: jax.Array,
    target_token_ids: jax.Array,
    *,
    top_p: float = 0.7,
    candidate_cap: int = 4096,
    top_ks: tuple[int, ...] = DEFAULT_TOP_KS,
    rank_count: int = DEFAULT_RANK_COUNT,
) -> dict[str, jax.Array]:
  """JAX equivalent of :func:`distribution_metrics_numpy` for ``[B,V]``."""
  base_logits = base_logits.astype(jnp.float32)
  grpo_logits = grpo_logits.astype(jnp.float32)
  base_probabilities = jax.nn.softmax(base_logits, axis=-1)
  grpo_probabilities = jax.nn.softmax(grpo_logits, axis=-1)
  base_truncated, base_coverage, base_nucleus_size, base_candidates = (
      _jax_nucleus(
          base_probabilities, top_p=top_p, candidate_cap=candidate_cap
      )
  )
  grpo_truncated, grpo_coverage, grpo_nucleus_size, grpo_candidates = (
      _jax_nucleus(
          grpo_probabilities, top_p=top_p, candidate_cap=candidate_cap
      )
  )
  largest_k = max(max(top_ks), rank_count)
  _, base_top_ids = jax.lax.top_k(base_logits, largest_k)
  _, grpo_top_ids = jax.lax.top_k(grpo_logits, largest_k)
  promoted = grpo_top_ids[:, :rank_count]
  promoted_base_probabilities = jnp.take_along_axis(
      base_probabilities, promoted, axis=-1
  )
  target_ids = target_token_ids[:, None]
  target_base_probabilities = jnp.take_along_axis(
      base_probabilities, target_ids, axis=-1
  )[:, 0]
  target_grpo_probabilities = jnp.take_along_axis(
      grpo_probabilities, target_ids, axis=-1
  )[:, 0]
  target_base_logprobabilities = jnp.take_along_axis(
      jax.nn.log_softmax(base_logits, axis=-1), target_ids, axis=-1
  )[:, 0]
  target_grpo_logprobabilities = jnp.take_along_axis(
      jax.nn.log_softmax(grpo_logits, axis=-1), target_ids, axis=-1
  )[:, 0]
  overlaps = []
  for k in top_ks:
    matches = base_top_ids[:, :k, None] == grpo_top_ids[:, None, :k]
    overlaps.append(jnp.sum(matches, axis=(-2, -1), dtype=jnp.float32) / k)

  return {
      'js_full': _jax_js(base_probabilities, grpo_probabilities),
      'js_truncated': _jax_js(base_truncated, grpo_truncated),
      'base_entropy': _jax_entropy(base_probabilities),
      'grpo_entropy': _jax_entropy(grpo_probabilities),
      'base_nucleus_size': base_nucleus_size,
      'grpo_nucleus_size': grpo_nucleus_size,
      'base_candidate_covered_mass': base_coverage,
      'grpo_candidate_covered_mass': grpo_coverage,
      'nucleus_covered': (base_coverage + 1e-6 >= top_p)
      & (grpo_coverage + 1e-6 >= top_p),
      'base_top1_token_id': base_top_ids[:, 0],
      'grpo_top1_token_id': grpo_top_ids[:, 0],
      'top1_changed': base_top_ids[:, 0] != grpo_top_ids[:, 0],
      'target_base_probability': target_base_probabilities,
      'target_grpo_probability': target_grpo_probabilities,
      'target_base_logprob': target_base_logprobabilities,
      'target_grpo_logprob': target_grpo_logprobabilities,
      'target_base_rank': _jax_stable_ranks(base_logits, target_ids)[:, 0],
      'target_grpo_rank': _jax_stable_ranks(grpo_logits, target_ids)[:, 0],
      'grpo_top_token_ids': promoted,
      'grpo_top_base_probabilities': promoted_base_probabilities,
      'grpo_top_base_ranks': _jax_stable_ranks(base_logits, promoted),
      'topk_overlap': jnp.stack(overlaps, axis=-1),
      # Candidate IDs make top-p sampling reusable by cross-sampling without a
      # second vocabulary sort. They are deliberately omitted from Parquet.
      '_base_nucleus_candidate_ids': base_candidates,
      '_grpo_nucleus_candidate_ids': grpo_candidates,
  }
