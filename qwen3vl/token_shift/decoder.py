"""Compiled same-prefix dual-policy scoring and cross-sampling."""

from __future__ import annotations

from functools import partial
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp

from qwen3vl.token_shift.metrics import DEFAULT_TOP_KS
from qwen3vl.token_shift.metrics import distribution_metrics_jax


def _compact_metrics(metrics: dict[str, jax.Array]) -> dict[str, jax.Array]:
  return {name: value for name, value in metrics.items() if not name.startswith('_')}


def _last_logits(logits: jax.Array) -> jax.Array:
  return logits[:, -1, :].astype(jnp.float32)


def _next_positions(prompt_positions: jax.Array, prompt_mask: jax.Array) -> jax.Array:
  masked = jnp.where(prompt_mask, prompt_positions[0], -1)
  return jnp.max(masked, axis=-1).astype(jnp.int32) + 1


def _decode_positions(position: jax.Array) -> jax.Array:
  return jnp.broadcast_to(position[None, :, None], (3, position.shape[0], 1))


@partial(
    nnx.jit,
    static_argnames=('cache_size', 'top_p', 'candidate_cap', 'top_ks'),
)
def score_forced_trajectory(
    base_model: Any,
    grpo_model: Any,
    *,
    prompt_tokens: jax.Array,
    prompt_positions: jax.Array,
    prompt_mask: jax.Array,
    pixel_values: jax.Array,
    vision_grid: Any,
    completion_tokens: jax.Array,
    cache_size: int,
    top_p: float = 0.7,
    candidate_cap: int = 4096,
    top_ks: tuple[int, ...] = DEFAULT_TOP_KS,
) -> dict[str, jax.Array]:
  """Teacher-force one trajectory through base and GRPO on the same prefix.

  ``completion_tokens`` has a static bucket width. Callers slice the returned
  metrics to the real completion length. Full-vocabulary logits exist only as
  loop-local temporaries and are never accumulated over sequence positions.
  """
  if completion_tokens.ndim != 1:
    raise ValueError('completion_tokens must be a rank-one static bucket.')
  batch_size, prompt_length = prompt_tokens.shape
  if batch_size != 1:
    raise ValueError('the audited scorer requires one trajectory per TP host.')
  if prompt_length + completion_tokens.shape[0] > cache_size:
    raise ValueError('prompt plus completion bucket exceeds cache_size.')

  base_cache = base_model.init_cache(
      batch_size, cache_size, base_model.config.param_dtype
  )
  grpo_cache = grpo_model.init_cache(
      batch_size, cache_size, grpo_model.config.param_dtype
  )
  base_logits, base_cache = base_model(
      prompt_tokens,
      prompt_positions,
      pixel_values,
      vision_grid,
      base_cache,
      prompt_mask,
  )
  grpo_logits, grpo_cache = grpo_model(
      prompt_tokens,
      prompt_positions,
      pixel_values,
      vision_grid,
      grpo_cache,
      prompt_mask,
  )
  first_metrics = _compact_metrics(distribution_metrics_jax(
      _last_logits(base_logits),
      _last_logits(grpo_logits),
      completion_tokens[:1],
      top_p=top_p,
      candidate_cap=candidate_cap,
      top_ks=top_ks,
  ))

  token_valid_mask = jnp.pad(
      prompt_mask,
      ((0, 0), (0, cache_size - prompt_length)),
      constant_values=False,
  )
  next_positions = _next_positions(prompt_positions, prompt_mask)

  def step(carry, inputs):
    current_base_cache, current_grpo_cache, valid_mask = carry
    index, previous_token, target_token = inputs
    valid_mask = valid_mask.at[:, prompt_length + index].set(True)
    position = next_positions + index
    token = previous_token.reshape(batch_size, 1)
    base_next, current_base_cache = base_model(
        token,
        _decode_positions(position),
        None,
        None,
        current_base_cache,
        valid_mask,
    )
    grpo_next, current_grpo_cache = grpo_model(
        token,
        _decode_positions(position),
        None,
        None,
        current_grpo_cache,
        valid_mask,
    )
    observed = _compact_metrics(distribution_metrics_jax(
        _last_logits(base_next),
        _last_logits(grpo_next),
        target_token.reshape(batch_size),
        top_p=top_p,
        candidate_cap=candidate_cap,
        top_ks=top_ks,
    ))
    return (
        current_base_cache,
        current_grpo_cache,
        valid_mask,
    ), observed

  if completion_tokens.shape[0] == 1:
    return jax.tree.map(lambda value: value[:, None, ...], first_metrics)
  indices = jnp.arange(completion_tokens.shape[0] - 1, dtype=jnp.int32)
  _, remaining = jax.lax.scan(
      step,
      (base_cache, grpo_cache, token_valid_mask),
      (indices, completion_tokens[:-1], completion_tokens[1:]),
  )
  # scan returns [T-1,B,...]; normalize every metric to [B,T,...].
  remaining = jax.tree.map(lambda value: jnp.swapaxes(value, 0, 1), remaining)
  return jax.tree.map(
      lambda first, rest: jnp.concatenate([first[:, None, ...], rest], axis=1),
      first_metrics,
      remaining,
  )


def _sample_top_p(
    logits: jax.Array,
    key: jax.Array,
    *,
    top_p: float,
    candidate_cap: int,
) -> tuple[jax.Array, jax.Array]:
  probabilities = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
  candidate_probabilities, candidate_ids = jax.lax.top_k(
      probabilities, candidate_cap
  )
  cumulative = jnp.cumsum(candidate_probabilities, axis=-1)
  keep = (cumulative - candidate_probabilities) < top_p
  categorical_logits = jnp.where(
      keep, jnp.log(candidate_probabilities), -jnp.inf
  )
  sampled_index = jax.random.categorical(key, categorical_logits, axis=-1)
  sampled_token = jnp.take_along_axis(
      candidate_ids, sampled_index[:, None], axis=-1
  )[:, 0]
  coverage = jnp.sum(candidate_probabilities, axis=-1)
  return sampled_token, coverage


def _decision(
    *,
    base_logits: jax.Array,
    grpo_logits: jax.Array,
    base_key: jax.Array,
    grpo_key: jax.Array,
    step_index: jax.Array,
    primary_is_grpo: bool,
    threshold: float,
    budget: int,
    interventions_used: jax.Array,
    active: jax.Array,
    stop_token_ids: jax.Array,
    pad_token_id: int,
    top_p: float,
    candidate_cap: int,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
  dummy_target = jnp.zeros((base_logits.shape[0],), dtype=jnp.int32)
  observed = distribution_metrics_jax(
      base_logits,
      grpo_logits,
      dummy_target,
      top_p=top_p,
      candidate_cap=candidate_cap,
      top_ks=DEFAULT_TOP_KS,
  )
  base_sample, base_coverage = _sample_top_p(
      base_logits,
      jax.random.fold_in(base_key, step_index),
      top_p=top_p,
      candidate_cap=candidate_cap,
  )
  grpo_sample, grpo_coverage = _sample_top_p(
      grpo_logits,
      jax.random.fold_in(grpo_key, step_index),
      top_p=top_p,
      candidate_cap=candidate_cap,
  )
  may_intervene = (budget < 0) | (interventions_used < budget)
  triggered = active & (observed['js_truncated'] > threshold) & may_intervene
  primary_sample = jnp.where(primary_is_grpo, grpo_sample, base_sample)
  intervention_sample = jnp.where(primary_is_grpo, base_sample, grpo_sample)
  selected = jnp.where(triggered, intervention_sample, primary_sample)
  selected = jnp.where(active, selected, jnp.int32(pad_token_id))
  effective = triggered & (base_sample != grpo_sample)
  is_stop = active & jnp.isin(selected, stop_token_ids)
  new_active = active & ~is_stop
  new_count = interventions_used + triggered.astype(jnp.int32)
  return selected, new_active, {
      'js_truncated': observed['js_truncated'],
      'js_full': observed['js_full'],
      'base_sample': base_sample,
      'grpo_sample': grpo_sample,
      'selected_token': selected,
      'decision_valid': active,
      'output_valid': active & ~is_stop,
      'triggered': triggered,
      'effective': effective,
      'interventions_used': new_count,
      'nucleus_covered': observed['nucleus_covered']
      & (base_coverage + 1e-6 >= top_p)
      & (grpo_coverage + 1e-6 >= top_p),
  }


@partial(
    nnx.jit,
    static_argnames=(
        'primary_is_grpo', 'cache_size', 'top_p', 'candidate_cap',
        'max_new_tokens'
    ),
)
def crosssample_trajectory(
    base_model: Any,
    grpo_model: Any,
    *,
    prompt_tokens: jax.Array,
    prompt_positions: jax.Array,
    prompt_mask: jax.Array,
    pixel_values: jax.Array,
    vision_grid: Any,
    base_key: jax.Array,
    grpo_key: jax.Array,
    primary_is_grpo: bool,
    threshold: float,
    budget: int,
    stop_token_ids: jax.Array,
    pad_token_id: int,
    cache_size: int,
    max_new_tokens: int = 8192,
    top_p: float = 0.7,
    candidate_cap: int = 4096,
) -> dict[str, jax.Array]:
  """Run online forward/reverse cross-sampling on one shared prefix."""
  batch_size, prompt_length = prompt_tokens.shape
  if batch_size != 1:
    raise ValueError('the audited cross-sampler requires batch size one.')
  if prompt_length + max_new_tokens > cache_size:
    raise ValueError('prompt plus max_new_tokens exceeds cache_size.')
  base_cache = base_model.init_cache(
      batch_size, cache_size, base_model.config.param_dtype
  )
  grpo_cache = grpo_model.init_cache(
      batch_size, cache_size, grpo_model.config.param_dtype
  )
  base_logits, base_cache = base_model(
      prompt_tokens, prompt_positions, pixel_values, vision_grid,
      base_cache, prompt_mask
  )
  grpo_logits, grpo_cache = grpo_model(
      prompt_tokens, prompt_positions, pixel_values, vision_grid,
      grpo_cache, prompt_mask
  )
  active = jnp.ones((batch_size,), dtype=jnp.bool_)
  count = jnp.zeros((batch_size,), dtype=jnp.int32)
  first_token, active, first = _decision(
      base_logits=_last_logits(base_logits),
      grpo_logits=_last_logits(grpo_logits),
      base_key=base_key,
      grpo_key=grpo_key,
      step_index=jnp.int32(0),
      primary_is_grpo=primary_is_grpo,
      threshold=threshold,
      budget=budget,
      interventions_used=count,
      active=active,
      stop_token_ids=stop_token_ids,
      pad_token_id=pad_token_id,
      top_p=top_p,
      candidate_cap=candidate_cap,
  )
  count = first['interventions_used']
  valid_mask = jnp.pad(
      prompt_mask,
      ((0, 0), (0, cache_size - prompt_length)),
      constant_values=False,
  )
  next_positions = _next_positions(prompt_positions, prompt_mask)

  def step(carry, step_index):
    (
        current_base_cache,
        current_grpo_cache,
        current_mask,
        previous_token,
        current_active,
        current_count,
    ) = carry
    previous_index = step_index - 1
    current_mask = current_mask.at[
        :, prompt_length + previous_index
    ].set(True)
    position = next_positions + previous_index
    token = previous_token.reshape(batch_size, 1)
    base_next, current_base_cache = base_model(
        token, _decode_positions(position), None, None,
        current_base_cache, current_mask
    )
    grpo_next, current_grpo_cache = grpo_model(
        token, _decode_positions(position), None, None,
        current_grpo_cache, current_mask
    )
    selected, current_active, event = _decision(
        base_logits=_last_logits(base_next),
        grpo_logits=_last_logits(grpo_next),
        base_key=base_key,
        grpo_key=grpo_key,
        step_index=step_index,
        primary_is_grpo=primary_is_grpo,
        threshold=threshold,
        budget=budget,
        interventions_used=current_count,
        active=current_active,
        stop_token_ids=stop_token_ids,
        pad_token_id=pad_token_id,
        top_p=top_p,
        candidate_cap=candidate_cap,
    )
    return (
        current_base_cache,
        current_grpo_cache,
        current_mask,
        selected,
        current_active,
        event['interventions_used'],
    ), event

  if max_new_tokens == 1:
    return jax.tree.map(lambda value: value[:, None, ...], first)
  _, remaining = jax.lax.scan(
      step,
      (base_cache, grpo_cache, valid_mask, first_token, active, count),
      jnp.arange(1, max_new_tokens, dtype=jnp.int32),
  )
  remaining = jax.tree.map(lambda value: jnp.swapaxes(value, 0, 1), remaining)
  return jax.tree.map(
      lambda initial, rest: jnp.concatenate([initial[:, None, ...], rest], 1),
      first,
      remaining,
  )
