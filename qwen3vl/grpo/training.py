"""Tunix-v1 GRPO objective and JAX/NNX training operations."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Sequence
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from tunix.rl import common as tunix_common

from qwen3vl import model as model_lib
from qwen3vl.grpo.config import SUPPORTED_LOSS_AGG_MODES, TrainerConfig

# QWEN3VL_GRAD_SHARDING=param constrains every micro-step gradient (and so the
# donated accumulator) to its parameter's own partition spec. Unconstrained,
# XLA keeps the gradient tree replicated over fsdp: each micro-step then
# all-reduces full bf16 weight gradients and adds them into an fsdp-replicated
# fp32 accumulator (2026-10-12 profile). Sharded, the reduction can be a
# reduce-scatter. Same sums; the reduction order may differ.
GRAD_SHARDING = os.environ.get('QWEN3VL_GRAD_SHARDING', '')
if GRAD_SHARDING not in ('', 'param'):
  raise ValueError(
      f'QWEN3VL_GRAD_SHARDING must be unset or "param", got {GRAD_SHARDING!r}'
  )


@dataclasses.dataclass(frozen=True, slots=True)
class CoreGRPOConfig:
  """Scalar configuration for the deterministic Tunix objective."""

  beta: float = 0.04
  epsilon: float = 0.2
  epsilon_high: float | None = None
  clip_ratio_c: float | None = None
  loss_agg_mode: str = 'sequence-mean-token-mean'

  def __post_init__(self) -> None:
    if self.beta < 0 or self.epsilon < 0:
      raise ValueError('beta and epsilon must be non-negative.')
    if self.resolved_epsilon_high < 0:
      raise ValueError('epsilon_high must be non-negative.')
    if self.clip_ratio_c is not None and self.clip_ratio_c <= 1:
      raise ValueError('clip_ratio_c must exceed 1 when set.')
    if self.loss_agg_mode not in SUPPORTED_LOSS_AGG_MODES:
      raise ValueError(
          f'Unsupported loss aggregation mode: {self.loss_agg_mode!r}.'
      )

  @property
  def resolved_epsilon_high(self) -> float:
    return self.epsilon if self.epsilon_high is None else self.epsilon_high


def compute_advantages(
    rewards: np.ndarray | Sequence[float],
    num_generations: int,
    *,
    epsilon: float = 1e-4,
) -> np.ndarray:
  """Compute Tunix group-relative advantages exactly."""
  if num_generations <= 1:
    raise ValueError('num_generations must be greater than 1.')
  rewards_array = np.asarray(rewards)
  if rewards_array.ndim != 1:
    raise ValueError(
        f'rewards must be rank 1. Received shape: {rewards_array.shape}'
    )
  if rewards_array.size % num_generations:
    raise ValueError(
        f'Reward count {rewards_array.size} is not divisible by '
        f'num_generations={num_generations}.'
    )
  if epsilon <= 0:
    raise ValueError('Advantage epsilon must be positive.')
  grouped = rewards_array.reshape(-1, num_generations)
  means = grouped.mean(axis=-1).repeat(num_generations)
  stds = grouped.std(axis=-1, ddof=1).repeat(num_generations)
  return (rewards_array - means) / (stds + epsilon)


def grpo_objective(
    per_token_logps: jax.Array,
    completion_mask: jax.Array,
    advantages: jax.Array,
    *,
    old_per_token_logps: jax.Array | None,
    ref_per_token_logps: jax.Array | None,
    config: CoreGRPOConfig,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Compute the clipped Tunix-v1 GRPO objective and sufficient metrics."""
  if per_token_logps.ndim != 2:
    raise ValueError('per_token_logps must have shape [batch, length].')
  if completion_mask.shape != per_token_logps.shape:
    raise ValueError('completion_mask must match per_token_logps.')
  if advantages.shape != (per_token_logps.shape[0],):
    raise ValueError(
        f'advantages must have shape {(per_token_logps.shape[0],)}.'
    )
  if old_per_token_logps is not None and (
      old_per_token_logps.shape != per_token_logps.shape
  ):
    raise ValueError('old_per_token_logps must match per_token_logps.')
  if config.beta != 0.0 and ref_per_token_logps is None:
    raise ValueError('ref_per_token_logps is required when beta is nonzero.')
  if ref_per_token_logps is not None and (
      ref_per_token_logps.shape != per_token_logps.shape
  ):
    raise ValueError('ref_per_token_logps must match per_token_logps.')

  mask = completion_mask.astype(jnp.float32)
  current = per_token_logps.astype(jnp.float32)
  old = (
      jax.lax.stop_gradient(current)
      if old_per_token_logps is None
      else old_per_token_logps.astype(jnp.float32)
  )
  advantages = advantages.astype(jnp.float32)
  # Match veRL's numerically safe GRPO ratio. The clamp is behaviorally inert
  # in the normal PPO trust region and prevents inf/NaN on extreme deltas.
  ratio = jnp.exp(jnp.clip(current - old, min=-20.0, max=20.0))
  clipped_ratio = jnp.clip(
      ratio, 1.0 - config.epsilon, 1.0 + config.resolved_epsilon_high
  )
  expanded_advantages = advantages[:, None]
  pg_losses_1 = -ratio * expanded_advantages
  pg_losses_2 = -clipped_ratio * expanded_advantages
  per_token_policy_loss = jnp.maximum(pg_losses_1, pg_losses_2)
  dual_clip_applied = jnp.zeros_like(per_token_policy_loss, dtype=jnp.bool_)
  if config.clip_ratio_c is not None:
    dual_clip_limit = -config.clip_ratio_c * expanded_advantages
    dual_clipped = jnp.minimum(dual_clip_limit, per_token_policy_loss)
    dual_clip_applied = (
        (expanded_advantages < 0)
        & (dual_clipped < per_token_policy_loss)
    )
    per_token_policy_loss = jnp.where(
        expanded_advantages < 0,
        dual_clipped,
        per_token_policy_loss,
    )
  per_token_loss = per_token_policy_loss
  raw_token_count = mask.sum()
  token_count = jnp.clip(raw_token_count, min=1.0)
  actually_clipped = pg_losses_2 > pg_losses_1
  below_low = ratio < 1.0 - config.epsilon
  above_high = ratio > 1.0 + config.resolved_epsilon_high
  pg_clipfrac = (actually_clipped * mask).sum() / token_count

  mean_kl = jnp.asarray(0.0, dtype=jnp.float32)
  ref_kl = jnp.zeros_like(current)
  if config.beta != 0.0:
    ref_kl = tunix_common.compute_kl_divergence(current, ref_per_token_logps)
    per_token_loss = per_token_loss + config.beta * ref_kl
    mean_kl = (ref_kl * mask).sum() / token_count

  policy_loss = tunix_common.aggregate_loss(
      per_token_policy_loss, mask, config.loss_agg_mode
  )
  kl_penalty_loss = tunix_common.aggregate_loss(
      config.beta * ref_kl, mask, config.loss_agg_mode
  )
  loss = tunix_common.aggregate_loss(per_token_loss, mask, config.loss_agg_mode)
  aux = {
      'kl': mean_kl,
      'policy_loss': policy_loss,
      'kl_penalty_loss': kl_penalty_loss,
      'pg_clipfrac': pg_clipfrac,
      'pg_dual_clipfrac': (dual_clip_applied * mask).sum() / token_count,
      'ratio_mean': (ratio * mask).sum() / token_count,
      'ppo_kl': ((old - current) * mask).sum() / token_count,
      'logp_mean': (current * mask).sum() / token_count,
      'metric_token_count': raw_token_count,
      'metric_completion_count': jnp.asarray(
          current.shape[0], dtype=jnp.float32
      ),
      'metric_logp_sum': (current * mask).sum(),
      'metric_logp_min': jnp.min(jnp.where(mask > 0, current, jnp.inf)),
      'metric_logp_max': jnp.max(jnp.where(mask > 0, current, -jnp.inf)),
      'metric_ratio_sum': (ratio * mask).sum(),
      'metric_ratio_min': jnp.min(jnp.where(mask > 0, ratio, jnp.inf)),
      'metric_ratio_max': jnp.max(jnp.where(mask > 0, ratio, -jnp.inf)),
      'metric_ppo_kl_sum': ((old - current) * mask).sum(),
      'metric_ppo_kl_min': jnp.min(
          jnp.where(mask > 0, old - current, jnp.inf)
      ),
      'metric_ppo_kl_max': jnp.max(
          jnp.where(mask > 0, old - current, -jnp.inf)
      ),
      'metric_old_low_var_kl_sum': (
          tunix_common.compute_kl_divergence(current, old) * mask
      ).sum(),
      'metric_ref_kl_sum': (ref_kl * mask).sum(),
      'metric_clip_low_count': (actually_clipped * below_low * mask).sum(),
      'metric_clip_high_count': (actually_clipped * above_high * mask).sum(),
      'metric_below_low_count': (below_low * mask).sum(),
      'metric_above_high_count': (above_high * mask).sum(),
  }
  return loss, aux


def completion_microbatch_loss_scales(
    completion_masks: Sequence[np.ndarray | jax.Array],
    loss_agg_mode: str,
) -> list[float]:
  """Return weights that make split gradients match one logical batch."""
  if not completion_masks:
    raise ValueError('At least one completion mask is required.')
  if loss_agg_mode not in SUPPORTED_LOSS_AGG_MODES:
    raise ValueError(f'Unsupported loss aggregation mode: {loss_agg_mode!r}.')
  arrays = [np.asarray(mask) for mask in completion_masks]
  if any(mask.ndim != 2 for mask in arrays):
    raise ValueError('Every completion mask must have shape [batch, length].')
  if loss_agg_mode == 'token-mean':
    weights = np.asarray([mask.sum() for mask in arrays], dtype=np.float64)
  else:
    weights = np.asarray([mask.shape[0] for mask in arrays], dtype=np.float64)
  total = float(weights.sum())
  if total <= 0:
    if loss_agg_mode == 'token-mean':
      return [0.0] * len(arrays)
    raise ValueError('Completion micro-batches contain no examples.')
  return (weights / total).tolist()


def compute_view(model: model_lib.Qwen3VL) -> model_lib.Qwen3VL:
  """Return ``model`` with float32 parameters cast to bfloat16 for compute.

  With fp32 master weights the optimizer updates fp32 parameters while the
  forward/backward runs in bfloat16 exactly as with bf16 parameters. The cast
  is differentiable, so gradients reach the fp32 parameters as float32. A
  bf16 model is returned unchanged.
  """
  graphdef, params, rest = nnx.split(model, nnx.Param, ...)
  if not any(
      getattr(leaf, 'dtype', None) == jnp.float32
      for leaf in jax.tree.leaves(params)
  ):
    return model
  params = jax.tree.map(
      lambda leaf: leaf.astype(jnp.bfloat16)
      if getattr(leaf, 'dtype', None) == jnp.float32 else leaf,
      params,
  )
  return nnx.merge(graphdef, params, rest)


def require_master_dtype(
    model: model_lib.Qwen3VL, optimizer: Any, master_weights_dtype: str
) -> None:
  """Fail if floating parameters or optimizer moments differ from the master dtype."""
  expected = jnp.dtype(master_weights_dtype)
  leaves = jax.tree.leaves(nnx.state(model, nnx.Param))
  leaves += jax.tree.leaves(nnx.state(optimizer, nnx.OptState)) if hasattr(nnx, 'OptState') else []
  bad = sorted({
      str(leaf.dtype) for leaf in leaves
      if hasattr(leaf, 'dtype') and jnp.issubdtype(leaf.dtype, jnp.floating)
      and leaf.dtype != expected
  })
  if bad:
    raise RuntimeError(
        f'Restored floating state has dtypes {bad}, expected {expected.name} '
        '(training.master_weights_dtype); refusing to train with mismatched precision.'
    )


def grpo_loss_fn(
    model: model_lib.Qwen3VL,
    input_tokens: jax.Array,
    positions: jax.Array,
    pixel_values: jax.Array,
    vision_grid,
    padding_mask: jax.Array,
    completion_mask: jax.Array,
    advantages: jax.Array,
    old_per_token_logps: jax.Array | None = None,
    ref_per_token_logps: jax.Array | None = None,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    clip_ratio_c: float | None = None,
    kl_coeff: float = 0.0,
    loss_agg_mode: str = 'sequence-mean-token-mean',
    log_metrics: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Run the multimodal actor and apply the Tunix-v1 objective."""
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  logits = logits[:, :-1, :].astype(jnp.float32)
  targets = input_tokens[:, 1:]
  per_token_logps = selected_token_logps(logits, targets)
  loss, core_aux = grpo_objective(
      per_token_logps,
      completion_mask[:, 1:].astype(jnp.float32),
      advantages,
      old_per_token_logps=old_per_token_logps,
      ref_per_token_logps=ref_per_token_logps,
      config=CoreGRPOConfig(
          beta=kl_coeff,
          epsilon=clip_eps_low,
          epsilon_high=clip_eps_high,
          clip_ratio_c=clip_ratio_c,
          loss_agg_mode=loss_agg_mode,
      ),
  )
  if log_metrics:
    aux = dict(core_aux)
    aux['clipfrac'] = core_aux['pg_clipfrac']
  else:
    zero = jnp.zeros(())
    aux = {'logp_mean': zero, 'clipfrac': zero, 'ppo_kl': zero, 'kl': zero}
  return loss, aux


def selected_token_logps(
    logits: jax.Array, targets: jax.Array
) -> jax.Array:
  """Return target-token log-probabilities without a full log-softmax result.

  The identity ``log p(target) = target_logit - logsumexp(logits)`` has the
  same value and derivative as gathering from ``log_softmax``. Expressing it
  directly lets XLA avoid retaining a separate full-vocabulary log-probability
  tensor in long-sequence forward/backward programs.
  """
  target_logits = jnp.take_along_axis(
      logits, targets[..., None], axis=-1
  )[..., 0]
  return target_logits - jax.nn.logsumexp(logits, axis=-1)


def _train_step_impl(
    model,
    optimizer,
    input_tokens,
    positions,
    pixel_values,
    vision_grid,
    padding_mask,
    completion_mask,
    advantages,
    old_per_token_logps=None,
    ref_per_token_logps=None,
    clip_eps_low=0.2,
    clip_eps_high=0.2,
    clip_ratio_c=None,
    kl_coeff=0.0,
    loss_agg_mode='sequence-mean-token-mean',
    log_metrics=False,
):
  def loss_only(current_model):
    return grpo_loss_fn(
        compute_view(current_model),
        input_tokens,
        positions,
        pixel_values,
        vision_grid,
        padding_mask,
        completion_mask,
        advantages,
        old_per_token_logps,
        ref_per_token_logps,
        clip_eps_low,
        clip_eps_high,
        clip_ratio_c,
        kl_coeff,
        loss_agg_mode,
        log_metrics,
    )

  (loss, aux), grads = nnx.value_and_grad(loss_only, has_aux=True)(model)
  grad_norm = optax.global_norm(grads)
  optimizer.update(model, grads)
  return loss, aux, grad_norm


train_step = nnx.jit(
    _train_step_impl,
    donate_argnames=('optimizer',),
    static_argnames=(
        'clip_eps_low', 'clip_eps_high', 'clip_ratio_c', 'kl_coeff',
        'loss_agg_mode',
        'log_metrics',
    ),
)


def _completion_grad_step_impl(
    model,
    input_tokens,
    positions,
    pixel_values,
    vision_grid,
    padding_mask,
    completion_mask,
    advantages,
    old_per_token_logps=None,
    ref_per_token_logps=None,
    clip_eps_low=0.2,
    clip_eps_high=0.2,
    clip_ratio_c=None,
    kl_coeff=0.0,
    loss_agg_mode='sequence-mean-token-mean',
    log_metrics=False,
):
  def loss_only(current_model):
    return grpo_loss_fn(
        compute_view(current_model),
        input_tokens,
        positions,
        pixel_values,
        vision_grid,
        padding_mask,
        completion_mask,
        advantages,
        old_per_token_logps,
        ref_per_token_logps,
        clip_eps_low,
        clip_eps_high,
        clip_ratio_c,
        kl_coeff,
        loss_agg_mode,
        log_metrics,
    )

  (loss, aux), grads = nnx.value_and_grad(loss_only, has_aux=True)(model)
  return loss, aux, grads


def _completion_grad_accumulate_step_impl(
    model,
    gradient_accumulator,
    loss_scale,
    input_tokens,
    positions,
    pixel_values,
    vision_grid,
    padding_mask,
    completion_mask,
    advantages,
    old_per_token_logps=None,
    ref_per_token_logps=None,
    clip_eps_low=0.2,
    clip_eps_high=0.2,
    clip_ratio_c=None,
    kl_coeff=0.0,
    loss_agg_mode='sequence-mean-token-mean',
    log_metrics=False,
):
  """Compute and accumulate one scaled microbatch gradient in one program.

  Donating a non-empty accumulator lets XLA alias the returned gradient tree
  to its input buffers. Long-sequence GRPO therefore does not need a second
  full gradient tree resident beside the prior microbatch accumulator while
  loading and executing the next backward program.
  """
  loss, aux, grads = _completion_grad_step_impl(
      model,
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      padding_mask,
      completion_mask,
      advantages,
      old_per_token_logps,
      ref_per_token_logps,
      clip_eps_low,
      clip_eps_high,
      clip_ratio_c,
      kl_coeff,
      loss_agg_mode,
      log_metrics,
  )
  scaled_grads = jax.tree.map(
      lambda gradient: gradient * loss_scale, grads
  )
  if GRAD_SHARDING == 'param':
    specs = nnx.get_partition_spec(nnx.state(model, nnx.Param))
    scaled_grads = jax.tree.map(
        lambda gradient, spec: model_lib.shard(gradient, tuple(spec)),
        scaled_grads,
        specs,
    )
  if gradient_accumulator is None:
    return loss, aux, scaled_grads
  return loss, aux, jax.tree.map(
      lambda accumulated, current: accumulated + current,
      gradient_accumulator,
      scaled_grads,
  )


completion_grad_accumulate_step = nnx.jit(
    _completion_grad_accumulate_step_impl,
    donate_argnames=('gradient_accumulator',),
    static_argnames=(
        'clip_eps_low', 'clip_eps_high', 'clip_ratio_c', 'kl_coeff',
        'loss_agg_mode',
        'log_metrics',
    ),
)


def _apply_completion_grads_impl(model, optimizer, grads):
  grad_norm = optax.global_norm(grads)
  optimizer.update(model, grads)
  return grad_norm


apply_completion_grads = nnx.jit(
    _apply_completion_grads_impl, donate_argnames=('optimizer',)
)


def _gradient_norm_impl(grads):
  return optax.global_norm(grads)


gradient_norm = nnx.jit(_gradient_norm_impl)


def _logps_step_impl(
    model, input_tokens, positions, pixel_values, vision_grid, padding_mask
):
  model = compute_view(model)
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  logits = logits[:, :-1, :].astype(jnp.float32)
  targets = input_tokens[:, 1:]
  return jax.lax.stop_gradient(
      selected_token_logps(logits, targets)
  )


logps_step = nnx.jit(_logps_step_impl)


def _entropy_step_impl(
    model,
    input_tokens,
    positions,
    pixel_values,
    vision_grid,
    padding_mask,
    completion_mask,
):
  model = compute_view(model)
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  log_probs = jax.nn.log_softmax(logits[:, :-1, :].astype(jnp.float32), axis=-1)
  entropy = -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)
  mask = completion_mask[:, 1:].astype(jnp.float32)
  return tuple(jax.lax.stop_gradient(value) for value in (
      jnp.sum(entropy * mask),
      jnp.sum(mask),
      jnp.min(jnp.where(mask > 0, entropy, jnp.inf)),
      jnp.max(jnp.where(mask > 0, entropy, -jnp.inf)),
  ))


entropy_step = nnx.jit(_entropy_step_impl)


def shard_optimizer_state(
    optimizer: nnx.Optimizer, mesh: jax.sharding.Mesh
) -> None:
  """Apply stable sharding constraints to optimizer state."""
  if mesh.empty:
    return
  state = nnx.state(optimizer, nnx.optimizer.OptState)
  specs = nnx.get_partition_spec(state)
  replicated = jax.sharding.PartitionSpec()
  specs = jax.tree.map(
      lambda leaf, spec: replicated if leaf.ndim == 0 else spec,
      state,
      specs,
  )
  nnx.update(
      optimizer, jax.lax.with_sharding_constraint(state, specs)
  )


def create_learning_rate_schedule(
    config: TrainerConfig,
) -> Callable[[Any], Any]:
  """Return the optimizer-count-indexed learning-rate schedule."""
  if config.lr_warmup_steps > 0:
    outer_schedule = optax.join_schedules(
        schedules=[
            optax.linear_schedule(
                init_value=0.0,
                end_value=config.learning_rate,
                transition_steps=config.lr_warmup_steps,
            ),
            optax.constant_schedule(config.learning_rate),
        ],
        boundaries=[config.lr_warmup_steps],
    )
    # Some upstream recipes advance their scheduler once after a group of
    # optimizer mutations (for example, Vero performs two mini-batch updates
    # and then one scheduler step per outer rollout). Floor-dividing the
    # restored optimizer counter reproduces that staircase exactly and keeps
    # resume behavior deterministic.
    schedule = lambda count: outer_schedule(
        count // config.lr_schedule_updates_per_step
    )
    return schedule
  return lambda _count: config.learning_rate


def create_optimizer(
    model: model_lib.Qwen3VL,
    mesh: jax.sharding.Mesh,
    config: TrainerConfig,
) -> tuple[nnx.Optimizer, Callable[[Any], Any]]:
  """Construct the single-update-per-logical-batch AdamW optimizer."""
  lr_fn = create_learning_rate_schedule(config)
  transform = optax.adamw(lr_fn, weight_decay=config.weight_decay)
  if config.grad_clip > 0:
    transform = optax.chain(
        optax.clip_by_global_norm(config.grad_clip), transform
    )
  with mesh:
    optimizer = nnx.Optimizer(model, transform, wrt=nnx.Param)
    shard_optimizer_state(optimizer, mesh)
  return optimizer, lr_fn
