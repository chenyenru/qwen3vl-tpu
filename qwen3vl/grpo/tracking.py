"""GRPO metrics, W&B logging, and Orbax checkpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import dataclasses
import jax
import logging
from typing import Any

from flax import nnx
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from etils import epath

from qwen3vl.grpo.config import TrainerConfig


logger = logging.getLogger(__name__)
FULL_STATE_ITEMS = frozenset({
    'model', 'optimizer', 'total_updates', 'rollout_step'
})


def initialize_wandb(
    config: TrainerConfig,
    *,
    is_primary: bool,
    extra_config: Mapping[str, Any] | None = None,
):
  if not config.wandb_enabled or not is_primary:
    return None
  import wandb

  return wandb.init(
      project=config.wandb_project,
      entity=config.wandb_entity,
      name=config.wandb_run_name,
      id=config.wandb_run_id,
      resume=config.wandb_resume,
      mode=config.wandb_mode,
      config={
          'model': config.model_id,
          'dataset': config.dataset_id,
          'task': config.dataset_task,
          **dict(extra_config or {}),
      },
  )


def create_checkpoint_manager(
    config: TrainerConfig,
) -> ocp.CheckpointManager | None:
  """Create the full-state manager, or return ``None`` for smoke runs."""
  if config.disable_checkpoints:
    return None
  return ocp.CheckpointManager(
      directory=config.ckpt_dir,
      options=ocp.CheckpointManagerOptions(
          save_interval_steps=config.ckpt_every_n_steps,
          max_to_keep=config.ckpt_max_to_keep,
      ),
  )


def checkpoint_restore_args(target, stored_metadata):
  """Keep current placement/shapes while restoring each stored array dtype."""
  args = ocp.checkpoint_utils.construct_restore_args(target=target)
  def preserve_dtype(path, arg):
    metadata = stored_metadata
    for entry in path:
      key = getattr(entry, 'key', getattr(entry, 'idx', getattr(entry, 'name', None)))
      if isinstance(metadata, dict) and str(key) in metadata:
        key = str(key)
      metadata = metadata[key]
    return dataclasses.replace(arg, dtype=metadata.dtype)
  return jax.tree_util.tree_map_with_path(preserve_dtype, args)


def restore_full_state(
    directory: str,
    step: int,
    model: Any,
    optimizer: Any,
    *,
    optimizer_updates_per_rollout: int,
) -> tuple[int, int]:
  """Restore mandatory model, optimizer, update, and rollout state."""
  manager = ocp.CheckpointManager(directory=directory)
  target = {
      'model': nnx.state(model, nnx.Param),
      'optimizer': nnx.state(optimizer, nnx.optimizer.OptState),
      'total_updates': np.asarray(0, dtype=np.int64),
      'rollout_step': np.asarray(0, dtype=np.int64),
  }
  # epath keeps gs:// URIs intact (pathlib.Path would collapse 'gs://' to 'gs:/').
  metadata = ocp.PyTreeCheckpointer().metadata(epath.Path(directory) / str(step) / 'default').item_metadata
  restore_args = checkpoint_restore_args(target, metadata.tree)
  try:
    restored = manager.restore(
        step,
        args=ocp.args.PyTreeRestore(
            item=target, restore_args=restore_args
        ),
    )
  finally:
    manager.close()
  validate_full_state_items(
      restored, checkpoint=f'Checkpoint {directory}/{step}'
  )
  total_updates = int(np.asarray(restored['total_updates']))
  rollout_step = int(np.asarray(restored['rollout_step']))
  restored_optimizer = restored['optimizer']
  try:
    optimizer_step = int(np.asarray(restored_optimizer['step']))
  except (KeyError, TypeError, ValueError) as error:
    raise RuntimeError(
        f'Checkpoint {directory}/{step} has no scalar optimizer step.'
    ) from error
  validate_restored_counters(
      requested_step=step,
      total_updates=total_updates,
      rollout_step=rollout_step,
      optimizer_step=optimizer_step,
      optimizer_updates_per_rollout=optimizer_updates_per_rollout,
      checkpoint=f'Checkpoint {directory}/{step}',
  )
  # Validate before mutating either object so every host fails from the same
  # pristine state when a checkpoint is corrupt or incompatible.
  nnx.update(model, restored['model'])
  nnx.update(optimizer, restored_optimizer)
  return total_updates, rollout_step


def validate_restored_counters(
    *,
    requested_step: int,
    total_updates: int,
    rollout_step: int,
    optimizer_step: int,
    optimizer_updates_per_rollout: int,
    checkpoint: str = 'Checkpoint',
) -> None:
  """Validate checkpoint directory, optimizer, and rollout counter ordering."""
  if optimizer_updates_per_rollout < 1:
    raise ValueError('optimizer_updates_per_rollout must be at least 1.')
  if total_updates != requested_step:
    raise RuntimeError(
        f'{checkpoint} requested step {requested_step} contains '
        f'total_updates={total_updates}.'
    )
  if optimizer_step != total_updates:
    raise RuntimeError(
        f'{checkpoint} has optimizer_step={optimizer_step}, but '
        f'total_updates={total_updates}.'
    )
  expected_rollout_step = (
      total_updates + optimizer_updates_per_rollout - 1
  ) // optimizer_updates_per_rollout
  if rollout_step != expected_rollout_step:
    raise RuntimeError(
        f'{checkpoint} has rollout_step={rollout_step}, expected '
        f'{expected_rollout_step}=ceil(total_updates={total_updates} / '
        'optimizer_updates_per_rollout='
        f'{optimizer_updates_per_rollout}).'
    )


def validate_full_state_items(
    state: Mapping[str, Any], *, checkpoint: str = 'Checkpoint'
) -> None:
  """Reject model-only or otherwise incomplete checkpoint payloads."""
  missing = sorted(FULL_STATE_ITEMS - set(state))
  if missing:
    raise RuntimeError(
        f'{checkpoint} is not a full Tunix state; missing items: {missing}.'
    )


def save_full_state(
    manager: ocp.CheckpointManager,
    *,
    step: int,
    rollout_step: int,
    model: Any,
    optimizer: Any,
    force: bool,
) -> bool:
  """Synchronously save the complete resumable Tunix state; return whether Orbax wrote it."""
  saved = manager.save(
      step,
      args=ocp.args.PyTreeSave(item={
          'model': nnx.state(model, nnx.Param),
          'optimizer': nnx.state(optimizer, nnx.optimizer.OptState),
          'total_updates': np.asarray(step, dtype=np.int64),
          'rollout_step': np.asarray(rollout_step, dtype=np.int64),
      }),
      force=force,
      custom_metadata={
          'qwen3vl_full_state_schema_version': 1,
          'total_updates': int(step),
          'optimizer_step': int(step),
          'rollout_step': int(rollout_step),
      },
  )
  manager.wait_until_finished()
  return bool(saved)


ADDITIVE_AUX_KEYS = frozenset({
    'metric_token_count',
    'metric_completion_count',
    'metric_logp_sum',
    'metric_ratio_sum',
    'metric_ppo_kl_sum',
    'metric_old_low_var_kl_sum',
    'metric_ref_kl_sum',
    'metric_clip_low_count',
    'metric_clip_high_count',
    'metric_below_low_count',
    'metric_above_high_count',
})
MIN_AUX_KEYS = frozenset({
    'metric_logp_min', 'metric_ratio_min', 'metric_ppo_kl_min'
})
MAX_AUX_KEYS = frozenset({
    'metric_logp_max', 'metric_ratio_max', 'metric_ppo_kl_max'
})
WEIGHTED_AUX_KEYS = frozenset({'policy_loss', 'kl_penalty_loss'})

TRAIN_HOST_FIELDS = (
    'optimizer_step', 'rollout_step', 'loss_numerator',
    'policy_loss_numerator', 'kl_penalty_loss_numerator', 'loss_weight',
    'grad_norm', 'grad_clip_scale', 'lr', 'update_sec',
    'metric_token_count', 'metric_completion_count', 'metric_logp_sum',
    'metric_logp_min', 'metric_logp_max', 'metric_ratio_sum',
    'metric_ratio_min', 'metric_ratio_max', 'metric_ppo_kl_sum',
    'metric_ppo_kl_min', 'metric_ppo_kl_max',
    'metric_old_low_var_kl_sum', 'metric_ref_kl_sum',
    'metric_clip_low_count', 'metric_clip_high_count',
    'metric_below_low_count', 'metric_above_high_count',
)


def entropy_is_due(rollout_step: int, every_n_rollouts: int) -> bool:
  """Whether sampled entropy runs on this rollout (1, 1 + N, ...)."""
  return (
      every_n_rollouts > 0
      and rollout_step >= 1
      and (rollout_step - 1) % every_n_rollouts == 0
  )


def validate_checkpoint_cadence(
    *,
    checkpoints_disabled: bool,
    every_n_steps: int,
    optimizer_updates_per_rollout: int,
) -> None:
  """Reject cadences that cannot be observed at rollout boundaries."""
  if every_n_steps < 1:
    raise ValueError('Checkpoint cadence must be at least 1.')
  if (
      not checkpoints_disabled
      and every_n_steps % optimizer_updates_per_rollout
  ):
    raise ValueError(
        'Under tunix-v1, QWEN3VL_CKPT_EVERY_N_STEPS must be divisible '
        'by optimizer_updates_per_outer_step because checkpoints are only '
        'considered at rollout boundaries. Got cadence '
        f'{every_n_steps} and {optimizer_updates_per_rollout} updates/rollout.'
    )

def merge_objective_aux(
    accumulated: Mapping[str, Any] | None,
    current: Mapping[str, Any],
    loss_scale: Any,
) -> dict[str, Any]:
  """Merge one completion micro-batch without distorting metric statistics."""
  if accumulated is None:
    result = {}
    for key, value in current.items():
      unscaled = (
          key in ADDITIVE_AUX_KEYS or key in MIN_AUX_KEYS
          or key in MAX_AUX_KEYS
      )
      # Aliases are loss-scale weighted like on every later micro-batch (the
      # first one used to enter unweighted).
      result[key] = value if unscaled else value * loss_scale
    return result
  result = dict(accumulated)
  for key, value in current.items():
    if key in WEIGHTED_AUX_KEYS:
      result[key] = result[key] + value * loss_scale
    elif key in ADDITIVE_AUX_KEYS:
      result[key] = result[key] + value
    elif key in MIN_AUX_KEYS:
      result[key] = jnp.minimum(result[key], value)
    elif key in MAX_AUX_KEYS:
      result[key] = jnp.maximum(result[key], value)
    else:
      # Normalized compatibility aliases are finalized from sufficient stats.
      result[key] = result.get(key, 0) + value * loss_scale
  return result


def _summary(values: Any) -> dict[str, float]:
  a = np.asarray(values, dtype=np.float64).reshape(-1)
  if not a.size:
    return {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
  return {
      'mean': float(a.mean()),
      'std': float(a.std(ddof=0)),
      'min': float(a.min()),
      'max': float(a.max()),
  }


def _put_summary(out: dict[str, float], prefix: str, values: Any) -> None:
  for suffix, value in _summary(values).items():
    out[f'{prefix}/{suffix}'] = value


def aggregate_rollout_metrics(
    *,
    rewards: Any,
    raw_answer_rewards: Any,
    answer_rewards: Any,
    raw_format_rewards: Any,
    weighted_format_rewards: Any,
    dapo_overlong_rewards: Any,
    advantages: Any,
    group_reward_stds: Any,
    completion_lengths: Any,
    terminated: Any,
    prompt_token_count: int,
    timings: Mapping[str, Sequence[float] | float],
) -> dict[str, float]:
  """Create canonical Tunix/TRL rollout metrics from global host data."""
  out: dict[str, float] = {}
  _put_summary(out, 'reward', rewards)
  _put_summary(out, 'reward/answer_raw', raw_answer_rewards)
  _put_summary(out, 'reward/answer', answer_rewards)
  _put_summary(out, 'reward/format_raw', raw_format_rewards)
  _put_summary(out, 'reward/format_weighted', weighted_format_rewards)
  _put_summary(out, 'reward/dapo_overlong', dapo_overlong_rewards)
  _put_summary(out, 'advantage', advantages)
  advantages_a = np.asarray(advantages, dtype=np.float64).reshape(-1)
  out['advantage/zero_fraction'] = float(np.mean(advantages_a == 0))
  _put_summary(out, 'reward/group_std', group_reward_stds)
  group_stds = np.asarray(group_reward_stds, dtype=np.float64).reshape(-1)
  out['reward/group_zero_std_fraction'] = float(np.mean(group_stds < 1e-6))
  out['frac_reward_zero_std'] = out['reward/group_zero_std_fraction']

  lengths = np.asarray(completion_lengths, dtype=np.float64).reshape(-1)
  terminated_a = np.asarray(terminated, dtype=bool).reshape(-1)
  _put_summary(out, 'completion/length', lengths)
  out['completion/count'] = float(lengths.size)
  out['completion/token_count'] = float(lengths.sum())
  out['completion/terminated_count'] = float(terminated_a.sum())
  out['completion/truncation_ratio'] = float(np.mean(~terminated_a))
  if np.any(terminated_a):
    _put_summary(out, 'completion/terminated_length', lengths[terminated_a])

  out['tokens/prompt'] = float(prompt_token_count)
  out['tokens/completion'] = float(lengths.sum())
  out['tokens/total'] = float(prompt_token_count + lengths.sum())
  out['num_tokens'] = out['tokens/total']
  for name, values in timings.items():
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    out[f'timing/{name}_sec'] = float(vals.max()) if vals.size else 0.0
  total_sec = max(out.get('timing/total_step_sec', 0.0), 1e-12)
  rollout_sec = max(out.get('timing/rollout_sec', 0.0), 1e-12)
  out['throughput/completion_tokens_per_sec'] = float(lengths.sum() / total_sec)
  out['throughput/rollout_tokens_per_sec'] = float(lengths.sum() / rollout_sec)

  # TRL-style canonical aliases.
  out['reward'] = out['reward/mean']
  out['reward_std'] = out['reward/std']
  for suffix in ('mean', 'min', 'max'):
    out[f'completions/{suffix}_length'] = out[
        f'completion/length/{suffix}'
    ]
  if np.any(terminated_a):
    for suffix in ('mean', 'min', 'max'):
      out[f'completions/{suffix}_terminated_length'] = out[
          f'completion/terminated_length/{suffix}'
      ]
  out['completions/clipped_ratio'] = out['completion/truncation_ratio']
  out['step_time'] = out.get('timing/total_step_sec', 0.0)

  # Backward-compatible aliases whose meaning remains unchanged.
  for suffix in ('mean', 'min', 'max'):
    out[f'actor_critic/score/{suffix}'] = out[f'reward/{suffix}']
    out[f'actor_critic/rewards/answer/{suffix}'] = out[
        f'reward/answer/{suffix}'
    ]
    out[f'actor_critic/rewards/answer_raw/{suffix}'] = out[
        f'reward/answer_raw/{suffix}'
    ]
    out[f'actor_critic/rewards/format/{suffix}'] = out[
        f'reward/format_weighted/{suffix}'
    ]
    out[f'advantages/{suffix}'] = out[f'advantage/{suffix}']
    out[f'response_length/{suffix}'] = out[f'completion/length/{suffix}']
  out['advantages/collapse_frac'] = out['reward/group_zero_std_fraction']
  return out


def aggregate_train_update(
    host_records: Sequence[Mapping[str, float]],
    *,
    beta: float,
) -> dict[str, float]:
  """Reduce one optimizer update across hosts from additive sufficient stats."""
  if not host_records:
    raise ValueError('At least one host train record is required.')
  token_count = sum(r['metric_token_count'] for r in host_records)
  loss_weight = sum(r['loss_weight'] for r in host_records)
  safe_tokens = max(token_count, 1.0)
  safe_weight = max(loss_weight, 1.0)
  sum_key = lambda key: sum(r[key] for r in host_records)
  min_key = lambda key: min(r[key] for r in host_records)
  max_key = lambda key: max(r[key] for r in host_records)

  out = {
      'loss/total': sum_key('loss_numerator') / safe_weight,
      'loss/policy': sum_key('policy_loss_numerator') / safe_weight,
      'loss/kl_penalty': sum_key('kl_penalty_loss_numerator') / safe_weight,
      'actor/grad_norm': max_key('grad_norm'),
      'actor/grad_clip_scale': min_key('grad_clip_scale'),
      'optim/lr': host_records[0]['lr'],
      'policy/logp_mean': sum_key('metric_logp_sum') / safe_tokens,
      'policy/logp_min': min_key('metric_logp_min'),
      'policy/logp_max': max_key('metric_logp_max'),
      'policy/importance_ratio_mean': sum_key('metric_ratio_sum') / safe_tokens,
      'policy/importance_ratio_min': min_key('metric_ratio_min'),
      'policy/importance_ratio_max': max_key('metric_ratio_max'),
      'policy/ppo_kl': sum_key('metric_ppo_kl_sum') / safe_tokens,
      'policy/ppo_kl_min': min_key('metric_ppo_kl_min'),
      'policy/ppo_kl_max': max_key('metric_ppo_kl_max'),
      'policy/low_var_kl': (
          sum_key('metric_old_low_var_kl_sum') / safe_tokens
      ),
      'actor/clip_ratio/low': sum_key('metric_clip_low_count') / safe_tokens,
      'actor/clip_ratio/high': sum_key('metric_clip_high_count') / safe_tokens,
      'actor/clip_ratio/total': (
          sum_key('metric_clip_low_count')
          + sum_key('metric_clip_high_count')
      ) / safe_tokens,
      'actor/clip_region/low': (
          sum_key('metric_below_low_count') / safe_tokens
      ),
      'actor/clip_region/high': (
          sum_key('metric_above_high_count') / safe_tokens
      ),
      'timing/update_sec': max_key('update_sec'),
      'optimizer_step': int(host_records[0]['optimizer_step']),
      'rollout_step': int(host_records[0]['rollout_step']),
  }
  if beta > 0:
    out['reference/kl'] = sum_key('metric_ref_kl_sum') / safe_tokens
    out['kl'] = out['reference/kl']
  out['loss'] = out['loss/total']
  out['policy_loss'] = out['loss/policy']
  out['grad_norm'] = out['actor/grad_norm']
  out['learning_rate'] = out['optim/lr']
  out['actor/pg_clipfrac'] = out['actor/clip_ratio/total']
  out['clip_ratio/low_mean'] = out['actor/clip_ratio/low']
  out['clip_ratio/high_mean'] = out['actor/clip_ratio/high']
  out['clip_ratio/region_mean'] = out['actor/clip_ratio/total']
  out['actor/ppo_kl/mean'] = out['policy/ppo_kl']
  out['actor/ppo_kl/min'] = out['policy/ppo_kl_min']
  out['actor/ppo_kl/max'] = out['policy/ppo_kl_max']
  return out


def pack_train_records(records: Sequence[Mapping[str, float]]) -> np.ndarray:
  """Pack local records into one fixed-width all-gather payload."""
  return np.asarray(
      [[record[field] for field in TRAIN_HOST_FIELDS] for record in records],
      dtype=np.float32,
  )


def aggregate_gathered_train_records(
    gathered: Any, *, beta: float
) -> list[dict[str, float]]:
  """Reduce a ``[hosts, updates, fields]`` payload into W&B records."""
  values = np.asarray(gathered, dtype=np.float64)
  if values.ndim == 2:
    values = values[None, ...]
  if values.ndim != 3 or values.shape[-1] != len(TRAIN_HOST_FIELDS):
    raise ValueError(
        'Gathered train payload must have shape [hosts, updates, fields]; '
        f'got {values.shape}.'
    )
  result = []
  for update_index in range(values.shape[1]):
    host_records = [
        dict(zip(TRAIN_HOST_FIELDS, values[host, update_index], strict=True))
        for host in range(values.shape[0])
    ]
    result.append(aggregate_train_update(host_records, beta=beta))
  return result


def log_rollout_updates(
    wandb: Any,
    train_records: Sequence[Mapping[str, float]],
    rollout_metrics: Mapping[str, float],
) -> None:
  for index, record in enumerate(train_records):
    payload = dict(record)
    if index == len(train_records) - 1:
      payload.update(rollout_metrics)
    step = int(record['optimizer_step'])
    payload['trainer_step'] = step
    wandb.log(payload, step=step, commit=True)


def update_wandb_rollout_progress(
    wandb: Any,
    *,
    rollout_step: int,
    optimizer_updates_completed: int,
    chunks_completed: int,
    chunks_total: int,
    last_chunk_seconds: float,
) -> None:
  """Publish live rollout progress without advancing W&B history steps."""
  try:
    wandb.summary.update({
        'progress/phase': 'rollout',
        'progress/rollout_step': rollout_step,
        'progress/optimizer_updates_completed': optimizer_updates_completed,
        'progress/rollout_chunks_completed': chunks_completed,
        'progress/rollout_chunks_total': chunks_total,
        'progress/rollout_fraction': chunks_completed / chunks_total,
        'progress/last_chunk_seconds': last_chunk_seconds,
    })
  except Exception:
    logger.warning('Failed to update W&B rollout progress summary.', exc_info=True)
