"""Globally aggregated GRPO metrics and persistent run tracking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import logging
import os
from typing import Any

from flax import nnx
import numpy as np
import jax.numpy as jnp
import orbax.checkpoint as ocp

from qwen3vl.grpo import SEMANTICS_VERSION
from qwen3vl.grpo.config import TrainerConfig


logger = logging.getLogger(__name__)

RUN_MANIFEST_FILENAME = 'grpo_run_config.json'
WANDB_RUN_ID_FILENAME = 'wandb_run_id.txt'
WANDB_LOGGED_UNTIL_FILENAME = 'wandb_logged_until.txt'
FULL_STATE_ITEMS = frozenset({
    'model', 'optimizer', 'total_updates', 'rollout_step'
})


def append_gradient_diagnostics(
    directory: str | os.PathLike[str],
    process_index: int,
    records: Sequence[Mapping[str, Any]],
) -> str:
  """Append prompt and optimizer-update magnitudes to one process JSONL."""
  directory = os.fspath(directory)
  os.makedirs(directory, exist_ok=True)
  path = os.path.join(
      directory, f'process_{int(process_index):05d}.jsonl'
  )
  with open(path, 'a', encoding='utf-8') as file:
    for record in records:
      file.write(json.dumps(dict(record), ensure_ascii=False) + '\n')
  return path


def read_text_file(
    directory: str | os.PathLike[str] | None, filename: str
) -> str | None:
  """Read a stripped tracking metadata file when it exists."""
  if not directory:
    return None
  try:
    path = os.path.join(os.fspath(directory), filename)
    with open(path, encoding='utf-8') as file:
      return file.read().strip() or None
  except OSError:
    return None


def read_int_file(
    directory: str | os.PathLike[str] | None, filename: str
) -> int | None:
  """Read an integer tracking watermark when it exists and is valid."""
  text = read_text_file(directory, filename)
  if text is None:
    return None
  try:
    return int(text)
  except ValueError:
    return None


def write_text_file(
    directory: str | os.PathLike[str], filename: str, value: str
) -> None:
  """Persist one small tracking metadata value."""
  directory = os.fspath(directory)
  os.makedirs(directory, exist_ok=True)
  with open(os.path.join(directory, filename), 'w', encoding='utf-8') as file:
    file.write(f'{value}\n')


def write_int_file(
    directory: str | os.PathLike[str], filename: str, value: int
) -> None:
  """Persist one integer tracking watermark."""
  write_text_file(directory, filename, str(int(value)))


def validate_wandb_append_only_resume(
    *, enabled: bool, checkpoint_directory: str,
    resume_directory: str | None, start_step: int,
) -> int | None:
  """Reject a W&B resume that could overwrite already logged history."""
  if not enabled:
    return None
  logged_until = read_int_file(
      checkpoint_directory, WANDB_LOGGED_UNTIL_FILENAME
  )
  if (
      resume_directory
      and logged_until is not None
      and start_step < logged_until
  ):
    raise RuntimeError(
        'Refusing W&B resume that could overwrite old history: '
        f'{WANDB_LOGGED_UNTIL_FILENAME} says step {logged_until} was already '
        f'logged, but resume starts from checkpoint step {start_step}. Resume '
        'from a checkpoint at or after the logged step, set QWEN3VL_WANDB=0, '
        'or use a new WANDB_RUN_ID for a separate run.'
    )
  return logged_until


def resolve_wandb_identity(config: TrainerConfig) -> tuple[str | None, str]:
  """Resolve stable W&B run identity without initializing the client."""
  run_id = config.wandb_run_id
  if config.wandb_enabled and run_id is None and config.resume_from:
    same_directory = os.path.abspath(config.resume_from) == os.path.abspath(
        config.ckpt_dir
    )
    if same_directory:
      run_id = read_text_file(config.ckpt_dir, WANDB_RUN_ID_FILENAME)
      if run_id is None:
        raise RuntimeError(
            'W&B resume requested from the same checkpoint directory, but no '
            f'{WANDB_RUN_ID_FILENAME} exists in {config.ckpt_dir}. Set '
            'WANDB_RUN_ID to the original W&B run id, or resume with '
            'QWEN3VL_WANDB=0.'
        )
    else:
      run_id = config.wandb_run_name or config.run_id
  resume = config.wandb_resume
  if resume is None:
    resume = 'must' if config.resume_from and run_id else 'allow'
  return run_id, resume


def initialize_wandb(
    config: TrainerConfig,
    *,
    is_primary: bool,
    run_id: str | None,
    resume: str | None,
    optimizer_updates_per_rollout: int,
) -> Any | None:
  """Initialize process-zero W&B logging with the stable metric schema."""
  if not config.wandb_enabled or not is_primary:
    return None
  import wandb

  wandb.init(
      project=os.environ.get('WANDB_PROJECT', 'qwen3vl-grpo-verify'),
      entity=os.environ.get('WANDB_ENTITY') or None,
      name=config.wandb_run_name,
      id=run_id,
      resume=resume if run_id else None,
      config={
          'model_size': config.model_size,
          'grpo_semantics': SEMANTICS_VERSION,
          'lr': config.learning_rate,
          'grad_clip': config.grad_clip,
          'lr_warmup_steps': config.lr_warmup_steps,
          'grad_accum_steps': 1,
          'clip_eps_low': config.clip_eps_low,
          'clip_eps_high': config.clip_eps_high,
          'kl_coeff': config.kl_coeff,
          'num_prompts': config.num_prompts,
          'num_generations': config.num_generations,
          'max_steps': config.max_steps,
          'num_iterations': config.num_iterations,
          'loss_agg_mode': config.loss_agg_mode,
          'mini_batch_size': None,
          'train_micro_batch_size': config.train_micro_batch_size,
          'actor_train_completion_micro_batch_size': (
              config.completion_micro_batch_size
          ),
          'optimizer_updates_per_outer_step': optimizer_updates_per_rollout,
          'wandb_metrics_global': True,
          'wandb_entropy_every_n_rollouts': (
              config.wandb_entropy_every_n_rollouts
          ),
          'gradient_diagnostics_enabled': (
              config.gradient_diagnostics_enabled
          ),
          'replicate_prompts': config.replicate_prompts,
          'checkpoint_every_n_optimizer_steps': config.ckpt_every_n_steps,
          'format_reward_weight': config.format_reward_weight,
          'max_new_tokens': config.max_new_tokens,
          'max_seq_len': config.max_seq_len,
          'train_seq_len_buckets': list(config.train_seq_len_buckets),
          'overfit': config.overfit,
          'rollout_fsdp': config.rollout_fsdp,
      },
  )
  wandb.define_metric('trainer_step')
  wandb.define_metric('*', step_metric='trainer_step')
  try:
    write_text_file(config.ckpt_dir, WANDB_RUN_ID_FILENAME, wandb.run.id)
  except OSError as error:
    logger.warning(
        '[wandb] failed to save run id in %s: %s', config.ckpt_dir, error
    )
  return wandb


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


def restore_full_state(
    directory: str,
    step: int,
    model: Any,
    optimizer: Any,
) -> tuple[int, int]:
  """Restore mandatory model, optimizer, update, and rollout state."""
  manager = ocp.CheckpointManager(directory=directory)
  target = {
      'model': nnx.state(model, nnx.Param),
      'optimizer': nnx.state(optimizer, nnx.optimizer.OptState),
      'total_updates': np.asarray(0, dtype=np.int64),
      'rollout_step': np.asarray(0, dtype=np.int64),
  }
  restore_args = ocp.checkpoint_utils.construct_restore_args(target=target)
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
  nnx.update(model, restored['model'])
  nnx.update(optimizer, restored['optimizer'])
  total_updates = int(np.asarray(restored['total_updates']))
  rollout_step = int(np.asarray(restored['rollout_step']))
  if total_updates != step:
    raise RuntimeError(
        f'Checkpoint directory step {step} contains '
        f'total_updates={total_updates}.'
    )
  return total_updates, rollout_step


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
) -> None:
  """Synchronously save the complete resumable Tunix state."""
  manager.save(
      step,
      args=ocp.args.PyTreeSave(item={
          'model': nnx.state(model, nnx.Param),
          'optimizer': nnx.state(optimizer, nnx.optimizer.OptState),
          'total_updates': np.asarray(step, dtype=np.int64),
          'rollout_step': np.asarray(rollout_step, dtype=np.int64),
      }),
      force=force,
  )
  manager.wait_until_finished()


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


def build_run_manifest(**values: Any) -> dict[str, Any]:
  """Build the fixed Tunix-v1, JSON-serializable run manifest."""
  supplied_semantics = values.pop('grpo_semantics', SEMANTICS_VERSION)
  if supplied_semantics != SEMANTICS_VERSION:
    raise ValueError(
        f'Only {SEMANTICS_VERSION!r} manifests are supported; received '
        f'{supplied_semantics!r}.'
    )
  manifest = {
      'manifest_version': 1,
      'grpo_semantics': SEMANTICS_VERSION,
      **values,
  }
  json.dumps(manifest, sort_keys=True, allow_nan=False)
  return manifest


def read_run_manifest(
    directory: str | os.PathLike[str],
) -> dict[str, Any] | None:
  """Read a run manifest, returning ``None`` when it is absent."""
  path = os.path.join(os.fspath(directory), RUN_MANIFEST_FILENAME)
  try:
    with open(path, encoding='utf-8') as file:
      manifest = json.load(file)
  except FileNotFoundError:
    return None
  if not isinstance(manifest, dict):
    raise RuntimeError(f'Run manifest {path} must contain a JSON object.')
  return manifest


def validate_resume_manifest(
    resume_directory: str | os.PathLike[str],
) -> dict[str, Any]:
  """Require an explicit Tunix-v1 manifest before full-state restoration."""
  manifest = read_run_manifest(resume_directory)
  if manifest is None:
    raise RuntimeError(
        f'Refusing to resume {resume_directory}: no '
        f'{RUN_MANIFEST_FILENAME} exists. Pre-manifest/model-only checkpoints '
        'are no longer supported.'
    )
  if manifest.get('grpo_semantics') != SEMANTICS_VERSION:
    raise RuntimeError(
        f'Refusing to resume {resume_directory}: expected '
        f'grpo_semantics={SEMANTICS_VERSION!r}, found '
        f'{manifest.get("grpo_semantics")!r}.'
    )
  if manifest.get('manifest_version') != 1:
    raise RuntimeError(
        f'Refusing to resume {resume_directory}: expected manifest_version=1, '
        f'found {manifest.get("manifest_version")!r}.'
    )
  return manifest


def ensure_run_manifest(
    directory: str | os.PathLike[str], manifest: Mapping[str, Any]
) -> str:
  """Create the manifest once or require exact append-only equality."""
  directory = os.fspath(directory)
  expected = dict(manifest)
  normalized = build_run_manifest(**{
      key: value
      for key, value in expected.items()
      if key not in ('manifest_version', 'grpo_semantics')
  })
  if expected != normalized:
    raise ValueError(
        'Run manifest must use the complete fixed Tunix-v1 schema, including '
        'manifest_version=1 and grpo_semantics="tunix-v1".'
    )
  path = os.path.join(directory, RUN_MANIFEST_FILENAME)
  existing = read_run_manifest(directory)
  if existing is not None:
    if existing != expected:
      differing = sorted(
          key
          for key in set(existing) | set(expected)
          if existing.get(key) != expected.get(key)
      )
      raise RuntimeError(
          f'Refusing to change append-only run manifest {path}; differing '
          f'fields: {differing}.'
      )
    return path
  if os.path.isdir(directory):
    entries = [
        entry for entry in os.listdir(directory) if not entry.startswith('.')
    ]
    if entries:
      raise RuntimeError(
          f'Refusing to attach {SEMANTICS_VERSION} semantics to non-empty '
          f'pre-manifest run directory {directory}. Existing entries: '
          f'{sorted(entries)[:10]}.'
      )
  os.makedirs(directory, exist_ok=True)
  try:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
  except FileExistsError:
    concurrent = read_run_manifest(directory)
    if concurrent != expected:
      raise RuntimeError(
          f'Concurrent writer created a different run manifest at {path}.'
      )
  else:
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
      json.dump(expected, file, indent=2, sort_keys=True, allow_nan=False)
      file.write('\n')
      file.flush()
      os.fsync(file.fileno())
  return path


def merge_objective_aux(
    accumulated: Mapping[str, Any] | None,
    current: Mapping[str, Any],
    loss_scale: Any,
) -> dict[str, Any]:
  """Merge one completion micro-batch without distorting metric statistics."""
  if accumulated is None:
    result = {}
    for key, value in current.items():
      result[key] = value * loss_scale if key in WEIGHTED_AUX_KEYS else value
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
    answer_rewards: Any,
    raw_format_rewards: Any,
    weighted_format_rewards: Any,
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
  _put_summary(out, 'reward/answer', answer_rewards)
  _put_summary(out, 'reward/format_raw', raw_format_rewards)
  _put_summary(out, 'reward/format_weighted', weighted_format_rewards)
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
  """Log every update exactly once; attach rollout values to the final one."""
  for index, record in enumerate(train_records):
    payload = dict(record)
    if index == len(train_records) - 1:
      payload.update(rollout_metrics)
    step = int(record['optimizer_step'])
    payload['trainer_step'] = step
    # W&B defaults to commit=False whenever an explicit step is supplied.
    # Without this, the final update of each rollout remains staged until the
    # next rollout logs, so dashboards temporarily expose only N-1 updates.
    wandb.log(payload, step=step, commit=True)
