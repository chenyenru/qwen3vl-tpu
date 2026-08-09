"""Globally aggregated GRPO metrics and persistent run tracking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import errno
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
WANDB_RUN_METADATA_FILENAME = 'wandb_run_metadata.json'
WANDB_LOGGED_UNTIL_FILENAME = 'wandb_logged_until.txt'
WANDB_RUN_METADATA_VERSION = 1
FULL_STATE_ITEMS = frozenset({
    'model', 'optimizer', 'total_updates', 'rollout_step'
})


@dataclasses.dataclass(frozen=True, slots=True)
class WandbRunMetadata:
  """Durable W&B identity stored beside the full-state checkpoints."""

  run_id: str
  project: str
  entity: str | None
  original_name: str | None
  mode: str
  url: str | None
  schema_version: int = WANDB_RUN_METADATA_VERSION

  def as_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True)
class WandbRunSpec:
  """Validated arguments for one fresh or resumed W&B initialization."""

  run_id: str | None
  project: str
  entity: str | None
  name: str | None
  original_name: str | None
  expected_url: str | None
  mode: str
  resume: str | None
  resume_from: str | None
  restored_step: int
  known_logged_until: int | None
  require_entity_match: bool
  is_resume: bool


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


def _read_tracking_text_strict(
    directory: str | os.PathLike[str] | None, filename: str
) -> str | None:
  """Read critical tracking metadata, distinguishing absent from unreadable."""
  if not directory:
    return None
  path = os.path.join(os.fspath(directory), filename)
  try:
    with open(path, encoding='utf-8') as file:
      return file.read().strip() or None
  except FileNotFoundError:
    return None
  except OSError as error:
    raise RuntimeError(f'Could not read tracking file {path}: {error}') from error


def write_text_file(
    directory: str | os.PathLike[str], filename: str, value: str
) -> None:
  """Atomically persist one small tracking metadata value."""
  _atomic_write_text(directory, filename, f'{value}\n')


def _fsync_directory(directory: str) -> None:
  """Durably publish a rename when the backing filesystem supports it."""
  descriptor = None
  try:
    descriptor = os.open(
        directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    )
    os.fsync(descriptor)
  except OSError as error:
    unsupported = {
        errno.EBADF, errno.EINVAL, errno.EROFS,
        getattr(errno, 'ENOTSUP', errno.EINVAL),
        getattr(errno, 'EOPNOTSUPP', errno.EINVAL),
    }
    if error.errno not in unsupported:
      raise
  finally:
    if descriptor is not None:
      os.close(descriptor)


def _atomic_write_text(
    directory: str | os.PathLike[str], filename: str, value: str
) -> None:
  directory = os.fspath(directory)
  os.makedirs(directory, exist_ok=True)
  path = os.path.join(directory, filename)
  temporary = f'{path}.tmp.{os.getpid()}'
  try:
    with open(temporary, 'w', encoding='utf-8') as file:
      file.write(value)
      file.flush()
      os.fsync(file.fileno())
    os.replace(temporary, path)
    _fsync_directory(directory)
  finally:
    try:
      os.unlink(temporary)
    except FileNotFoundError:
      pass


def write_int_file(
    directory: str | os.PathLike[str], filename: str, value: int
) -> None:
  """Persist one integer tracking watermark."""
  write_text_file(directory, filename, str(int(value)))


def persist_wandb_logged_until(
    directory: str | os.PathLike[str],
    step: int,
    *,
    checkpoints_disabled: bool,
) -> bool:
  """Durably record W&B progress when a resumable checkpoint can exist.

  A production run must not continue after logging metrics that are newer than
  its durable watermark: a later checkpoint resume could otherwise replay
  those optimizer updates into the same append-only W&B history. Diagnostic
  runs with checkpointing disabled are deliberately non-resumable, so they do
  not need or write this checkpoint-side watermark.

  Returns:
    Whether a watermark was written.
  """
  if checkpoints_disabled:
    return False
  write_int_file(directory, WANDB_LOGGED_UNTIL_FILENAME, step)
  return True


def _read_json_object(
    directory: str | os.PathLike[str] | None, filename: str
) -> dict[str, Any] | None:
  if not directory:
    return None
  path = os.path.join(os.fspath(directory), filename)
  try:
    with open(path, encoding='utf-8') as file:
      value = json.load(file)
  except FileNotFoundError:
    return None
  except (OSError, json.JSONDecodeError) as error:
    raise RuntimeError(f'Could not read metadata file {path}: {error}') from error
  if not isinstance(value, dict):
    raise RuntimeError(f'Metadata file {path} must contain a JSON object.')
  return value


def read_wandb_run_metadata(
    directory: str | os.PathLike[str] | None,
) -> WandbRunMetadata | None:
  """Read and strictly validate structured W&B identity metadata."""
  raw = _read_json_object(directory, WANDB_RUN_METADATA_FILENAME)
  if raw is None:
    return None
  path = os.path.join(os.fspath(directory), WANDB_RUN_METADATA_FILENAME)
  required = {
      'schema_version', 'run_id', 'project', 'entity', 'original_name',
      'mode', 'url',
  }
  if set(raw) != required:
    raise RuntimeError(
        f'W&B metadata {path} must contain exactly {sorted(required)}; '
        f'found {sorted(raw)}.'
    )
  if raw['schema_version'] != WANDB_RUN_METADATA_VERSION:
    raise RuntimeError(
        f'W&B metadata {path} has unsupported schema_version='
        f'{raw["schema_version"]!r}; expected {WANDB_RUN_METADATA_VERSION}.'
    )
  for field in ('run_id', 'project', 'mode'):
    if not isinstance(raw[field], str) or not raw[field]:
      raise RuntimeError(
          f'W&B metadata {path} field {field!r} must be a non-empty string.'
      )
  for field in ('entity', 'original_name', 'url'):
    if raw[field] is not None and not isinstance(raw[field], str):
      raise RuntimeError(
          f'W&B metadata {path} field {field!r} must be a string or null.'
      )
  metadata = WandbRunMetadata(**raw)
  legacy_id = _read_tracking_text_strict(directory, WANDB_RUN_ID_FILENAME)
  if legacy_id is not None and legacy_id != metadata.run_id:
    raise RuntimeError(
        f'W&B identity mismatch in {directory}: '
        f'{WANDB_RUN_METADATA_FILENAME} has id {metadata.run_id!r}, while '
        f'{WANDB_RUN_ID_FILENAME} has {legacy_id!r}.'
    )
  return metadata


def _write_json_file(
    directory: str | os.PathLike[str], filename: str, value: Any
) -> None:
  encoded = json.dumps(
      value, indent=2, sort_keys=True, allow_nan=False
  ) + '\n'
  _atomic_write_text(directory, filename, encoded)


def persist_wandb_run_metadata(
    directory: str | os.PathLike[str], metadata: WandbRunMetadata
) -> None:
  """Persist structured identity plus the legacy text id, fail closed."""
  existing = read_wandb_run_metadata(directory)
  existing_legacy_id = _read_tracking_text_strict(
      directory, WANDB_RUN_ID_FILENAME
  )
  if (
      existing is None
      and existing_legacy_id is not None
      and existing_legacy_id != metadata.run_id
  ):
    raise RuntimeError(
        f'Refusing to change legacy W&B id in {directory}: '
        f'{existing_legacy_id!r} != {metadata.run_id!r}.'
    )
  if existing is not None:
    old_identity = (
        existing.run_id, existing.project, existing.entity, existing.mode
    )
    new_identity = (
        metadata.run_id, metadata.project, metadata.entity, metadata.mode
    )
    if old_identity != new_identity:
      raise RuntimeError(
          f'Refusing to change W&B identity in {directory}: '
          f'{old_identity!r} != {new_identity!r}.'
      )
    if (
        existing.original_name is not None
        and metadata.original_name != existing.original_name
    ):
      raise RuntimeError(
          f'Refusing to rename resumed W&B run {existing.run_id!r}: '
          f'{existing.original_name!r} != {metadata.original_name!r}.'
      )
    if existing.url is not None and metadata.url != existing.url:
      raise RuntimeError(
          f'Refusing to change W&B URL for run {existing.run_id!r}: '
          f'{existing.url!r} != {metadata.url!r}.'
      )
  # Publish the complete authoritative identity first. If compatibility-file
  # publication is interrupted, the structured metadata remains sufficient
  # for a fail-closed resume; the reverse order could masquerade as legacy.
  _write_json_file(
      directory, WANDB_RUN_METADATA_FILENAME, metadata.as_dict()
  )
  write_text_file(directory, WANDB_RUN_ID_FILENAME, metadata.run_id)


def _read_wandb_watermark(
    directory: str | os.PathLike[str] | None,
) -> int | None:
  text = _read_tracking_text_strict(
      directory, WANDB_LOGGED_UNTIL_FILENAME
  )
  if text is None:
    return None
  try:
    step = int(text)
  except ValueError as error:
    raise RuntimeError(
        f'Invalid {WANDB_LOGGED_UNTIL_FILENAME} in {directory}: {text!r}.'
    ) from error
  if step < 0:
    raise RuntimeError(
        f'Invalid negative W&B logged-step watermark in {directory}: {step}.'
    )
  return step


def _identity_tuple(
    metadata: WandbRunMetadata,
) -> tuple[str, str, str | None, str, str | None, str | None]:
  return (
      metadata.run_id,
      metadata.project,
      metadata.entity,
      metadata.mode,
      metadata.original_name,
      metadata.url,
  )


def resolve_wandb_run_spec(
    config: TrainerConfig, *, restored_step: int
) -> WandbRunSpec | None:
  """Resolve W&B identity after full-state restoration, without network I/O."""
  if not config.wandb_enabled:
    return None
  if restored_step < 0:
    raise ValueError('restored_step must be non-negative.')

  if not config.resume_from:
    if restored_step:
      raise RuntimeError(
          'A nonzero restored_step requires QWEN3VL_RESUME_FROM.'
      )
    if config.wandb_rewind:
      raise RuntimeError(
          'QWEN3VL_WANDB_REWIND=1 applies only to checkpoint resumes.'
      )
    if config.wandb_resume not in (None, 'never'):
      raise RuntimeError(
          'Fresh training may not use WANDB_RESUME='
          f'{config.wandb_resume!r}; leave it unset. Explicit WANDB_RUN_ID '
          'values start with resume="never".'
      )
    existing = read_wandb_run_metadata(config.ckpt_dir)
    legacy_id = _read_tracking_text_strict(
        config.ckpt_dir, WANDB_RUN_ID_FILENAME
    )
    if existing is not None or legacy_id is not None:
      raise RuntimeError(
          f'Checkpoint destination {config.ckpt_dir} already has W&B '
          'identity metadata. Set QWEN3VL_RESUME_FROM and resume a full-state '
          'checkpoint instead of starting a second run.'
      )
    return WandbRunSpec(
        run_id=config.wandb_run_id,
        project=config.wandb_project,
        entity=config.wandb_entity,
        name=config.wandb_run_name,
        original_name=config.wandb_run_name,
        expected_url=None,
        mode=config.wandb_mode,
        resume='never' if config.wandb_run_id else None,
        resume_from=None,
        restored_step=0,
        known_logged_until=None,
        require_entity_match=config.wandb_entity is not None,
        is_resume=False,
    )

  if restored_step != config.resume_from_step:
    raise RuntimeError(
        'Restored checkpoint counter does not match '
        f'QWEN3VL_RESUME_FROM_STEP: {restored_step} != '
        f'{config.resume_from_step}.'
    )
  if config.wandb_resume not in (None, 'must'):
    raise RuntimeError(
        'Checkpoint resume requires WANDB_RESUME to be unset or "must"; '
        f'received {config.wandb_resume!r}. "allow" can silently create a '
        'new W&B run.'
    )

  source = read_wandb_run_metadata(config.resume_from)
  legacy_source = source is None
  if source is None:
    legacy_id = _read_tracking_text_strict(
        config.resume_from, WANDB_RUN_ID_FILENAME
    )
    if legacy_id is None:
      raise RuntimeError(
          f'Checkpoint resume source {config.resume_from} has neither '
          f'{WANDB_RUN_METADATA_FILENAME} nor {WANDB_RUN_ID_FILENAME}. '
          'Set QWEN3VL_WANDB=0 or restore the original W&B identity metadata.'
      )
    # Old checkpoints recorded only the id. Use the launcher's explicit
    # project/entity for the one-time migration; the resumed W&B run returns
    # and persists the resolved entity and original display name.
    source = WandbRunMetadata(
        run_id=legacy_id,
        project=config.wandb_project,
        entity=config.wandb_entity,
        original_name=None,
        mode=config.wandb_mode,
        url=None,
    )

  if config.wandb_run_id and config.wandb_run_id != source.run_id:
    raise RuntimeError(
        f'WANDB_RUN_ID={config.wandb_run_id!r} does not match resume source '
        f'id {source.run_id!r}. The checkpoint source is authoritative.'
    )
  if (
      config.wandb_project_explicit
      and config.wandb_project != source.project
  ):
    raise RuntimeError(
        f'WANDB_PROJECT={config.wandb_project!r} does not match resume '
        f'source project {source.project!r}.'
    )
  if (
      config.wandb_entity_explicit
      and config.wandb_entity != source.entity
  ):
    raise RuntimeError(
        f'WANDB_ENTITY={config.wandb_entity!r} does not match resume source '
        f'entity {source.entity!r}.'
    )
  if config.wandb_mode_explicit and config.wandb_mode != source.mode:
    raise RuntimeError(
        f'WANDB_MODE={config.wandb_mode!r} does not match resume source '
        f'mode {source.mode!r}.'
    )
  if source.mode != 'online':
    raise RuntimeError(
        'Checkpoint W&B continuation requires source mode "online"; '
        f'found {source.mode!r}. W&B 0.28 does not provide verified '
        'same-run resume and step-watermark semantics for that mode.'
    )

  destination = read_wandb_run_metadata(config.ckpt_dir)
  destination_legacy_id = _read_tracking_text_strict(
      config.ckpt_dir, WANDB_RUN_ID_FILENAME
  )
  if destination is not None:
    if legacy_source:
      if (
          destination.run_id != source.run_id
          or destination.project != source.project
          or destination.mode != source.mode
          or (
              source.entity is not None
              and destination.entity != source.entity
          )
      ):
        raise RuntimeError(
            f'W&B identity in destination {config.ckpt_dir} does not match '
            f'legacy resume source {config.resume_from}: '
            f'{_identity_tuple(destination)!r} != '
            f'{_identity_tuple(source)!r}.'
        )
      # A prior retry may already have upgraded the destination from the
      # legacy id-only source. Its server-verified entity and name are then
      # more complete than the source's unknown values.
      source = destination
      legacy_source = False
    elif _identity_tuple(destination) != _identity_tuple(source):
      raise RuntimeError(
          f'W&B identity in destination {config.ckpt_dir} does not match '
          f'resume source {config.resume_from}: '
          f'{_identity_tuple(destination)!r} != '
          f'{_identity_tuple(source)!r}.'
      )
  if (
      destination is None
      and destination_legacy_id is not None
      and destination_legacy_id != source.run_id
  ):
    raise RuntimeError(
        f'{WANDB_RUN_ID_FILENAME} in destination {config.ckpt_dir} has '
        f'{destination_legacy_id!r}, expected {source.run_id!r}.'
    )

  directories = {
      os.path.abspath(os.fspath(config.resume_from)),
      os.path.abspath(os.fspath(config.ckpt_dir)),
  }
  watermarks = [
      value
      for value in (
          _read_wandb_watermark(directory) for directory in directories
      )
      if value is not None
  ]
  known_logged_until = max(watermarks, default=None)
  if (
      known_logged_until is not None
      and known_logged_until > restored_step
      and not config.wandb_rewind
  ):
    raise RuntimeError(
        'Refusing W&B resume that would overlap append-only history: '
        f'source/destination {WANDB_LOGGED_UNTIL_FILENAME} reaches step '
        f'{known_logged_until}, but the restored checkpoint is step '
        f'{restored_step}. Resume a checkpoint at or after that step, or '
        'explicitly set QWEN3VL_WANDB_REWIND=1 to truncate the same run.'
    )

  return WandbRunSpec(
      run_id=source.run_id,
      project=source.project,
      entity=source.entity,
      name=None,
      original_name=source.original_name,
      expected_url=source.url,
      mode=source.mode,
      resume=None if config.wandb_rewind else 'must',
      resume_from=(
          f'{source.run_id}?_step={restored_step}'
          if config.wandb_rewind else None
      ),
      restored_step=restored_step,
      known_logged_until=known_logged_until,
      require_entity_match=not legacy_source,
      is_resume=True,
  )


def initialize_wandb(
    config: TrainerConfig,
    *,
    is_primary: bool,
    run_spec: WandbRunSpec | None,
    optimizer_updates_per_rollout: int,
    dataset_sampling_manifest: Mapping[str, Any] | None = None,
) -> Any | None:
  """Initialize process-zero W&B logging with the stable metric schema."""
  if not config.wandb_enabled or not is_primary:
    return None
  if run_spec is None:
    raise RuntimeError('W&B is enabled but no validated run spec was supplied.')
  import wandb

  init_kwargs = {
      'project': run_spec.project,
      'entity': run_spec.entity,
      'name': run_spec.name,
      'mode': run_spec.mode,
      'force': run_spec.mode == 'online',
      # Keep process 0 below the 180-second multihost status-gate timeout.
      # W&B's default finish_timeout=0 is unbounded and can otherwise strand
      # peers while process 0 is trying to report an initialization failure.
      'settings': {
          'init_timeout': 90.0,
          'finish_timeout': 15.0,
      },
      'config': {
          'model_size': config.model_size,
          'grpo_semantics': SEMANTICS_VERSION,
          'lr': config.learning_rate,
          'weight_decay': config.weight_decay,
          'grad_clip': config.grad_clip,
          'lr_warmup_steps': config.lr_warmup_steps,
          'lr_schedule_updates_per_step': (
              config.lr_schedule_updates_per_step
          ),
          'lr_warmup_unit': 'scheduler-steps',
          'grad_accum_steps': 1,
          'clip_eps_low': config.clip_eps_low,
          'clip_eps_high': config.clip_eps_high,
          'clip_ratio_c': config.clip_ratio_c,
          'advantage_epsilon': config.advantage_epsilon,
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
          'reward_alpha': config.reward_alpha,
          'answer_reward_weight': 1.0 - config.reward_alpha,
          'format_reward_weight': config.reward_alpha,
          'dapo_overlong_enabled': config.dapo_overlong_enabled,
          'dapo_overlong_buffer_length': (
              config.dapo_overlong_buffer_length
          ),
          'dapo_overlong_buffer_penalty': (
              config.dapo_overlong_buffer_penalty
          ),
          'dapo_overlong_max_response_length': (
              config.dapo_overlong_max_response_length
          ),
          'max_new_tokens': config.max_new_tokens,
          'max_seq_len': config.max_seq_len,
          'train_seq_len_buckets': list(config.train_seq_len_buckets),
          'overfit': config.overfit,
          'rollout_fsdp': config.rollout_fsdp,
          **dict(dataset_sampling_manifest or {}),
      },
  }
  # W&B 0.28 requires resume and resume_from to be mutually exclusive.
  if run_spec.resume is not None:
    init_kwargs['resume'] = run_spec.resume
  if run_spec.resume_from is not None:
    init_kwargs['resume_from'] = run_spec.resume_from
  else:
    init_kwargs['id'] = run_spec.run_id
  run = wandb.init(**init_kwargs)
  try:
    actual_id = str(run.id)
    actual_project = str(run.project)
    actual_entity = getattr(run, 'entity', None) or None
    actual_name = getattr(run, 'name', None) or None
    actual_url = getattr(run, 'url', None) or None
    if actual_id != run_spec.run_id and run_spec.run_id is not None:
      raise RuntimeError(
          f'W&B initialized id {actual_id!r}, expected {run_spec.run_id!r}.'
      )
    if actual_project != run_spec.project:
      raise RuntimeError(
          f'W&B initialized project {actual_project!r}, expected '
          f'{run_spec.project!r}.'
      )
    if run_spec.require_entity_match and actual_entity != run_spec.entity:
      raise RuntimeError(
          f'W&B initialized entity {actual_entity!r}, expected '
          f'{run_spec.entity!r}.'
      )
    if (
        run_spec.original_name is not None
        and actual_name != run_spec.original_name
    ):
      raise RuntimeError(
          f'W&B resumed run name {actual_name!r}, expected original name '
          f'{run_spec.original_name!r}.'
      )
    if (
        run_spec.expected_url is not None
        and actual_url != run_spec.expected_url
    ):
      raise RuntimeError(
          f'W&B resumed run URL {actual_url!r}, expected source URL '
          f'{run_spec.expected_url!r}.'
      )
    if run_spec.is_resume:
      # In wandb 0.28, Run.step is the step of the *next* log() call. A
      # checkpoint at N therefore permits N+1; anything larger proves the
      # remote history is ahead of the restored optimizer state.
      next_wandb_step = int(run.step)
      if next_wandb_step > run_spec.restored_step + 1:
        raise RuntimeError(
            f'W&B run {actual_id!r} is already at step '
            f'{next_wandb_step - 1}, ahead of restored checkpoint step '
            f'{run_spec.restored_step}. Set QWEN3VL_WANDB_REWIND=1 '
            'explicitly to resume_from the checkpoint and truncate the '
            'same run.'
        )

    metadata = WandbRunMetadata(
        run_id=actual_id,
        project=actual_project,
        entity=actual_entity,
        original_name=run_spec.original_name or actual_name,
        mode=run_spec.mode,
        url=actual_url,
    )
    wandb.define_metric('trainer_step')
    wandb.define_metric('*', step_metric='trainer_step')
    persist_wandb_run_metadata(config.ckpt_dir, metadata)
  except Exception:
    try:
      run.finish(exit_code=1)
    except Exception:
      logger.exception('[wandb] failed to finish after initialization error')
    raise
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
      custom_metadata={
          'qwen3vl_full_state_schema_version': 1,
          'total_updates': int(step),
          'optimizer_step': int(step),
          'rollout_step': int(rollout_step),
      },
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
  """Build the v2 Tunix manifest with immutable and mutable sections."""
  supplied_semantics = values.pop('grpo_semantics', SEMANTICS_VERSION)
  if supplied_semantics != SEMANTICS_VERSION:
    raise ValueError(
        f'Only {SEMANTICS_VERSION!r} manifests are supported; received '
        f'{supplied_semantics!r}.'
    )
  immutable = values.pop('immutable', None)
  mutable = values.pop('mutable', None)
  if immutable is not None and values:
    raise ValueError(
        'Pass either immutable=/mutable= manifest sections or flat immutable '
        'fields, not both.'
    )
  if immutable is None:
    immutable = values
  if mutable is None:
    mutable = {}
  if not isinstance(immutable, Mapping) or not isinstance(mutable, Mapping):
    raise ValueError('Manifest immutable and mutable sections must be mappings.')
  manifest = {
      'manifest_version': 2,
      'grpo_semantics': SEMANTICS_VERSION,
      'immutable': dict(immutable),
      'mutable': dict(mutable),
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
    expected: Mapping[str, Any] | None = None,
    *,
    allow_legacy: bool = False,
) -> dict[str, Any]:
  """Require manifest v2 and reject immutable configuration drift."""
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
  if manifest.get('manifest_version') == 1 and allow_legacy:
    if expected is None:
      raise ValueError(
          'Legacy manifest validation requires an expected v2 manifest.'
      )
    expected_immutable = expected.get('immutable')
    if not isinstance(expected_immutable, dict):
      raise ValueError('Expected resume manifest lacks immutable settings.')
    comparable = {
        key: value
        for key, value in manifest.items()
        if key not in (
            'manifest_version', 'grpo_semantics', 'max_steps'
        )
        and key in expected_immutable
    }
    differing = sorted(
        key for key, value in comparable.items()
        if expected_immutable.get(key) != value
    )
    if differing:
      raise RuntimeError(
          f'Refusing legacy resume {resume_directory}: known immutable '
          f'configuration differs in fields {differing}.'
      )
    logger.warning(
        '[manifest] explicitly accepting legacy v1 resume manifest at %s; '
        'only fields present in v1 were validated. The destination must be '
        'a new directory so it receives a complete v2 manifest.',
        resume_directory,
    )
    return manifest
  if manifest.get('manifest_version') != 2:
    raise RuntimeError(
        f'Refusing to resume {resume_directory}: expected manifest_version=2, '
        f'found {manifest.get("manifest_version")!r}. Legacy manifests must '
        'be migrated explicitly; they are not safe to infer.'
    )
  if not isinstance(manifest.get('immutable'), dict):
    raise RuntimeError(
        f'Refusing to resume {resume_directory}: manifest immutable section '
        'is missing or invalid.'
    )
  if not isinstance(manifest.get('mutable'), dict):
    raise RuntimeError(
        f'Refusing to resume {resume_directory}: manifest mutable section '
        'is missing or invalid.'
    )
  if expected is not None:
    expected_manifest = dict(expected)
    if expected_manifest.get('manifest_version') != 2:
      raise ValueError('Expected resume manifest must use manifest_version=2.')
    expected_immutable = expected_manifest.get('immutable')
    if not isinstance(expected_immutable, dict):
      raise ValueError('Expected resume manifest lacks immutable settings.')
    if manifest['immutable'] != expected_immutable:
      differing = sorted(
          key
          for key in set(manifest['immutable']) | set(expected_immutable)
          if manifest['immutable'].get(key) != expected_immutable.get(key)
      )
      raise RuntimeError(
          f'Refusing to resume {resume_directory}: immutable training '
          f'configuration differs in fields {differing}.'
      )
  return manifest


def ensure_run_manifest(
    directory: str | os.PathLike[str], manifest: Mapping[str, Any]
) -> str:
  """Create the manifest once or require exact append-only equality."""
  directory = os.fspath(directory)
  expected = dict(manifest)
  normalized = build_run_manifest(
      immutable=expected.get('immutable'),
      mutable=expected.get('mutable'),
      grpo_semantics=expected.get('grpo_semantics', SEMANTICS_VERSION),
  )
  if expected != normalized:
    raise ValueError(
        'Run manifest must use the complete v2 Tunix schema.'
    )
  path = os.path.join(directory, RUN_MANIFEST_FILENAME)
  existing = read_run_manifest(directory)
  if existing is not None:
    validate_resume_manifest(directory, expected)
    if existing.get('mutable') != expected.get('mutable'):
      logger.info(
          '[manifest] retaining existing mutable settings in %s; '
          'current launch overrides=%s',
          path,
          sorted(
              key
              for key in (
                  set(existing.get('mutable', {}))
                  | set(expected.get('mutable', {}))
              )
              if existing.get('mutable', {}).get(key)
              != expected.get('mutable', {}).get(key)
          ),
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
