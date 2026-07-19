"""Core GRPO semantics shared by the Qwen3-VL training paths.

This module deliberately excludes model loading and TPU orchestration.  It
contains the deterministic pieces that must remain in parity with Tunix:
trajectory assembly, grouped advantages, the clipped GRPO objective, and the
append-only semantic manifest used to protect checkpoints.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from transformers import AutoProcessor

from qwen3vl import model as model_lib
from qwen3vl.utils import EncodedBatch
from qwen3vl.utils import encode_batch
from tunix.rl import common as tunix_common


LEGACY_SEMANTICS = 'legacy-v0'
TUNIX_SEMANTICS = 'tunix-v1'
SUPPORTED_SEMANTICS = frozenset((LEGACY_SEMANTICS, TUNIX_SEMANTICS))

RUN_MANIFEST_FILENAME = 'grpo_run_config.json'
SUPPORTED_LOSS_AGG_MODES = frozenset((
    'token-mean',
    'sequence-mean-token-mean',
    'sequence-mean-token-scale',
    'sequence-mean-token-sum-norm',
))


@dataclasses.dataclass(frozen=True, slots=True)
class CoreGRPOConfig:
  """Configuration for the deterministic core-GRPO objective."""

  num_generations: int
  num_iterations: int = 1
  beta: float = 0.04
  epsilon: float = 0.2
  epsilon_high: float | None = None
  loss_agg_mode: str = 'sequence-mean-token-mean'

  def __post_init__(self) -> None:
    if self.num_generations <= 1:
      raise ValueError(
          'num_generations must be greater than 1. Received: '
          f'{self.num_generations}'
      )
    if self.num_iterations < 1:
      raise ValueError(
          f'num_iterations must be at least 1. Received: {self.num_iterations}'
      )
    if self.beta < 0:
      raise ValueError(f'beta must be non-negative. Received: {self.beta}')
    if self.epsilon < 0:
      raise ValueError(
          f'epsilon must be non-negative. Received: {self.epsilon}'
      )
    high = self.epsilon if self.epsilon_high is None else self.epsilon_high
    if high < 0:
      raise ValueError(f'epsilon_high must be non-negative. Received: {high}')
    if self.loss_agg_mode not in SUPPORTED_LOSS_AGG_MODES:
      raise ValueError(
          f'Unsupported loss aggregation mode: {self.loss_agg_mode!r}. '
          f'Supported modes: {sorted(SUPPORTED_LOSS_AGG_MODES)}'
      )

  @property
  def resolved_epsilon_high(self) -> float:
    return self.epsilon if self.epsilon_high is None else self.epsilon_high


@dataclasses.dataclass(frozen=True, slots=True)
class TunixBatchingPlan:
  """Resolved local/global batching values for the Tunix-compatible loop."""

  global_prompt_batch: int
  train_micro_batch_global: int
  train_micro_batch_local: int
  logical_splits: int
  local_completions_per_logical_batch: int
  completion_micro_batch_size: int
  optimizer_updates_per_rollout: int


def resolve_tunix_batching(
    *,
    local_num_prompts: int,
    num_generations: int,
    process_count: int,
    train_micro_batch_global: int | None,
    completion_micro_batch_size: int,
    num_iterations: int,
) -> TunixBatchingPlan:
  """Resolve Tunix prompt-count batching and validate group preservation."""
  if local_num_prompts < 1 or process_count < 1:
    raise ValueError('local_num_prompts and process_count must be at least 1.')
  if num_generations <= 1:
    raise ValueError('num_generations must be greater than 1.')
  if completion_micro_batch_size < 1 or num_iterations < 1:
    raise ValueError(
        'completion_micro_batch_size and num_iterations must be at least 1.'
    )
  global_prompt_batch = local_num_prompts * process_count
  global_micro = train_micro_batch_global or global_prompt_batch
  if global_micro % process_count:
    raise ValueError(
        'Global prompt train micro-batch must be divisible by process_count. '
        f'Got {global_micro} and {process_count}.'
    )
  local_micro = global_micro // process_count
  if local_micro < 1 or local_num_prompts % local_micro:
    raise ValueError(
        f'Local prompt count {local_num_prompts} must be divisible by local '
        f'prompt train micro-batch {local_micro}.'
    )
  logical_splits = local_num_prompts // local_micro
  return TunixBatchingPlan(
      global_prompt_batch=global_prompt_batch,
      train_micro_batch_global=global_micro,
      train_micro_batch_local=local_micro,
      logical_splits=logical_splits,
      local_completions_per_logical_batch=local_micro * num_generations,
      completion_micro_batch_size=completion_micro_batch_size,
      optimizer_updates_per_rollout=logical_splits * num_iterations,
  )


def validate_semantics(semantics: str) -> str:
  """Validate and return a semantic-version string."""
  if semantics not in SUPPORTED_SEMANTICS:
    raise ValueError(
        f'Unsupported QWEN3VL_GRPO_SEMANTICS={semantics!r}; expected one of '
        f'{sorted(SUPPORTED_SEMANTICS)}.'
    )
  return semantics


def compute_advantages(
    rewards: np.ndarray | Sequence[float], num_generations: int
) -> np.ndarray:
  """Compute Tunix GRPO group-relative advantages exactly."""
  if num_generations <= 1:
    raise ValueError(
        f'num_generations must be greater than 1. Received: {num_generations}'
    )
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
  grouped = rewards_array.reshape(-1, num_generations)
  means = grouped.mean(axis=-1).repeat(num_generations)
  stds = grouped.std(axis=-1, ddof=1).repeat(num_generations)
  return (rewards_array - means) / (stds + 1e-4)


def grpo_objective(
    per_token_logps: jax.Array,
    completion_mask: jax.Array,
    advantages: jax.Array,
    *,
    old_per_token_logps: jax.Array | None,
    ref_per_token_logps: jax.Array | None,
    config: CoreGRPOConfig,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Compute the core Tunix GRPO objective from aligned token log-probs.

  Args:
    per_token_logps: Current-policy log probabilities, shape ``[B, C]``.
    completion_mask: Generated-token mask aligned with ``per_token_logps``.
    advantages: One scalar advantage per completion, shape ``[B]``.
    old_per_token_logps: Frozen behavior-policy log probabilities.  ``None``
      has Tunix's single-iteration semantics: a stopped-gradient view of the
      current log probabilities, giving a value-one ratio with the correct
      policy gradient.
    ref_per_token_logps: Frozen reference-policy log probabilities, required
      when ``config.beta`` is nonzero.
    config: Core GRPO hyperparameters.

  Returns:
    ``(loss, aux)`` using Tunix's clipping, KL estimator, and aggregation.
  """
  if per_token_logps.ndim != 2:
    raise ValueError(
        'per_token_logps must have shape [batch, completion_length]. '
        f'Received: {per_token_logps.shape}'
    )
  if completion_mask.shape != per_token_logps.shape:
    raise ValueError(
        'completion_mask must match per_token_logps. Received '
        f'{completion_mask.shape} versus {per_token_logps.shape}.'
    )
  if advantages.shape != (per_token_logps.shape[0],):
    raise ValueError(
        f'advantages must have shape {(per_token_logps.shape[0],)}. '
        f'Received: {advantages.shape}'
    )
  if old_per_token_logps is not None and (
      old_per_token_logps.shape != per_token_logps.shape
  ):
    raise ValueError(
        'old_per_token_logps must match per_token_logps. Received '
        f'{old_per_token_logps.shape} versus {per_token_logps.shape}.'
    )
  if config.beta != 0.0 and ref_per_token_logps is None:
    raise ValueError('ref_per_token_logps is required when beta is nonzero.')
  if ref_per_token_logps is not None and (
      ref_per_token_logps.shape != per_token_logps.shape
  ):
    raise ValueError(
        'ref_per_token_logps must match per_token_logps. Received '
        f'{ref_per_token_logps.shape} versus {per_token_logps.shape}.'
    )

  mask = completion_mask.astype(jnp.float32)
  current = per_token_logps.astype(jnp.float32)
  old = (
      jax.lax.stop_gradient(current)
      if old_per_token_logps is None
      else old_per_token_logps.astype(jnp.float32)
  )
  advantages = advantages.astype(jnp.float32)

  importance_ratio = jnp.exp(current - old)
  clipped_ratio = jnp.clip(
      importance_ratio,
      1.0 - config.epsilon,
      1.0 + config.resolved_epsilon_high,
  )
  expanded_advantages = jnp.expand_dims(advantages, axis=1)
  pg_losses_1 = -importance_ratio * expanded_advantages
  pg_losses_2 = -clipped_ratio * expanded_advantages
  per_token_policy_loss = jnp.maximum(pg_losses_1, pg_losses_2)
  per_token_loss = per_token_policy_loss

  raw_token_count = mask.sum()
  token_count = jnp.clip(raw_token_count, min=1.0)
  actually_clipped = pg_losses_2 > pg_losses_1
  below_low = importance_ratio < 1.0 - config.epsilon
  above_high = importance_ratio > 1.0 + config.resolved_epsilon_high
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

  loss = tunix_common.aggregate_loss(
      per_token_loss,
      mask,
      config.loss_agg_mode,
  )
  aux = {
      'kl': mean_kl,
      'policy_loss': policy_loss,
      'kl_penalty_loss': kl_penalty_loss,
      'pg_clipfrac': pg_clipfrac,
      'ratio_mean': (importance_ratio * mask).sum() / token_count,
      'ppo_kl': ((old - current) * mask).sum() / token_count,
      'logp_mean': (current * mask).sum() / token_count,
      # Additive sufficient statistics make metric aggregation invariant to
      # completion micro-batching. Min/max values use masked sentinels and are
      # reduced with min/max, never averaged with loss weights.
      'metric_token_count': raw_token_count,
      'metric_completion_count': jnp.asarray(
          current.shape[0], dtype=jnp.float32
      ),
      'metric_logp_sum': (current * mask).sum(),
      'metric_logp_min': jnp.min(jnp.where(mask > 0, current, jnp.inf)),
      'metric_logp_max': jnp.max(jnp.where(mask > 0, current, -jnp.inf)),
      'metric_ratio_sum': (importance_ratio * mask).sum(),
      'metric_ratio_min': jnp.min(
          jnp.where(mask > 0, importance_ratio, jnp.inf)
      ),
      'metric_ratio_max': jnp.max(
          jnp.where(mask > 0, importance_ratio, -jnp.inf)
      ),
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
      'metric_clip_low_count': (
          actually_clipped * below_low * mask
      ).sum(),
      'metric_clip_high_count': (
          actually_clipped * above_high * mask
      ).sum(),
      'metric_below_low_count': (below_low * mask).sum(),
      'metric_above_high_count': (above_high * mask).sum(),
  }
  return loss, aux


def completion_microbatch_loss_scales(
    completion_masks: Sequence[np.ndarray | jax.Array],
    loss_agg_mode: str,
) -> list[float]:
  """Return Tunix-equivalent gradient weights for completion micro-batches."""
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


def align_completion_logps(
    completion_logps: Sequence[np.ndarray | Sequence[float]],
    completion_mask: np.ndarray | jax.Array,
) -> np.ndarray:
  """Place sampled completion log-probs into full shifted-token coordinates."""
  mask = np.asarray(completion_mask, dtype=bool)
  if mask.ndim != 2:
    raise ValueError('completion_mask must have shape [batch, full_length].')
  if len(completion_logps) != mask.shape[0]:
    raise ValueError(
        f'Expected {mask.shape[0]} completion log-prob rows; received '
        f'{len(completion_logps)}.'
    )
  # Model log-probs at column i predict the input token at column i + 1.
  shifted_mask = mask[:, 1:]
  aligned = np.zeros(shifted_mask.shape, dtype=np.float32)
  for row, values in enumerate(completion_logps):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    positions = np.flatnonzero(shifted_mask[row])
    if values.size != positions.size:
      raise ValueError(
          f'Completion log-prob row {row} has {values.size} values but the '
          f'trajectory mask contains {positions.size} generated tokens.'
      )
    aligned[row, positions] = values
  return aligned


def build_exact_trajectory(
    processor: AutoProcessor,
    prompt_texts: Sequence[str],
    images: Sequence[Any],
    rollout_prompt_tokens: np.ndarray,
    completion_tokens: Sequence[np.ndarray | Sequence[int]],
    *,
    vcfg: model_lib.VisionModelConfig,
    max_seq_len: int,
) -> EncodedBatch:
  """Build a multimodal teacher-forcing batch from exact rollout token IDs.

  Prompt processing is repeated only to recover Qwen3-VL vision tensors and
  M-RoPE metadata.  The reconstructed prompt IDs must be byte-for-byte equal
  to the rollout IDs.  Completions are appended from the raw rollout arrays;
  decoded text is never tokenized for training.
  """
  batch_size = len(prompt_texts)
  if len(images) != batch_size or len(completion_tokens) != batch_size:
    raise ValueError(
        'prompt_texts, images, and completion_tokens must have equal lengths. '
        f'Received {batch_size}, {len(images)}, and {len(completion_tokens)}.'
    )
  rollout_prompt_tokens = np.asarray(rollout_prompt_tokens, dtype=np.int32)
  if rollout_prompt_tokens.ndim != 2:
    raise ValueError(
        'rollout_prompt_tokens must have shape [batch, prompt_length]. '
        f'Received: {rollout_prompt_tokens.shape}'
    )
  if rollout_prompt_tokens.shape[0] != batch_size:
    raise ValueError(
        'rollout prompt row count does not match prompt_texts. Received '
        f'{rollout_prompt_tokens.shape[0]} versus {batch_size}.'
    )

  prompt_length = rollout_prompt_tokens.shape[1]
  if max_seq_len < prompt_length:
    raise ValueError(
        f'max_seq_len={max_seq_len} is shorter than rollout prompt length '
        f'{prompt_length}.'
    )

  prompt_batch = encode_batch(
      processor,
      list(prompt_texts),
      [[image] for image in images],
      vcfg=vcfg,
      max_length=prompt_length,
      padding='max_length',
      truncation=False,
      pad_to_multiple_of=128,
      padding_side='left',
  )
  reconstructed = np.asarray(prompt_batch.input_tokens, dtype=np.int32)
  if reconstructed.shape != rollout_prompt_tokens.shape:
    raise RuntimeError(
        'Reconstructed prompt shape differs from rollout prompt shape: '
        f'{reconstructed.shape} versus {rollout_prompt_tokens.shape}.'
    )
  mismatch = np.argwhere(reconstructed != rollout_prompt_tokens)
  if mismatch.size:
    row, column = (int(x) for x in mismatch[0])
    raise RuntimeError(
        'Reconstructed prompt tokens differ from the rollout tokens at '
        f'row={row}, column={column}: reconstructed={reconstructed[row, column]}, '
        f'rollout={rollout_prompt_tokens[row, column]}.'
    )

  tokenizer = processor.tokenizer
  pad_id = (
      tokenizer.pad_token_id
      if tokenizer.pad_token_id is not None
      else tokenizer.eos_token_id
  )
  if pad_id is None:
    raise ValueError('The processor tokenizer has neither a pad nor EOS token.')

  input_tokens = np.full(
      (batch_size, max_seq_len), int(pad_id), dtype=np.int32
  )
  input_mask = np.zeros((batch_size, max_seq_len), dtype=bool)
  completion_mask = np.zeros((batch_size, max_seq_len), dtype=bool)
  positions = np.zeros((3, batch_size, max_seq_len), dtype=np.int32)

  input_tokens[:, :prompt_length] = rollout_prompt_tokens
  input_mask[:, :prompt_length] = np.asarray(
      prompt_batch.input_mask, dtype=bool
  )
  positions[:, :, :prompt_length] = np.asarray(
      prompt_batch.positions, dtype=np.int32
  )

  available_completion_length = max_seq_len - prompt_length
  for row, raw_completion in enumerate(completion_tokens):
    completion = np.asarray(raw_completion, dtype=np.int32)
    if completion.ndim != 1:
      raise ValueError(
          f'completion_tokens[{row}] must be rank 1. Received: '
          f'{completion.shape}'
      )
    if completion.size > available_completion_length:
      raise ValueError(
          f'completion_tokens[{row}] has length {completion.size}, exceeding '
          f'the available {available_completion_length} tokens in '
          f'max_seq_len={max_seq_len}.'
      )
    end = prompt_length + completion.size
    input_tokens[row, prompt_length:end] = completion
    input_mask[row, prompt_length:end] = True
    completion_mask[row, prompt_length:end] = True

    # This is the same continuation rule as Qwen3VLSampler: generated text
    # proceeds on a scalar text position after the multimodal prompt, repeated
    # across all three M-RoPE axes.
    next_position = int(positions[0, row, :prompt_length].max()) + 1
    continuation = np.arange(
        next_position,
        next_position + completion.size,
        dtype=np.int32,
    )
    positions[:, row, prompt_length:end] = continuation[None, :]

  if np.any(completion_mask & ~input_mask):
    raise AssertionError('Completion mask contains padded positions.')
  if np.any(completion_mask[:, :prompt_length]):
    raise AssertionError('Completion mask includes prompt positions.')

  return EncodedBatch(
      input_tokens=input_tokens,
      input_mask=input_mask,
      completion_mask=completion_mask,
      positions=positions,
      pixel_values=prompt_batch.pixel_values,
      vision_grid=prompt_batch.vision_grid,
  )


def build_run_manifest(**values: Any) -> dict[str, Any]:
  """Build a JSON-serializable, schema-versioned run manifest."""
  manifest = {'manifest_version': 1, **values}
  semantics = manifest.get('grpo_semantics')
  if semantics is None:
    raise ValueError('Run manifest requires grpo_semantics.')
  validate_semantics(str(semantics))
  # Fail before touching a checkpoint directory if a caller supplied a value
  # that JSON would stringify or otherwise lose.
  json.dumps(manifest, sort_keys=True, allow_nan=False)
  return manifest


def read_run_manifest(directory: str | os.PathLike[str]) -> dict[str, Any] | None:
  """Read a run manifest, returning ``None`` for pre-manifest checkpoints."""
  path = os.path.join(os.fspath(directory), RUN_MANIFEST_FILENAME)
  try:
    with open(path, encoding='utf-8') as file:
      manifest = json.load(file)
  except FileNotFoundError:
    return None
  if not isinstance(manifest, dict):
    raise RuntimeError(f'Run manifest {path} must contain a JSON object.')
  return manifest


def validate_resume_semantics(
    resume_directory: str | os.PathLike[str], semantics: str
) -> dict[str, Any] | None:
  """Reject a checkpoint whose recorded semantics differ from this run."""
  validate_semantics(semantics)
  manifest = read_run_manifest(resume_directory)
  recorded = (
      LEGACY_SEMANTICS if manifest is None else manifest.get('grpo_semantics')
  )
  if recorded != semantics:
    source = (
        'no manifest (therefore legacy-v0)'
        if manifest is None
        else f'grpo_semantics={recorded!r}'
    )
    raise RuntimeError(
        f'Refusing to resume {resume_directory}: checkpoint has {source}, but '
        f'this run requests grpo_semantics={semantics!r}.'
    )
  return manifest


def ensure_run_manifest(
    directory: str | os.PathLike[str], manifest: Mapping[str, Any]
) -> str:
  """Create a run manifest once or require exact equality with the existing one."""
  directory = os.fspath(directory)
  expected = dict(manifest)
  build_run_manifest(**{
      key: value for key, value in expected.items() if key != 'manifest_version'
  })
  path = os.path.join(directory, RUN_MANIFEST_FILENAME)
  existing = read_run_manifest(directory)
  if existing is not None:
    if existing != expected:
      differing_keys = sorted(
          key
          for key in set(existing) | set(expected)
          if existing.get(key) != expected.get(key)
      )
      raise RuntimeError(
          f'Refusing to change append-only run manifest {path}; differing '
          f'fields: {differing_keys}.'
      )
    return path

  if os.path.isdir(directory):
    entries = [entry for entry in os.listdir(directory) if not entry.startswith('.')]
    if entries and expected.get('grpo_semantics') != LEGACY_SEMANTICS:
      raise RuntimeError(
          f'Refusing to attach {TUNIX_SEMANTICS} semantics to non-empty '
          f'pre-manifest run directory {directory}. Existing entries: '
          f'{sorted(entries)[:10]}. Use an empty output directory or explicitly '
          f'continue the old run with {LEGACY_SEMANTICS}.'
      )

  os.makedirs(directory, exist_ok=True)
  try:
    # Exclusive creation works on local filesystems and gcsfuse. Never use a
    # replace/rename operation for this append-only compatibility record.
    file_descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
  except FileExistsError:
    concurrent = read_run_manifest(directory)
    if concurrent != expected:
      raise RuntimeError(
          f'Concurrent writer created a different run manifest at {path}.'
      )
  else:
    with os.fdopen(file_descriptor, 'w', encoding='utf-8') as file:
      json.dump(expected, file, indent=2, sort_keys=True, allow_nan=False)
      file.write('\n')
      file.flush()
      os.fsync(file.fileno())
  return path
