from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import os
from pathlib import Path
import shlex
import types
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

from qwen3vl.grpo import SEMANTICS_VERSION


DEFAULT_SYSTEM_PROMPT = (
    'You are given a chart image and a question about it. Think step by '
    'step inside <think>...</think> tags, then give only the final answer '
    'inside <answer>...</answer> tags.'
)

REMOVED_ENV_VARS = frozenset({
    'QWEN3VL_FORMAT_REWARD',
    'QWEN3VL_GRPO_SEMANTICS',
    'QWEN3VL_MINI_BATCH_SIZE',
    'QWEN3VL_GRAD_ACCUM_STEPS',
    'QWEN3VL_RESUME_OPTIMIZER',
    'QWEN3VL_RESUME_UPDATE_COUNT',
})

SUPPORTED_LOSS_AGG_MODES = frozenset({
    'token-mean',
    'sequence-mean-token-mean',
})


def _bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
  value = env.get(name)
  if value is None:
    return default
  if value in ('1', 'true', 'True'):
    return True
  if value in ('0', 'false', 'False'):
    return False
  raise ValueError(f'{name} must be a boolean 0/1 value; received {value!r}.')


def _optional_int(env: Mapping[str, str], name: str) -> int | None:
  value = env.get(name)
  return int(value) if value not in (None, '') else None


def _sequence_length_buckets(
    value: object,
    *,
    rollout_prompt_len: int,
    max_seq_len: int,
) -> tuple[int, ...]:
  """Resolve fixed or automatic actor-training sequence-length buckets."""
  if value is None or value == '':
    return (max_seq_len,)
  if isinstance(value, str):
    if value.strip().lower() == 'auto':
      candidates = (1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288)
      return tuple(dict.fromkeys(
          candidate
          for candidate in (*candidates, max_seq_len)
          if rollout_prompt_len <= candidate <= max_seq_len
      ))
    value = [part.strip() for part in value.split(',')]
  if not isinstance(value, (list, tuple)):
    raise ValueError(
        'training.sequence_buckets must be "auto" or a list of integers.'
    )
  try:
    return tuple(int(candidate) for candidate in value)
  except (TypeError, ValueError) as error:
    raise ValueError(
        'training.sequence_buckets must be "auto" or a list of integers.'
    ) from error


@dataclasses.dataclass(frozen=True, slots=True)
class BatchingPlan:
  """Resolved local/global prompt batching for one distributed run."""

  global_prompt_batch: int
  train_micro_batch_global: int
  train_micro_batch_local: int
  logical_splits: int
  local_completions_per_logical_batch: int
  completion_micro_batch_size: int
  optimizer_updates_per_rollout: int


def resolve_batching(
    *,
    local_num_prompts: int,
    num_generations: int,
    process_count: int,
    train_micro_batch_global: int | None,
    completion_micro_batch_size: int,
    num_iterations: int,
) -> BatchingPlan:
  """Resolve Tunix prompt-count batching and preserve complete groups."""
  if local_num_prompts < 1 or process_count < 1:
    raise ValueError('local_num_prompts and process_count must be at least 1.')
  if num_generations <= 1:
    raise ValueError('num_generations must be greater than 1.')
  if completion_micro_batch_size < 1 or num_iterations < 1:
    raise ValueError(
        'completion_micro_batch_size and num_iterations must be at least 1.'
    )
  global_prompt_batch = local_num_prompts * process_count
  global_micro = (
      global_prompt_batch
      if train_micro_batch_global is None
      else train_micro_batch_global
  )
  if global_micro < 1:
    raise ValueError('Global prompt train micro-batch must be at least 1.')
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
  return BatchingPlan(
      global_prompt_batch=global_prompt_batch,
      train_micro_batch_global=global_micro,
      train_micro_batch_local=local_micro,
      logical_splits=logical_splits,
      local_completions_per_logical_batch=local_micro * num_generations,
      completion_micro_batch_size=completion_micro_batch_size,
      optimizer_updates_per_rollout=logical_splits * num_iterations,
  )


@dataclasses.dataclass(frozen=True, slots=True)
class ModelSettings:
  path: str = 'Qwen/Qwen3-VL-4B-Instruct'
  size: str = '4b'
  decoder_attention: str = 'xla'


@dataclasses.dataclass(frozen=True, slots=True)
class DataSettings:
  id: str = 'HuggingFaceM4/ChartQA'
  split: str = 'train'
  task: str = 'chartqa'
  train_epochs: int = 1
  shuffle_seed: int | None = None
  replicate_prompts: bool = False
  system_prompt: str = DEFAULT_SYSTEM_PROMPT
  # Geo3K only: JSON list of train indices to drop before scheduling (or a
  # mapping with an ``excluded`` list), e.g. questions the base model always
  # answers correctly. Relative paths resolve against the working directory.
  exclude_indices_file: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class RolloutSettings:
  engine: str = 'vanilla'
  prompts_per_process: int = 2
  generations_per_prompt: int = 4
  max_new_tokens: int = 128
  cache_size: int = 1536
  prompt_length: int = 768
  batch_size: int | None = None
  fsdp: bool = False
  temperature: float = 1.0
  top_p: float | None = 0.95
  top_k: int | None = None
  # Dynamic sampling: generate this many prompt rounds (each prompts_per_process
  # prompts) per rollout and keep prompts_per_process groups, preferring groups
  # with non-zero reward variance. 1 disables it.
  dynamic_sampling_rounds: int = 1


@dataclasses.dataclass(frozen=True, slots=True)
class TrainingSettings:
  iterations: int = 1
  max_sequence_length: int = 1536
  sequence_buckets: tuple[int, ...] = (1536,)
  learning_rate: float = 1e-6
  weight_decay: float = 1e-4
  grad_clip: float = 0.0
  lr_warmup_steps: int = 0
  lr_schedule_updates_per_step: int = 1
  clip_epsilon_low: float = 0.2
  clip_epsilon_high: float = 0.2
  clip_ratio_c: float | None = None
  advantage_epsilon: float = 1e-4
  kl_coefficient: float = 0.04
  loss_aggregation: str = 'sequence-mean-token-mean'
  # Actor parameter / optimizer-state dtype. 'float32' keeps fp32 master
  # weights (forward/backward still run on a bf16 cast); 'bfloat16' updates
  # bf16 parameters in place, where updates below half a bf16 spacing vanish.
  master_weights_dtype: str = 'bfloat16'
  # Geo3K training reward: correct only with exactly one \boxed{} (held-out
  # evaluation is unaffected).
  geo3k_single_boxed: bool = False
  reward_alpha: float = 0.2
  dapo_overlong_buffer_length: int = 0
  dapo_overlong_buffer_penalty: float = 1.0
  dapo_overlong_max_response_length: int = 128
  prompt_micro_batch_size: int | None = None
  completion_micro_batch_size: int = 1
  max_steps: int = 4


@dataclasses.dataclass(frozen=True, slots=True)
class VisionSettings:
  max_image_size: int = 512
  max_image_pixels: int = 512**2
  forced_length: int | None = None
  forced_windows: int | None = None
  forced_hw: int | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class CheckpointSettings:
  directory: str = '/tmp/qwen3vl_grpo_chartqa_ckpts'
  every_n_steps: int = 25
  disabled: bool = False
  max_to_keep: int = 3
  resume_from: str | None = None
  resume_step: int | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class LoggingSettings:
  sample_dump_directory: str | None = None
  wandb_enabled: bool = False
  wandb_entropy_every_n_rollouts: int = 10
  wandb_resume: str | None = None
  wandb_project: str = 'qwen3vl-grpo-verify'
  wandb_entity: str | None = None
  wandb_mode: str = 'online'
  wandb_run_name: str = 'qwen3vl-grpo'
  wandb_run_id: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class EvaluationSettings:
  """Held-out evaluation during training (the task's scorer, greedy decoding).

  Runs at step 0 (or the resume boundary), every ``every_n_updates`` optimizer
  updates and at the final update. 0 disables it.
  """

  every_n_updates: int = 0
  # Dataset to evaluate; defaults to data.id (VisualProbe keeps its held-out
  # sets in separate repositories, e.g. Mini-o3/VisualProbe_Hard).
  dataset_id: str | None = None
  split: str = 'test'
  # Evaluate only the first N examples of the split (None = all).
  max_examples: int | None = None
  # Defaults to rollout.max_new_tokens.
  max_new_tokens: int | None = None
  # Prompt width for the evaluation rollout; defaults to rollout.prompt_length.
  prompt_length: int | None = None
  # Per-host generations and per-update summaries (local path or gs://).
  # Defaults to a ``heldout`` directory next to the checkpoint directory.
  output_dir: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class PerformanceSettings:
  """Speed and numerics switches, exported as the env vars the modules read.

  ``None`` leaves a switch at its module default. See docs/OPTIMIZATION.md.
  """

  # fp32 LM-head logits (needed for completion micro-batch 2).
  logits_f32: bool | None = None
  # 'update': pause Python's cyclic GC during optimizer updates.
  gc: str | None = None
  # 'param': reduce-scatter gradients into the parameter sharding.
  grad_sharding: str | None = None
  # Decoder rematerialization: 'block', 'dots' or 'none'.
  remat: str | None = None
  # KV-cache write: 'per_row', 'shared' or 'shared_cond'.
  kv_write: str | None = None
  # Causal mask: 'index' or 'position'.
  causal_mask: str | None = None
  # Per-image vision attention window for rollouts (patches; 0 = off).
  vision_window_max: int | None = None
  # Smallest actor vision patch bucket (fewer compiled shapes).
  actor_vision_min_patches: int | None = None
  # Encode and prefill each GRPO prompt once for all its generations.
  prefill_once: bool | None = None
  # Rollout vision Splash blocks 'block_q,block_kv,block_kv_compute'.
  vision_splash_blocks: str | None = None
  # Actor vision Splash blocks (forward/backward): 3, 6 or 8 values.
  actor_vision_splash_blocks: str | None = None
  # Train each host's micro-batches longest-first.
  sort_micro_by_length: bool | None = None
  # Decode rollout chunks in groups of this many (1 = off).
  decode_group: int | None = None
  # Continuous batching: slot pool size (0 = off), admission group, decode
  # segment length and the smallest pool after every row is admitted.
  decode_cb_slots: int | None = None
  decode_cb_admit: int | None = None
  decode_cb_segment: int | None = None
  decode_cb_min_slots: int | None = None
  # Per-micro-step NaN probe: '0' off, '1' synchronous, 'lagged' async.
  debug_nonfinite: str | None = None


_PERFORMANCE_ENV_NAMES = {
    'logits_f32': 'QWEN3VL_LOGITS_F32',
    'gc': 'QWEN3VL_GC',
    'grad_sharding': 'QWEN3VL_GRAD_SHARDING',
    'remat': 'QWEN3VL_REMAT',
    'kv_write': 'QWEN3VL_KV_WRITE',
    'causal_mask': 'QWEN3VL_CAUSAL_MASK',
    'vision_window_max': 'QWEN3VL_VISION_WINDOW_MAX',
    'actor_vision_min_patches': 'QWEN3VL_ACTOR_VISION_MIN_PATCHES',
    'prefill_once': 'QWEN3VL_PREFILL_ONCE',
    'vision_splash_blocks': 'QWEN3VL_VISION_SPLASH_BLOCKS',
    'actor_vision_splash_blocks': 'QWEN3VL_ACTOR_VISION_SPLASH_BLOCKS',
    'sort_micro_by_length': 'QWEN3VL_SORT_MICRO_BY_LENGTH',
    'decode_group': 'QWEN3VL_DECODE_GROUP',
    'decode_cb_slots': 'QWEN3VL_DECODE_CB_SLOTS',
    'decode_cb_admit': 'QWEN3VL_DECODE_CB_ADMIT',
    'decode_cb_segment': 'QWEN3VL_DECODE_CB_SEGMENT',
    'decode_cb_min_slots': 'QWEN3VL_DECODE_CB_MIN_SLOTS',
    'debug_nonfinite': 'QWEN3VL_DEBUG_NONFINITE',
}

_PERFORMANCE_CHOICES = {
    'gc': ('update',),
    'grad_sharding': ('param',),
    'remat': ('block', 'dots', 'none'),
    'kv_write': ('per_row', 'shared', 'shared_cond'),
    'causal_mask': ('index', 'position'),
    'debug_nonfinite': ('0', '1', 'lagged'),
}


# Module defaults for unset performance variables (see the modules named in
# PerformanceSettings); used to compare effective values.
_PERFORMANCE_DEFAULTS = {
    'logits_f32': False,
    'gc': '',
    'grad_sharding': '',
    'remat': 'block',
    'kv_write': 'per_row',
    'causal_mask': 'index',
    'vision_window_max': 0,
    'actor_vision_min_patches': 0,
    'prefill_once': False,
    'vision_splash_blocks': '',
    'actor_vision_splash_blocks': '',
    'sort_micro_by_length': False,
    'decode_group': 1,
    'decode_cb_slots': 0,
    'decode_cb_admit': 16,
    'decode_cb_segment': 32,
    'decode_cb_min_slots': 16,
    'debug_nonfinite': '0',
}


def _effective_performance(field: str, raw: object) -> object:
  """Value a module acts on for one performance switch (env text or config)."""
  default = _PERFORMANCE_DEFAULTS[field]
  if raw is None or raw == '':
    return default
  if isinstance(default, bool):
    # The modules enable boolean switches only for the exact text '1'.
    return raw is True or raw == '1'
  if isinstance(default, int):
    return int(raw)
  if field == 'debug_nonfinite':
    return raw if raw in ('1', 'lagged') else '0'
  return raw


def check_performance_environment(
    config: 'TrainerConfig', environ: Mapping[str, str]
) -> None:
  """Fail if the environment disagrees with the config's performance section.

  The modules read these switches from the environment at import time, so a
  YAML value only takes effect when it was exported before the process
  started. ``scripts/run_rl_vanilla.sh`` does that; for a direct
  ``python -m qwen3vl.grpo --config ...`` run, export the output of
  ``python -m qwen3vl.grpo.config --config ...`` first.
  """
  mismatched = {}
  for field, name in _PERFORMANCE_ENV_NAMES.items():
    value = getattr(config.performance, field)
    if value is None:
      continue
    wanted = _effective_performance(field, value)
    actual = _effective_performance(field, environ.get(name))
    if wanted != actual:
      mismatched[name] = (wanted, environ.get(name))
  if mismatched:
    raise ValueError(
        'performance settings in the config are not in effect (config value, '
        f'environment value): {mismatched}. Export them before starting the '
        'trainer, e.g. eval "$(python -m qwen3vl.grpo.config --config ...)".'
    )


def _performance_from_env(env: Mapping[str, str]) -> dict[str, object]:
  """Read the performance env vars that are set, as the modules interpret them.

  Unset variables stay None (module default).
  """
  return {
      field: _effective_performance(field, env[name])
      for field, name in _PERFORMANCE_ENV_NAMES.items()
      if env.get(name) not in (None, '')
  }


@dataclasses.dataclass(frozen=True, slots=True)
class RuntimeSettings:
  run_id: str = 'default'
  mesh_shape: tuple[int, ...] = (1, 1)
  overfit: bool = False


_T = TypeVar('_T')


def _coerce_typed(value: object, annotation: object, path: str) -> object:
  """Validate YAML values without silently converting strings to numbers."""
  origin = get_origin(annotation)
  args = get_args(annotation)
  if origin in (Union, types.UnionType):
    if value is None and type(None) in args:
      return None
    candidates = tuple(candidate for candidate in args if candidate is not type(None))
    errors: list[ValueError] = []
    for candidate in candidates:
      try:
        return _coerce_typed(value, candidate, path)
      except ValueError as error:
        errors.append(error)
    cause = errors[-1] if errors else None
    raise ValueError(
        f'{path} has invalid type {type(value).__name__}; expected {annotation}.'
    ) from cause
  if origin is tuple:
    if not isinstance(value, (list, tuple)):
      raise ValueError(f'{path} must be a list.')
    item_type = args[0] if args else Any
    return tuple(
        _coerce_typed(item, item_type, f'{path}[{index}]')
        for index, item in enumerate(value)
    )
  if annotation is Any:
    return value
  if annotation is float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
      raise ValueError(f'{path} must be a number.')
    return float(value)
  if annotation is int:
    if isinstance(value, bool) or not isinstance(value, int):
      raise ValueError(f'{path} must be an integer.')
    return value
  if annotation is bool:
    if not isinstance(value, bool):
      raise ValueError(f'{path} must be a boolean.')
    return value
  if annotation is str:
    if not isinstance(value, str):
      raise ValueError(f'{path} must be a string.')
    return value
  return value


def _build_group(cls: type[_T], raw: object, group: str) -> _T:
  if raw is None:
    raw = {}
  if not isinstance(raw, Mapping):
    raise ValueError(f'{group} must be a mapping.')
  fields = {field.name: field for field in dataclasses.fields(cls)}
  unknown = sorted(set(raw) - set(fields))
  if unknown:
    raise ValueError(f'Unknown {group} configuration keys: {unknown}.')
  hints = get_type_hints(cls)
  values = {
      name: _coerce_typed(value, hints[name], f'{group}.{name}')
      for name, value in raw.items()
  }
  return cls(**values)


def _expand_environment(value: object) -> object:
  if isinstance(value, str):
    return os.path.expandvars(value)
  if isinstance(value, Mapping):
    return {key: _expand_environment(item) for key, item in value.items()}
  if isinstance(value, list):
    return [_expand_environment(item) for item in value]
  return value


def _apply_overrides(
    raw: Mapping[str, object], overrides: Sequence[str]
) -> dict[str, object]:
  resolved = {key: value for key, value in raw.items()}
  for override in overrides:
    if '=' not in override:
      raise ValueError(f'Override must be group.key=value; received {override!r}.')
    dotted_key, text = override.split('=', 1)
    parts = dotted_key.split('.')
    if len(parts) != 2 or not all(parts):
      raise ValueError(f'Override must be group.key=value; received {override!r}.')
    group, key = parts
    group_values = resolved.get(group, {})
    if not isinstance(group_values, Mapping):
      raise ValueError(f'{group} must be a mapping.')
    group_copy = dict(group_values)
    group_copy[key] = yaml.safe_load(text)
    resolved[group] = group_copy
  return resolved


_FLAT_PATHS = {
    'model_id': ('model', 'path'),
    'model_size': ('model', 'size'),
    'decoder_attention_backend': ('model', 'decoder_attention'),
    'rollout_engine': ('rollout', 'engine'),
    'dataset_id': ('data', 'id'),
    'dataset_split': ('data', 'split'),
    'dataset_task': ('data', 'task'),
    'train_epochs': ('data', 'train_epochs'),
    'num_prompts': ('rollout', 'prompts_per_process'),
    'num_generations': ('rollout', 'generations_per_prompt'),
    'num_iterations': ('training', 'iterations'),
    'max_new_tokens': ('rollout', 'max_new_tokens'),
    'max_seq_len': ('training', 'max_sequence_length'),
    'train_seq_len_buckets': ('training', 'sequence_buckets'),
    'rollout_cache_size': ('rollout', 'cache_size'),
    'rollout_prompt_len': ('rollout', 'prompt_length'),
    'max_image_size': ('vision', 'max_image_size'),
    'max_image_pixels': ('vision', 'max_image_pixels'),
    'learning_rate': ('training', 'learning_rate'),
    'weight_decay': ('training', 'weight_decay'),
    'grad_clip': ('training', 'grad_clip'),
    'lr_warmup_steps': ('training', 'lr_warmup_steps'),
    'lr_schedule_updates_per_step': ('training', 'lr_schedule_updates_per_step'),
    'clip_eps_low': ('training', 'clip_epsilon_low'),
    'clip_eps_high': ('training', 'clip_epsilon_high'),
    'clip_ratio_c': ('training', 'clip_ratio_c'),
    'advantage_epsilon': ('training', 'advantage_epsilon'),
    'kl_coeff': ('training', 'kl_coefficient'),
    'loss_agg_mode': ('training', 'loss_aggregation'),
    'master_weights_dtype': ('training', 'master_weights_dtype'),
    'geo3k_single_boxed': ('training', 'geo3k_single_boxed'),
    'reward_alpha': ('training', 'reward_alpha'),
    'dapo_overlong_buffer_length': ('training', 'dapo_overlong_buffer_length'),
    'dapo_overlong_buffer_penalty': ('training', 'dapo_overlong_buffer_penalty'),
    'dapo_overlong_max_response_length': (
        'training', 'dapo_overlong_max_response_length'
    ),
    'train_micro_batch_size': ('training', 'prompt_micro_batch_size'),
    'completion_micro_batch_size': ('training', 'completion_micro_batch_size'),
    'data_shuffle_seed': ('data', 'shuffle_seed'),
    'rollout_batch_size': ('rollout', 'batch_size'),
    'dynamic_sampling_rounds': ('rollout', 'dynamic_sampling_rounds'),
    'forced_vision_length': ('vision', 'forced_length'),
    'forced_vision_windows': ('vision', 'forced_windows'),
    'forced_vision_hw': ('vision', 'forced_hw'),
    'rollout_fsdp': ('rollout', 'fsdp'),
    'max_steps': ('training', 'max_steps'),
    'ckpt_every_n_steps': ('checkpoint', 'every_n_steps'),
    'disable_checkpoints': ('checkpoint', 'disabled'),
    'ckpt_max_to_keep': ('checkpoint', 'max_to_keep'),
    'wandb_enabled': ('logging', 'wandb_enabled'),
    'wandb_entropy_every_n_rollouts': ('logging', 'wandb_entropy_every_n_rollouts'),
    'wandb_resume': ('logging', 'wandb_resume'),
    'wandb_project': ('logging', 'wandb_project'),
    'wandb_entity': ('logging', 'wandb_entity'),
    'wandb_mode': ('logging', 'wandb_mode'),
    'wandb_run_name': ('logging', 'wandb_run_name'),
    'wandb_run_id': ('logging', 'wandb_run_id'),
    'run_id': ('runtime', 'run_id'),
    'ckpt_dir': ('checkpoint', 'directory'),
    'sample_dump_dir': ('logging', 'sample_dump_directory'),
    'replicate_prompts': ('data', 'replicate_prompts'),
    'resume_from': ('checkpoint', 'resume_from'),
    'resume_from_step': ('checkpoint', 'resume_step'),
    'overfit': ('runtime', 'overfit'),
    'mesh_shape': ('runtime', 'mesh_shape'),
    'system_prompt': ('data', 'system_prompt'),
    'data_exclude_indices_file': ('data', 'exclude_indices_file'),
    'eval_every_n_updates': ('evaluation', 'every_n_updates'),
    'eval_dataset_id': ('evaluation', 'dataset_id'),
    'eval_split': ('evaluation', 'split'),
    'eval_max_examples': ('evaluation', 'max_examples'),
    'eval_max_new_tokens': ('evaluation', 'max_new_tokens'),
    'eval_prompt_len': ('evaluation', 'prompt_length'),
    'eval_output_dir': ('evaluation', 'output_dir'),
    'temperature': ('rollout', 'temperature'),
    'top_p': ('rollout', 'top_p'),
    'top_k': ('rollout', 'top_k'),
}

_LEGACY_ENV_NAMES = {
    'model_id': 'QWEN3VL_MODEL_DIR',
    'model_size': 'QWEN3VL_MODEL_SIZE',
    'decoder_attention_backend': 'QWEN3VL_DECODER_ATTENTION_BACKEND',
    'rollout_engine': 'QWEN3VL_ROLLOUT_ENGINE',
    'dataset_id': 'QWEN3VL_DATASET',
    'dataset_split': 'QWEN3VL_DATASET_SPLIT',
    'dataset_task': 'QWEN3VL_DATASET_TASK',
    'train_epochs': 'QWEN3VL_TRAIN_EPOCHS',
    'num_prompts': 'QWEN3VL_NUM_PROMPTS',
    'num_generations': 'QWEN3VL_NUM_GENERATIONS',
    'num_iterations': 'QWEN3VL_NUM_ITERATIONS',
    'max_new_tokens': 'QWEN3VL_MAX_NEW_TOKENS',
    'max_seq_len': 'QWEN3VL_MAX_SEQ_LEN',
    'train_seq_len_buckets': 'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS',
    'rollout_cache_size': 'QWEN3VL_ROLLOUT_CACHE_SIZE',
    'rollout_prompt_len': 'QWEN3VL_ROLLOUT_PROMPT_LEN',
    'max_image_size': 'QWEN3VL_MAX_IMAGE_SIZE',
    'max_image_pixels': 'QWEN3VL_MAX_IMAGE_PIXELS',
    'learning_rate': 'QWEN3VL_LR',
    'weight_decay': 'QWEN3VL_WEIGHT_DECAY',
    'grad_clip': 'QWEN3VL_GRAD_CLIP',
    'lr_warmup_steps': 'QWEN3VL_LR_WARMUP_STEPS',
    'lr_schedule_updates_per_step': 'QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP',
    'clip_eps_low': 'QWEN3VL_CLIP_EPS_LOW',
    'clip_eps_high': 'QWEN3VL_CLIP_EPS_HIGH',
    'clip_ratio_c': 'QWEN3VL_CLIP_RATIO_C',
    'advantage_epsilon': 'QWEN3VL_ADVANTAGE_EPSILON',
    'kl_coeff': 'QWEN3VL_KL_COEFF',
    'loss_agg_mode': 'QWEN3VL_LOSS_AGG_MODE',
    'master_weights_dtype': 'QWEN3VL_MASTER_WEIGHTS_DTYPE',
    'geo3k_single_boxed': 'QWEN3VL_GEO3K_SINGLE_BOXED',
    'reward_alpha': 'QWEN3VL_REWARD_ALPHA',
    'dapo_overlong_buffer_length': 'QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH',
    'dapo_overlong_buffer_penalty': 'QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY',
    'dapo_overlong_max_response_length': 'QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH',
    'train_micro_batch_size': 'QWEN3VL_TRAIN_MICRO_BATCH_SIZE',
    'completion_micro_batch_size': 'QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE',
    'data_shuffle_seed': 'QWEN3VL_DATA_SHUFFLE_SEED',
    'rollout_batch_size': 'QWEN3VL_ROLLOUT_BATCH_SIZE',
    'dynamic_sampling_rounds': 'QWEN3VL_DYNAMIC_SAMPLING_ROUNDS',
    'forced_vision_length': 'QWEN3VL_FORCED_VISION_LENGTH',
    'forced_vision_windows': 'QWEN3VL_FORCED_VISION_WINDOWS',
    'forced_vision_hw': 'QWEN3VL_FORCED_VISION_HW',
    'rollout_fsdp': 'QWEN3VL_ROLLOUT_FSDP',
    'max_steps': 'QWEN3VL_MAX_STEPS',
    'ckpt_every_n_steps': 'QWEN3VL_CKPT_EVERY_N_STEPS',
    'disable_checkpoints': 'QWEN3VL_DISABLE_CHECKPOINTS',
    'ckpt_max_to_keep': 'QWEN3VL_CKPT_MAX_TO_KEEP',
    'wandb_enabled': 'QWEN3VL_WANDB',
    'wandb_entropy_every_n_rollouts': 'QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS',
    'wandb_resume': 'WANDB_RESUME',
    'wandb_project': 'WANDB_PROJECT',
    'wandb_entity': 'WANDB_ENTITY',
    'wandb_mode': 'WANDB_MODE',
    'wandb_run_name': 'RUN_NAME',
    'wandb_run_id': 'WANDB_RUN_ID',
    'run_id': 'QWEN3VL_RUN_ID',
    'ckpt_dir': 'QWEN3VL_CKPT_DIR',
    'sample_dump_dir': 'QWEN3VL_SAMPLE_DUMP_DIR',
    'replicate_prompts': 'QWEN3VL_REPLICATE_PROMPTS',
    'resume_from': 'QWEN3VL_RESUME_FROM',
    'resume_from_step': 'QWEN3VL_RESUME_FROM_STEP',
    'overfit': 'QWEN3VL_OVERFIT',
    'mesh_shape': 'QWEN3VL_MESH_SHAPE',
    'system_prompt': 'QWEN3VL_SYSTEM_PROMPT',
    'data_exclude_indices_file': 'QWEN3VL_DATA_EXCLUDE_INDICES_FILE',
    'eval_every_n_updates': 'QWEN3VL_EVAL_EVERY_N_UPDATES',
    'eval_dataset_id': 'QWEN3VL_EVAL_DATASET',
    'eval_split': 'QWEN3VL_EVAL_SPLIT',
    'eval_max_examples': 'QWEN3VL_EVAL_MAX_EXAMPLES',
    'eval_max_new_tokens': 'QWEN3VL_EVAL_MAX_NEW_TOKENS',
    'eval_prompt_len': 'QWEN3VL_EVAL_PROMPT_LEN',
    'eval_output_dir': 'QWEN3VL_EVAL_OUTPUT_DIR',
    'temperature': 'QWEN3VL_TEMPERATURE',
    'top_p': 'QWEN3VL_TOP_P',
    'top_k': 'QWEN3VL_TOP_K',
}


@dataclasses.dataclass(frozen=True, slots=True)
class TrainerConfig:
  """Canonical, immutable GRPO configuration grouped by concern."""

  model: ModelSettings = dataclasses.field(default_factory=ModelSettings)
  data: DataSettings = dataclasses.field(default_factory=DataSettings)
  rollout: RolloutSettings = dataclasses.field(default_factory=RolloutSettings)
  training: TrainingSettings = dataclasses.field(default_factory=TrainingSettings)
  vision: VisionSettings = dataclasses.field(default_factory=VisionSettings)
  checkpoint: CheckpointSettings = dataclasses.field(default_factory=CheckpointSettings)
  logging: LoggingSettings = dataclasses.field(default_factory=LoggingSettings)
  runtime: RuntimeSettings = dataclasses.field(default_factory=RuntimeSettings)
  evaluation: EvaluationSettings = dataclasses.field(
      default_factory=EvaluationSettings
  )
  performance: PerformanceSettings = dataclasses.field(
      default_factory=PerformanceSettings
  )

  def __getattr__(self, name: str) -> object:
    """Expose legacy flat reads while call sites migrate to grouped fields."""
    path = _FLAT_PATHS.get(name)
    if path is None:
      raise AttributeError(name)
    return getattr(getattr(self, path[0]), path[1])

  @property
  def semantics(self) -> str:
    return SEMANTICS_VERSION

  @property
  def max_image_patches(self) -> int:
    """Most 16x16 patches one image can have under vision.max_image_pixels.

    The Qwen processor resizes each image to sides that are multiples of 32
    (16-pixel patches, 2x2 merge) with an area of at most max_image_pixels,
    so an image holds at most floor(max_image_pixels / 32**2) merged tokens,
    each 4 patches. The exception is an image below the processor's
    min_pixels (65,536 for Qwen3-VL), which it upsamples to about 180k pixels
    at most; that matters only for caps below that.
    """
    return self.vision.max_image_pixels // 32**2 * 4

  @property
  def dapo_overlong_enabled(self) -> bool:
    return self.training.dapo_overlong_buffer_length > 0

  @property
  def sample_dump_enabled(self) -> bool:
    value = self.logging.sample_dump_directory
    return value not in (None, '', '0', 'false', 'False')

  @classmethod
  def from_dict(cls, values: Mapping[str, object]) -> 'TrainerConfig':
    if not isinstance(values, Mapping):
      raise ValueError('Trainer configuration must be a mapping.')
    values = _expand_environment(values)
    groups = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(values) - groups)
    if unknown:
      raise ValueError(f'Unknown trainer configuration groups: {unknown}.')

    raw = {
        name: dict(value) if isinstance(value, Mapping) else value
        for name, value in values.items()
    }

    def mutable_group(name: str) -> dict[str, object]:
      value = raw.get(name)
      if value is None:
        return {}
      if not isinstance(value, Mapping):
        raise ValueError(f'{name} must be a mapping.')
      return dict(value)

    rollout_raw = mutable_group('rollout')
    training_raw = mutable_group('training')
    vision_raw = mutable_group('vision')
    checkpoint_raw = mutable_group('checkpoint')
    logging_raw = mutable_group('logging')

    rollout_defaults = RolloutSettings()
    training_defaults = TrainingSettings()
    vision_defaults = VisionSettings()
    checkpoint_defaults = CheckpointSettings()
    max_new_tokens = rollout_raw.get(
        'max_new_tokens', rollout_defaults.max_new_tokens
    )
    prompt_length = rollout_raw.get(
        'prompt_length', rollout_defaults.prompt_length
    )
    max_sequence_length = training_raw.get(
        'max_sequence_length', training_defaults.max_sequence_length
    )
    training_raw.setdefault(
        'clip_epsilon_high',
        training_raw.get('clip_epsilon_low', training_defaults.clip_epsilon_low),
    )
    training_raw.setdefault(
        'dapo_overlong_max_response_length', max_new_tokens
    )
    training_raw['sequence_buckets'] = _sequence_length_buckets(
        training_raw.get('sequence_buckets'),
        rollout_prompt_len=int(prompt_length),
        max_seq_len=int(max_sequence_length),
    )
    max_image_size = vision_raw.get(
        'max_image_size', vision_defaults.max_image_size
    )
    vision_raw.setdefault('max_image_pixels', int(max_image_size) ** 2)
    checkpoint_directory = checkpoint_raw.get(
        'directory', checkpoint_defaults.directory
    )
    logging_raw.setdefault(
        'sample_dump_directory',
        os.path.join(os.path.dirname(str(checkpoint_directory)), 'samples'),
    )

    raw['rollout'] = rollout_raw
    raw['training'] = training_raw
    raw['vision'] = vision_raw
    raw['checkpoint'] = checkpoint_raw
    raw['logging'] = logging_raw
    config = cls(
        model=_build_group(ModelSettings, raw.get('model'), 'model'),
        data=_build_group(DataSettings, raw.get('data'), 'data'),
        rollout=_build_group(RolloutSettings, raw.get('rollout'), 'rollout'),
        training=_build_group(TrainingSettings, raw.get('training'), 'training'),
        vision=_build_group(VisionSettings, raw.get('vision'), 'vision'),
        checkpoint=_build_group(
            CheckpointSettings, raw.get('checkpoint'), 'checkpoint'
        ),
        logging=_build_group(LoggingSettings, raw.get('logging'), 'logging'),
        runtime=_build_group(RuntimeSettings, raw.get('runtime'), 'runtime'),
        evaluation=_build_group(
            EvaluationSettings, raw.get('evaluation'), 'evaluation'
        ),
        performance=_build_group(
            PerformanceSettings, raw.get('performance'), 'performance'
        ),
    )
    if config.rollout.top_k is not None and config.rollout.top_k <= 0:
      config = dataclasses.replace(
          config,
          rollout=dataclasses.replace(config.rollout, top_k=None),
      )
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(
            config.model,
            size=config.model.size.lower(),
            decoder_attention=config.model.decoder_attention.lower(),
        ),
        data=dataclasses.replace(config.data, task=config.data.task.lower()),
        rollout=dataclasses.replace(
            config.rollout, engine=config.rollout.engine.lower()
        ),
    )
    config.validate()
    return config

  @classmethod
  def from_yaml(
      cls, path: str | os.PathLike[str], overrides: Sequence[str] = ()
  ) -> 'TrainerConfig':
    config_path = Path(path)
    try:
      loaded = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    except yaml.YAMLError as error:
      raise ValueError(f'Invalid YAML in {config_path}: {error}') from error
    if loaded is None:
      loaded = {}
    if not isinstance(loaded, Mapping):
      raise ValueError(f'{config_path} must contain a top-level mapping.')
    return cls.from_dict(_apply_overrides(loaded, overrides))

  @classmethod
  def from_env(
      cls, environ: Mapping[str, str] | None = None
  ) -> 'TrainerConfig':
    """Parse the legacy environment interface during the YAML transition."""
    env = os.environ if environ is None else environ
    removed = sorted(name for name in REMOVED_ENV_VARS if name in env)
    if removed:
      raise ValueError(
          'Removed legacy GRPO environment variables are set: '
          f'{removed}. The trainer now supports only tunix-v1; remove them.'
      )
    optional_float = lambda name, default='': (
        None
        if env.get(name, default) in ('', 'none', 'None')
        else float(env.get(name, default))
    )
    ckpt_dir = env.get(
        'QWEN3VL_CKPT_DIR', '/tmp/qwen3vl_grpo_chartqa_ckpts'
    )
    max_image_size = int(env.get('QWEN3VL_MAX_IMAGE_SIZE', '512'))
    raw: dict[str, object] = {
        'model': {
            'path': env.get('QWEN3VL_MODEL_DIR', 'Qwen/Qwen3-VL-4B-Instruct'),
            'size': env.get('QWEN3VL_MODEL_SIZE', '4b'),
            'decoder_attention': env.get('QWEN3VL_DECODER_ATTENTION_BACKEND', 'xla'),
        },
        'data': {
            'id': env.get('QWEN3VL_DATASET', 'HuggingFaceM4/ChartQA'),
            'split': env.get('QWEN3VL_DATASET_SPLIT', 'train'),
            'task': env.get('QWEN3VL_DATASET_TASK', 'chartqa'),
            'train_epochs': int(env.get('QWEN3VL_TRAIN_EPOCHS', '1')),
            'shuffle_seed': _optional_int(env, 'QWEN3VL_DATA_SHUFFLE_SEED'),
            'replicate_prompts': _bool(env, 'QWEN3VL_REPLICATE_PROMPTS'),
            'system_prompt': env.get('QWEN3VL_SYSTEM_PROMPT', DEFAULT_SYSTEM_PROMPT),
            'exclude_indices_file': (
                env.get('QWEN3VL_DATA_EXCLUDE_INDICES_FILE') or None
            ),
        },
        'rollout': {
            'engine': env.get('QWEN3VL_ROLLOUT_ENGINE', 'vanilla'),
            'prompts_per_process': int(env.get('QWEN3VL_NUM_PROMPTS', '2')),
            'generations_per_prompt': int(env.get('QWEN3VL_NUM_GENERATIONS', '4')),
            'max_new_tokens': int(env.get('QWEN3VL_MAX_NEW_TOKENS', '128')),
            'cache_size': int(env.get('QWEN3VL_ROLLOUT_CACHE_SIZE', '1536')),
            'prompt_length': int(env.get('QWEN3VL_ROLLOUT_PROMPT_LEN', '768')),
            'batch_size': _optional_int(env, 'QWEN3VL_ROLLOUT_BATCH_SIZE'),
            'fsdp': _bool(env, 'QWEN3VL_ROLLOUT_FSDP'),
            'temperature': float(env.get('QWEN3VL_TEMPERATURE', '1.0')),
            'top_p': optional_float('QWEN3VL_TOP_P', '0.95'),
            'top_k': _optional_int(env, 'QWEN3VL_TOP_K'),
            'dynamic_sampling_rounds': int(
                env.get('QWEN3VL_DYNAMIC_SAMPLING_ROUNDS', '1')
            ),
        },
        'training': {
            'iterations': int(env.get('QWEN3VL_NUM_ITERATIONS', '1')),
            'max_sequence_length': int(env.get('QWEN3VL_MAX_SEQ_LEN', '1536')),
            'sequence_buckets': env.get('QWEN3VL_TRAIN_SEQ_LEN_BUCKETS'),
            'learning_rate': float(env.get('QWEN3VL_LR', '1e-6')),
            'weight_decay': float(env.get('QWEN3VL_WEIGHT_DECAY', '1e-4')),
            'grad_clip': float(env.get('QWEN3VL_GRAD_CLIP', '0')),
            'lr_warmup_steps': int(env.get('QWEN3VL_LR_WARMUP_STEPS', '0')),
            'lr_schedule_updates_per_step': int(
                env.get('QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP', '1')
            ),
            'clip_epsilon_low': float(env.get('QWEN3VL_CLIP_EPS_LOW', '0.2')),
            'clip_epsilon_high': float(env.get(
                'QWEN3VL_CLIP_EPS_HIGH',
                env.get('QWEN3VL_CLIP_EPS_LOW', '0.2'),
            )),
            'clip_ratio_c': optional_float('QWEN3VL_CLIP_RATIO_C'),
            'advantage_epsilon': float(env.get('QWEN3VL_ADVANTAGE_EPSILON', '1e-4')),
            'kl_coefficient': float(env.get('QWEN3VL_KL_COEFF', '0.04')),
            'loss_aggregation': env.get(
                'QWEN3VL_LOSS_AGG_MODE', 'sequence-mean-token-mean'
            ),
            'master_weights_dtype': env.get(
                'QWEN3VL_MASTER_WEIGHTS_DTYPE', 'bfloat16'
            ),
            'geo3k_single_boxed': _bool(env, 'QWEN3VL_GEO3K_SINGLE_BOXED'),
            'reward_alpha': float(env.get('QWEN3VL_REWARD_ALPHA', '0.2')),
            'dapo_overlong_buffer_length': int(
                env.get('QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH', '0')
            ),
            'dapo_overlong_buffer_penalty': float(
                env.get('QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY', '1.0')
            ),
            'dapo_overlong_max_response_length': int(env.get(
                'QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH',
                env.get('QWEN3VL_MAX_NEW_TOKENS', '128'),
            )),
            'prompt_micro_batch_size': _optional_int(
                env, 'QWEN3VL_TRAIN_MICRO_BATCH_SIZE'
            ),
            'completion_micro_batch_size': int(env.get(
                'QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE', '1'
            )),
            'max_steps': int(env.get('QWEN3VL_MAX_STEPS', '4')),
        },
        'vision': {
            'max_image_size': max_image_size,
            'max_image_pixels': int(env.get(
                'QWEN3VL_MAX_IMAGE_PIXELS', str(max_image_size**2)
            )),
            'forced_length': _optional_int(env, 'QWEN3VL_FORCED_VISION_LENGTH'),
            'forced_windows': _optional_int(env, 'QWEN3VL_FORCED_VISION_WINDOWS'),
            'forced_hw': _optional_int(env, 'QWEN3VL_FORCED_VISION_HW'),
        },
        'checkpoint': {
            'directory': ckpt_dir,
            'every_n_steps': int(env.get('QWEN3VL_CKPT_EVERY_N_STEPS', '25')),
            'disabled': _bool(env, 'QWEN3VL_DISABLE_CHECKPOINTS'),
            'max_to_keep': int(env.get('QWEN3VL_CKPT_MAX_TO_KEEP', '3')),
            'resume_from': env.get('QWEN3VL_RESUME_FROM') or None,
            'resume_step': _optional_int(env, 'QWEN3VL_RESUME_FROM_STEP'),
        },
        'logging': {
            'sample_dump_directory': (
                env.get('QWEN3VL_SAMPLE_DUMP_DIR')
                or os.path.join(os.path.dirname(ckpt_dir), 'samples')
            ),
            'wandb_enabled': _bool(env, 'QWEN3VL_WANDB'),
            'wandb_entropy_every_n_rollouts': int(env.get(
                'QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS', '10'
            )),
            'wandb_resume': env.get('WANDB_RESUME') or None,
            'wandb_project': env.get('WANDB_PROJECT') or 'qwen3vl-grpo-verify',
            'wandb_entity': env.get('WANDB_ENTITY') or None,
            'wandb_mode': env.get('WANDB_MODE') or 'online',
            'wandb_run_name': env.get('RUN_NAME', 'qwen3vl-grpo'),
            'wandb_run_id': env.get('WANDB_RUN_ID') or None,
        },
        'runtime': {
            'run_id': env.get('QWEN3VL_RUN_ID', 'default'),
            'mesh_shape': tuple(
                int(value)
                for value in env.get('QWEN3VL_MESH_SHAPE', '1,1').split(',')
            ),
            'overfit': _bool(env, 'QWEN3VL_OVERFIT'),
        },
        'evaluation': {
            'every_n_updates': int(
                env.get('QWEN3VL_EVAL_EVERY_N_UPDATES') or '0'
            ),
            'dataset_id': env.get('QWEN3VL_EVAL_DATASET') or None,
            'split': env.get('QWEN3VL_EVAL_SPLIT') or 'test',
            'max_examples': _optional_int(env, 'QWEN3VL_EVAL_MAX_EXAMPLES'),
            'max_new_tokens': _optional_int(env, 'QWEN3VL_EVAL_MAX_NEW_TOKENS'),
            'prompt_length': _optional_int(env, 'QWEN3VL_EVAL_PROMPT_LEN'),
            'output_dir': env.get('QWEN3VL_EVAL_OUTPUT_DIR') or None,
        },
        'performance': _performance_from_env(env),
    }
    return cls.from_dict(raw)

  def to_dict(self) -> dict[str, object]:
    return dataclasses.asdict(self)

  def to_legacy_env(self) -> dict[str, str]:
    """Translate a resolved YAML config for the existing cloud launcher."""
    result: dict[str, str] = {}
    for attribute, env_name in _LEGACY_ENV_NAMES.items():
      value = getattr(self, attribute)
      if value is None:
        result[env_name] = ''
      elif isinstance(value, bool):
        result[env_name] = '1' if value else '0'
      elif isinstance(value, tuple):
        result[env_name] = ','.join(str(item) for item in value)
      else:
        result[env_name] = str(value)
    # Unset performance switches are not exported: the modules then use their
    # own defaults (an empty value is not a valid setting for several of them).
    for field, env_name in _PERFORMANCE_ENV_NAMES.items():
      value = getattr(self.performance, field)
      if value is None:
        continue
      result[env_name] = (
          ('1' if value else '0') if isinstance(value, bool) else str(value)
      )
    return result

  def write_yaml(self, path: str | os.PathLike[str]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(self.to_dict(), sort_keys=False), encoding='utf-8'
    )
    return output_path

  def validate(self) -> None:
    if self.rollout_engine != 'vanilla':
      raise ValueError('rollout engine must be vanilla')
    if self.decoder_attention_backend not in ('xla', 'splash-position-gqa-v1'):
      raise ValueError(
          'model.decoder_attention must be xla or splash-position-gqa-v1'
      )
    if self.dataset_task not in {'chartqa', 'geo3k', 'visualprobe'}:
      raise ValueError(f'unsupported dataset task: {self.dataset_task}')
    if self.train_epochs < 1:
      raise ValueError('data.train_epochs must be positive')
    if self.max_image_size < 1 or self.max_image_pixels < 1:
      raise ValueError('image size and pixel cap must be positive')
    if self.data_shuffle_seed is not None and not (
        0 <= self.data_shuffle_seed < 2**32
    ):
      raise ValueError('data.shuffle_seed must be an unsigned 32-bit integer')
    if self.num_generations < 2 or min(self.num_prompts, self.max_steps) < 1:
      raise ValueError('invalid prompt, generation, or step count')
    if self.dynamic_sampling_rounds < 1:
      raise ValueError('rollout.dynamic_sampling_rounds must be at least 1')
    needed = self.rollout_prompt_len + self.max_new_tokens
    if self.max_seq_len < needed or self.rollout_cache_size < needed:
      raise ValueError('sequence or rollout cache is too short')
    buckets = self.train_seq_len_buckets
    if not buckets or tuple(sorted(set(buckets))) != buckets:
      raise ValueError('train sequence buckets must be sorted and unique')
    if buckets[-1] != self.max_seq_len:
      raise ValueError('final train sequence bucket must equal max_seq_len')
    if self.master_weights_dtype not in ('bfloat16', 'float32'):
      raise ValueError('training.master_weights_dtype must be bfloat16 or float32')
    if self.loss_agg_mode not in SUPPORTED_LOSS_AGG_MODES:
      raise ValueError(f'unsupported loss aggregation: {self.loss_agg_mode}')
    if not 0 <= self.reward_alpha <= 1:
      raise ValueError('reward_alpha must be between 0 and 1')
    if min(
        self.dapo_overlong_buffer_length,
        self.dapo_overlong_buffer_penalty,
    ) < 0:
      raise ValueError('DAPO values must be non-negative')
    if (
        self.dapo_overlong_buffer_length
        > self.dapo_overlong_max_response_length
        or self.dapo_overlong_max_response_length > self.max_new_tokens
    ):
      raise ValueError('DAPO lengths must not exceed their parent limit')
    caps = (
        self.forced_vision_length,
        self.forced_vision_windows,
        self.forced_vision_hw,
    )
    if any(value is not None for value in caps) and not all(
        value is not None for value in caps
    ):
      raise ValueError('set all forced vision caps or none')
    if bool(self.resume_from) != (self.resume_from_step is not None):
      raise ValueError('resume path and step must be set together')
    if len(self.mesh_shape) != 2 or min(self.mesh_shape) < 1:
      raise ValueError('mesh_shape must contain positive fsdp,tp sizes')
    if self.data_exclude_indices_file and self.dataset_task != 'geo3k':
      raise ValueError('data.exclude_indices_file is supported only for geo3k')
    evaluation = self.evaluation
    if evaluation.every_n_updates < 0:
      raise ValueError('evaluation.every_n_updates must be non-negative')
    if evaluation.every_n_updates:
      if self.dataset_task not in ('geo3k', 'visualprobe'):
        raise ValueError(
            'held-out evaluation is implemented for geo3k and visualprobe'
        )
      for field in ('max_examples', 'max_new_tokens', 'prompt_length'):
        value = getattr(evaluation, field)
        if value is not None and value < 1:
          raise ValueError(f'evaluation.{field} must be positive')
      eval_prompt = evaluation.prompt_length or self.rollout_prompt_len
      eval_new = evaluation.max_new_tokens or self.max_new_tokens
      if eval_prompt + eval_new > self.rollout_cache_size:
        raise ValueError(
            'evaluation prompt_length + max_new_tokens exceeds '
            'rollout.cache_size'
        )
    for field, choices in _PERFORMANCE_CHOICES.items():
      value = getattr(self.performance, field)
      if value is not None and value not in choices:
        raise ValueError(
            f'performance.{field} must be one of {choices}; got {value!r}'
        )
    for field in (
        'vision_window_max', 'actor_vision_min_patches', 'decode_group',
        'decode_cb_slots', 'decode_cb_admit', 'decode_cb_segment',
        'decode_cb_min_slots',
    ):
      value = getattr(self.performance, field)
      if value is not None and value < 0:
        raise ValueError(f'performance.{field} must be non-negative')
    for field, lengths in (('vision_splash_blocks', (3,)),
                           ('actor_vision_splash_blocks', (3, 6, 8))):
      blocks = getattr(self.performance, field)
      if not blocks:
        continue
      try:
        values = tuple(int(value) for value in blocks.split(','))
      except ValueError:
        values = ()
      if (len(values) not in lengths or any(v <= 0 or v % 128 for v in values)
          or values[1] % values[2]
          or (len(values) >= 6 and values[4] % values[5])):
        raise ValueError(
            f'performance.{field} must be {"/".join(map(str, lengths))} '
            'comma-separated positive multiples of 128 (block_q,block_kv,'
            'block_kv_compute[,block_q_dkv,block_kv_dkv,block_kv_dkv_compute'
            '[,block_q_dq,block_kv_dq]]), each kv block a multiple of its '
            f'compute block; got {blocks!r}')
    window = self.performance.vision_window_max
    if window:
      if window % 128:
        raise ValueError('performance.vision_window_max must be a multiple of 128')
      if self.dataset_task != 'chartqa' and window < self.max_image_patches:
        raise ValueError(
            f'performance.vision_window_max={window} is smaller than the '
            f'{self.max_image_patches} patches one image can have under '
            'vision.max_image_pixels'
        )


def load_config(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> TrainerConfig:
  """Load a YAML configuration, falling back to the legacy environment."""
  parser = argparse.ArgumentParser(description='Run Qwen3-VL GRPO training.')
  parser.add_argument('--config', type=Path, help='Path to a YAML config file.')
  parser.add_argument(
      '--set',
      action='append',
      default=[],
      metavar='GROUP.KEY=VALUE',
      help='Override one YAML value. May be repeated.',
  )
  args = parser.parse_args(argv)
  if args.config is not None:
    return TrainerConfig.from_yaml(args.config, args.set)
  config = TrainerConfig.from_env(environ)
  if not args.set:
    return config
  return TrainerConfig.from_dict(_apply_overrides(config.to_dict(), args.set))


def _emit_shell_main(argv: Sequence[str] | None = None) -> None:
  parser = argparse.ArgumentParser(
      description='Resolve GRPO YAML into legacy launcher exports.'
  )
  parser.add_argument('--config', required=True, type=Path)
  parser.add_argument('--set', action='append', default=[])
  args = parser.parse_args(argv)
  config = TrainerConfig.from_yaml(args.config, args.set)
  for name, value in config.to_legacy_env().items():
    print(f'export {name}={shlex.quote(value)}')


if __name__ == '__main__':
  _emit_shell_main()
