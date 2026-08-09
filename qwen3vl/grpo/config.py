"""Side-effect-free configuration for the Tunix-v1 GRPO trainer."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import os
import re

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


def _optional_int_tuple(
    env: Mapping[str, str], name: str
) -> tuple[int, ...]:
  text = env.get(name)
  if text is None or not text.strip():
    return ()
  try:
    return tuple(int(value.strip()) for value in text.split(','))
  except ValueError as error:
    raise ValueError(
        f'{name} must be a comma-separated list of integers; '
        f'received {text!r}.'
    ) from error


def _sequence_length_buckets(
    env: Mapping[str, str],
    *,
    rollout_prompt_len: int,
    max_seq_len: int,
) -> tuple[int, ...]:
  """Parse fixed or automatic actor-training sequence-length buckets."""
  text = env.get('QWEN3VL_TRAIN_SEQ_LEN_BUCKETS')
  if text is None or not text.strip():
    # Preserve the legacy, single-shape behavior unless bucketing is requested.
    return (max_seq_len,)
  if text.strip().lower() == 'auto':
    candidates = (1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288)
    return tuple(dict.fromkeys(
        value
        for value in (*candidates, max_seq_len)
        if rollout_prompt_len <= value <= max_seq_len
    ))
  try:
    return tuple(int(value.strip()) for value in text.split(','))
  except ValueError as error:
    raise ValueError(
        'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS must be "auto" or a comma-separated '
        f'list of integers; received {text!r}.'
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
class TrainerConfig:
  """Complete immutable trainer configuration parsed from the environment."""

  model_id: str
  model_size: str
  rollout_engine: str
  dataset_id: str
  dataset_split: str
  dataset_task: str
  train_epochs: int
  chartqapro_partition: str
  chartqapro_train_fraction: float
  chartqapro_split_seed: int
  num_prompts: int
  num_generations: int
  num_iterations: int
  max_new_tokens: int
  max_seq_len: int
  train_seq_len_buckets: tuple[int, ...]
  completion_grad_memory_probe: tuple[int, ...]
  rollout_cache_size: int
  rollout_prompt_len: int
  max_image_size: int
  max_image_pixels: int
  vero_prompt_audit_sha256: str | None
  vero_prompt_audit_max_tokens: int | None
  vero_prompt_audit_selected_rows: int | None
  learning_rate: float
  weight_decay: float
  grad_clip: float
  lr_warmup_steps: int
  lr_schedule_updates_per_step: int
  clip_eps_low: float
  clip_eps_high: float
  clip_ratio_c: float | None
  advantage_epsilon: float
  kl_coeff: float
  loss_agg_mode: str
  reward_alpha: float
  dapo_overlong_buffer_length: int
  dapo_overlong_buffer_penalty: float
  dapo_overlong_max_response_length: int
  train_micro_batch_size: int | None
  completion_micro_batch_size: int
  data_shuffle_seed: int | None
  rollout_batch_size: int | None
  forced_vision_length: int | None
  forced_vision_windows: int | None
  forced_vision_hw: int | None
  rollout_fsdp: bool
  max_steps: int
  ckpt_every_n_steps: int
  disable_checkpoints: bool
  ckpt_max_to_keep: int
  wandb_enabled: bool
  wandb_entropy_every_n_rollouts: int
  wandb_resume: str | None
  wandb_rewind: bool
  wandb_project: str
  wandb_project_explicit: bool
  wandb_entity: str | None
  wandb_entity_explicit: bool
  wandb_mode: str
  wandb_mode_explicit: bool
  wandb_run_name: str
  wandb_run_id: str | None
  run_id: str
  ckpt_dir: str
  sample_dump_dir: str | None
  gradient_diagnostics_dir: str | None
  logprob_parity_dir: str | None
  replicate_prompts: bool
  resume_from: str | None
  resume_from_step: int | None
  overfit: bool
  mesh_shape: tuple[int, ...]
  system_prompt: str
  temperature: float
  top_p: float | None
  top_k: int | None
  vllm_hbm: float
  vllm_dp: int
  vllm_global_mesh: bool
  vllm_max_batched_tokens: int

  @property
  def semantics(self) -> str:
    return SEMANTICS_VERSION

  @property
  def dapo_overlong_enabled(self) -> bool:
    return self.dapo_overlong_buffer_length > 0

  @property
  def sample_dump_enabled(self) -> bool:
    return self.sample_dump_dir not in (None, '', '0', 'false', 'False')

  @property
  def gradient_diagnostics_enabled(self) -> bool:
    return self.gradient_diagnostics_dir not in (
        None, '', '0', 'false', 'False'
    )

  @property
  def logprob_parity_enabled(self) -> bool:
    return self.logprob_parity_dir not in (None, '', '0', 'false', 'False')

  @classmethod
  def from_env(
      cls, environ: Mapping[str, str] | None = None
  ) -> 'TrainerConfig':
    env = os.environ if environ is None else environ
    removed = sorted(name for name in REMOVED_ENV_VARS if name in env)
    if removed:
      raise ValueError(
          'Removed legacy GRPO environment variables are set: '
          f'{removed}. The trainer now supports only tunix-v1; remove them.'
      )

    clip_low = float(env.get('QWEN3VL_CLIP_EPS_LOW', '0.2'))
    clip_high = float(env.get('QWEN3VL_CLIP_EPS_HIGH', str(clip_low)))
    clip_ratio_c_text = env.get('QWEN3VL_CLIP_RATIO_C', '')
    clip_ratio_c = (
        None
        if clip_ratio_c_text in ('', 'none', 'None')
        else float(clip_ratio_c_text)
    )
    top_p_text = env.get('QWEN3VL_TOP_P', '0.95')
    top_p = None if top_p_text in ('', 'none', 'None') else float(top_p_text)
    top_k_text = env.get('QWEN3VL_TOP_K', '-1')
    top_k = None if top_k_text in ('', 'none', 'None') else int(top_k_text)
    if top_k is not None and top_k <= 0:
      top_k = None
    ckpt_dir = env.get(
        'QWEN3VL_CKPT_DIR', '/tmp/qwen3vl_grpo_chartqa_ckpts'
    )
    sample_dump_dir = env.get('QWEN3VL_SAMPLE_DUMP_DIR')
    if sample_dump_dir is None:
      sample_dump_dir = os.path.join(os.path.dirname(ckpt_dir), 'samples')
    gradient_diagnostics_dir = env.get('QWEN3VL_GRADIENT_DIAGNOSTICS_DIR')
    loss_agg_mode = env.get(
        'QWEN3VL_LOSS_AGG_MODE', 'sequence-mean-token-mean'
    )
    max_new_tokens = int(env.get('QWEN3VL_MAX_NEW_TOKENS', '128'))
    max_seq_len = int(env.get('QWEN3VL_MAX_SEQ_LEN', '1536'))
    rollout_prompt_len = int(
        env.get('QWEN3VL_ROLLOUT_PROMPT_LEN', '768')
    )
    max_image_size = int(env.get('QWEN3VL_MAX_IMAGE_SIZE', '512'))
    config = cls(
        model_id=env.get(
            'QWEN3VL_MODEL_DIR', 'Qwen/Qwen3-VL-4B-Instruct'
        ),
        model_size=env.get('QWEN3VL_MODEL_SIZE', '4b').lower(),
        rollout_engine=env.get('QWEN3VL_ROLLOUT_ENGINE', 'vanilla').lower(),
        dataset_id=env.get('QWEN3VL_DATASET', 'HuggingFaceM4/ChartQA'),
        dataset_split=env.get('QWEN3VL_DATASET_SPLIT', 'train'),
        dataset_task=env.get('QWEN3VL_DATASET_TASK', 'chartqa').lower(),
        train_epochs=int(env.get('QWEN3VL_TRAIN_EPOCHS', '1')),
        chartqapro_partition=env.get(
            'QWEN3VL_CHARTQAPRO_PARTITION', 'all'
        ).lower(),
        chartqapro_train_fraction=float(
            env.get('QWEN3VL_CHARTQAPRO_TRAIN_FRACTION', '0.8')
        ),
        chartqapro_split_seed=int(
            env.get('QWEN3VL_CHARTQAPRO_SPLIT_SEED', '42')
        ),
        num_prompts=int(env.get('QWEN3VL_NUM_PROMPTS', '2')),
        num_generations=int(env.get('QWEN3VL_NUM_GENERATIONS', '4')),
        num_iterations=int(env.get('QWEN3VL_NUM_ITERATIONS', '1')),
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        train_seq_len_buckets=_sequence_length_buckets(
            env,
            rollout_prompt_len=rollout_prompt_len,
            max_seq_len=max_seq_len,
        ),
        completion_grad_memory_probe=_optional_int_tuple(
            env, 'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE'
        ),
        rollout_cache_size=int(
            env.get('QWEN3VL_ROLLOUT_CACHE_SIZE', '1536')
        ),
        rollout_prompt_len=rollout_prompt_len,
        max_image_size=max_image_size,
        max_image_pixels=int(env.get(
            'QWEN3VL_MAX_IMAGE_PIXELS', str(max_image_size**2)
        )),
        vero_prompt_audit_sha256=(
            env.get('QWEN3VL_VERO_PROMPT_AUDIT_SHA256') or None
        ),
        vero_prompt_audit_max_tokens=_optional_int(
            env, 'QWEN3VL_VERO_PROMPT_AUDIT_MAX_TOKENS'
        ),
        vero_prompt_audit_selected_rows=_optional_int(
            env, 'QWEN3VL_VERO_PROMPT_AUDIT_SELECTED_ROWS'
        ),
        learning_rate=float(env.get('QWEN3VL_LR', '1e-6')),
        weight_decay=float(env.get('QWEN3VL_WEIGHT_DECAY', '1e-4')),
        grad_clip=float(env.get('QWEN3VL_GRAD_CLIP', '0')),
        lr_warmup_steps=int(env.get('QWEN3VL_LR_WARMUP_STEPS', '0')),
        lr_schedule_updates_per_step=int(
            env.get('QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP', '1')
        ),
        clip_eps_low=clip_low,
        clip_eps_high=clip_high,
        clip_ratio_c=clip_ratio_c,
        advantage_epsilon=float(
            env.get('QWEN3VL_ADVANTAGE_EPSILON', '1e-4')
        ),
        kl_coeff=float(env.get('QWEN3VL_KL_COEFF', '0.04')),
        loss_agg_mode=loss_agg_mode,
        reward_alpha=float(env.get('QWEN3VL_REWARD_ALPHA', '0.2')),
        dapo_overlong_buffer_length=int(
            env.get('QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH', '0')
        ),
        dapo_overlong_buffer_penalty=float(
            env.get('QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY', '1.0')
        ),
        dapo_overlong_max_response_length=int(env.get(
            'QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH',
            str(max_new_tokens),
        )),
        train_micro_batch_size=_optional_int(
            env, 'QWEN3VL_TRAIN_MICRO_BATCH_SIZE'
        ),
        completion_micro_batch_size=int(env.get(
            'QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE', '1'
        )),
        data_shuffle_seed=_optional_int(env, 'QWEN3VL_DATA_SHUFFLE_SEED'),
        rollout_batch_size=_optional_int(env, 'QWEN3VL_ROLLOUT_BATCH_SIZE'),
        forced_vision_length=_optional_int(
            env, 'QWEN3VL_FORCED_VISION_LENGTH'
        ),
        forced_vision_windows=_optional_int(
            env, 'QWEN3VL_FORCED_VISION_WINDOWS'
        ),
        forced_vision_hw=_optional_int(env, 'QWEN3VL_FORCED_VISION_HW'),
        rollout_fsdp=_bool(env, 'QWEN3VL_ROLLOUT_FSDP'),
        max_steps=int(env.get('QWEN3VL_MAX_STEPS', '4')),
        ckpt_every_n_steps=int(
            env.get('QWEN3VL_CKPT_EVERY_N_STEPS', '25')
        ),
        disable_checkpoints=_bool(env, 'QWEN3VL_DISABLE_CHECKPOINTS'),
        ckpt_max_to_keep=int(env.get('QWEN3VL_CKPT_MAX_TO_KEEP', '3')),
        wandb_enabled=_bool(env, 'QWEN3VL_WANDB'),
        wandb_entropy_every_n_rollouts=int(
            env.get('QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS', '10')
        ),
        wandb_resume=env.get('WANDB_RESUME') or None,
        wandb_rewind=_bool(env, 'QWEN3VL_WANDB_REWIND'),
        wandb_project=env.get('WANDB_PROJECT') or 'qwen3vl-grpo-verify',
        wandb_project_explicit=bool(env.get('WANDB_PROJECT')),
        wandb_entity=env.get('WANDB_ENTITY') or None,
        wandb_entity_explicit=bool(env.get('WANDB_ENTITY')),
        wandb_mode=env.get('WANDB_MODE') or 'online',
        wandb_mode_explicit=bool(env.get('WANDB_MODE')),
        wandb_run_name=env.get('RUN_NAME', 'qwen3vl-grpo'),
        wandb_run_id=env.get('WANDB_RUN_ID') or None,
        run_id=env.get('QWEN3VL_RUN_ID', 'default'),
        ckpt_dir=ckpt_dir,
        sample_dump_dir=sample_dump_dir,
        gradient_diagnostics_dir=gradient_diagnostics_dir,
        logprob_parity_dir=env.get('QWEN3VL_LOGPROB_PARITY_DIR'),
        replicate_prompts=_bool(env, 'QWEN3VL_REPLICATE_PROMPTS'),
        resume_from=env.get('QWEN3VL_RESUME_FROM') or None,
        resume_from_step=_optional_int(env, 'QWEN3VL_RESUME_FROM_STEP'),
        overfit=_bool(env, 'QWEN3VL_OVERFIT'),
        mesh_shape=tuple(
            int(value)
            for value in env.get('QWEN3VL_MESH_SHAPE', '1,1').split(',')
        ),
        system_prompt=env.get('QWEN3VL_SYSTEM_PROMPT', DEFAULT_SYSTEM_PROMPT),
        temperature=float(env.get('QWEN3VL_TEMPERATURE', '1.0')),
        top_p=top_p,
        top_k=top_k,
        vllm_hbm=float(env.get('QWEN3VL_VLLM_HBM', '0.3')),
        vllm_dp=int(env.get('QWEN3VL_VLLM_DP', '1')),
        vllm_global_mesh=_bool(env, 'QWEN3VL_VLLM_GLOBAL_MESH'),
        vllm_max_batched_tokens=int(
            env.get('QWEN3VL_VLLM_MAX_BATCHED_TOKENS', '16384')
        ),
    )
    config.validate()
    return config

  def validate(self) -> None:
    if self.rollout_engine not in ('vanilla', 'vllm'):
      raise ValueError(
          'QWEN3VL_ROLLOUT_ENGINE must be vanilla or vllm; received '
          f'{self.rollout_engine!r}.'
      )
    if self.dataset_task not in ('chartqa', 'chartqapro', 'vero_chart_ocr'):
      raise ValueError(
          'QWEN3VL_DATASET_TASK must be chartqa, chartqapro, or '
          'vero_chart_ocr; received '
          f'{self.dataset_task!r}.'
      )
    if self.train_epochs < 1:
      raise ValueError('QWEN3VL_TRAIN_EPOCHS must be at least 1.')
    if self.chartqapro_partition not in ('all', 'train', 'heldout'):
      raise ValueError(
          'QWEN3VL_CHARTQAPRO_PARTITION must be all, train, or heldout; '
          f'received {self.chartqapro_partition!r}.'
      )
    if not 0 < self.chartqapro_train_fraction < 1:
      raise ValueError(
          'QWEN3VL_CHARTQAPRO_TRAIN_FRACTION must be strictly between 0 and 1.'
      )
    if self.chartqapro_split_seed < 0:
      raise ValueError(
          'QWEN3VL_CHARTQAPRO_SPLIT_SEED must be non-negative.'
      )
    if (
        self.dataset_task != 'chartqapro'
        and self.chartqapro_partition != 'all'
    ):
      raise ValueError(
          'QWEN3VL_CHARTQAPRO_PARTITION applies only when '
          'QWEN3VL_DATASET_TASK=chartqapro.'
      )
    if self.num_prompts < 1 or self.num_generations <= 1:
      raise ValueError('NUM_PROMPTS must be positive and NUM_GENERATIONS > 1.')
    if self.num_iterations < 1 or self.max_steps < 1:
      raise ValueError('NUM_ITERATIONS and MAX_STEPS must be at least 1.')
    if min(
        self.max_new_tokens,
        self.max_seq_len,
        self.rollout_cache_size,
        self.rollout_prompt_len,
        self.max_image_size,
        self.max_image_pixels,
        self.completion_micro_batch_size,
        self.ckpt_every_n_steps,
        self.ckpt_max_to_keep,
    ) < 1:
      raise ValueError(
          'Lengths, batch sizes, and checkpoint values must be positive.'
      )
    if self.max_seq_len < self.rollout_prompt_len + self.max_new_tokens:
      raise ValueError(
          'QWEN3VL_MAX_SEQ_LEN must fit ROLLOUT_PROMPT_LEN + '
          'MAX_NEW_TOKENS for exact rollout trajectories.'
      )
    if self.rollout_cache_size < self.rollout_prompt_len + self.max_new_tokens:
      raise ValueError(
          'QWEN3VL_ROLLOUT_CACHE_SIZE must fit ROLLOUT_PROMPT_LEN + '
          'MAX_NEW_TOKENS.'
      )
    if (
        not self.train_seq_len_buckets
        or tuple(sorted(set(self.train_seq_len_buckets)))
        != self.train_seq_len_buckets
    ):
      raise ValueError(
          'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS must contain strictly increasing, '
          'unique lengths.'
      )
    if self.train_seq_len_buckets[-1] != self.max_seq_len:
      raise ValueError(
          'The final QWEN3VL_TRAIN_SEQ_LEN_BUCKETS value must equal '
          f'QWEN3VL_MAX_SEQ_LEN={self.max_seq_len}.'
      )
    if any(
        value < self.rollout_prompt_len
        for value in self.train_seq_len_buckets
    ) or any(value % 128 for value in self.train_seq_len_buckets[:-1]):
      raise ValueError(
          'Every QWEN3VL_TRAIN_SEQ_LEN_BUCKETS value must be at least '
          'QWEN3VL_ROLLOUT_PROMPT_LEN, and every intermediate bucket must be '
          'a multiple of 128.'
      )
    if self.completion_grad_memory_probe:
      if (
          tuple(sorted(set(self.completion_grad_memory_probe)))
          != self.completion_grad_memory_probe
      ):
        raise ValueError(
            'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE must contain strictly '
            'increasing, unique lengths.'
        )
      missing_probe_buckets = tuple(
          value
          for value in self.completion_grad_memory_probe
          if value not in self.train_seq_len_buckets
      )
      if missing_probe_buckets:
        raise ValueError(
            'Every QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE length must be in '
            'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS; missing '
            f'{missing_probe_buckets}.'
        )
      non_completion_probe_buckets = tuple(
          value
          for value in self.completion_grad_memory_probe
          if value <= self.rollout_prompt_len
      )
      if non_completion_probe_buckets:
        raise ValueError(
            'Every QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE length must exceed '
            f'QWEN3VL_ROLLOUT_PROMPT_LEN={self.rollout_prompt_len}; invalid '
            f'{non_completion_probe_buckets}.'
        )
      if self.rollout_engine != 'vanilla' or self.kl_coeff != 0:
        raise ValueError(
            'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE requires vanilla rollout '
            'and QWEN3VL_KL_COEFF=0.'
        )
    if self.clip_eps_low < 0 or self.clip_eps_high < 0:
      raise ValueError('GRPO clip epsilon values must be non-negative.')
    if self.clip_ratio_c is not None and self.clip_ratio_c <= 1:
      raise ValueError('QWEN3VL_CLIP_RATIO_C must exceed 1 when set.')
    if self.advantage_epsilon <= 0:
      raise ValueError('QWEN3VL_ADVANTAGE_EPSILON must be positive.')
    audit_values = (
        self.vero_prompt_audit_sha256,
        self.vero_prompt_audit_max_tokens,
        self.vero_prompt_audit_selected_rows,
    )
    if any(value is not None for value in audit_values):
      if not all(value is not None for value in audit_values):
        raise ValueError(
            'All QWEN3VL_VERO_PROMPT_AUDIT_* values must be set together.'
        )
      if not re.fullmatch(r'[0-9a-f]{64}', self.vero_prompt_audit_sha256):
        raise ValueError(
            'QWEN3VL_VERO_PROMPT_AUDIT_SHA256 must be 64 lowercase hex.'
        )
      if (
          self.vero_prompt_audit_max_tokens < 1
          or self.vero_prompt_audit_selected_rows < 1
      ):
        raise ValueError('VERO prompt-audit counts must be positive.')
    if self.kl_coeff < 0:
      raise ValueError('QWEN3VL_KL_COEFF must be non-negative.')
    if (
        self.learning_rate < 0
        or (self.learning_rate == 0 and not self.logprob_parity_enabled)
        or self.weight_decay < 0
        or self.grad_clip < 0
        or self.lr_warmup_steps < 0
        or self.lr_schedule_updates_per_step < 1
    ):
      raise ValueError(
          'Learning rate must be positive for training (zero is allowed only '
          'for log-probability parity diagnostics); weight decay, grad clip, '
          'and warmup must be non-negative; schedule updates per step must be '
          'at least 1.'
      )
    if not 0 <= self.reward_alpha <= 1:
      raise ValueError('QWEN3VL_REWARD_ALPHA must be between 0 and 1.')
    if self.dapo_overlong_buffer_length < 0:
      raise ValueError(
          'QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH must be non-negative; '
          'use 0 to disable the penalty.'
      )
    if (
        self.dapo_overlong_max_response_length < 1
        or self.dapo_overlong_max_response_length > self.max_new_tokens
    ):
      raise ValueError(
          'QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH must be positive and '
          'must not exceed QWEN3VL_MAX_NEW_TOKENS.'
      )
    if (
        self.dapo_overlong_buffer_length
        > self.dapo_overlong_max_response_length
    ):
      raise ValueError(
          'QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH must not exceed '
          'QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH='
          f'{self.dapo_overlong_max_response_length}.'
      )
    if self.dapo_overlong_buffer_penalty < 0:
      raise ValueError(
          'QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY must be non-negative.'
      )
    if self.loss_agg_mode not in SUPPORTED_LOSS_AGG_MODES:
      raise ValueError(
          f'Unsupported loss aggregation mode: {self.loss_agg_mode!r}.'
      )
    if self.wandb_entropy_every_n_rollouts < 0:
      raise ValueError(
          'QWEN3VL_WANDB_ENTROPY_EVERY_N_ROLLOUTS must be non-negative.'
      )
    if self.wandb_resume not in (None, 'allow', 'never', 'must'):
      raise ValueError(
          'WANDB_RESUME must be unset, "allow", "never", or "must".'
      )
    if not self.wandb_project:
      raise ValueError('WANDB_PROJECT must be non-empty.')
    if self.wandb_mode not in ('online', 'offline', 'disabled', 'shared'):
      raise ValueError(
          'WANDB_MODE must be online, offline, disabled, or shared.'
      )
    if self.wandb_rewind and not self.resume_from:
      raise ValueError(
          'QWEN3VL_WANDB_REWIND=1 requires QWEN3VL_RESUME_FROM.'
      )
    if (
        self.data_shuffle_seed is not None
        and not 0 <= self.data_shuffle_seed < 2**32
    ):
      raise ValueError(
          'QWEN3VL_DATA_SHUFFLE_SEED must be an unsigned 32-bit integer.'
      )
    vision_caps = (
        self.forced_vision_length,
        self.forced_vision_windows,
        self.forced_vision_hw,
    )
    if any(value is not None for value in vision_caps):
      if not all(value is not None for value in vision_caps):
        raise ValueError(
            'QWEN3VL_FORCED_VISION_LENGTH, '
            'QWEN3VL_FORCED_VISION_WINDOWS, and '
            'QWEN3VL_FORCED_VISION_HW must be set together.'
        )
      if any(value < 1 for value in vision_caps if value is not None):
        raise ValueError('Forced vision padding caps must be positive.')
      if self.rollout_engine != 'vanilla':
        raise ValueError(
            'Forced vision padding caps apply only to the vanilla rollout.'
        )
    if self.temperature <= 0:
      raise ValueError('QWEN3VL_TEMPERATURE must be positive.')
    if self.top_p is not None and not 0 < self.top_p <= 1:
      raise ValueError('QWEN3VL_TOP_P must be in (0, 1].')
    if not 0 < self.vllm_hbm < 1 or self.vllm_dp < 1:
      raise ValueError('vLLM HBM must be in (0, 1) and DP must be positive.')
    if self.vllm_max_batched_tokens < 1:
      raise ValueError('QWEN3VL_VLLM_MAX_BATCHED_TOKENS must be positive.')
    if self.resume_from and self.resume_from_step is None:
      raise ValueError(
          'QWEN3VL_RESUME_FROM_STEP is required with QWEN3VL_RESUME_FROM.'
      )
    if self.resume_from_step is not None and not self.resume_from:
      raise ValueError(
          'QWEN3VL_RESUME_FROM is required with QWEN3VL_RESUME_FROM_STEP.'
      )
    if self.resume_from_step is not None and self.resume_from_step < 1:
      raise ValueError('QWEN3VL_RESUME_FROM_STEP must be positive.')
    if len(self.mesh_shape) != 2 or any(size < 1 for size in self.mesh_shape):
      raise ValueError('QWEN3VL_MESH_SHAPE must contain positive fsdp,tp sizes.')
