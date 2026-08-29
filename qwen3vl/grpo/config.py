from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import os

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
  wandb_project: str
  wandb_entity: str | None
  wandb_mode: str
  wandb_run_name: str
  wandb_run_id: str | None
  run_id: str
  ckpt_dir: str
  sample_dump_dir: str | None
  gradient_diagnostics_dir: str | None
  replicate_prompts: bool
  resume_from: str | None
  resume_from_step: int | None
  overfit: bool
  mesh_shape: tuple[int, ...]
  system_prompt: str
  temperature: float
  top_p: float | None
  top_k: int | None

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
        wandb_project=env.get('WANDB_PROJECT') or 'qwen3vl-grpo-verify',
        wandb_entity=env.get('WANDB_ENTITY') or None,
        wandb_mode=env.get('WANDB_MODE') or 'online',
        wandb_run_name=env.get('RUN_NAME', 'qwen3vl-grpo'),
        wandb_run_id=env.get('WANDB_RUN_ID') or None,
        run_id=env.get('QWEN3VL_RUN_ID', 'default'),
        ckpt_dir=ckpt_dir,
        sample_dump_dir=sample_dump_dir,
        gradient_diagnostics_dir=gradient_diagnostics_dir,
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
    )
    config.validate()
    return config

  def validate(self) -> None:
    if self.rollout_engine != "vanilla":
      raise ValueError("rollout engine must be vanilla")
    if self.dataset_task not in {"chartqa", "chartqapro", "vero_chart_ocr"}:
      raise ValueError(f"unsupported dataset task: {self.dataset_task}")
    if self.num_generations < 2 or min(self.num_prompts, self.max_steps) < 1:
      raise ValueError("invalid prompt, generation, or step count")
    needed = self.rollout_prompt_len + self.max_new_tokens
    if self.max_seq_len < needed or self.rollout_cache_size < needed:
      raise ValueError("sequence or rollout cache is too short")
    buckets = self.train_seq_len_buckets
    if not buckets or tuple(sorted(set(buckets))) != buckets:
      raise ValueError("train sequence buckets must be sorted and unique")
    if buckets[-1] != self.max_seq_len:
      raise ValueError("final train sequence bucket must equal max_seq_len")
    if set(self.completion_grad_memory_probe) - set(buckets):
      raise ValueError("memory-probe buckets must be training buckets")
    if self.loss_agg_mode not in SUPPORTED_LOSS_AGG_MODES:
      raise ValueError(f"unsupported loss aggregation: {self.loss_agg_mode}")
    if not 0 <= self.reward_alpha <= 1:
      raise ValueError("reward_alpha must be between 0 and 1")
    if min(
        self.dapo_overlong_buffer_length,
        self.dapo_overlong_buffer_penalty,
    ) < 0:
      raise ValueError("DAPO values must be non-negative")
    if (
        self.dapo_overlong_buffer_length
        > self.dapo_overlong_max_response_length
        or self.dapo_overlong_max_response_length > self.max_new_tokens
    ):
      raise ValueError("DAPO lengths must not exceed their parent limit")
    caps = (
        self.forced_vision_length,
        self.forced_vision_windows,
        self.forced_vision_hw,
    )
    if any(value is not None for value in caps) and not all(
        value is not None for value in caps
    ):
      raise ValueError("set all forced vision caps or none")
    if bool(self.resume_from) != (self.resume_from_step is not None):
      raise ValueError("resume path and step must be set together")
    if len(self.mesh_shape) != 2 or min(self.mesh_shape) < 1:
      raise ValueError("mesh_shape must contain positive fsdp,tp sizes")
