"""Tunix-v1 GRPO runner for Qwen3-VL on ChartQA.

Standalone training loop modeled on ``train_example.py`` (SFT). Bypasses
``rl_cluster`` / ``PeftTrainer`` because their model-call signatures
assume the text-only Qwen3 interface; here we call Qwen3VL with its
native ``(input_tokens, positions_3d, pixel_values, vision_grid, cache,
padding_mask)`` signature.

Flow per rollout step:
  1. Sample ``NUM_PROMPTS`` prompts (image + question + label).
  2. Tile to G generations per prompt.
  3. Roll out completions through the selected vanilla or vLLM engine.
  4. Score completions and optionally add token-count DAPO overlong shaping.
  5. Compute group-relative advantages.
  6. Reconstruct multimodal prompt metadata and append the exact raw rollout
     tokens with a generated-token-only loss mask.
  7. Apply the clipped core-GRPO objective with optional reference KL.

Usage::

    python -m qwen3vl.grpo
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import time
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils
import numpy as np
from PIL import Image
from qwen3vl import model as model_lib
from qwen3vl import decoder_attention
from qwen3vl import vision as vision_lib
from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib
from qwen3vl.grpo import logprob_parity
from qwen3vl.grpo import runtime as runtime_lib
from qwen3vl.grpo import text_logprob_diagnostic
from qwen3vl.grpo import tracking
from qwen3vl.grpo import training
from qwen3vl.train_example import resolve_model_dir
from tunix.sft.utils import show_hbm_usage

logging.basicConfig(level=logging.INFO)
logging.getLogger().setLevel(logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameters (env-overridable)
# ---------------------------------------------------------------------------

CONFIG = config_lib.TrainerConfig.from_env()
MODEL_ID = CONFIG.model_id
MODEL_SIZE = CONFIG.model_size
GRPO_SEMANTICS = CONFIG.semantics
ROLLOUT_ENGINE = CONFIG.rollout_engine
NUM_PROMPTS = CONFIG.num_prompts
NUM_GENERATIONS = CONFIG.num_generations
NUM_ITERATIONS = CONFIG.num_iterations
MAX_NEW_TOKENS = CONFIG.max_new_tokens
MAX_SEQ_LEN = CONFIG.max_seq_len
TRAIN_SEQ_LEN_BUCKETS = CONFIG.train_seq_len_buckets
COMPLETION_GRAD_MEMORY_PROBE = CONFIG.completion_grad_memory_probe
MEMORY_PROBE_EXAMPLE_ID = os.environ.get(
    'QWEN3VL_MEMORY_PROBE_EXAMPLE_ID', ''
).strip()
ROLLOUT_PROMPT_LEN = CONFIG.rollout_prompt_len
GRAD_CLIP = CONFIG.grad_clip
CLIP_EPS_LOW = CONFIG.clip_eps_low
CLIP_EPS_HIGH = CONFIG.clip_eps_high
CLIP_RATIO_C = CONFIG.clip_ratio_c
ADVANTAGE_EPSILON = CONFIG.advantage_epsilon
KL_COEFF = CONFIG.kl_coeff
LOSS_AGG_MODE = CONFIG.loss_agg_mode
REWARD_ALPHA = CONFIG.reward_alpha
DAPO_OVERLONG_BUFFER_LENGTH = CONFIG.dapo_overlong_buffer_length
DAPO_OVERLONG_BUFFER_PENALTY = CONFIG.dapo_overlong_buffer_penalty
DAPO_OVERLONG_MAX_RESPONSE_LENGTH = (
    CONFIG.dapo_overlong_max_response_length
)
TRAIN_MICRO_BATCH_SIZE = CONFIG.train_micro_batch_size
COMPLETION_MICRO_BATCH_SIZE = CONFIG.completion_micro_batch_size
DATA_SHUFFLE_SEED = CONFIG.data_shuffle_seed
ROLLOUT_BATCH_SIZE = CONFIG.rollout_batch_size
MAX_STEPS = CONFIG.max_steps
CKPT_EVERY_N_STEPS = CONFIG.ckpt_every_n_steps
DISABLE_CHECKPOINTS = CONFIG.disable_checkpoints
WANDB_ENABLED = CONFIG.wandb_enabled
WANDB_ENTROPY_EVERY_N_ROLLOUTS = CONFIG.wandb_entropy_every_n_rollouts
CKPT_DIR = CONFIG.ckpt_dir
RESUME_FROM = CONFIG.resume_from
RESUME_FROM_STEP = CONFIG.resume_from_step
OVERFIT = CONFIG.overfit
MESH_SHAPE = CONFIG.mesh_shape
SYSTEM_PROMPT = CONFIG.system_prompt
GRADIENT_DIAGNOSTICS_DIR = CONFIG.gradient_diagnostics_dir
GRADIENT_DIAGNOSTICS_ENABLED = CONFIG.gradient_diagnostics_enabled


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def _global_actor_model_inputs(
    mesh: jax.sharding.Mesh,
    encoded: Any,
    vision_padding_target: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
  """Build the global FSDP text inputs for one process-local micro-batch."""
  pixel_values = encoded.pixel_values
  vision_grid = encoded.vision_grid
  if vision_padding_target is not None:
    pixel_values, vision_grid = runtime_lib.vision_lib.pad_vision_inputs(
        pixel_values,
        vision_grid,
        target_patches=vision_padding_target[0],
        target_windows=vision_padding_target[1],
        target_hw=vision_padding_target[2],
    )
  pixel_values, vision_grid = runtime_lib.make_process_global_vision_inputs(
      mesh,
      pixel_values,
      vision_grid,
      spatial_merge_size=2,
      dtype=jnp.bfloat16,
  )
  return {
      'input_tokens': runtime_lib.make_process_global_array(
          mesh, encoded.input_tokens, batch_axis=0, dtype=np.int32
      ),
      'positions': runtime_lib.make_process_global_array(
          mesh, encoded.positions, batch_axis=1, dtype=np.int32
      ),
      'pixel_values': pixel_values,
      'vision_grid': vision_grid,
      'padding_mask': runtime_lib.make_process_global_array(
          mesh, encoded.input_mask, batch_axis=0, dtype=np.bool_
      ),
  }


def _global_actor_loss_inputs(
    mesh: jax.sharding.Mesh,
    encoded: Any,
    advantages: Any,
) -> dict[str, jax.Array]:
  """Build globally owned per-row tensors consumed by the GRPO objective."""
  return {
      'completion_mask': runtime_lib.make_process_global_array(
          mesh, encoded.completion_mask, batch_axis=0, dtype=np.bool_
      ),
      'advantages': runtime_lib.make_process_global_array(
          mesh, advantages, batch_axis=0, dtype=np.float32
      ),
  }


def _run_completion_grad_memory_probe(
    *,
    model: Any,
    optimizer: nnx.Optimizer,
    rollout: Any,
    rollout_config: Any,
    processor: Any,
    mesh: jax.sharding.Mesh,
    example: dict[str, Any],
    model_config: model_lib.ModelConfig,
) -> None:
  """Faithfully reproduce the production long-sequence backward HBM boundary.

  This diagnostic keeps the actor, AdamW state, vanilla rollout copy, rollout
  executables, old-logprob executables, and smaller gradient executables
  resident before trying the requested long buckets. It never clears JAX
  caches. One warm optimizer call loads the production apply executable; the
  process exits after the diagnostic and saves no model or optimizer state.
  """
  if ROLLOUT_ENGINE != 'vanilla':
    raise ValueError(
        'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE currently requires the '
        'vanilla rollout engine and its resident rollout-model copy.'
    )
  if KL_COEFF != 0:
    raise ValueError(
        'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE requires QWEN3VL_KL_COEFF=0.'
    )
  if model.config.remat_config != model_lib.RematConfig.BLOCK:
    raise RuntimeError(
        'Completion-gradient memory probe requires actor BLOCK remat.'
    )
  if rollout.model_config.remat_config != model_lib.RematConfig.NONE:
    raise RuntimeError(
        'Completion-gradient memory probe requires rollout remat NONE.'
    )

  question = str(example['question'])
  image = example['image']
  if os.environ.get('QWEN3VL_MEMORY_PROBE_MAX_IMAGE', '0') == '1':
    image_side = min(
        CONFIG.max_image_size, math.isqrt(CONFIG.max_image_pixels)
    )
    image = Image.new('RGB', (image_side, image_side), color=(127, 127, 127))
    logger.info(
        '[grad-memory-probe] using synthetic max-area image size=%dx%d '
        'pixels=%d cap=%d',
        image_side,
        image_side,
        image_side * image_side,
        CONFIG.max_image_pixels,
    )
  prompt_text = data_lib.apply_chat_template(
      processor, question, SYSTEM_PROMPT
  )
  rollout_config.seed = 1
  logger.info(
      '[grad-memory-probe] loading production vanilla rollout executables '
      'proc=%d/%d',
      jax.process_index(),
      jax.process_count(),
  )
  rollout_out = runtime_lib.generate_in_chunks(
      rollout,
      [prompt_text],
      [image],
      rollout_config,
      num_splits=1,
      step=0,
      host_config=CONFIG,
  )
  runtime_lib.block_until_ready({
      'tokens': rollout_out.tokens,
      'prompt_tokens': rollout_out.left_padded_prompt_tokens,
  })
  runtime_lib.post_rollout_barrier(CONFIG, 0)
  prompt_tokens = np.asarray(rollout_out.left_padded_prompt_tokens)
  if prompt_tokens.shape != (1, ROLLOUT_PROMPT_LEN):
    raise RuntimeError(
        'Completion-gradient memory probe expected one rollout prompt with '
        f'shape (1, {ROLLOUT_PROMPT_LEN}); got {prompt_tokens.shape}.'
    )

  stop_ids = set(runtime_lib.qwen_stop_token_ids(processor))
  candidates = processor.tokenizer.encode('0', add_special_tokens=False)
  completion_token_id = next(
      (int(token_id) for token_id in candidates if token_id not in stop_ids),
      None,
  )
  if completion_token_id is None:
    raise RuntimeError(
        'Could not find a non-stop tokenizer ID for the memory probe.'
    )

  probe_buckets = COMPLETION_GRAD_MEMORY_PROBE
  probe_vision_target = (
      CONFIG.forced_vision_length,
      CONFIG.forced_vision_windows,
      CONFIG.forced_vision_hw,
  )
  if any(value is None for value in probe_vision_target):
    raise ValueError(
        'Completion-gradient memory probe requires all forced vision caps.'
    )
  first_probe = probe_buckets[0]
  warm_buckets = tuple(
      bucket for bucket in TRAIN_SEQ_LEN_BUCKETS if bucket < first_probe
  )
  logger.info(
      '[grad-memory-probe] warm_buckets=%s probe_buckets=%s '
      'actor_remat=%s rollout_remat=%s',
      warm_buckets,
      probe_buckets,
      model.config.remat_config.name,
      rollout.model_config.remat_config.name,
  )
  runtime_lib.block_until_ready(nnx.state(optimizer))
  show_hbm_usage()

  def build_trajectory(bucket: int):
    completion_length = bucket - ROLLOUT_PROMPT_LEN
    if completion_length < 1:
      raise ValueError(
          f'Memory-probe bucket {bucket} must exceed prompt length '
          f'{ROLLOUT_PROMPT_LEN}.'
      )
    completion = np.full(
        (completion_length,), completion_token_id, dtype=np.int32
    )
    return data_lib.build_exact_trajectory(
        processor,
        [prompt_text],
        [image],
        prompt_tokens,
        [completion],
        vcfg=model_config.vision_config,
        max_seq_len=bucket,
    )

  # Trajectory/image preprocessing is variable-duration host work. Build and
  # drain every shape before any process enters make_process_global_array()
  # below; otherwise a fast host can dispatch the first global actor
  # collective while a peer is still preprocessing a longer bucket. Reuse
  # the same host-backed trajectories for the warm and step-two passes.
  all_trajectory_buckets = (*warm_buckets, *probe_buckets)
  prebuilt_trajectories = {
      bucket: build_trajectory(bucket) for bucket in all_trajectory_buckets
  }
  runtime_lib.block_until_ready(tuple(prebuilt_trajectories.values()))
  logger.info(
      '[grad-memory-probe] host trajectories ready buckets=%s proc=%d/%d',
      all_trajectory_buckets,
      jax.process_index(),
      jax.process_count(),
  )
  runtime_lib.host_barrier(
      CONFIG, 'grad_memory_probe_trajectories_ready_before_actor_collectives'
  )

  def prepare_old_logps(buckets: tuple[int, ...]):
    prepared = []
    with mesh:
      for bucket in buckets:
        encoded = prebuilt_trajectories[bucket]
        model_inputs = _global_actor_model_inputs(
            mesh, encoded, probe_vision_target
        )
        old_logps = training.logps_step(model, **model_inputs)
        runtime_lib.block_until_ready(old_logps)
        expected_input_shape = (jax.process_count(), bucket)
        expected_logps_shape = (jax.process_count(), bucket - 1)
        if model_inputs['input_tokens'].shape != expected_input_shape:
          raise RuntimeError(
              'Completion-gradient memory probe built the wrong global '
              f'input shape at bucket={bucket}: '
              f'{model_inputs["input_tokens"].shape} versus '
              f'{expected_input_shape}.'
          )
        if old_logps.shape != expected_logps_shape:
          raise RuntimeError(
              'Completion-gradient memory probe built the wrong global '
              f'old-logprob shape at bucket={bucket}: '
              f'{old_logps.shape} versus {expected_logps_shape}.'
          )
        prepared.append((bucket, encoded, old_logps))
        logger.info(
            '[grad-memory-probe] old_logps ready bucket=%d shape=%s '
            'proc=%d/%d',
            bucket,
            old_logps.shape,
            jax.process_index(),
            jax.process_count(),
        )
    return prepared

  def run_gradients(prepared, accumulated_grads):
    with mesh:
      for bucket, encoded, old_logps in prepared:
        common_kwargs = {
            **_global_actor_model_inputs(
                mesh, encoded, probe_vision_target
            ),
            **_global_actor_loss_inputs(
                mesh, encoded, np.ones((1,), dtype=np.float32)
            ),
        }
        started = time.perf_counter()
        loss, _, accumulated_grads = (
            training.completion_grad_accumulate_step(
                model,
                accumulated_grads,
                loss_scale=1.0,
                **common_kwargs,
                old_per_token_logps=old_logps,
                ref_per_token_logps=None,
                clip_eps_low=CLIP_EPS_LOW,
                clip_eps_high=CLIP_EPS_HIGH,
                clip_ratio_c=CLIP_RATIO_C,
                kl_coeff=KL_COEFF,
                loss_agg_mode=LOSS_AGG_MODE,
                log_metrics=True,
            )
        )
        grad_norm = training.gradient_norm(accumulated_grads)
        runtime_lib.block_until_ready({
            'loss': loss,
            'accumulated_grads': accumulated_grads,
            'grad_norm': grad_norm,
        })
        loss_host = float(loss)
        grad_norm_host = float(grad_norm)
        if not np.isfinite(loss_host) or not np.isfinite(grad_norm_host):
          raise RuntimeError(
              'Non-finite completion-gradient memory probe result at '
              f'bucket={bucket}: loss={loss_host}, '
              f'grad_norm={grad_norm_host}.'
          )
        logger.info(
            '[grad-memory-probe] PASS bucket=%d loss=%.6g grad_norm=%.6g '
            'elapsed_sec=%.2f proc=%d/%d',
            bucket,
            loss_host,
            grad_norm_host,
            time.perf_counter() - started,
            jax.process_index(),
            jax.process_count(),
        )
    return accumulated_grads

  accumulated_grads = None
  if warm_buckets:
    warm_prepared = prepare_old_logps(warm_buckets)
    accumulated_grads = run_gradients(warm_prepared, accumulated_grads)
    with mesh:
      apply_grad_norm = training.apply_completion_grads(
          model, optimizer, accumulated_grads
      )
    runtime_lib.block_until_ready(apply_grad_norm)
    logger.info(
        '[grad-memory-probe] optimizer apply executable warmed '
        'grad_norm=%.6g proc=%d/%d',
        float(apply_grad_norm),
        jax.process_index(),
        jax.process_count(),
    )
    del warm_prepared
    del accumulated_grads
    accumulated_grads = None

    # Match the production outer-step boundary: after AdamW, the updated
    # global actor is copied into the host-local vanilla rollout mesh before
    # the next rollout and its training work. This also warms the real
    # actor-to-rollout reshard/copy path without retaining a second rollout.
    actor_params = nnx.state(model, nnx.Param)
    runtime_lib.block_until_ready(actor_params)
    rollout.sync_from_actor(actor_params)
    runtime_lib.block_until_ready(rollout.parameter_state())
    logger.info(
        '[grad-memory-probe] actor-to-rollout synchronization warmed '
        'proc=%d/%d',
        jax.process_index(),
        jax.process_count(),
    )
    released_rollout_bytes = rollout.release_parameter_buffers()
    logger.info(
        '[grad-memory-probe] rollout parameter buffers released bytes=%d '
        'proc=%d/%d',
        released_rollout_bytes,
        jax.process_index(),
        jax.process_count(),
    )

  runtime_lib.host_barrier(CONFIG, 'grad_memory_probe_before_targets')
  # Recreate the step-2 live state: behavior log-probabilities for every
  # observed shape remain referenced while small-bucket gradients accumulate
  # ahead of the first 6,144-token target.
  step_two_buckets = all_trajectory_buckets
  step_two_prepared = prepare_old_logps(step_two_buckets)
  accumulated_grads = run_gradients(
      step_two_prepared, accumulated_grads
  )
  runtime_lib.block_until_ready(accumulated_grads)
  runtime_lib.host_barrier(CONFIG, 'grad_memory_probe_complete')
  logger.info(
      'GRPO completion-grad memory probe complete buckets=%s proc=%d/%d',
      probe_buckets,
      jax.process_index(),
      jax.process_count(),
  )


def main():
  # Multi-host vanilla may use a persistent cache only when every process has
  # a verified process-specific directory. Sharing process 0's executable with
  # a non-zero-base host-local TPU subset can crash (JAX issue #38004).
  # initialize_jax validates the directory/process mapping fail closed.
  runtime_lib.initialize_jax(rollout_engine=ROLLOUT_ENGINE)
  if ROLLOUT_ENGINE == 'vanilla':
    runtime_lib.validate_multihost_preflight_identity(
        os.environ.get('QWEN3VL_SOURCE_MANIFEST_HASH'),
        process_count=jax.process_count(),
    )
    runtime_lib.validate_vanilla_actor_topology(
        MESH_SHAPE,
        process_count=jax.process_count(),
        local_device_count=jax.local_device_count(),
        device_count=jax.device_count(),
    )
  is_primary = jax.process_index() == 0
  if is_primary:
    os.makedirs(CKPT_DIR, exist_ok=True)

  # --- Tunix prompt-count batching and optimizer-update accounting.
  local_batch_size = NUM_PROMPTS * NUM_GENERATIONS
  batching = config_lib.resolve_batching(
      local_num_prompts=NUM_PROMPTS,
      num_generations=NUM_GENERATIONS,
      process_count=jax.process_count(),
      train_micro_batch_global=TRAIN_MICRO_BATCH_SIZE,
      completion_micro_batch_size=COMPLETION_MICRO_BATCH_SIZE,
      num_iterations=NUM_ITERATIONS,
  )
  train_micro_batch_global = batching.train_micro_batch_global
  train_micro_batch_local = batching.train_micro_batch_local
  completion_micro_batch_size = batching.completion_micro_batch_size
  num_splits = batching.logical_splits
  optimizer_updates_per_outer_step = batching.optimizer_updates_per_rollout
  if (
      GRADIENT_DIAGNOSTICS_ENABLED
      and NUM_GENERATIONS % completion_micro_batch_size
  ):
    raise ValueError(
        'Prompt gradient diagnostics require QWEN3VL_NUM_GENERATIONS '
        'to be divisible by '
        'QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE; received '
        f'{NUM_GENERATIONS} and {completion_micro_batch_size}.'
    )
  logger.info(
      '[minibatch] semantics=tunix-v1 global_prompts=%d '
      'train_micro_batch_global=%d train_micro_batch_local=%d '
      'logical_splits=%d generations_per_prompt=%d iterations=%d',
      batching.global_prompt_batch, train_micro_batch_global,
      train_micro_batch_local, num_splits, NUM_GENERATIONS, NUM_ITERATIONS,
  )
  logger.info(
      '[minibatch] actor_train_completion_micro_batch_size_local=%d',
      completion_micro_batch_size,
  )
  logger.info(
      '[minibatch] actor_train_sequence_length_buckets=%s',
      TRAIN_SEQ_LEN_BUCKETS,
  )
  tracking.validate_checkpoint_cadence(
      checkpoints_disabled=DISABLE_CHECKPOINTS,
      every_n_steps=CKPT_EVERY_N_STEPS,
      optimizer_updates_per_rollout=optimizer_updates_per_outer_step,
  )
  start_step = RESUME_FROM_STEP or 0
  logger.info(
      '[optim] optimizer_updates_per_outer_step=%d resume_step=%d',
      optimizer_updates_per_outer_step, start_step,
  )

  rollout_num_splits = runtime_lib.rollout_splits(
      local_batch_size, ROLLOUT_BATCH_SIZE
  )
  logger.info(
      '[rollout] rollout_splits=%d (local_batch=%d, rollout_batch_local=%d)',
      rollout_num_splits, local_batch_size,
      local_batch_size // rollout_num_splits,
  )

  # --- Mesh + model ---
  config = getattr(model_lib.ModelConfig, f'qwen3vl_{MODEL_SIZE}')()
  config.stable_parity_math = os.environ.get(
      'QWEN3VL_STABLE_PARITY_MATH', '0'
  ).strip().lower() not in ('0', 'false', 'no', 'off')
  config.decoder_attention_backend = os.environ.get(
      'QWEN3VL_DECODER_ATTENTION_BACKEND',
      decoder_attention.DECODER_ATTENTION_BACKEND_XLA,
  ).strip().lower()
  if config.decoder_attention_backend not in (
      decoder_attention.DECODER_ATTENTION_BACKEND_XLA,
      decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH,
  ):
    raise ValueError(
        'QWEN3VL_DECODER_ATTENTION_BACKEND must be one of '
        f'{decoder_attention.DECODER_ATTENTION_BACKEND_XLA!r} or '
        f'{decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH!r}; got '
        f'{config.decoder_attention_backend!r}.'
    )
  if (
      config.decoder_attention_backend
      == decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
      and config.stable_parity_math
  ):
    raise ValueError(
        'Decoder Splash attention cannot be combined with '
        'QWEN3VL_STABLE_PARITY_MATH=1.'
    )
  logger.info('[model] size=%s (from QWEN3VL_MODEL_SIZE)', MODEL_SIZE)
  logger.info(
      '[model] stable_parity_math=%s', config.stable_parity_math
  )
  logger.info(
      '[model] decoder_attention_backend=%s semantics=%s',
      config.decoder_attention_backend,
      decoder_attention.DECODER_ATTENTION_SEMANTICS,
  )
  # Training and vanilla rollout use separate model/config instances. Keep
  # block rematerialization enabled for the actor backward pass; the rollout
  # factory gives its sampler copy a remat-disabled config because nnx.remat
  # cannot be nested inside the sampler's jax.lax.while_loop. Splash's
  # shard-map also cannot be nested inside remat on JAX 0.9.2, so Attention
  # uses Splash's memory-bounded custom VJP without the outer block wrapper;
  # every actor MLP remains rematerialized. The old smoke-era behavior
  # disabled remat for both copies and made a 6,144-token 8B
  # completion-gradient executable request 73.37 GiB per v5p chip.
  config.remat_config = model_lib.RematConfig.BLOCK
  logger.info('[model] actor_remat=%s', config.remat_config.name)
  if (
      config.decoder_attention_backend
      == decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
  ):
    logger.info(
        '[model] decoder_attention_remat_policy=%s',
        decoder_attention.DECODER_ATTENTION_REMAT_POLICY,
    )

  # Keep every process in the same initialization phase. In particular,
  # create_model_from_safe_tensors() internally enters multihost assertions;
  # if one process is still resolving/downloading files while another enters
  # those assertions, the latter can wait indefinitely.
  runtime_lib.host_barrier(CONFIG, 'model_load_00_before_resolve')
  model_dir = resolve_model_dir(MODEL_ID)
  logger.info(
      '[preload] proc=%d/%d model_id=%r model_dir=%r model_size=%s '
      'mesh_shape=%s device_count=%d local_device_count=%d',
      jax.process_index(),
      jax.process_count(),
      MODEL_ID,
      model_dir,
      MODEL_SIZE,
      MESH_SHAPE,
      jax.device_count(),
      jax.local_device_count(),
  )
  sampling_manifest = data_lib.dataset_sampling_manifest(
      CONFIG, process_count=jax.process_count()
  )
  if CONFIG.dataset_task == 'vero_chart_ocr':
    if (
        CONFIG.lr_schedule_updates_per_step
        != optimizer_updates_per_outer_step
    ):
      raise RuntimeError(
          'VERO advances its LR scheduler once per outer rollout, so '
          'QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP must equal the resolved '
          'optimizer updates per outer step: '
          f'{CONFIG.lr_schedule_updates_per_step} != '
          f'{optimizer_updates_per_outer_step}.'
      )
    if (
        CONFIG.vero_prompt_audit_sha256 is None
        or CONFIG.vero_prompt_audit_max_tokens is None
        or CONFIG.vero_prompt_audit_selected_rows
        != data_lib.VERO_CHART_OCR_FREE_RESPONSE_ROWS
    ):
      raise RuntimeError(
          'VERO training requires a complete exact prompt-expansion audit '
          f'for all {data_lib.VERO_CHART_OCR_FREE_RESPONSE_ROWS} selected rows.'
      )
    if CONFIG.vero_prompt_audit_max_tokens > ROLLOUT_PROMPT_LEN:
      raise RuntimeError(
          'VERO prompt audit exceeds QWEN3VL_ROLLOUT_PROMPT_LEN: '
          f'{CONFIG.vero_prompt_audit_max_tokens} > {ROLLOUT_PROMPT_LEN}.'
      )
  if CONFIG.dataset_task == 'vero_chart_ocr' and not DISABLE_CHECKPOINTS:
    expected_updates = (
        sampling_manifest['prompt_dataset_target_rollouts']
        * optimizer_updates_per_outer_step
    )
    if MAX_STEPS != expected_updates:
      raise ValueError(
          'Exact VERO epoch accounting requires QWEN3VL_MAX_STEPS='
          f'{expected_updates}; received {MAX_STEPS}. '
          f'epochs={CONFIG.train_epochs} '
          'selected_rows='
          f'{sampling_manifest["prompt_dataset_selected_rows"]} '
          'global_prompt_batch='
          f'{sampling_manifest["prompt_dataset_target_global_batch"]}.'
      )
  run_manifest = tracking.build_run_manifest(
      immutable={
          'source_manifest_hash': os.environ.get(
              'QWEN3VL_SOURCE_MANIFEST_HASH', 'unverified'
          ),
          'source_git_commit': os.environ.get(
              'QWEN3VL_SOURCE_GIT_COMMIT', 'unverified'
          ),
          'model_id': MODEL_ID,
          'resolved_model_dir': (
              model_dir if '://' in model_dir else os.path.abspath(model_dir)
          ),
          'model_size': MODEL_SIZE,
          'dataset_id': CONFIG.dataset_id,
          'dataset_split': CONFIG.dataset_split,
          'dataset_task': CONFIG.dataset_task,
          'chartqapro_partition': CONFIG.chartqapro_partition,
          'chartqapro_train_fraction': CONFIG.chartqapro_train_fraction,
          'chartqapro_split_seed': CONFIG.chartqapro_split_seed,
          'system_prompt': SYSTEM_PROMPT,
          'rollout_engine': ROLLOUT_ENGINE,
          'process_count': jax.process_count(),
          'local_device_count': jax.local_device_count(),
          'mesh_shape': list(MESH_SHAPE),
          'num_prompts_per_process': NUM_PROMPTS,
          'num_generations': NUM_GENERATIONS,
          'num_iterations': NUM_ITERATIONS,
          'global_prompt_batch': batching.global_prompt_batch,
          'loss_agg_mode': LOSS_AGG_MODE,
          'beta': KL_COEFF,
          'epsilon': CLIP_EPS_LOW,
          'epsilon_high': CLIP_EPS_HIGH,
          'clip_ratio_c': CLIP_RATIO_C,
          'advantage_epsilon': ADVANTAGE_EPSILON,
          'global_prompt_train_micro_batch': train_micro_batch_global,
          'local_prompt_train_micro_batch': train_micro_batch_local,
          'logical_train_splits': num_splits,
          'optimizer_updates_per_rollout': (
              optimizer_updates_per_outer_step
          ),
          'completion_micro_batch_size': completion_micro_batch_size,
          'data_shuffle_seed': DATA_SHUFFLE_SEED,
          'rollout_batch_size': ROLLOUT_BATCH_SIZE,
          'rollout_num_splits': rollout_num_splits,
          'rollout_fsdp': CONFIG.rollout_fsdp,
          'replicate_prompts': CONFIG.replicate_prompts,
          'overfit': OVERFIT,
          **sampling_manifest,
          'max_new_tokens': MAX_NEW_TOKENS,
          'max_seq_len': MAX_SEQ_LEN,
          'rollout_cache_size': CONFIG.rollout_cache_size,
          'rollout_prompt_len': ROLLOUT_PROMPT_LEN,
          'train_seq_len_buckets': list(TRAIN_SEQ_LEN_BUCKETS),
          'max_image_size': CONFIG.max_image_size,
          'max_image_pixels': CONFIG.max_image_pixels,
          'forced_vision_length': CONFIG.forced_vision_length,
          'forced_vision_windows': CONFIG.forced_vision_windows,
          'forced_vision_hw': CONFIG.forced_vision_hw,
          'vision_attention_semantics': (
              vision_lib.VISION_ATTENTION_SEMANTICS
          ),
          'decoder_attention_backend': (
              config.decoder_attention_backend
          ),
          'decoder_attention_semantics': (
              decoder_attention.DECODER_ATTENTION_SEMANTICS
          ),
          'decoder_attention_remat_policy': (
              decoder_attention.DECODER_ATTENTION_REMAT_POLICY
              if config.decoder_attention_backend
              == decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
              else config.remat_config.name
          ),
          'actor_vision_padding_semantics': (
              runtime_lib.ACTOR_VISION_PADDING_SEMANTICS
          ),
          'actor_vision_patch_buckets': list(
              runtime_lib.ACTOR_VISION_PATCH_BUCKETS
          ),
          'temperature': CONFIG.temperature,
          'top_p': CONFIG.top_p,
          'top_k': CONFIG.top_k,
          'stable_parity_math': config.stable_parity_math,
          'actor_remat': config.remat_config.name,
          'learning_rate': CONFIG.learning_rate,
          'weight_decay': CONFIG.weight_decay,
          'grad_clip': CONFIG.grad_clip,
          'lr_warmup_steps': CONFIG.lr_warmup_steps,
          'lr_schedule_updates_per_step': (
              CONFIG.lr_schedule_updates_per_step
          ),
          'lr_warmup_unit': 'scheduler-steps',
          'reward_alpha': REWARD_ALPHA,
          'answer_reward_weight': 1.0 - REWARD_ALPHA,
          'format_reward_weight': REWARD_ALPHA,
          'dapo_overlong_buffer_length': DAPO_OVERLONG_BUFFER_LENGTH,
          'dapo_overlong_buffer_penalty': DAPO_OVERLONG_BUFFER_PENALTY,
          'dapo_overlong_max_response_length': (
              DAPO_OVERLONG_MAX_RESPONSE_LENGTH
          ),
          'dapo_overlong_length_unit': 'generated_tokens',
          'step_interpretation': 'optimizer-updates',
      },
      mutable={
          'max_steps': MAX_STEPS,
          'checkpoint_every_n_steps': CKPT_EVERY_N_STEPS,
          'checkpoint_max_to_keep': CONFIG.ckpt_max_to_keep,
          'checkpoints_disabled': DISABLE_CHECKPOINTS,
          'sample_dump_enabled': CONFIG.sample_dump_enabled,
          'gradient_diagnostics_enabled': (
              CONFIG.gradient_diagnostics_enabled
          ),
      },
  )
  if RESUME_FROM:
    tracking.validate_resume_manifest(
        RESUME_FROM,
        run_manifest,
        allow_legacy=os.environ.get(
            'QWEN3VL_ALLOW_LEGACY_MANIFEST', '0'
        ).strip().lower() in ('1', 'true', 'yes', 'on'),
    )
  manifest_path = os.path.join(CKPT_DIR, tracking.RUN_MANIFEST_FILENAME)
  if is_primary:
    manifest_path = tracking.ensure_run_manifest(CKPT_DIR, run_manifest)
  logger.info('[semantics] mode=%s manifest=%s', GRPO_SEMANTICS, manifest_path)
  runtime_lib.host_barrier(CONFIG, 'run_manifest_ready')
  logger.info(
      '[preload] proc=%d local_devices=%s',
      jax.process_index(),
      [
          (d.id, d.process_index, d.platform, d.device_kind)
          for d in jax.local_devices()
      ],
  )
  runtime_lib.host_barrier(CONFIG, 'model_load_01_after_resolve')

  logger.info(
      'Loading Qwen3-VL from %s on mesh %s (proc %d/%d)',
      model_dir,
      MESH_SHAPE,
      jax.process_index(),
      jax.process_count(),
  )
  mesh = runtime_lib.make_actor_mesh(MESH_SHAPE)

  model, ref_model, processor = runtime_lib.load_model_stack(
      CONFIG,
      model_directory=model_dir,
      model_config=config,
      actor_mesh=mesh,
  )
  rollout, rollout_model, rollout_config = runtime_lib.build_rollout_engine(
      CONFIG,
      model=model,
      model_config=config,
      model_directory=model_dir,
      actor_mesh=mesh,
      processor=processor,
  )

  if CONFIG.logprob_parity_enabled:
    if os.environ.get('QWEN3VL_TEXT_LOGPROB_DIAGNOSTIC', '0') == '1':
      text_logprob_diagnostic.run(
          CONFIG,
          model=model,
          processor=processor,
          rollout=rollout,
          rollout_model=rollout_model,
          model_directory=model_dir,
          model_config=config,
          actor_mesh=mesh,
      )
    else:
      logprob_parity.run(
          CONFIG,
          model=model,
          processor=processor,
          rollout=rollout,
          rollout_config=rollout_config,
          actor_mesh=mesh,
      )
    return

  # The vanilla sampler owns the live rollout Variables. A merged NNX model
  # held across sync_from_actor() would retain the replaced Variables and keep
  # a complete stale rollout copy resident beside the actor. Diagnostics above
  # may need a concrete model, but normal training and the HBM probe must drop
  # that external owner before the first synchronization.
  if ROLLOUT_ENGINE == 'vanilla':
    if rollout_model is None:
      raise RuntimeError('Vanilla rollout engine did not provide its model.')
    rollout_model = None

  # --- Optimizer and full-state resume.
  optimizer, lr_fn = training.create_optimizer(model, mesh, CONFIG)
  total_updates = 0
  restored_rollout_step = 0
  if RESUME_FROM:
    assert RESUME_FROM_STEP is not None
    logger.info(
        'Resuming full train state from %s step %d',
        RESUME_FROM, RESUME_FROM_STEP,
    )
    total_updates, restored_rollout_step = tracking.restore_full_state(
        RESUME_FROM,
        RESUME_FROM_STEP,
        model,
        optimizer,
        optimizer_updates_per_rollout=optimizer_updates_per_outer_step,
    )
    logger.info(
        '[resume] restored total_updates=%d rollout_step=%d',
        total_updates, restored_rollout_step,
    )
    show_hbm_usage()

  # The rollout copy is loaded from pretrained weights, so synchronize it
  # after full-state restoration.
  if RESUME_FROM:
    actor_params = nnx.state(model, nnx.Param)
    runtime_lib.block_until_ready(actor_params)
    rollout.sync_from_actor(actor_params)
    if ROLLOUT_ENGINE != 'vllm':
      runtime_lib.block_until_ready(rollout.parameter_state())

  # --- Dataset ---
  data_iter = iter(data_lib.create_dataset(CONFIG))
  if COMPLETION_GRAD_MEMORY_PROBE:
    if MEMORY_PROBE_EXAMPLE_ID:
      if CONFIG.dataset_task != 'vero_chart_ocr':
        raise ValueError(
            'QWEN3VL_MEMORY_PROBE_EXAMPLE_ID requires '
            'QWEN3VL_DATASET_TASK=vero_chart_ocr.'
        )
      probe_example = data_lib.load_vero_chart_ocr_example_by_id(
          CONFIG.dataset_id, CONFIG.dataset_split, MEMORY_PROBE_EXAMPLE_ID
      )
      logger.info(
          '[memory-probe] selected audited VERO example id=%s',
          MEMORY_PROBE_EXAMPLE_ID,
      )
    else:
      probe_example = next(data_iter)
    _run_completion_grad_memory_probe(
        model=model,
        optimizer=optimizer,
        rollout=rollout,
        rollout_config=rollout_config,
        processor=processor,
        mesh=mesh,
        example=probe_example,
        model_config=config,
    )
    return
  fixed_batch: list[dict[str, Any]] | None = None
  if OVERFIT:
    fixed_batch = [next(data_iter) for _ in range(NUM_PROMPTS)]
    logger.info(
        '[overfit] captured %d fixed prompts; will reuse for every step',
        len(fixed_batch),
    )
  elif restored_rollout_step:
    prompts_to_skip = restored_rollout_step * NUM_PROMPTS
    logger.info(
        '[resume] fast-forwarding local dataset by %d prompts for %d rollouts',
        prompts_to_skip,
        restored_rollout_step,
    )
    for _ in range(prompts_to_skip):
      next(data_iter)

  # --- Checkpoint manager (process-0 writes; others participate in collective save) ---
  # Smoke gates can disable model/optimizer checkpoints entirely while still
  # retaining the small run manifest in CKPT_DIR for semantic evidence.
  ckpt_mgr = tracking.create_checkpoint_manager(CONFIG)
  if ckpt_mgr is None:
    logger.info('[checkpoint] disabled for this run')

  # Resolve identity only after the full checkpoint has restored and its
  # counter has been validated. Process zero owns the W&B client; every host
  # waits on a host-only status gate so an init failure cannot strand peers in
  # rollout or in the next TPU collective.
  wandb = None
  wandb_spec = None
  wandb_init_error = None
  if WANDB_ENABLED and is_primary:
    try:
      wandb_spec = tracking.resolve_wandb_run_spec(
          CONFIG, restored_step=total_updates
      )
      wandb = tracking.initialize_wandb(
          CONFIG,
          is_primary=True,
          run_spec=wandb_spec,
          optimizer_updates_per_rollout=optimizer_updates_per_outer_step,
          dataset_sampling_manifest=sampling_manifest,
      )
    except Exception as error:  # Propagate through the coordination service.
      wandb_init_error = error
  if WANDB_ENABLED:
    runtime_lib.coordinate_primary_initialization(
        CONFIG, f'wandb_init_step_{total_updates}', wandb_init_error
    )
  if wandb is not None:
    logger.info('[wandb] logging to project=%s name=%s id=%s resume=%s',
                wandb_spec.project,
                wandb.run.name,
                wandb.run.id,
                wandb_spec.resume or wandb_spec.resume_from)
  # Continue the optimizer and rollout counters from the full checkpoint.
  if start_step:
    logger.info(
        '[resume] continuing from step %d -> %d; total_updates=%d',
        start_step,
        MAX_STEPS,
        total_updates,
    )

  rollout_step_iterator = itertools.count(restored_rollout_step + 1)
  for step in rollout_step_iterator:
    if total_updates >= MAX_STEPS:
      break
    outer_step_start = time.perf_counter()
    # 1. Sample NUM_PROMPTS prompts on each process (or reuse the fixed
    # batch when running in overfit mode).
    if fixed_batch is not None:
      batch = fixed_batch
    else:
      batch = [next(data_iter) for _ in range(NUM_PROMPTS)]

    # 2. Tile to NUM_GENERATIONS per prompt.
    questions = [b['question'] for b in batch for _ in range(NUM_GENERATIONS)]
    images = [b['image'] for b in batch for _ in range(NUM_GENERATIONS)]
    labels = [b['label'] for b in batch for _ in range(NUM_GENERATIONS)]
    reward_types = [
        b.get('reward_type') for b in batch for _ in range(NUM_GENERATIONS)
    ]
    tolerances = [
        b.get('tolerance') for b in batch for _ in range(NUM_GENERATIONS)
    ]
    prompt_sample_weights = np.asarray(
        [b.get('sample_weight', 1.0) for b in batch], dtype=np.float32
    )
    reward_documents = [
        b.get('reward_document') for b in batch for _ in range(NUM_GENERATIONS)
    ]
    prompt_strs = [
        data_lib.apply_chat_template(processor, question, SYSTEM_PROMPT)
        for question in questions
    ]

    # 3. Rollout. Vary the seed per step so we actually explore — without
    # this the sampler is deterministic and overfit mode (fixed prompts)
    # would loop at the same completions forever.
    rollout_config.seed = step
    logger.info('[step %d] rolling out %d completions', step, len(prompt_strs))
    _t_roll = time.perf_counter()
    stop_rollout_heartbeat = runtime_lib.start_rollout_heartbeat(step)
    try:
      rollout_out = runtime_lib.generate_in_chunks(
          rollout,
          prompt_strs,
          images,
          rollout_config,
          rollout_num_splits,
          step,
          host_config=CONFIG,
      )
    finally:
      stop_rollout_heartbeat()
    logger.info(
      '[step %d] before rollout drain proc=%d/%d',
      step,
      jax.process_index(),
      jax.process_count(),
    )

    runtime_lib.block_until_ready({
      'tokens': rollout_out.tokens,
      'prompt_tokens': rollout_out.left_padded_prompt_tokens,
    })
    local_rollout_sec = time.perf_counter() - _t_roll

    logger.info(
        '[step %d] local rollout complete sec=%.2f proc=%d/%d',
        step,
        local_rollout_sec,
        jax.process_index(),
        jax.process_count(),
    )
    local_barrier_sec = runtime_lib.post_rollout_barrier(CONFIG, step)

    # Generation and actor training are sequential. The behavior logps and
    # generated tokens have been drained to host above, and every host has
    # exited rollout at this barrier. Release the old local rollout weights
    # before the first actor collective; sync_from_actor() rehydrates the
    # sampler with updated weights after all optimizer updates below.
    if ROLLOUT_ENGINE == 'vanilla':
      released_rollout_bytes = rollout.release_parameter_buffers()
      logger.info(
          '[step %d] released rollout parameter buffers bytes=%d proc=%d/%d',
          step,
          released_rollout_bytes,
          jax.process_index(),
          jax.process_count(),
      )

    logger.info(
        '[step %d] all hosts completed rollout; local_rollout_sec=%.2f',
        step,
        local_rollout_sec,
    )
    # 3b. One-time cluster-wide assertion that every host padded the
    # prompt to the same forced length. The Phase 4 silent-death failure
    # mode was per-process prompt-length divergence → different compiled
    # decode graphs → the run hangs ~7 min in with no traceback. This
    # check makes the regression loud at step 1 instead of silent later.
    if step == restored_rollout_step + 1:
      local_len = jnp.asarray(rollout_out.prompt_seq_len, dtype=jnp.int32)
      all_lens = multihost_utils.process_allgather(local_len)
      all_lens_np = np.asarray(all_lens)
      if not np.all(all_lens_np == ROLLOUT_PROMPT_LEN):
        raise RuntimeError(
            f'prompt_seq_len mismatch across hosts: got {all_lens_np.tolist()},'
            f' expected {ROLLOUT_PROMPT_LEN}. Sampler is no longer respecting'
            ' forced_prompt_length — multi-host SPMD will silent-die.'
        )
      logger.info(
          '[step %d] prompt_seq_len OK across %d hosts: %d',
          step,
          int(all_lens_np.size),
          ROLLOUT_PROMPT_LEN,
      )

    # 4. Score. Alpha is a convex mixture of unit-scale binary rewards;
    # DAPO soft-overlong shaping is then added using exact generated-token
    # counts from the rollout trajectory, not decoded string length.
    completion_lengths = np.asarray(
        [len(tokens) for tokens in rollout_out.tokens], dtype=np.int32
    )
    (
        raw_answer_rewards,
        answer_rewards,
        raw_format_rewards,
        format_rewards,
        rewards,
    ) = data_lib.score_completions(
        questions,
        rollout_out.text,
        labels,
        REWARD_ALPHA,
        dataset_task=CONFIG.dataset_task,
        reward_documents=(
            reward_documents if CONFIG.dataset_task == 'chartqapro' else None
        ),
        reward_types=(
            reward_types
            if CONFIG.dataset_task == 'vero_chart_ocr'
            else None
        ),
        tolerances=(
            tolerances
            if CONFIG.dataset_task == 'vero_chart_ocr'
            else None
        ),
    )
    dapo_overlong_rewards = data_lib.dapo_overlong_rewards(
        completion_lengths,
        buffer_length=DAPO_OVERLONG_BUFFER_LENGTH,
        buffer_penalty=DAPO_OVERLONG_BUFFER_PENALTY,
        max_response_length=DAPO_OVERLONG_MAX_RESPONSE_LENGTH,
    )
    rewards = rewards + dapo_overlong_rewards
    if step == 1 and is_primary:
      logger.info(
          '[reward] raw_answer_unique=%s raw_format_unique=%s alpha=%.4g '
          'answer_weight=%.4g format_weight=%.4g '
          'dapo_overlong_enabled=%s buffer_tokens=%d max_tokens=%d '
          'penalty=%.4g',
          np.unique(raw_answer_rewards).tolist(),
          np.unique(raw_format_rewards).tolist(),
          REWARD_ALPHA,
          1.0 - REWARD_ALPHA,
          REWARD_ALPHA,
          CONFIG.dapo_overlong_enabled,
          DAPO_OVERLONG_BUFFER_LENGTH,
          DAPO_OVERLONG_MAX_RESPONSE_LENGTH,
          DAPO_OVERLONG_BUFFER_PENALTY,
      )
    completion_terminated = getattr(rollout_out, 'terminated', None)
    if completion_terminated is None:
      # Generic rollout engines do not yet expose finish reasons. A completion
      # shorter than the generation cap is the best available EOS proxy.
      completion_terminated = completion_lengths < MAX_NEW_TOKENS
    completion_terminated = np.asarray(
        completion_terminated, dtype=np.float32
    )
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
      pad_id = processor.tokenizer.eos_token_id
    rollout_prompt_tokens_np = np.asarray(
        rollout_out.left_padded_prompt_tokens
    )
    local_prompt_token_count = int(np.sum(
        rollout_prompt_tokens_np != pad_id
    ))

    data_lib.dump_step_samples(
        CONFIG,
        step,
        batch,
        prompt_strs,
        rollout_out.text,
        raw_answer_rewards,
        answer_rewards,
        raw_format_rewards,
        format_rewards,
        dapo_overlong_rewards,
        completion_lengths,
        rewards,
    )

    # Diagnostic: show what the model actually produced for the first
    # completion so we can tell empty/truncated/no-format apart.
    if is_primary:
      _first = rollout_out.text[0] if rollout_out.text else ''
      logger.info(
          '[step %d] completion[0] tokens=%d label=%r ans_r=%.2f '
          'fmt_r=%.2f overlong_r=%.2f text=%r',
          step,
          int(completion_lengths[0]),
          labels[0],
          float(answer_rewards[0]),
          float(format_rewards[0]),
          float(dapo_overlong_rewards[0]),
          _first[:300],
      )

    # 5. Group-relative advantages: (r - mean) / (sample std + 1e-4).
    grouped = rewards.reshape(NUM_PROMPTS, NUM_GENERATIONS)
    std = grouped.std(axis=-1, ddof=1, keepdims=True)
    advantages_np = training.compute_advantages(
        rewards, NUM_GENERATIONS, epsilon=ADVANTAGE_EPSILON
    )
    if CONFIG.dataset_task == 'vero_chart_ocr':
      gathered_prompt_weights = np.asarray(
          multihost_utils.process_allgather(
              jnp.asarray(prompt_sample_weights, dtype=jnp.float32)
          ),
          dtype=np.float32,
      ).reshape((-1, NUM_PROMPTS))
      (
          advantages_np,
          global_real_prompts_per_chunk,
          padding_loss_scales,
      ) = data_lib.apply_prompt_sample_weights(
          advantages_np,
          prompt_sample_weights,
          gathered_prompt_weights,
          num_generations=NUM_GENERATIONS,
          local_prompts_per_logical_batch=train_micro_batch_local,
      )
      if np.any(prompt_sample_weights == 0) or is_primary:
        logger.info(
            '[step %d] VERO real_prompts_per_logical_batch=%s '
            'padding_loss_scales=%s local_real_prompts=%d/%d',
            step,
            global_real_prompts_per_chunk,
            tuple(round(value, 8) for value in padding_loss_scales),
            int(prompt_sample_weights.sum()),
            NUM_PROMPTS,
        )

    logger.info(
        '[step %d] rewards mean=%.3f min=%.3f max=%.3f advantages |range|=[%.3f, %.3f]',
        step,
        float(rewards.mean()),
        float(rewards.min()),
        float(rewards.max()),
        float(advantages_np.min()),
        float(advantages_np.max()),
    )

    # 6. Split into logical prompt mini-batches. Each logical batch may be
    # split by completion purely for memory; those micro-batch
    # gradients are weighted and summed before one optimizer update.
    mini_bs = local_batch_size // num_splits
    logical_micro_specs = []
    for i in range(num_splits):
      lo, hi = i * mini_bs, (i + 1) * mini_bs
      specs = []
      for micro_lo in range(lo, hi, completion_micro_batch_size):
        micro_hi = min(micro_lo + completion_micro_batch_size, hi)
        specs.append((micro_lo, micro_hi))
      logical_micro_specs.append(specs)

    flat_micro_specs = [
        spec for specs in logical_micro_specs for spec in specs
    ]
    prompt_sequence_length = int(rollout_prompt_tokens_np.shape[1])
    local_required_lengths = tuple(
        prompt_sequence_length + max(
            len(tokens)
            for tokens in rollout_out.tokens[micro_lo:micro_hi]
        )
        for micro_lo, micro_hi in flat_micro_specs
    )
    (
        global_required_lengths,
        selected_sequence_buckets,
    ) = runtime_lib.resolve_global_sequence_length_buckets(
        local_required_lengths, TRAIN_SEQ_LEN_BUCKETS
    )
    local_sequence_token_counts = tuple(
        int(np.sum(
            rollout_prompt_tokens_np[micro_lo:micro_hi] != pad_id
        )) + sum(
            len(tokens)
            for tokens in rollout_out.tokens[micro_lo:micro_hi]
        )
        for micro_lo, micro_hi in flat_micro_specs
    )
    sequence_micro_batch_sizes = tuple(
        micro_hi - micro_lo for micro_lo, micro_hi in flat_micro_specs
    )
    local_allocated_sequence_tokens = sum(
        batch_size * bucket
        for batch_size, bucket in zip(
            sequence_micro_batch_sizes, selected_sequence_buckets
        )
    )
    local_valid_sequence_tokens = sum(local_sequence_token_counts)
    bucket_counts = {
        bucket: selected_sequence_buckets.count(bucket)
        for bucket in TRAIN_SEQ_LEN_BUCKETS
        if bucket in selected_sequence_buckets
    }
    logger.info(
        '[step %d] train_seq_buckets counts=%s global_required=[%d,%d] '
        'local_valid_tokens=%d allocated_tokens=%d efficiency=%.4f '
        'proc=%d/%d',
        step,
        bucket_counts,
        min(global_required_lengths),
        max(global_required_lengths),
        local_valid_sequence_tokens,
        local_allocated_sequence_tokens,
        local_valid_sequence_tokens / local_allocated_sequence_tokens,
        jax.process_index(),
        jax.process_count(),
    )

    chunks = []
    flat_bucket_index = 0
    for specs in logical_micro_specs:
      micro_chunks = []
      for micro_lo, micro_hi in specs:
        sequence_bucket = selected_sequence_buckets[flat_bucket_index]
        global_required_length = global_required_lengths[flat_bucket_index]
        flat_bucket_index += 1
        encoded = data_lib.build_exact_trajectory(
            processor,
            prompt_strs[micro_lo:micro_hi],
            images[micro_lo:micro_hi],
            rollout_prompt_tokens_np[micro_lo:micro_hi],
            rollout_out.tokens[micro_lo:micro_hi],
            vcfg=config.vision_config,
            max_seq_len=sequence_bucket,
        )
        micro_chunks.append({
            'encoded': encoded,
            'advantages': np.asarray(
                advantages_np[micro_lo:micro_hi], dtype=np.float32
            ),
            'prompt_index': micro_lo // NUM_GENERATIONS,
            'sequence_bucket': sequence_bucket,
            'global_required_sequence_length': global_required_length,
        })
        if ROLLOUT_ENGINE == 'vanilla':
          micro_chunks[-1]['sampled_old_logps'] = (
              data_lib.validate_and_align_behavior_logps(
                  rollout_out.tokens[micro_lo:micro_hi],
                  (
                      None
                      if rollout_out.logprobs is None
                      else rollout_out.logprobs[micro_lo:micro_hi]
                  ),
                  encoded.completion_mask,
              )
          )
        elif ROLLOUT_ENGINE == 'vllm' and NUM_ITERATIONS > 1:
          if rollout_out.logprobs is None:
            raise RuntimeError(
                'tunix-v1 with vLLM and NUM_ITERATIONS>1 requires sampled '
                'behavior log-probabilities, but rollout returned none.'
            )
          micro_chunks[-1]['sampled_old_logps'] = np.asarray(
              data_lib.align_completion_logps(
                  rollout_out.logprobs[micro_lo:micro_hi],
                  encoded.completion_mask,
              ),
              dtype=np.float32,
          )
      chunks.append({'micro_chunks': micro_chunks})

    if CONFIG.dataset_task == 'vero_chart_ocr':
      vision_caps = (
          CONFIG.forced_vision_length,
          CONFIG.forced_vision_windows,
          CONFIG.forced_vision_hw,
      )
      if any(value is None for value in vision_caps):
        raise RuntimeError(
            'VERO actor training requires all QWEN3VL_FORCED_VISION_* '
            'values as hard caps for synchronized vision bucketing.'
        )
      flat_micros = [
          micro for chunk in chunks for micro in chunk['micro_chunks']
      ]
      # Trajectory/image preprocessing is variable-duration host work. Do not
      # let a fast process enter the global shape collective while a peer is
      # still finishing or draining it (the same race class as rollout).
      runtime_lib.block_until_ready([
          micro['encoded'].positions for micro in flat_micros
      ])
      vision_targets = (
          runtime_lib.resolve_process_actor_vision_targets(
              [micro['encoded'] for micro in flat_micros],
              config=CONFIG,
              phase=f'actor_vision_shapes_{step}',
              max_patches=CONFIG.forced_vision_length,
              max_windows=CONFIG.forced_vision_windows,
              max_hw=CONFIG.forced_vision_hw,
              spatial_merge_size=config.vision_config.spatial_merge_size,
          )
      )
      for micro, target in zip(flat_micros, vision_targets):
        # Store only three integers. Padding is host-backed and applied to one
        # micro-batch immediately before each model call; retaining 128 padded
        # 65k-patch images would consume tens of GiB of host/device memory.
        micro['vision_padding_target'] = target
      vision_target_counts = {
          target: vision_targets.count(target)
          for target in sorted(set(vision_targets))
      }
      logger.info(
          '[step %d] actor_vision_buckets counts=%s proc=%d/%d',
          step,
          vision_target_counts,
          jax.process_index(),
          jax.process_count(),
      )
    else:
      # All trajectory builders use JAX M-RoPE helpers and return host arrays.
      # A host barrier after the complete local build prevents a fast process
      # from issuing the loss-scale TPU collective while a peer still has
      # preprocessing work in flight.
      runtime_lib.host_barrier(CONFIG, f'actor_trajectories_{step}')

    # Only now, after every host completed every trajectory, may vanilla use
    # the global completion-count collective.
    for chunk in chunks:
      micro_chunks = chunk['micro_chunks']
      scale_masks = [
          micro['encoded'].completion_mask for micro in micro_chunks
      ]
      scales = (
          runtime_lib.global_completion_microbatch_loss_scales(
              scale_masks, LOSS_AGG_MODE
          )
          if ROLLOUT_ENGINE == 'vanilla'
          else training.completion_microbatch_loss_scales(
              scale_masks, LOSS_AGG_MODE
          )
      )
      for micro, loss_scale in zip(micro_chunks, scales):
        micro['loss_scale'] = jnp.asarray(loss_scale, dtype=jnp.float32)
      if GRADIENT_DIAGNOSTICS_ENABLED:
        # A memory micro-batch may contain only part of one prompt's G
        # completions. Keep the training scale above (relative to the whole
        # logical batch), and separately normalize each prompt's pieces so
        # diagnostics still report one exact gradient norm per prompt.
        for _, prompt_micro_group in itertools.groupby(
            micro_chunks, key=lambda micro: micro['prompt_index']
        ):
          prompt_micro_chunks = list(prompt_micro_group)
          prompt_scales = training.completion_microbatch_loss_scales(
              [
                  micro['encoded'].completion_mask
                  for micro in prompt_micro_chunks
              ],
              LOSS_AGG_MODE,
          )
          for group_idx, (micro, prompt_scale) in enumerate(
              zip(prompt_micro_chunks, prompt_scales)
          ):
            micro['prompt_loss_scale'] = jnp.asarray(
                prompt_scale, dtype=jnp.float32
            )
            micro['prompt_group_complete'] = (
                group_idx == len(prompt_micro_chunks) - 1
            )

    # 6b. Vanilla uses the exact sampled behavior logps for every update.
    # Reference logps and the legacy vLLM fallback are evaluated once before
    # any update from this rollout.
    needs_old_logps = (
        ROLLOUT_ENGINE == 'vanilla'
        or optimizer_updates_per_outer_step > 1
    )
    needs_ref_logps = KL_COEFF > 0
    if needs_old_logps or needs_ref_logps:
      with mesh:
        for c in chunks:
          for logps_chunk in c['micro_chunks']:
            e = logps_chunk['encoded']
            logps_kwargs = _global_actor_model_inputs(
                mesh, e, logps_chunk.get('vision_padding_target')
            )
            sampled_old_logps = logps_chunk.get('sampled_old_logps')
            if sampled_old_logps is not None:
              sampled_old_logps = runtime_lib.make_process_global_array(
                  mesh,
                  sampled_old_logps,
                  batch_axis=0,
                  dtype=np.float32,
              )
            if ROLLOUT_ENGINE == 'vanilla':
              if sampled_old_logps is None:
                raise RuntimeError(
                    'Vanilla training requires sampled behavior '
                    'log-probabilities for every completion micro-batch.'
                )
              logps_chunk['old_logps'] = sampled_old_logps
            else:
              logps_chunk['old_logps'] = (
                  sampled_old_logps
                  if needs_old_logps and sampled_old_logps is not None
                  else (
                      training.logps_step(model, **logps_kwargs)
                      if needs_old_logps
                      else None
                  )
              )
            logps_chunk['ref_logps'] = (
                training.logps_step(ref_model, **logps_kwargs)
                if ref_model is not None
                else None
            )

    # 7. Sequential logical prompt-batch updates, all from this one rollout.
    # Completion micro-batches are accumulated into one gradient before each
    # AdamW call, so total_updates advances exactly once per logical batch.
    last_loss = None
    last_lr = float(lr_fn(total_updates))
    local_train_records = [] if WANDB_ENABLED else None
    entropy_sample_this_rollout = (
        WANDB_ENABLED
        and tracking.entropy_is_due(
            step, WANDB_ENTROPY_EVERY_N_ROLLOUTS
        )
    )
    local_entropy_stats = {
        'sum': 0.0, 'count': 0.0, 'min': np.inf, 'max': -np.inf,
        'completion_count': 0.0,
    }
    reached_update_limit = False
    local_train_start = time.perf_counter()
    with mesh:
      iteration_chunks = []
      for iteration_idx in range(NUM_ITERATIONS):
        chunk_indices = np.arange(len(chunks))
        if DATA_SHUFFLE_SEED is not None:
          shuffle_rng = np.random.default_rng(
              np.random.SeedSequence([
                  DATA_SHUFFLE_SEED, step, iteration_idx
              ])
          )
          shuffle_rng.shuffle(chunk_indices)
        iteration_chunks.extend(
            (iteration_idx, int(chunk_idx), chunks[int(chunk_idx)])
            for chunk_idx in chunk_indices
        )
      for iteration_idx, chunk_idx, c in iteration_chunks:
        if total_updates >= MAX_STEPS:
          reached_update_limit = True
          break
        update_start = time.perf_counter()
        logical_loss = jnp.asarray(0.0, dtype=jnp.float32)
        logical_aux = None
        logical_grads = None
        prompt_gradient_records = []
        prompt_grad_accumulator = None
        prompt_global_loss_scale = 0.0
        prompt_completion_token_count = 0
        for micro in c['micro_chunks']:
          e = micro['encoded']
          common_kwargs = {
              **_global_actor_model_inputs(
                  mesh, e, micro.get('vision_padding_target')
              ),
              **_global_actor_loss_inputs(
                  mesh, e, micro['advantages']
              ),
          }
          if (
              entropy_sample_this_rollout
              and iteration_idx == 0
              and chunk_idx == 0
          ):
            esum, ecount, emin, emax = training.entropy_step(
                model,
                input_tokens=common_kwargs['input_tokens'],
                positions=common_kwargs['positions'],
                pixel_values=common_kwargs['pixel_values'],
                vision_grid=common_kwargs['vision_grid'],
                padding_mask=common_kwargs['padding_mask'],
                completion_mask=common_kwargs['completion_mask'],
            )
            local_entropy_stats['sum'] += float(esum)
            local_entropy_stats['count'] += float(ecount)
            local_entropy_stats['min'] = min(
                local_entropy_stats['min'], float(emin)
            )
            local_entropy_stats['max'] = max(
                local_entropy_stats['max'], float(emax)
            )
            local_entropy_stats['completion_count'] += int(
                np.asarray(e.completion_mask).shape[0]
            )
          loss_scale = micro['loss_scale']
          if GRADIENT_DIAGNOSTICS_ENABLED:
            micro_loss, micro_aux, micro_grads = (
                training.completion_grad_step(
                    model,
                    **common_kwargs,
                    old_per_token_logps=micro.get('old_logps'),
                    ref_per_token_logps=micro.get('ref_logps'),
                    clip_eps_low=CLIP_EPS_LOW,
                    clip_eps_high=CLIP_EPS_HIGH,
                    clip_ratio_c=CLIP_RATIO_C,
                    kl_coeff=KL_COEFF,
                    loss_agg_mode=LOSS_AGG_MODE,
                    log_metrics=(
                        WANDB_ENABLED or ROLLOUT_ENGINE == 'vanilla'
                    ),
                )
            )
            scaled_grads = jax.tree.map(
                lambda gradient: gradient * loss_scale, micro_grads
            )
            prompt_index = int(micro['prompt_index'])
            prompt_scaled_grads = jax.tree.map(
                lambda gradient: gradient * micro['prompt_loss_scale'],
                micro_grads,
            )
            prompt_grad_accumulator = (
                prompt_scaled_grads
                if prompt_grad_accumulator is None
                else jax.tree.map(
                    lambda accumulated, current: accumulated + current,
                    prompt_grad_accumulator,
                    prompt_scaled_grads,
                )
            )
            prompt_global_loss_scale += float(loss_scale)
            prompt_completion_token_count += int(
                np.sum(np.asarray(e.completion_mask))
            )
            if micro['prompt_group_complete']:
              prompt_grad_norm = training.gradient_norm(
                  prompt_grad_accumulator
              )
              prompt_gradient_records.append({
                  'prompt_index': prompt_index,
                  'question': str(batch[prompt_index]['question']),
                  'label': list(batch[prompt_index]['label']),
                  'reward_mean': float(np.mean(grouped[prompt_index])),
                  'reward_std': float(np.std(
                      grouped[prompt_index], ddof=1
                  )),
                  'advantage_l2': float(np.linalg.norm(
                      advantages_np[
                          prompt_index * NUM_GENERATIONS:
                          (prompt_index + 1) * NUM_GENERATIONS
                      ]
                  )),
                  'completion_token_count': prompt_completion_token_count,
                  'prompt_grad_norm': prompt_grad_norm,
                  'prompt_contribution_grad_norm': (
                      prompt_grad_norm * prompt_global_loss_scale
                  ),
                  'loss_scale': prompt_global_loss_scale,
              })
              prompt_grad_accumulator = None
              prompt_global_loss_scale = 0.0
              prompt_completion_token_count = 0
            logical_grads = (
                scaled_grads
                if logical_grads is None
                else jax.tree.map(
                    lambda accumulated, current: accumulated + current,
                    logical_grads,
                    scaled_grads,
                )
            )
          else:
            micro_loss, micro_aux, logical_grads = (
                training.completion_grad_accumulate_step(
                    model,
                    logical_grads,
                    loss_scale=loss_scale,
                    **common_kwargs,
                    old_per_token_logps=micro.get('old_logps'),
                    ref_per_token_logps=micro.get('ref_logps'),
                    clip_eps_low=CLIP_EPS_LOW,
                    clip_eps_high=CLIP_EPS_HIGH,
                    clip_ratio_c=CLIP_RATIO_C,
                    kl_coeff=KL_COEFF,
                    loss_agg_mode=LOSS_AGG_MODE,
                    # The vanilla finite-update gate consumes ratio extrema
                    # even when W&B is disabled.
                    log_metrics=(
                        WANDB_ENABLED or ROLLOUT_ENGINE == 'vanilla'
                    ),
                )
            )
          logical_loss = logical_loss + micro_loss * loss_scale
          logical_aux = tracking.merge_objective_aux(
              logical_aux, micro_aux, loss_scale
          )
        if GRADIENT_DIAGNOSTICS_ENABLED and prompt_grad_accumulator is not None:
          raise RuntimeError(
              'A prompt gradient diagnostic group ended before all of its '
              'completion micro-batches were accumulated.'
          )
        last_loss = logical_loss
        aux = logical_aux
        update_norm = None
        param_norm = None
        if ROLLOUT_ENGINE == 'vanilla':
          preapply_grad_norm = training.gradient_norm(logical_grads)
          runtime_lib.block_until_ready({
              'loss': logical_loss,
              'grad_norm': preapply_grad_norm,
              'ratio_mean': aux['ratio_mean'],
              'ratio_min': aux['metric_ratio_min'],
              'ratio_max': aux['metric_ratio_max'],
          })
          runtime_lib.require_finite_update(
              CONFIG,
              rollout_step=step,
              optimizer_step=total_updates + 1,
              values={
                  'loss': float(logical_loss),
                  'grad_norm': float(preapply_grad_norm),
                  'ratio_mean': float(aux['ratio_mean']),
                  'ratio_min': float(aux['metric_ratio_min']),
                  'ratio_max': float(aux['metric_ratio_max']),
              },
          )
        if GRADIENT_DIAGNOSTICS_ENABLED:
          gnorm, update_norm, param_norm = (
              training.apply_completion_grads_with_diagnostics(
                  model, optimizer, logical_grads
              )
          )
        else:
          gnorm = training.apply_completion_grads(
              model, optimizer, logical_grads
          )
        # The AdamW transformation uses the LR at the current update count.
        last_lr = float(lr_fn(total_updates))
        total_updates += 1
        logger.info(
            '[step %d] optimizer_step=%d iteration=%d/%d '
            'logical_prompt_chunk=%d/%d',
            step,
            total_updates,
            iteration_idx + 1,
            NUM_ITERATIONS,
            chunk_idx + 1,
            len(chunks),
        )
        if GRADIENT_DIAGNOSTICS_ENABLED:
          grad_norm_h = float(gnorm)
          update_norm_h = float(update_norm)
          param_norm_h = float(param_norm)
          diag_records = []
          for prompt_record in prompt_gradient_records:
            prompt_grad_norm_h = float(prompt_record.pop('prompt_grad_norm'))
            contribution_norm_h = float(
                prompt_record.pop('prompt_contribution_grad_norm')
            )
            diag_records.append({
                'run_id': CONFIG.run_id,
                'rollout_step': step,
                'optimizer_step': total_updates,
                'iteration': iteration_idx + 1,
                'logical_prompt_chunk': chunk_idx + 1,
                'process_index': jax.process_index(),
                'process_count': jax.process_count(),
                **prompt_record,
                'prompt_grad_norm': prompt_grad_norm_h,
                'prompt_contribution_grad_norm': contribution_norm_h,
                'prompt_contribution_to_batch_norm_ratio': (
                    contribution_norm_h / max(grad_norm_h, 1e-30)
                ),
                'batch_grad_norm': grad_norm_h,
                'optimizer_update_norm': update_norm_h,
                'parameter_norm_before_update': param_norm_h,
                'relative_optimizer_update_norm': (
                    update_norm_h / max(param_norm_h, 1e-30)
                ),
                'learning_rate': last_lr,
            })
          diag_path = tracking.append_gradient_diagnostics(
              GRADIENT_DIAGNOSTICS_DIR,
              jax.process_index(),
              diag_records,
          )
          if is_primary:
            logger.info(
                '[grad-diag] optimizer_step=%d batch_grad_norm=%.6g '
                'optimizer_update_norm=%.6g relative_update_norm=%.6g '
                'prompt_grad_norms=%s path=%s',
                total_updates,
                grad_norm_h,
                update_norm_h,
                update_norm_h / max(param_norm_h, 1e-30),
                [round(row['prompt_grad_norm'], 6) for row in diag_records],
                diag_path,
            )
        if WANDB_ENABLED:
          aux_h = {key: float(value) for key, value in aux.items()}
          token_count = aux_h['metric_token_count']
          loss_weight = (
              token_count
              if LOSS_AGG_MODE == 'token-mean'
              else aux_h['metric_completion_count']
          )
          grad_norm_h = float(gnorm)
          grad_clip_scale = (
              1.0 if GRAD_CLIP <= 0
              else min(1.0, GRAD_CLIP / max(grad_norm_h, 1e-12))
          )
          record = {
              key: aux_h[key]
              for key in tracking.TRAIN_HOST_FIELDS
              if key.startswith('metric_')
          }
          record.update({
              'optimizer_step': total_updates,
              'rollout_step': step,
              'loss_numerator': float(last_loss) * loss_weight,
              'policy_loss_numerator': (
                  aux_h['policy_loss'] * loss_weight
              ),
              'kl_penalty_loss_numerator': (
                  aux_h['kl_penalty_loss'] * loss_weight
              ),
              'loss_weight': loss_weight,
              'grad_norm': grad_norm_h,
              'grad_clip_scale': grad_clip_scale,
              'lr': last_lr,
              'update_sec': time.perf_counter() - update_start,
          })
          local_train_records.append(record)
    local_train_sec = time.perf_counter() - local_train_start
    global_train_records = None
    gathered_metrics = None
    if WANDB_ENABLED:
      # Logging data stays off the TPU collective stream.  A device all-gather
      # here can wedge behind asynchronous optimizer collectives before model
      # synchronization; the coordination service is sufficient for metrics.
      local_payload = {
          'train': jnp.asarray(
              tracking.pack_train_records(local_train_records)
          ),
          'rewards': jnp.asarray(rewards),
          'raw_answer_rewards': jnp.asarray(raw_answer_rewards),
          'answer_rewards': jnp.asarray(answer_rewards),
          'raw_format_rewards': jnp.asarray(raw_format_rewards),
          'weighted_format_rewards': jnp.asarray(format_rewards),
          'dapo_overlong_rewards': jnp.asarray(dapo_overlong_rewards),
          'advantages': jnp.asarray(advantages_np),
          'group_stds': jnp.asarray(std.reshape(-1)),
          'completion_lengths': jnp.asarray(completion_lengths),
          'terminated': jnp.asarray(completion_terminated),
          'prompt_token_count': jnp.asarray(
              local_prompt_token_count, dtype=jnp.float32
          ),
          'sequence_bucket_lengths': jnp.asarray(
              selected_sequence_buckets, dtype=jnp.float32
          ),
          'sequence_micro_batch_sizes': jnp.asarray(
              sequence_micro_batch_sizes, dtype=jnp.float32
          ),
          'sequence_valid_token_counts': jnp.asarray(
              local_sequence_token_counts, dtype=jnp.float32
          ),
          'entropy': jnp.asarray([
              local_entropy_stats['sum'], local_entropy_stats['count'],
              local_entropy_stats['min'], local_entropy_stats['max'],
              local_entropy_stats['completion_count'],
          ], dtype=jnp.float32),
      }
      gathered_metrics = runtime_lib.gather_wandb_metrics(
          CONFIG, step, local_payload
      )
      if is_primary:
        assert gathered_metrics is not None
        global_train_records = (
            tracking.aggregate_gathered_train_records(
                gathered_metrics['train'], beta=KL_COEFF
            )
        )
    actor_params = nnx.state(model, nnx.Param)

    # Ensure the global-mesh training update has completed before starting
    # a copy into the local rollout mesh.
    logger.info('[step %d] syncing rollout weights', step)
    sync_start = time.perf_counter()
    runtime_lib.block_until_ready(actor_params)
    rollout.sync_from_actor(actor_params)

    # Ensure rollout weights are ready before the next generation step.
    logger.info('[step %d] draining train work', step)
    if ROLLOUT_ENGINE != 'vllm':
      runtime_lib.block_until_ready(rollout.parameter_state())
    local_sync_sec = time.perf_counter() - sync_start
    local_total_step_sec = time.perf_counter() - outer_step_start
    host_timings = runtime_lib.gather_post_sync_timings(CONFIG, step, {
        'rollout': local_rollout_sec,
        'barrier': local_barrier_sec,
        'train': local_train_sec,
        'synchronization': local_sync_sec,
        'total_step': local_total_step_sec,
    }) if WANDB_ENABLED else None
    logger.info(
        '[step %d] optimizer_step=%d loss=%.4f',
        step,
        total_updates,
        float(last_loss),
    )
    wandb_watermark_error = None
    if WANDB_ENABLED and is_primary and wandb is not None:
      rollout_metrics = tracking.aggregate_rollout_metrics(
          rewards=np.asarray(gathered_metrics['rewards']).reshape(-1),
          raw_answer_rewards=np.asarray(
              gathered_metrics['raw_answer_rewards']
          ).reshape(-1),
          answer_rewards=np.asarray(
              gathered_metrics['answer_rewards']
          ).reshape(-1),
          raw_format_rewards=np.asarray(
              gathered_metrics['raw_format_rewards']
          ).reshape(-1),
          weighted_format_rewards=np.asarray(
              gathered_metrics['weighted_format_rewards']
          ).reshape(-1),
          dapo_overlong_rewards=np.asarray(
              gathered_metrics['dapo_overlong_rewards']
          ).reshape(-1),
          advantages=np.asarray(
              gathered_metrics['advantages']
          ).reshape(-1),
          group_reward_stds=np.asarray(
              gathered_metrics['group_stds']
          ).reshape(-1),
          completion_lengths=np.asarray(
              gathered_metrics['completion_lengths']
          ).reshape(-1),
          terminated=np.asarray(
              gathered_metrics['terminated']
          ).reshape(-1).astype(bool),
          prompt_token_count=int(np.asarray(
              gathered_metrics['prompt_token_count']
          ).sum()),
          timings={
              name: [host[name] for host in host_timings]
              for name in host_timings[0]
          },
      )
      entropy_global = np.asarray(gathered_metrics['entropy'])
      global_bucket_lengths = np.asarray(
          gathered_metrics['sequence_bucket_lengths'], dtype=np.float64
      )
      global_sequence_batch_sizes = np.asarray(
          gathered_metrics['sequence_micro_batch_sizes'], dtype=np.float64
      )
      global_sequence_valid_tokens = float(np.asarray(
          gathered_metrics['sequence_valid_token_counts'],
          dtype=np.float64,
      ).sum())
      global_sequence_allocated_tokens = float(np.sum(
          global_bucket_lengths * global_sequence_batch_sizes
      ))
      rollout_metrics.update({
          'training/sequence_bucket_length_mean': float(
              np.sum(global_bucket_lengths * global_sequence_batch_sizes)
              / np.sum(global_sequence_batch_sizes)
          ),
          'training/sequence_valid_token_count': (
              global_sequence_valid_tokens
          ),
          'training/sequence_allocated_token_count': (
              global_sequence_allocated_tokens
          ),
          'training/sequence_padding_efficiency': (
              global_sequence_valid_tokens
              / global_sequence_allocated_tokens
          ),
      })
      entropy_count = float(entropy_global[..., 1].sum())
      if entropy_count > 0:
        rollout_metrics.update({
            'policy/entropy_sampled/mean': (
                float(entropy_global[..., 0].sum()) / entropy_count
            ),
            'policy/entropy_sampled/min': float(
                entropy_global[..., 2].min()
            ),
            'policy/entropy_sampled/max': float(
                entropy_global[..., 3].max()
            ),
            'policy/entropy_sampled/token_count': entropy_count,
            'policy/entropy_sampled/completion_count': float(
                entropy_global[..., 4].sum()
            ),
        })
      tracking.log_rollout_updates(
          wandb, global_train_records, rollout_metrics
      )
      wandb_step = int(global_train_records[-1]['optimizer_step'])
      logger.info(
          '[wandb] global rollout=%d updates=%d..%d completions=%d '
          'entropy_completions=%d',
          step,
          int(global_train_records[0]['optimizer_step']),
          wandb_step,
          int(rollout_metrics['completion/count']),
          int(rollout_metrics.get(
              'policy/entropy_sampled/completion_count', 0
          )),
      )
      try:
        watermark_written = tracking.persist_wandb_logged_until(
            CKPT_DIR,
            wandb_step,
            checkpoints_disabled=DISABLE_CHECKPOINTS,
        )
        if not watermark_written:
          logger.info(
              '[wandb] checkpointing disabled; not persisting logged-step '
              'watermark'
          )
      except Exception as error:  # Publish the fatal I/O error to every host.
        wandb_watermark_error = error

    # A missing production watermark makes append-only W&B recovery unsafe.
    # Coordinate the outcome before any host enters the collective checkpoint
    # save, so process-0 filesystem failures cannot strand its peers.
    if WANDB_ENABLED and not DISABLE_CHECKPOINTS:
      runtime_lib.coordinate_primary_initialization(
          CONFIG,
          f'wandb_watermark_step_{total_updates}',
          wandb_watermark_error,
      )

    # 7b. Characterize peak HBM after step 1 (rollout + train step both
    # done) so we know our margin to OOM. Cheap; one-shot.
    if step == 1:
      show_hbm_usage()

    # Save checkpoint at the configured cadence, plus always save the last
    # step even when MAX_STEPS is not a multiple of the cadence.
    checkpoint_step = total_updates
    should_save_ckpt = not DISABLE_CHECKPOINTS and (
        checkpoint_step % CKPT_EVERY_N_STEPS == 0
        or checkpoint_step == MAX_STEPS
    )
    if should_save_ckpt:
      force_ckpt_save = (
          checkpoint_step == MAX_STEPS
          and checkpoint_step % CKPT_EVERY_N_STEPS != 0
      )
      logger.info(
          '[step %d] saving checkpoint optimizer_step=%d',
          step,
          checkpoint_step,
      )
      assert ckpt_mgr is not None
      tracking.save_full_state(
          ckpt_mgr,
          step=checkpoint_step,
          rollout_step=step,
          model=model,
          optimizer=optimizer,
          force=force_ckpt_save,
      )
    if reached_update_limit:
      break

  if ckpt_mgr is not None:
    ckpt_mgr.close()
  if wandb is not None:
    wandb.finish()
  if DISABLE_CHECKPOINTS:
    logger.info(
        'GRPO smoke complete. Checkpointing disabled; run metadata in %s',
        CKPT_DIR,
    )
  else:
    logger.info('GRPO smoke complete. Checkpoints in %s', CKPT_DIR)
