from __future__ import annotations

import copy
import gc
import itertools
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Sequence

from flax import nnx
import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils
import numpy as np
from qwen3vl import model as model_lib
from qwen3vl import decoder_attention
from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib
from qwen3vl.grpo import dynamic_sampling
from qwen3vl.grpo import runtime as runtime_lib
from qwen3vl.grpo import tracking
from qwen3vl.grpo import training
from qwen3vl.utils import resolve_model_dir
from tunix.sft.utils import show_hbm_usage

# Per-micro-step wall-clock timestamps on every host (diagnostic, off by default):
# QWEN3VL_MICRO_TIMING=1 appends one JSON line per optimizer update to
# $QWEN3VL_MICRO_TIMING_DIR/micro-timing-<process>.jsonl.
MICRO_TIMING = os.environ.get('QWEN3VL_MICRO_TIMING') == '1'
# QWEN3VL_GC=update: keep Python's cyclic GC out of the optimizer updates.
# Each host tracks ~3.1M objects, so a full collection takes ~1.5 s; hosts
# collect at the same micro-steps and every pause delays the whole SPMD step
# (~38 s per ~111 s update, 2026-10-12). Even a frozen-heap collection of a
# few ms costs ~0.47 s when it lands in a micro-step's dispatch window. So
# once per rollout step, before the updates: collect, freeze the survivors and
# disable automatic GC until the updates end. Unfreezing first means cycles
# that died since the last rollout step are still reclaimed.
NONFINITE_MODE = os.environ.get('QWEN3VL_DEBUG_NONFINITE', '')
GC_MODE = os.environ.get('QWEN3VL_GC', '')
if GC_MODE not in ('', 'update'):
  raise ValueError(f'QWEN3VL_GC must be unset or "update", got {GC_MODE!r}')


@jax.jit
def _accumulate_objective(logical_loss, logical_aux, micro_loss, micro_aux,
                          loss_scale):
  """Loss/metric bookkeeping for one micro-step as a single SPMD program.

  Done eagerly, each ``+``/``*`` on these global arrays was its own multi-host
  program (~37 per micro-step; 2026-10-12 profile). Same arithmetic.
  """
  return (
      logical_loss + micro_loss * loss_scale,
      tracking.merge_objective_aux(logical_aux, micro_aux, loss_scale),
  )


def _completion_micro_specs(
    lo: int,
    hi: int,
    micro_batch_size: int,
    lengths: Sequence[int],
    *,
    sort_by_length: bool,
) -> list[list[int]]:
  """Rows of each completion micro-batch of the logical batch [lo, hi).

  With ``sort_by_length`` and micro-batches of more than one row, rows of
  similar length are paired (longest first) so a multi-row micro-batch pads
  little; any partition of a logical batch gives the same summed gradient.
  Then equal-sized micro-batches are ordered longest-first: hosts step through
  micro-batches in lockstep and each step pads to the longest sequence across
  hosts, so aligning similar lengths lets shorter buckets apply. Partial tails
  keep their place so every host has the same micro-batch size schedule. The
  update sums weighted micro-batch gradients, so order only affects
  floating-point summation order. Micro-batch 1 gives the original order.
  """
  rows = list(range(lo, hi))
  if sort_by_length and micro_batch_size > 1:
    rows.sort(key=lambda row: (-lengths[row], row))
  specs = [
      rows[start:start + micro_batch_size]
      for start in range(0, len(rows), micro_batch_size)
  ]
  if sort_by_length and len({len(spec) for spec in specs}) == 1:
    specs.sort(key=lambda spec: (-max(lengths[row] for row in spec), spec[0]))
  return specs


def _check_nonfinite_probe(fetched, probe_keys, e, micro, chunk_idx, c):
  """Raise (after logging this host's row details) if a micro-step probe is non-finite."""
  probe = {'loss': float(fetched[0])}
  probe.update(
      (key, float(value))
      for key, value in zip(probe_keys, fetched[1:])
  )
  if not all(np.isfinite(v) for v in probe.values()):
    logger.error('[debug_nonfinite] probe=%s chunk=%d micro_id=%d proc=%d/%d',
                 json.dumps(probe), int(chunk_idx),
                 next(i for i, m in enumerate(c['micro_chunks']) if m is micro),
                 jax.process_index(), jax.process_count())
    try:
      tokens_np = np.asarray(e.input_tokens)
      comp = np.asarray(e.completion_mask).astype(bool)
      comp_tokens = tokens_np[..., :comp.shape[-1]][comp[..., :tokens_np.shape[-1]]]
      old_np = micro.get('sampled_old_logps')
      details = dict(
          micro_index=next(i for i, m in enumerate(c['micro_chunks']) if m is micro),
          logical_chunk=int(chunk_idx), probe=probe,
          prompt_index=micro.get('prompt_index'),
          sequence_bucket=micro.get('sequence_bucket'),
          vision_padding_target=micro.get('vision_padding_target'),
          pixel_shape=list(np.shape(e.pixel_values)),
          input_shape=list(tokens_np.shape),
          valid_tokens=int(np.asarray(e.input_mask).sum()),
          completion_tokens=int(comp.sum()),
          image_pad_total=int((tokens_np == 151655).sum()),
          image_pad_in_completion=int((comp_tokens == 151655).sum()),
          vision_markers_in_completion=int(np.isin(
              comp_tokens, [151652, 151653, 151654, 151655, 151656]
          ).sum()),
          max_token=int(tokens_np.max()),
          advantages=np.asarray(micro['advantages']).tolist(),
          old_finite=(None if old_np is None
                      else bool(np.isfinite(old_np).all())),
      )
      logger.error('[debug_nonfinite] %s proc=%d/%d',
                   json.dumps(details, default=str),
                   jax.process_index(), jax.process_count())
    except Exception as detail_error:  # pylint: disable=broad-except
      logger.error('[debug_nonfinite] detail error %r proc=%d/%d', detail_error, jax.process_index(), jax.process_count())
    raise FloatingPointError(
        'debug: non-finite micro-step ' + json.dumps(probe)
    )

logging.basicConfig(level=logging.INFO)
logging.getLogger().setLevel(logging.INFO)
logger = logging.getLogger(__name__)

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
  per_row = (
      vision_padding_target is not None
      and np.asarray(vision_grid.row_token_counts).size > 1
  )
  if per_row:
    # Completion micro-batch > 1: the target is a per-row shape.
    pixel_values, vision_grid = runtime_lib.vision_lib.pad_vision_rows(
        pixel_values,
        vision_grid,
        target_patches=vision_padding_target[0],
        target_windows=vision_padding_target[1],
        target_hw=vision_padding_target[2],
        spatial_merge_size=2,
    )
  elif vision_padding_target is not None:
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
      owned=per_row,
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
  return {
      'completion_mask': runtime_lib.make_process_global_array(
          mesh, encoded.completion_mask, batch_axis=0, dtype=np.bool_
      ),
      'advantages': runtime_lib.make_process_global_array(
          mesh, advantages, batch_axis=0, dtype=np.float32
      ),
  }

def main(argv: Sequence[str] | None = None):
  # Parse at execution time so importing this module has no config side effects.
  CONFIG = config_lib.load_config(argv)
  MODEL_ID = CONFIG.model_id
  MODEL_SIZE = CONFIG.model_size
  ROLLOUT_ENGINE = CONFIG.rollout_engine
  NUM_PROMPTS = CONFIG.num_prompts
  NUM_GENERATIONS = CONFIG.num_generations
  NUM_ITERATIONS = CONFIG.num_iterations
  MAX_NEW_TOKENS = CONFIG.max_new_tokens
  MAX_SEQ_LEN = CONFIG.max_seq_len
  TRAIN_SEQ_LEN_BUCKETS = CONFIG.train_seq_len_buckets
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
  DYNAMIC_SAMPLING_ROUNDS = CONFIG.dynamic_sampling_rounds
  # Prompts drawn and generated per rollout; training always keeps NUM_PROMPTS.
  GENERATED_PROMPTS = NUM_PROMPTS * DYNAMIC_SAMPLING_ROUNDS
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

  # Multi-host vanilla may use a persistent cache only when every process has
  # a verified process-specific directory. Sharing process 0's executable with
  # a non-zero-base host-local TPU subset can crash (JAX issue #38004).
  # initialize_jax validates the directory/process mapping fail closed.
  runtime_lib.initialize_jax(rollout_engine=ROLLOUT_ENGINE)
  if ROLLOUT_ENGINE == 'vanilla':
    runtime_lib.validate_vanilla_actor_topology(
        MESH_SHAPE,
        process_count=jax.process_count(),
        local_device_count=jax.local_device_count(),
        device_count=jax.device_count(),
    )
  is_primary = jax.process_index() == 0
  if is_primary:
    # epath handles both local directories and gs:// checkpoint roots.
    from etils import epath
    import yaml
    epath.Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)
    resolved_config_path = epath.Path(CKPT_DIR).parent / 'resolved_config.yaml'
    resolved_config_path.write_text(
        yaml.safe_dump(CONFIG.to_dict(), sort_keys=False)
    )
    logger.info('[config] wrote resolved config to %s', resolved_config_path)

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

  generated_batch_size = GENERATED_PROMPTS * NUM_GENERATIONS
  rollout_num_splits = runtime_lib.rollout_splits(
      generated_batch_size, ROLLOUT_BATCH_SIZE
  )
  logger.info(
      '[rollout] rollout_splits=%d (local_batch=%d, rollout_batch_local=%d)',
      rollout_num_splits, generated_batch_size,
      generated_batch_size // rollout_num_splits,
  )
  if DYNAMIC_SAMPLING_ROUNDS > 1:
    if OVERFIT:
      raise ValueError('dynamic sampling cannot be combined with overfit mode')
    if CONFIG.dataset_task == 'vero_chart_ocr':
      raise ValueError('dynamic sampling does not support VERO sample weights')
    logger.info(
        '[dynamic_sampling] rounds=%d generated_prompts=%d kept_prompts=%d '
        'criterion=total-reward-not-constant fill=zero-variance-groups',
        DYNAMIC_SAMPLING_ROUNDS, GENERATED_PROMPTS, NUM_PROMPTS,
    )

  # --- Mesh + model ---
  config = getattr(model_lib.ModelConfig, f'qwen3vl_{MODEL_SIZE}')()
  config.decoder_attention_backend = CONFIG.decoder_attention_backend

  logger.info('[model] size=%s', MODEL_SIZE)
  logger.info(
      '[model] decoder_attention_backend=%s semantics=%s',
      config.decoder_attention_backend,
      decoder_attention.DECODER_ATTENTION_SEMANTICS,
  )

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
  if CONFIG.dataset_task == 'geo3k':
    # The manifest counts NUM_PROMPTS-sized prompt batches; dynamic sampling
    # draws DYNAMIC_SAMPLING_ROUNDS of them per rollout.
    epoch_updates = (
        sampling_manifest['prompt_dataset_target_rollouts']
        // DYNAMIC_SAMPLING_ROUNDS
        * optimizer_updates_per_outer_step
    )
    if MAX_STEPS > epoch_updates:
      raise ValueError(f'Geo3K max_steps={MAX_STEPS} exceeds finite epoch schedule {epoch_updates}')
    logger.info('[geo3k] epoch_target_updates=%d requested_updates=%d', epoch_updates, MAX_STEPS)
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

  # The vanilla sampler owns the live rollout Variables. A merged NNX model
  # held across sync_from_actor() would retain the replaced Variables and keep
  # a complete stale rollout copy resident beside the actor. Drop that external
  # owner before the first synchronization.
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
    # Orbax restores each array's stored dtype: a bf16 checkpoint would
    # silently turn fp32 master weights (and moments) back into bf16.
    training.require_master_dtype(
        model, optimizer, CONFIG.master_weights_dtype
    )
    show_hbm_usage()

  # The rollout copy is loaded from pretrained weights, so synchronize it
  # after full-state restoration.
  if RESUME_FROM:
    actor_params = nnx.state(model, nnx.Param)
    runtime_lib.block_until_ready(actor_params)
    rollout.sync_from_actor(runtime_lib.rollout_param_view(actor_params))
    runtime_lib.block_until_ready(rollout.parameter_state())

  # --- Dataset ---
  data_iter = iter(data_lib.create_dataset(CONFIG))
  fixed_batch: list[dict[str, Any]] | None = None
  if OVERFIT:
    fixed_batch = [next(data_iter) for _ in range(NUM_PROMPTS)]
    logger.info(
        '[overfit] captured %d fixed prompts; will reuse for every step',
        len(fixed_batch),
    )
  elif restored_rollout_step:
    prompts_to_skip = restored_rollout_step * GENERATED_PROMPTS
    logger.info(
        '[resume] fast-forwarding local dataset by %d prompts for %d rollouts',
        prompts_to_skip,
        restored_rollout_step,
    )
    for _ in range(prompts_to_skip):
      next(data_iter)

  # --- Checkpoint manager (process-0 writes; others participate in collective save) ---
  ckpt_mgr = tracking.create_checkpoint_manager(CONFIG)
  if ckpt_mgr is None:
    logger.info('[checkpoint] disabled for this run')

  wandb = None
  wandb_init_error = None
  if WANDB_ENABLED and is_primary:
    try:
      wandb = tracking.initialize_wandb(
          CONFIG,
          is_primary=True,
          extra_config={
              'optimizer_updates_per_rollout': (
                  optimizer_updates_per_outer_step
              ),
              'resolved_config': CONFIG.to_dict(),
              **sampling_manifest,
          },
      )
    except Exception as error:  # Propagate through the coordination service.
      wandb_init_error = error
  if WANDB_ENABLED:
    runtime_lib.coordinate_primary_initialization(
        CONFIG, f'wandb_init_step_{total_updates}', wandb_init_error
    )
  if wandb is not None:
    logger.info(
        '[wandb] logging to project=%s name=%s id=%s',
        CONFIG.wandb_project,
        wandb.name,
        wandb.id,
    )
  # Continue the optimizer and rollout counters from the full checkpoint.
  if start_step:
    logger.info(
        '[resume] continuing from step %d -> %d; total_updates=%d',
        start_step,
        MAX_STEPS,
        total_updates,
    )

  from qwen3vl.grpo.parity_eval import evaluate as parity_evaluate
  # Evaluate at the starting boundary: step 0 on a fresh run, or the restored
  # boundary on resume, so an evaluation interrupted after its checkpoint save
  # (including the final one) is completed. The evaluator skips completed ones.
  # Held-out evaluation may keep its own prompt width (QWEN3VL_EVAL_PROMPT_LEN)
  # when training rollouts use a shorter one: its shapes stay fixed.
  eval_rollout_config = copy.copy(rollout_config)
  eval_rollout_config.max_prompt_length = int(
      os.environ.get('QWEN3VL_EVAL_PROMPT_LEN') or rollout_config.max_prompt_length)
  if eval_rollout_config.max_prompt_length + rollout_config.max_tokens_to_generate > CONFIG.rollout_cache_size:
    raise ValueError('QWEN3VL_EVAL_PROMPT_LEN + max_new_tokens exceeds rollout.cache_size.')
  parity_evaluate(CONFIG, rollout, eval_rollout_config, processor, wandb, rollout_step=restored_rollout_step, optimizer_step=total_updates)

  rollout_step_iterator = itertools.count(restored_rollout_step + 1)
  for step in rollout_step_iterator:
    if total_updates >= MAX_STEPS:
      break
    outer_step_start = time.perf_counter()
    if GC_MODE == 'update' and not gc.isenabled():
      # Only reachable if an update raised and the loop continued in-process.
      gc.enable()
    if GC_MODE == 'update':
      hbm = [d.memory_stats() or {} for d in jax.local_devices()]
      logger.info(
          '[step %d] hbm before rollout: in_use_gib=%.2f peak_gib=%.2f',
          step,
          max(m.get('bytes_in_use', 0) for m in hbm) / 2**30,
          max(m.get('peak_bytes_in_use', 0) for m in hbm) / 2**30,
      )
    # 1. Sample NUM_PROMPTS prompts on each process (or reuse the fixed
    # batch when running in overfit mode).
    if fixed_batch is not None:
      batch = fixed_batch
    else:
      batch = [next(data_iter) for _ in range(GENERATED_PROMPTS)]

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
          continuous=True,
          progress_callback=(
              (
                  lambda completed, total, elapsed: (
                      tracking.update_wandb_rollout_progress(
                          wandb,
                          rollout_step=step,
                          optimizer_updates_completed=total_updates,
                          chunks_completed=completed,
                          chunks_total=total,
                          last_chunk_seconds=elapsed,
                      )
                  )
              )
              if wandb is not None and is_primary
              else None
          ),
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
        geo3k_single_boxed=CONFIG.geo3k_single_boxed,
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

    # 4b. Dynamic sampling: keep NUM_PROMPTS of the GENERATED_PROMPTS groups,
    # preferring groups whose total reward varies. Metrics over every
    # generated completion are kept for comparison with runs without it.
    ds_generated = None
    if DYNAMIC_SAMPLING_ROUNDS > 1:
      kept_groups, ds_counts = dynamic_sampling.select_groups(
          rewards, NUM_GENERATIONS, NUM_PROMPTS
      )
      kept = dynamic_sampling.completion_indices(kept_groups, NUM_GENERATIONS)
      ds_generated = {
          'raw_answer_rewards': np.asarray(raw_answer_rewards, dtype=np.float32),
          'rewards': np.asarray(rewards, dtype=np.float32),
          'completion_lengths': np.asarray(completion_lengths, dtype=np.float32),
          'terminated': np.asarray(completion_terminated, dtype=np.float32),
          'counts': np.asarray([
              ds_counts['generated_groups'], ds_counts['informative_groups'],
              ds_counts['kept_informative_groups'],
              ds_counts['filled_zero_variance_groups'],
          ], dtype=np.float32),
      }
      logger.info(
          '[step %d] dynamic_sampling %s proc=%d/%d',
          step, ds_counts, jax.process_index(), jax.process_count(),
      )
      total_completions = len(rollout_out.tokens)
      batch = dynamic_sampling.take(batch, kept_groups)
      prompt_sample_weights = prompt_sample_weights[kept_groups]
      (questions, images, labels, reward_types, tolerances, reward_documents,
       prompt_strs) = (
           dynamic_sampling.take(values, kept)
           for values in (questions, images, labels, reward_types,
                          tolerances, reward_documents, prompt_strs)
       )
      (raw_answer_rewards, answer_rewards, raw_format_rewards, format_rewards,
       dapo_overlong_rewards, rewards, completion_lengths,
       completion_terminated) = (
           np.asarray(values)[kept]
           for values in (raw_answer_rewards, answer_rewards,
                          raw_format_rewards, format_rewards,
                          dapo_overlong_rewards, rewards, completion_lengths,
                          completion_terminated)
       )
      rollout_out = dynamic_sampling.subset_rollout_output(
          rollout_out, kept, total_completions
      )
      rollout_prompt_tokens_np = rollout_prompt_tokens_np[kept]
      local_prompt_token_count = int(np.sum(
          rollout_prompt_tokens_np != pad_id
      ))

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
      specs = _completion_micro_specs(
          lo, hi, completion_micro_batch_size,
          [len(tokens) for tokens in rollout_out.tokens],
          sort_by_length=(
              os.environ.get('QWEN3VL_SORT_MICRO_BY_LENGTH', '0') == '1'
          ),
      )
      logical_micro_specs.append(specs)

    flat_micro_specs = [
        spec for specs in logical_micro_specs for spec in specs
    ]
    prompt_sequence_length = int(rollout_prompt_tokens_np.shape[1])
    local_required_lengths = tuple(
        prompt_sequence_length + max(
            len(rollout_out.tokens[row]) for row in spec
        )
        for spec in flat_micro_specs
    )
    (
        global_required_lengths,
        selected_sequence_buckets,
    ) = runtime_lib.resolve_global_sequence_length_buckets(
        local_required_lengths, TRAIN_SEQ_LEN_BUCKETS
    )
    local_sequence_token_counts = tuple(
        int(np.sum(
            rollout_prompt_tokens_np[spec] != pad_id
        )) + sum(
            len(rollout_out.tokens[row]) for row in spec
        )
        for spec in flat_micro_specs
    )
    sequence_micro_batch_sizes = tuple(
        len(spec) for spec in flat_micro_specs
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
      for spec in specs:
        sequence_bucket = selected_sequence_buckets[flat_bucket_index]
        global_required_length = global_required_lengths[flat_bucket_index]
        flat_bucket_index += 1
        encoded = data_lib.build_exact_trajectory(
            processor,
            [prompt_strs[row] for row in spec],
            [images[row] for row in spec],
            rollout_prompt_tokens_np[spec],
            [rollout_out.tokens[row] for row in spec],
            vcfg=config.vision_config,
            max_seq_len=sequence_bucket,
        )
        micro_chunks.append({
            'encoded': encoded,
            'advantages': np.asarray(
                advantages_np[spec], dtype=np.float32
            ),
            'prompt_index': [row // NUM_GENERATIONS for row in spec],
            'sequence_bucket': sequence_bucket,
            'global_required_sequence_length': global_required_length,
        })
        micro_chunks[-1]['sampled_old_logps'] = (
            data_lib.validate_and_align_behavior_logps(
                [rollout_out.tokens[row] for row in spec],
                (
                    None
                    if rollout_out.logprobs is None
                    else [rollout_out.logprobs[row] for row in spec]
                ),
                encoded.completion_mask,
            )
        )
      chunks.append({'micro_chunks': micro_chunks})

    if CONFIG.dataset_task == 'vero_chart_ocr' or (
        CONFIG.dataset_task == 'geo3k'
        and CONFIG.forced_vision_length is not None
    ):
      flat_micros = [
          micro for chunk in chunks for micro in chunk['micro_chunks']
      ]
      # Barrier to prevent race.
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
    # 6b. Use the exact sampled behavior logps for every update. Reference
    # logps are evaluated once before any update from this rollout.
    needs_old_logps = True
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
    if GC_MODE == 'update':
      gc_start = time.perf_counter()
      gc.unfreeze()
      gc.collect()
      gc.freeze()
      gc.disable()
      logger.info(
          '[step %d] gc: collected and froze %d objects in %.2f s; '
          'automatic GC off for the updates',
          step, gc.get_freeze_count(), time.perf_counter() - gc_start,
      )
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
        micro_times = [] if MICRO_TIMING else None
        pending_probe = None
        for micro in c['micro_chunks']:
          if MICRO_TIMING:
            now = time.time()
            if micro_times:
              micro_times[-1].append(now)  # previous micro-step ends here
            micro_times.append([now])  # [start, inputs, dispatched, merged, end]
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
          if MICRO_TIMING:
            micro_times[-1].append(time.time())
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
                  log_metrics=(WANDB_ENABLED or ROLLOUT_ENGINE == 'vanilla'),
              )
          )
          if MICRO_TIMING:
            micro_times[-1].append(time.time())
          logical_loss, logical_aux = _accumulate_objective(
              logical_loss, logical_aux, micro_loss, micro_aux, loss_scale
          )
          if MICRO_TIMING:
            micro_times[-1].append(time.time())
          if NONFINITE_MODE in ('1', 'lagged'):
            # Diagnostic: find the first non-finite micro-step. Each micro-step
            # is one global computation (its rows on every host), so every
            # host logs its own rows' details before raising. '1' fetches the
            # probes synchronously (the host waits for every micro-step);
            # 'lagged' copies them to the host asynchronously and checks the
            # previous micro-step once this one is dispatched, so the TPU
            # keeps a queued micro-step while the host checks.
            probe_keys = [
                key for key in ('logp_mean', 'metric_logp_min',
                                'metric_logp_max', 'metric_ratio_min',
                                'metric_ratio_max', 'kl')
                if key in micro_aux
            ]
            probe_arrays = [micro_loss] + [micro_aux[key] for key in probe_keys]
            if NONFINITE_MODE == '1':
              _check_nonfinite_probe(
                  jax.device_get(probe_arrays), probe_keys, e, micro,
                  chunk_idx, c,
              )
            else:
              for array in probe_arrays:
                array.copy_to_host_async()
              if pending_probe is not None:
                _check_nonfinite_probe(
                    jax.device_get(pending_probe[0]), *pending_probe[1:]
                )
              pending_probe = (probe_arrays, probe_keys, e, micro, chunk_idx, c)
        if pending_probe is not None:
          _check_nonfinite_probe(
              jax.device_get(pending_probe[0]), *pending_probe[1:]
          )
          pending_probe = None
        if MICRO_TIMING and micro_times:
          micro_times[-1].append(time.time())
        last_loss = logical_loss
        aux = logical_aux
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
          # Same host values as the finite gate; the ratio spread measures
          # rollout-vs-actor logprob agreement for this update.
          logger.info(
              '[step %d] update_check update=%d loss=%.6g grad_norm=%.6g '
              'ratio_mean=%.6f ratio_min=%.6f ratio_max=%.6f',
              step, total_updates + 1, float(logical_loss),
              float(preapply_grad_norm),
              float(aux['metric_ratio_sum'])
              / max(float(aux['metric_token_count']), 1.0),
              float(aux['metric_ratio_min']), float(aux['metric_ratio_max']),
          )
        if MICRO_TIMING:
          update_checked_at = time.time()
        gnorm = training.apply_completion_grads(model, optimizer, logical_grads)
        # Drop the accumulated gradient tree now; otherwise the last update's
        # tree stays alive through the next rollout.
        logical_grads = None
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
        if MICRO_TIMING:
          timing_dir = Path(os.environ.get('QWEN3VL_MICRO_TIMING_DIR', '/tmp'))
          timing_dir.mkdir(parents=True, exist_ok=True)
          with (timing_dir / f'micro-timing-{jax.process_index()}.jsonl').open('a') as handle:
            handle.write(json.dumps({
                'process': jax.process_index(),
                'rollout_step': step,
                'optimizer_step': total_updates,
                'update_started_at': time.time() - (time.perf_counter() - update_start),
                'checked_at': update_checked_at,
                'applied_at': time.time(),
                'buckets': [m.get('sequence_bucket') for m in c['micro_chunks']],
                'micro_times': micro_times,
            }) + '\n')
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
    if GC_MODE == 'update':
      # Cycles created during the updates may hold device buffers; free them
      # before the next rollout needs the HBM (only unfrozen objects scanned).
      gc_start = time.perf_counter()
      gc.collect()
      gc.enable()
      logger.info(
          '[step %d] gc: post-update collect %.2f s; automatic GC on',
          step, time.perf_counter() - gc_start,
      )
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
      if ds_generated is not None:
        local_payload.update({
            f'ds_{name}': jnp.asarray(value)
            for name, value in ds_generated.items()
        })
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
    rollout.sync_from_actor(runtime_lib.rollout_param_view(actor_params))

    # Ensure rollout weights are ready before the next generation step.
    logger.info('[step %d] draining train work', step)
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
      if ds_generated is not None:
        ds_counts_global = np.asarray(
            gathered_metrics['ds_counts'], dtype=np.float64
        ).reshape(-1, 4)
        rollout_metrics.update(dynamic_sampling.generated_metrics(
            raw_answer_rewards=np.asarray(
                gathered_metrics['ds_raw_answer_rewards']
            ),
            rewards=np.asarray(gathered_metrics['ds_rewards']),
            completion_lengths=np.asarray(
                gathered_metrics['ds_completion_lengths']
            ),
            terminated=np.asarray(gathered_metrics['ds_terminated']),
            num_generations=NUM_GENERATIONS,
            selection_counts=[
                {
                    'generated_groups': int(row[0]),
                    'informative_groups': int(row[1]),
                    'kept_informative_groups': int(row[2]),
                    'filled_zero_variance_groups': int(row[3]),
                }
                for row in ds_counts_global
            ],
        ))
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
    parity_evaluate(CONFIG, rollout, eval_rollout_config, processor, wandb, rollout_step=step, optimizer_step=total_updates)
    if reached_update_limit:
      break

  if ckpt_mgr is not None:
    ckpt_mgr.close()
  if wandb is not None:
    wandb.finish()
  if DISABLE_CHECKPOINTS:
    logger.info('GRPO smoke complete. Checkpointing disabled.')
  else:
    logger.info('GRPO smoke complete. Checkpoints in %s', CKPT_DIR)
