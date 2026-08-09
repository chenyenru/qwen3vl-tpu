"""Strict rollout-versus-trainer sampled-token log-probability diagnostic."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils
import numpy as np

from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib
from qwen3vl.grpo import runtime as runtime_lib
from qwen3vl.grpo import training


logger = logging.getLogger(__name__)


def _summary(values: np.ndarray) -> dict[str, float | int]:
  values = np.asarray(values, dtype=np.float64)
  return {
      'count': int(values.size),
      'mean': float(np.mean(values)),
      'std': float(np.std(values)),
      'min': float(np.min(values)),
      'p01': float(np.quantile(values, 0.01)),
      'p05': float(np.quantile(values, 0.05)),
      'p50': float(np.quantile(values, 0.50)),
      'p95': float(np.quantile(values, 0.95)),
      'p99': float(np.quantile(values, 0.99)),
      'max': float(np.max(values)),
  }


def run(
    config: config_lib.TrainerConfig,
    *,
    model: Any,
    processor: Any,
    rollout: Any,
    rollout_config: Any,
    actor_mesh: jax.sharding.Mesh,
) -> None:
  """Generate once, compare exact sampled tokens, write CSV/JSON, and return."""
  if not config.logprob_parity_enabled:
    raise ValueError('The log-prob parity diagnostic output directory is unset.')

  data_iter = iter(data_lib.create_dataset(config))
  batch = [next(data_iter) for _ in range(config.num_prompts)]
  questions = [
      item['question']
      for item in batch
      for _ in range(config.num_generations)
  ]
  images = [
      item['image']
      for item in batch
      for _ in range(config.num_generations)
  ]
  prompts = [
      data_lib.apply_chat_template(processor, question, config.system_prompt)
      for question in questions
  ]
  num_completions = len(prompts)
  rollout_config.seed = 1
  rollout_splits = runtime_lib.rollout_splits(
      num_completions, config.rollout_batch_size
  )
  logger.info(
      '[logprob-parity] frozen no-update run starting proc=%d/%d '
      'local_completions=%d global_completions=%d',
      jax.process_index(), jax.process_count(), num_completions,
      num_completions * jax.process_count(),
  )
  output = runtime_lib.generate_in_chunks(
      rollout,
      prompts,
      images,
      rollout_config,
      rollout_splits,
      step=1,
      host_config=config,
  )
  runtime_lib.block_until_ready({
      'tokens': output.tokens,
      'prompt_tokens': output.left_padded_prompt_tokens,
  })
  runtime_lib.post_rollout_barrier(config, step=1)
  if output.logprobs is None:
    raise RuntimeError(
        'Parity mode requested rollout log-probabilities, but the rollout '
        'engine returned none.'
    )

  trainer_rows = []
  rollout_rows = []
  mask_rows = []
  token_rows = []
  micro_batch = config.completion_micro_batch_size
  for lo in range(0, num_completions, micro_batch):
    hi = min(lo + micro_batch, num_completions)
    encoded = data_lib.build_exact_trajectory(
        processor,
        prompts[lo:hi],
        images[lo:hi],
        np.asarray(output.left_padded_prompt_tokens[lo:hi]),
        output.tokens[lo:hi],
        vcfg=model.config.vision_config,
        max_seq_len=config.max_seq_len,
    )
    pixel_values, vision_grid = (
        runtime_lib.make_process_global_vision_inputs(
            actor_mesh,
            encoded.pixel_values,
            encoded.vision_grid,
            spatial_merge_size=2,
            dtype=jnp.bfloat16,
        )
    )
    with actor_mesh:
      trainer_logps = training.logps_step(
          model,
          input_tokens=runtime_lib.make_process_global_array(
              actor_mesh,
              encoded.input_tokens,
              batch_axis=0,
              dtype=np.int32,
          ),
          positions=runtime_lib.make_process_global_array(
              actor_mesh,
              encoded.positions,
              batch_axis=1,
              dtype=np.int32,
          ),
          pixel_values=pixel_values,
          vision_grid=vision_grid,
          padding_mask=runtime_lib.make_process_global_array(
              actor_mesh,
              encoded.input_mask,
              batch_axis=0,
              dtype=np.bool_,
          ),
      )
    # The actor result is one global process-major batch. Select this
    # process's source rows so the existing per-process rollout CSV remains
    # aligned before its final host gather.
    trainer_global = np.asarray(
        multihost_utils.process_allgather(trainer_logps, tiled=True),
        dtype=np.float32,
    )
    local_rows = hi - lo
    process_lo = jax.process_index() * local_rows
    trainer_rows.append(
        trainer_global[process_lo:process_lo + local_rows]
    )
    rollout_rows.append(data_lib.align_completion_logps(
        output.logprobs[lo:hi], encoded.completion_mask
    ))
    mask_rows.append(np.asarray(encoded.completion_mask[:, 1:], dtype=bool))
    token_rows.append(np.asarray(encoded.input_tokens[:, 1:], dtype=np.int32))

  trainer_local = np.concatenate(trainer_rows, axis=0)
  rollout_local = np.concatenate(rollout_rows, axis=0)
  mask_local = np.concatenate(mask_rows, axis=0)
  tokens_local = np.concatenate(token_rows, axis=0)

  # Shapes are fixed by max_seq_len and the per-host completion count, so a
  # host collective can assemble every token on process zero without padding.
  trainer_all = np.asarray(multihost_utils.process_allgather(trainer_local))
  rollout_all = np.asarray(multihost_utils.process_allgather(rollout_local))
  mask_all = np.asarray(multihost_utils.process_allgather(mask_local))
  tokens_all = np.asarray(multihost_utils.process_allgather(tokens_local))

  if jax.process_index() != 0:
    logger.info(
        '[logprob-parity] process %d complete; no parameters updated',
        jax.process_index(),
    )
    return

  delta_all = rollout_all - trainer_all
  delta = delta_all[mask_all]
  ratios = np.exp(delta.astype(np.float64))
  output_dir = Path(config.logprob_parity_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  csv_path = output_dir / 'token_logprob_parity.csv'
  with csv_path.open('w', newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=(
        'process_index', 'local_completion_index', 'global_completion_index',
        'prompt_index', 'generation_index', 'completion_token_index',
        'teacher_forcing_index', 'token_id', 'rollout_logp', 'trainer_logp',
        'delta', 'importance_ratio',
    ))
    writer.writeheader()
    for process_index in range(jax.process_count()):
      for completion_index in range(num_completions):
        positions = np.flatnonzero(mask_all[process_index, completion_index])
        for completion_token_index, position in enumerate(positions):
          rollout_logp = float(rollout_all[process_index, completion_index, position])
          trainer_logp = float(trainer_all[process_index, completion_index, position])
          token_delta = rollout_logp - trainer_logp
          writer.writerow({
              'process_index': process_index,
              'local_completion_index': completion_index,
              'global_completion_index': (
                  process_index * num_completions + completion_index
              ),
              'prompt_index': completion_index // config.num_generations,
              'generation_index': completion_index % config.num_generations,
              'completion_token_index': completion_token_index,
              'teacher_forcing_index': int(position),
              'token_id': int(tokens_all[process_index, completion_index, position]),
              'rollout_logp': rollout_logp,
              'trainer_logp': trainer_logp,
              'delta': token_delta,
              'importance_ratio': float(np.exp(token_delta)),
          })

  summary = {
      'status': 'complete',
      'parameters_updated': False,
      'rollout_engine': config.rollout_engine,
      'process_count': jax.process_count(),
      'local_completions': num_completions,
      'global_completions': num_completions * jax.process_count(),
      'valid_completion_tokens': int(mask_all.sum()),
      'delta_rollout_minus_trainer': _summary(delta),
      'absolute_delta': _summary(np.abs(delta)),
      'importance_ratio': _summary(ratios),
      'fraction_abs_delta_gt_1e-4': float(np.mean(np.abs(delta) > 1e-4)),
      'fraction_abs_delta_gt_1e-3': float(np.mean(np.abs(delta) > 1e-3)),
      'fraction_abs_delta_gt_1e-2': float(np.mean(np.abs(delta) > 1e-2)),
      'csv': str(csv_path),
  }
  summary_path = output_dir / 'summary.json'
  summary_path.write_text(
      json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8'
  )
  logger.info(
      '[logprob-parity] complete tokens=%d delta_mean=%.6g '
      'delta_abs_p99=%.6g delta_abs_max=%.6g ratio=[%.6g, %.6g] '
      'csv=%s summary=%s; no parameters updated',
      delta.size, float(np.mean(delta)), float(np.quantile(np.abs(delta), 0.99)),
      float(np.max(np.abs(delta))), float(np.min(ratios)),
      float(np.max(ratios)), csv_path, summary_path,
  )
