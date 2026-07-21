#!/usr/bin/env python3
"""Resumable ChartQA/DocVQA pass@k evaluation with vanilla or vLLM rollout.

This intentionally bypasses lmms-eval's vLLM model adapter. It restores the
actor parameter subtree from a full-state GRPO Orbax checkpoint directly into
either the training ``Qwen3VLVanillaRollout`` / ``Qwen3VLSampler`` stack or
Tunix's in-process vLLM/JAX rollout with mapped actor-weight synchronization.
"""

from __future__ import annotations

import argparse
from concurrent import futures
import dataclasses
import glob
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Mapping, Sequence

import datasets
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from tunix.rl.rollout import base_rollout

from qwen3vl import chartqa_passk
from qwen3vl import docvqa_passk
from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.train_example import resolve_model_dir
from qwen3vl.utils import load_processor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CHARTQA_SYSTEM_PROMPT = (
    'You are given a chart image and a question about it. Think step by '
    'step inside <think>...</think> tags, then give only the final answer '
    'inside <answer>...</answer> tags.'
)
# Backward-compatible name used by the ChartQA contract tests and viewers.
SYSTEM_PROMPT = CHARTQA_SYSTEM_PROMPT
DOCVQA_SYSTEM_PROMPT = (
    'You are given a document image and a question about it. Think step by '
    'step inside <think>...</think> tags, then give only the final answer '
    'inside <answer>...</answer> tags.'
)


def _task_module(task: str):
  if task == 'chartqa':
    return chartqa_passk
  if task == 'docvqa':
    return docvqa_passk
  raise ValueError(f'unsupported evaluation task {task!r}.')


def _run_gcloud(
    args: list[str], *, capture: bool = False
) -> subprocess.CompletedProcess:
  return subprocess.run(
      ['gcloud', 'storage', *args],
      check=False,
      text=True,
      stdout=subprocess.PIPE if capture else None,
      stderr=subprocess.PIPE if capture else None,
  )


def _gcs_exists(uri: str) -> bool:
  return _run_gcloud(['ls', uri], capture=True).returncode == 0


def _upload_file(local_path: Path, uri: str) -> None:
  result = _run_gcloud(['cp', str(local_path), uri], capture=True)
  if result.returncode:
    raise RuntimeError(
        f'gcloud upload failed for {local_path} -> {uri}: {result.stderr}'
    )


def _download_text(uri: str) -> str:
  result = _run_gcloud(['cat', uri], capture=True)
  if result.returncode:
    raise RuntimeError(f'gcloud cat failed for {uri}: {result.stderr}')
  return result.stdout


def _json_dump(path: Path, value: Any) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + '.tmp')
  with tmp.open('w', encoding='utf-8') as f:
    json.dump(value, f, indent=2, sort_keys=True)
    f.write('\n')
  os.replace(tmp, path)


def _render_prompt(processor, question: str, task: str = 'chartqa') -> str:
  system_prompt = (
      CHARTQA_SYSTEM_PROMPT if task == 'chartqa' else DOCVQA_SYSTEM_PROMPT
  )
  return processor.apply_chat_template(
      [
          {'role': 'system', 'content': system_prompt},
          {
              'role': 'user',
              'content': [
                  {'type': 'image'},
                  {'type': 'text', 'text': question},
              ],
          },
      ],
      tokenize=False,
      add_generation_prompt=True,
  )


def _metadata_tree(manager: ocp.CheckpointManager, step: int):
  metadata = manager.item_metadata(step)
  # CheckpointManager may expose a single PyTree checkpoint either directly
  # or through Orbax's Composite(default=...) wrapper. The latter is the
  # on-disk layout produced by qwen3vl.grpo (step/default/_METADATA). If we
  # fail to unwrap it, a full train-state checkpoint is misclassified as a
  # legacy model-only checkpoint and restore targets the wrong tree root.
  if isinstance(metadata, Mapping) and 'default' in metadata:
    metadata = metadata['default']
  return getattr(metadata, 'tree', metadata)


def _is_full_state_metadata(metadata_tree) -> bool:
  return isinstance(metadata_tree, Mapping) and 'model' in metadata_tree


def _is_full_state_checkpoint(
    manager: ocp.CheckpointManager, step: int
) -> bool:
  """Detects the model subtree in both registered and default-item saves."""
  if _is_full_state_metadata(_metadata_tree(manager, step)):
    return True

  # A manager opened without an explicit default-item handler may intentionally
  # omit that item's metadata from item_metadata(). Read the authoritative
  # PyTree metadata written beside the OCDBT data instead. Full train-state
  # checkpoints have flattened keys beginning with ('model', ...), whereas
  # legacy model-only checkpoints begin directly with ('embedder', ...), etc.
  metadata_path = manager.directory / str(step) / 'default' / '_METADATA'
  try:
    payload = json.loads(metadata_path.read_text())
  except (OSError, ValueError, AttributeError):
    return False
  tree_metadata = payload.get('tree_metadata', {})
  return any(
      str(flat_key).startswith("('model',") for flat_key in tree_metadata
  )


def _restore_model_state(
    manager: ocp.CheckpointManager,
    step: int,
    abstract_model_state,
):
  """Restores the actor subtree from full-state or legacy model-only saves."""
  full_state = _is_full_state_checkpoint(manager, step)
  logger.info('[step %d] checkpoint full_state=%s', step, full_state)
  target = {'model': abstract_model_state} if full_state else abstract_model_state
  restore_args = ocp.checkpoint_utils.construct_restore_args(target=target)
  restored = manager.restore(
      step,
      args=ocp.args.PyTreeRestore(
          item=target,
          restore_args=restore_args,
          partial_restore=full_state,
      ),
  )
  return restored['model'] if full_state else restored


def _block_until_ready(tree) -> None:
  for leaf in jax.tree.leaves(tree):
    block = getattr(leaf, 'block_until_ready', None)
    if block is not None:
      block()
  jax.effects_barrier()


def _local_rollout_mesh(device_index: int = 0) -> jax.sharding.Mesh:
  # This is the active training run's QWEN3VL_ROLLOUT_FSDP=0 behavior.
  devices = jax.local_devices()
  if not 0 <= device_index < len(devices):
    raise ValueError(
        f'local device index {device_index} is outside [0, {len(devices)}).'
    )
  device = devices[device_index]
  return jax.sharding.Mesh(
      np.asarray([device], dtype=object).reshape((1, 1)), ('fsdp', 'tp')
  )


def _local_vllm_mesh() -> jax.sharding.Mesh:
  """Uses every local TPU as one host-local tensor-parallel vLLM engine."""
  devices = np.asarray(jax.local_devices(), dtype=object)
  if not devices.size:
    raise ValueError('vLLM requires at least one local device.')
  return jax.sharding.Mesh(
      devices.reshape((1, int(devices.size))), ('fsdp', 'tp')
  )


def _create_scalar_rollout_lanes(
    model: model_lib.Qwen3VL,
    processor,
    cache_size: int,
    lane_count: int,
    lane_processors: Sequence[Any] | None = None,
) -> tuple[list[qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout], list[Any]]:
  """Replicates one loaded model into independent batch-one device lanes.

  Safetensors and checkpoint metadata are read only for ``model``. Its NNX
  graph is reused and its array state is copied directly to one local TPU per
  lane. Each returned rollout therefore compiles and executes an invariant
  batch-one graph, avoiding the batch-shaped numerical changes observed with
  tensor batching while still allowing concurrent candidate generation.
  """
  devices = list(jax.local_devices())
  if lane_count < 1:
    raise ValueError('scalar rollout lane count must be positive.')
  if lane_count > len(devices):
    raise ValueError(
        f'requested {lane_count} scalar lanes but only {len(devices)} local '
        'devices are available.'
    )
  if lane_processors is None:
    if lane_count > 1:
      raise ValueError(
          'multiple scalar lanes require independent lane processors.'
      )
    lane_processors = [processor] * lane_count
  else:
    lane_processors = list(lane_processors)
    if len(lane_processors) != lane_count:
      raise ValueError('lane processor count must equal scalar lane count.')
  graphdef = nnx.graphdef(model)
  source_state = nnx.state(model)
  rollouts = []
  lane_devices = devices[:lane_count]
  for lane_index, (device, lane_processor) in enumerate(
      zip(lane_devices, lane_processors)
  ):
    lane_state = jax.device_put(
        source_state, jax.sharding.SingleDeviceSharding(device)
    )
    lane_model = nnx.merge(graphdef, lane_state)
    rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
        model=lane_model,
        processor=lane_processor,
        cache_config_or_size=cache_size,
    )
    rollouts.append(rollout)
    logger.info(
        '[scalar-lane] created lane=%d device=%s batch_size=1',
        lane_index,
        device,
    )
  _block_until_ready([
      nnx.state(rollout.model(), nnx.Param) for rollout in rollouts
  ])
  return rollouts, lane_devices


def _sync_scalar_rollout_lanes(
    rollouts: Sequence[qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout],
    lane_devices: Sequence[Any],
    restored_state,
) -> None:
  """Copies one restored checkpoint state to every local scalar lane."""
  if len(rollouts) != len(lane_devices):
    raise ValueError('rollout lane/device cardinality mismatch.')
  for rollout, device in zip(rollouts, lane_devices):
    lane_state = jax.device_put(
        restored_state, jax.sharding.SingleDeviceSharding(device)
    )
    rollout.update_params(lane_state)
  _block_until_ready([
      nnx.state(rollout.model(), nnx.Param) for rollout in rollouts
  ])


def _generate_scalar_lane(
    rollout: qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout,
    prompt: str,
    image,
    rollout_config: base_rollout.RolloutConfig,
    seed: int,
) -> base_rollout.RolloutOutput:
  """Runs one classic scalar-seed, batch-one rollout on one device lane."""
  lane_config = dataclasses.replace(rollout_config, seed=seed)
  # PIL and HuggingFace image processors are not guaranteed to be safe when
  # several threads operate on the same lazy image object. Give every lane an
  # independent image backing store; the 512x512 copy is negligible beside a
  # model forward and prevents rare prompt-token divergence across lanes.
  lane_image = image.copy() if hasattr(image, 'copy') else image
  return rollout.generate(
      prompts=[prompt], rollout_config=lane_config, images=[lane_image]
  )


def _generate_with_scalar_lanes(
    rollouts: Sequence[qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout],
    prompt: str,
    image,
    rollout_config: base_rollout.RolloutConfig,
    candidate_indices: Sequence[int],
    checkpoint_step: int,
    doc_id: int,
) -> list[tuple[int, int, base_rollout.RolloutOutput]]:
  """Dispatches scalar candidates concurrently and preserves input order."""
  if len(candidate_indices) > len(rollouts):
    raise ValueError('candidate group is larger than the scalar lane count.')
  seeds = [
      chartqa_passk.candidate_seed(checkpoint_step, doc_id, candidate_index)
      for candidate_index in candidate_indices
  ]
  with futures.ThreadPoolExecutor(max_workers=len(candidate_indices)) as pool:
    pending = [
        pool.submit(
            _generate_scalar_lane,
            rollouts[lane_index],
            prompt,
            image,
            rollout_config,
            seed,
        )
        for lane_index, seed in enumerate(seeds)
    ]
    outputs = [future.result() for future in pending]
  return list(zip(candidate_indices, seeds, outputs))


def _dataset_split_name(item: dict[str, Any]) -> str:
  value = item['human_or_machine']
  if isinstance(value, str):
    return 'human' if value == 'human' else 'augmented'
  return 'human' if int(value) == 0 else 'augmented'


def _task_item(item: dict[str, Any], task: str):
  if task == 'chartqa':
    return (
        str(item['query']),
        list(item['label']),
        _dataset_split_name(item),
        None,
    )
  return (
      str(item['question']),
      list(item['answers']),
      'validation',
      item.get('questionId'),
  )


def _prepare_image(image, image_size: int, image_long_edge: int = 0):
  """Converts to RGB and optionally preserves aspect ratio at higher res."""
  image = image.convert('RGB')
  if image_long_edge > 0:
    width, height = image.size
    scale = image_long_edge / max(width, height)
    # Qwen3-VL uses 16px patches with 2x spatial merging. Multiples of 32
    # avoid processor-side shape surprises while preserving document aspect.
    resized_width = max(32, int(round(width * scale / 32)) * 32)
    resized_height = max(32, int(round(height * scale / 32)) * 32)
    return image.resize((resized_width, resized_height))
  return image.resize((image_size, image_size))


def _validate_rollout_output(
    output: base_rollout.RolloutOutput,
    expected_count: int,
    prompt_length: int,
) -> None:
  """Cardinality checks mirrored from GRPOLearner evaluation."""
  if len(output.text) != expected_count:
    raise ValueError(
        f'rollout text count {len(output.text)} != prompts {expected_count}.'
    )
  if len(output.tokens) != expected_count:
    raise ValueError(
        f'rollout token count {len(output.tokens)} != prompts {expected_count}.'
    )
  if output.left_padded_prompt_tokens.shape != (
      expected_count,
      prompt_length,
  ):
    raise ValueError(
        'left-padded prompt shape '
        f'{output.left_padded_prompt_tokens.shape} != '
        f'{(expected_count, prompt_length)}.'
    )


def _make_rollout_config(args) -> base_rollout.RolloutConfig:
  return base_rollout.RolloutConfig(
      max_tokens_to_generate=args.max_new_tokens,
      max_prompt_length=args.prompt_length,
      temperature=args.temperature,
      top_p=args.top_p,
      top_k=None,
  )


def _make_vllm_engine_config(args, model_dir: str) -> base_rollout.RolloutConfig:
  """Builds the engine configuration proven by qwen3vl.grpo's vLLM path."""
  return base_rollout.RolloutConfig(
      max_tokens_to_generate=args.max_new_tokens,
      max_prompt_length=args.prompt_length,
      temperature=args.temperature,
      top_p=args.top_p,
      top_k=None,
      tensor_parallel_size=len(jax.local_devices()),
      data_parallel_size=1,
      rollout_vllm_model_version=model_dir,
      rollout_vllm_hf_config_path=model_dir,
      rollout_vllm_tpu_backend_type='jax',
      rollout_vllm_init_with_random_weights=True,
      rollout_vllm_hbm_utilization=args.vllm_hbm_utilization,
      rollout_vllm_max_num_seqs=args.vllm_max_num_seqs,
      rollout_vllm_max_num_batched_tokens=args.vllm_max_num_batched_tokens,
  )


def _evaluate_document(
    *,
    rollout: qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout | None = None,
    rollouts: Sequence[
        qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout
    ] | None = None,
    rollout_config: base_rollout.RolloutConfig,
    processor,
    item: dict[str, Any],
    doc_id: int,
    checkpoint_step: int,
    num_candidates: int,
    image_size: int,
    candidate_batch_size: int = 1,
    rollout_engine: str = 'vanilla',
    sampling_seeds_supported: bool = True,
    task: str = 'chartqa',
    image_long_edge: int = 0,
) -> dict:
  if candidate_batch_size < 1:
    raise ValueError('candidate_batch_size must be positive.')
  if rollouts is None:
    if rollout is None:
      raise ValueError('one rollout or a sequence of rollouts is required.')
    rollouts = [rollout]
  elif rollout is not None:
    raise ValueError('pass either rollout or rollouts, not both.')
  rollouts = list(rollouts)
  if not rollouts:
    raise ValueError('at least one rollout lane is required.')
  if len(rollouts) > 1 and candidate_batch_size != 1:
    raise ValueError(
        'scalar rollout lanes require candidate_batch_size=1; tensor batching '
        'and scalar lane parallelism are mutually exclusive.'
    )
  question, labels, split, question_id = _task_item(item, task)
  image = _prepare_image(item['image'], image_size, image_long_edge)
  prompt = _render_prompt(processor, question, task)
  candidates = []
  prompt_token_ids = None
  decoded = []
  pad_id = rollouts[0].pad_id()
  eos_id = rollouts[0].eos_id()

  for lane in rollouts[1:]:
    if lane.pad_id() != pad_id or lane.eos_id() != eos_id:
      raise ValueError('rollout lanes disagree on pad/eos token ids.')

  # Equivalent ordering to Tunix's np.repeat(prompt, G): all candidates for a
  # prompt remain contiguous. Per-row seeds preserve retry determinism even
  # when several candidates share one TPU generation call.
  generation_group_size = (
      len(rollouts) if len(rollouts) > 1 else candidate_batch_size
  )
  for batch_start in range(0, num_candidates, generation_group_size):
    batch_stop = min(batch_start + generation_group_size, num_candidates)
    candidate_indices = list(range(batch_start, batch_stop))
    if len(rollouts) > 1:
      generated_rows = []
      for candidate_index, candidate_seed, output in _generate_with_scalar_lanes(
          rollouts,
          prompt,
          image,
          rollout_config,
          candidate_indices,
          checkpoint_step,
          doc_id,
      ):
        _validate_rollout_output(
            output, 1, rollout_config.max_prompt_length
        )
        generated_rows.append((candidate_index, candidate_seed, output, 0))
    else:
      row_seeds = [
          chartqa_passk.candidate_seed(
              checkpoint_step, doc_id, candidate_index
          )
          for candidate_index in candidate_indices
      ]
      batch_config = dataclasses.replace(rollout_config, seed=row_seeds[0])
      generate_kwargs = {}
      if sampling_seeds_supported and len(candidate_indices) > 1:
        generate_kwargs['row_seeds'] = row_seeds
      generate_start = time.perf_counter()
      output = rollouts[0].generate(
          prompts=[prompt] * len(candidate_indices),
          rollout_config=batch_config,
          images=[image] * len(candidate_indices),
          **generate_kwargs,
      )
      logger.info(
          '[eval-generate] engine=%s batch=%d elapsed_sec=%.3f',
          rollout_engine,
          len(candidate_indices),
          time.perf_counter() - generate_start,
      )
      _validate_rollout_output(
          output, len(candidate_indices), rollout_config.max_prompt_length
      )
      generated_rows = [
          (candidate_index, candidate_seed, output, row_index)
          for row_index, (candidate_index, candidate_seed) in enumerate(
              zip(candidate_indices, row_seeds)
          )
      ]
    for candidate_index, candidate_seed, output, row_index in generated_rows:
      terminated_values = getattr(output, 'terminated', None)
      raw_tokens = [
          int(x) for x in np.asarray(output.tokens[row_index]).reshape(-1)
      ]
      # Qwen3VLSampler already strips EOS/pad. Right-padding here is solely the
      # Tunix-compatible metric/storage shape check; raw tokens stay untouched.
      padded = chartqa_passk.right_pad_completion_tokens(
          raw_tokens, rollout_config.max_tokens_to_generate, pad_id
      )
      if len(padded) != rollout_config.max_tokens_to_generate:
        raise AssertionError('right-padded completion has the wrong length.')
      if terminated_values is None:
        _, terminated = chartqa_passk.trim_completion_tokens(
            raw_tokens, pad_id, eos_id
        )
      else:
        terminated = bool(terminated_values[row_index])
      text = output.text[row_index]
      decoded.append(text)
      current_prompt_ids = [
          int(x)
          for x in np.asarray(
              output.left_padded_prompt_tokens[row_index]
          ).reshape(-1)
      ]
      if prompt_token_ids is None:
        prompt_token_ids = current_prompt_ids
      elif prompt_token_ids != current_prompt_ids:
        raise ValueError('prompt token ids changed across pass@k candidates.')
      candidates.append({
          'candidate_index': candidate_index,
          'trajectory_id': f'{doc_id}_{candidate_index}',
          # ``seed`` remains as a backward-compatible trajectory identifier.
          # vLLM/JAX rejects per-request seeds, so it is explicitly marked as
          # requested-but-not-applied instead of implying retry-identical RNG.
          'seed': int(candidate_seed),
          'sampling_seed_applied': sampling_seeds_supported,
          'text': text,
          'completion_token_ids': raw_tokens,
          'token_count': len(raw_tokens),
          'terminated': terminated,
          'truncated': (
              not terminated
              and len(raw_tokens) >= rollout_config.max_tokens_to_generate
          ),
      })

  if task == 'chartqa':
    standard, strict = chartqa_passk.score_completions(decoded, labels)
    for candidate, standard_value, strict_value in zip(
        candidates, standard, strict
    ):
      candidate['standard_correct'] = standard_value
      candidate['train_strict_correct'] = strict_value
    metrics = chartqa_passk.document_metrics(standard, strict)
  else:
    scores = [docvqa_passk.anls_score(text, labels) for text in decoded]
    for candidate, score in zip(candidates, scores):
      candidate['parsed_answer'] = docvqa_passk.extract_answer(
          candidate['text']
      )
      candidate['anls_score'] = score
      candidate['correct'] = score > 0.0
    metrics = docvqa_passk.document_metrics(scores)
  result = {
      'task': task,
      'checkpoint_step': checkpoint_step,
      'doc_id': doc_id,
      'split': split,
      'question': question,
      'labels': labels,
      'answers': labels,
      'prompt': prompt,
      'left_padded_prompt_token_ids': prompt_token_ids,
      'metrics': metrics,
      'candidates': candidates,
  }
  if question_id is not None:
    result['question_id'] = question_id
  return result


def _shard_prefix(gcs_output: str, step: int, shard_id: int) -> str:
  return f'{gcs_output.rstrip("/")}/step_{step:04d}/shard_{shard_id:05d}'


def _has_current_metric_semantics(
    summary: Mapping[str, Any], task: str = 'chartqa'
) -> bool:
  return summary.get('metric_semantics') == _task_module(task).METRIC_SEMANTICS


def _rescore_completed_shard(
    *, prefix: str, local_root: Path, checkpoint_step: int, shard_id: int,
    task: str = 'chartqa'
) -> None:
  """Rewrites an old completed shard without regenerating its candidates."""
  old_summary = json.loads(_download_text(f'{prefix}/summary.json'))
  task_helpers = _task_module(task)
  documents = [
      task_helpers.rescore_document(json.loads(line))
      for line in _download_text(f'{prefix}/results.jsonl').splitlines()
      if line.strip()
  ]
  summary = dict(old_summary)
  summary.update(task_helpers.aggregate_documents(documents))
  summary['metric_semantics'] = task_helpers.METRIC_SEMANTICS

  shard_dir = (
      local_root
      / f'step_{checkpoint_step:04d}'
      / f'shard_{shard_id:05d}'
  )
  shard_dir.mkdir(parents=True, exist_ok=True)
  results_path = shard_dir / 'results.jsonl'
  with results_path.open('w', encoding='utf-8') as f:
    for document in documents:
      f.write(json.dumps(document, ensure_ascii=False) + '\n')
  summary_path = shard_dir / 'summary.json'
  _json_dump(summary_path, summary)
  _upload_file(results_path, f'{prefix}/results.jsonl')
  _upload_file(summary_path, f'{prefix}/summary.json')
  logger.info(
      '[step %d shard %d] rescored with metric_semantics=%s',
      checkpoint_step,
      shard_id,
      task_helpers.METRIC_SEMANTICS,
  )


def _evaluate_shard(
    *,
    args,
    dataset,
    rollouts,
    rollout_config,
    processor,
    checkpoint_step: int,
    shard_id: int,
    local_root: Path,
) -> None:
  task = getattr(args, 'task', 'chartqa')
  task_helpers = _task_module(task)
  prefix = _shard_prefix(args.gcs_output, checkpoint_step, shard_id)
  if _gcs_exists(f'{prefix}/_SUCCESS'):
    summary = json.loads(_download_text(f'{prefix}/summary.json'))
    if _has_current_metric_semantics(summary, task):
      logger.info(
          '[step %d shard %d] already complete', checkpoint_step, shard_id
      )
      return
    _rescore_completed_shard(
        prefix=prefix,
        local_root=local_root,
        checkpoint_step=checkpoint_step,
        shard_id=shard_id,
        task=task,
    )
    return
  doc_ids = task_helpers.shard_doc_ids(
      len(dataset), args.total_shards, shard_id
  )
  shard_dir = local_root / f'step_{checkpoint_step:04d}' / f'shard_{shard_id:05d}'
  shard_dir.mkdir(parents=True, exist_ok=True)
  results_path = shard_dir / 'results.jsonl'
  documents = []
  with results_path.open('w', encoding='utf-8') as f:
    for doc_id in doc_ids:
      document = _evaluate_document(
          rollouts=rollouts,
          rollout_config=rollout_config,
          processor=processor,
          item=dataset[doc_id],
          doc_id=doc_id,
          checkpoint_step=checkpoint_step,
          num_candidates=args.num_candidates,
          image_size=args.image_size,
          candidate_batch_size=args.candidate_batch_size,
          rollout_engine=args.rollout_engine,
          sampling_seeds_supported=args.rollout_engine == 'vanilla',
          task=task,
          image_long_edge=args.image_long_edge,
      )
      documents.append(document)
      f.write(json.dumps(document, ensure_ascii=False) + '\n')
      f.flush()
  summary = task_helpers.aggregate_documents(documents)
  summary.update({
      'task': task,
      'metric_semantics': task_helpers.METRIC_SEMANTICS,
      'checkpoint_step': checkpoint_step,
      'shard_id': shard_id,
      'total_shards': args.total_shards,
      'num_candidates': args.num_candidates,
      'doc_ids': doc_ids,
      'rollout_config': {
          'rollout_engine': args.rollout_engine,
          'max_tokens_to_generate': rollout_config.max_tokens_to_generate,
          'max_prompt_length': rollout_config.max_prompt_length,
          'temperature': rollout_config.temperature,
          'top_p': rollout_config.top_p,
          'top_k': rollout_config.top_k,
          'cache_size': args.cache_size,
          'image_size': args.image_size,
          'image_long_edge': args.image_long_edge,
          'rollout_batch_size': args.candidate_batch_size,
          'scalar_rollout_lanes': args.scalar_rollout_lanes,
          'sampling_seeds_supported': args.rollout_engine == 'vanilla',
          'vllm_hbm_utilization': (
              args.vllm_hbm_utilization
              if args.rollout_engine == 'vllm'
              else None
          ),
      },
  })
  summary_path = shard_dir / 'summary.json'
  _json_dump(summary_path, summary)
  _upload_file(results_path, f'{prefix}/results.jsonl')
  _upload_file(summary_path, f'{prefix}/summary.json')
  success_path = shard_dir / '_SUCCESS'
  success_path.write_text('ok\n', encoding='utf-8')
  _upload_file(success_path, f'{prefix}/_SUCCESS')
  logger.info(
      '[step %d shard %d] complete documents=%d completions=%d',
      checkpoint_step,
      shard_id,
      len(documents),
      len(documents) * args.num_candidates,
  )


def _wait_and_merge(args, checkpoint_step: int, local_root: Path) -> None:
  task_helpers = _task_module(args.task)
  deadline = time.monotonic() + args.merge_timeout_sec
  step_prefix = f'{args.gcs_output.rstrip("/")}/step_{checkpoint_step:04d}'
  while True:
    marker_result = _run_gcloud(
        ['ls', f'{step_prefix}/shard_*/_SUCCESS'], capture=True
    )
    complete = (
        len([line for line in marker_result.stdout.splitlines() if line.strip()])
        if marker_result.returncode == 0
        else 0
    )
    summaries = []
    if complete == args.total_shards:
      for shard_id in range(args.total_shards):
        uri = (
            f'{_shard_prefix(args.gcs_output, checkpoint_step, shard_id)}'
            '/summary.json'
        )
        summaries.append(json.loads(_download_text(uri)))
      if all(
          _has_current_metric_semantics(summary, args.task)
          for summary in summaries
      ):
        break
    if time.monotonic() >= deadline:
      raise TimeoutError(
          f'only {complete}/{args.total_shards} shards completed for '
          f'checkpoint {checkpoint_step}.'
      )
    logger.info(
        '[step %d merge] waiting: %d/%d shards complete',
        checkpoint_step,
        complete,
        args.total_shards,
    )
    time.sleep(args.merge_poll_sec)

  merged = task_helpers.merge_aggregate_summaries(summaries)
  merged.update({
      'task': args.task,
      'metric_semantics': task_helpers.METRIC_SEMANTICS,
      'checkpoint_step': checkpoint_step,
      'total_shards': args.total_shards,
      'num_candidates': args.num_candidates,
  })
  expected_completions = len(merged['doc_ids']) * args.num_candidates
  expected_doc_ids = list(range(args.expected_num_documents))
  if merged['doc_ids'] != expected_doc_ids:
    missing = sorted(set(expected_doc_ids).difference(merged['doc_ids']))
    extra = sorted(set(merged['doc_ids']).difference(expected_doc_ids))
    raise ValueError(
        'merged document ids do not exactly cover the dataset: '
        f'missing={missing[:20]} extra={extra[:20]}.'
    )
  if len(merged['doc_ids']) != len(set(merged['doc_ids'])):
    raise ValueError('merged output contains duplicate document ids.')
  if merged['num_completions'] != expected_completions:
    raise ValueError(
        f'merged completions {merged["num_completions"]} != '
        f'expected {expected_completions}.'
    )
  merged_path = local_root / f'step_{checkpoint_step:04d}' / 'merged_results.json'
  _json_dump(merged_path, merged)
  _upload_file(merged_path, f'{step_prefix}/merged_results.json')
  success_path = merged_path.with_name('_SUCCESS')
  success_path.write_text('ok\n', encoding='utf-8')
  _upload_file(success_path, f'{step_prefix}/_SUCCESS')
  logger.info(
      '[step %d merge] complete documents=%d completions=%d',
      checkpoint_step,
      merged['num_documents'],
      merged['num_completions'],
  )


def _parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--task', choices=('chartqa', 'docvqa'), default='chartqa')
  parser.add_argument('--checkpoint-dir', required=True)
  parser.add_argument('--checkpoint-steps', default='224,448,672,896,1120')
  parser.add_argument(
      '--base-model-only',
      action='store_true',
      help=(
          'Evaluate the untouched safetensors loaded from --model-dir as '
          'synthetic checkpoint step 0; no Orbax state is restored.'
      ),
  )
  parser.add_argument('--model-dir', required=True)
  parser.add_argument('--model-size', default='8b')
  parser.add_argument('--dataset', default='HuggingFaceM4/ChartQA')
  parser.add_argument('--dataset-config', default=None)
  parser.add_argument(
      '--dataset-files',
      default=None,
      help='Optional local parquet glob; avoids a Hub metadata request.',
  )
  parser.add_argument('--dataset-split', default='test')
  parser.add_argument('--gcs-output', required=True)
  parser.add_argument('--local-output', default=None)
  parser.add_argument('--worker-index', type=int, required=True)
  parser.add_argument('--worker-count', type=int, default=8)
  parser.add_argument('--total-shards', type=int, default=256)
  parser.add_argument('--shard-stop', type=int, default=None)
  parser.add_argument('--num-candidates', type=int, default=64)
  parser.add_argument('--candidate-batch-size', type=int, default=1)
  parser.add_argument('--scalar-rollout-lanes', type=int, default=1)
  parser.add_argument(
      '--rollout-engine', choices=('vanilla', 'vllm'), default='vanilla'
  )
  parser.add_argument('--vllm-hbm-utilization', type=float, default=0.5)
  parser.add_argument('--vllm-max-num-seqs', type=int, default=16)
  parser.add_argument('--vllm-max-num-batched-tokens', type=int, default=16384)
  parser.add_argument('--max-new-tokens', type=int, default=128)
  parser.add_argument('--prompt-length', type=int, default=768)
  parser.add_argument('--cache-size', type=int, default=1536)
  parser.add_argument('--image-size', type=int, default=512)
  parser.add_argument(
      '--image-long-edge', type=int, default=0,
      help='If positive, resize the longest edge and preserve aspect ratio.',
  )
  parser.add_argument('--temperature', type=float, default=1.0)
  parser.add_argument('--top-p', type=float, default=0.95)
  parser.add_argument('--merge-on-worker-zero', action='store_true')
  parser.add_argument('--merge-timeout-sec', type=int, default=7 * 24 * 3600)
  parser.add_argument('--merge-poll-sec', type=int, default=60)
  return parser.parse_args()


def _validate_evaluation_steps(steps: list[int], base_model_only: bool) -> None:
  if not steps:
    raise ValueError('at least one checkpoint step is required.')
  if base_model_only and steps != [0]:
    raise ValueError(
        '--base-model-only requires --checkpoint-steps=0 so base results '
        'cannot be confused with a trained checkpoint.'
    )
  if not base_model_only and any(step <= 0 for step in steps):
    raise ValueError('trained checkpoint steps must be positive integers.')


def main() -> None:
  args = _parse_args()
  steps = [int(x) for x in args.checkpoint_steps.split(',') if x]
  _validate_evaluation_steps(steps, args.base_model_only)
  if args.num_candidates < 1 or args.num_candidates > 64:
    raise ValueError('--num-candidates must be in [1, 64].')
  if args.candidate_batch_size < 1:
    raise ValueError('--candidate-batch-size must be positive.')
  if args.candidate_batch_size > args.num_candidates:
    raise ValueError('--candidate-batch-size cannot exceed --num-candidates.')
  if args.scalar_rollout_lanes < 1:
    raise ValueError('--scalar-rollout-lanes must be positive.')
  if args.scalar_rollout_lanes > 1 and args.candidate_batch_size != 1:
    raise ValueError(
        '--scalar-rollout-lanes > 1 requires --candidate-batch-size=1.'
    )
  if args.rollout_engine == 'vllm' and args.scalar_rollout_lanes != 1:
    raise ValueError('--rollout-engine=vllm requires --scalar-rollout-lanes=1.')
  if not 0 < args.vllm_hbm_utilization < 1:
    raise ValueError('--vllm-hbm-utilization must be in (0, 1).')
  if args.prompt_length + args.max_new_tokens > args.cache_size:
    raise ValueError('prompt length + max new tokens exceeds cache size.')
  if args.image_long_edge < 0:
    raise ValueError('--image-long-edge must be non-negative.')
  shard_stop = args.shard_stop or args.total_shards
  if not 0 < shard_stop <= args.total_shards:
    raise ValueError('--shard-stop must be in (0, total-shards].')
  local_root = Path(
      args.local_output
      or tempfile.mkdtemp(prefix=f'{args.task}_eval_rank{args.worker_index}_')
  )
  local_root.mkdir(parents=True, exist_ok=True)

  logger.info(
      'worker=%d/%d steps=%s total_shards=%d shard_stop=%d '
      'candidate_batch_size=%d output=%s',
      args.worker_index,
      args.worker_count,
      steps,
      args.total_shards,
      shard_stop,
      args.candidate_batch_size,
      args.gcs_output,
  )
  logger.info(
      '[rollout] engine=%s scalar_lanes=%d',
      args.rollout_engine,
      args.scalar_rollout_lanes,
  )
  model_dir = resolve_model_dir(args.model_dir)
  processor = load_processor(model_dir)
  if args.dataset_files:
    dataset_files = sorted(glob.glob(args.dataset_files))
    if not dataset_files:
      raise FileNotFoundError(
          f'--dataset-files matched no files: {args.dataset_files}'
      )
    logger.info('[dataset] loading %d local parquet shards', len(dataset_files))
    dataset = datasets.load_dataset(
        'parquet', data_files={args.dataset_split: dataset_files},
        split=args.dataset_split,
    )
  else:
    dataset = datasets.load_dataset(
        args.dataset,
        args.dataset_config or None,
        split=args.dataset_split,
    )
  args.expected_num_documents = len(dataset)
  config = getattr(model_lib.ModelConfig, f'qwen3vl_{args.model_size}')()
  config.remat_config = model_lib.RematConfig.NONE
  mesh = (
      _local_vllm_mesh()
      if args.rollout_engine == 'vllm'
      else _local_rollout_mesh(0)
  )
  with mesh:
    model = params_lib.create_model_from_safe_tensors(
        model_dir, config, mesh=mesh, dtype=jnp.bfloat16
    )
  base_model_state = nnx.state(model, nnx.Param)
  _block_until_ready(base_model_state)
  if args.rollout_engine == 'vllm':
    # Import lazily so the vanilla evaluator remains usable in environments
    # without vLLM. The TPU backend does not accept per-request seeds.
    os.environ.setdefault('TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS', '1')
    from tunix.rl.rollout import vllm_rollout  # pylint: disable=g-import-not-at-top

    engine_config = _make_vllm_engine_config(args, model_dir)
    logger.info(
        '[vllm] initializing tp=%d dp=1 hbm=%.3f max_num_seqs=%d '
        'max_num_batched_tokens=%d',
        len(jax.local_devices()),
        args.vllm_hbm_utilization,
        args.vllm_max_num_seqs,
        args.vllm_max_num_batched_tokens,
    )
    rollouts = [vllm_rollout.VllmRollout(
        model,
        processor.tokenizer,
        cache_config_or_size=args.cache_size,
        mesh=mesh,
        rollout_config=engine_config,
    )]
    lane_devices = []
  else:
    lane_processors = [processor] + [
        load_processor(model_dir)
        for _ in range(args.scalar_rollout_lanes - 1)
    ]
    rollouts, lane_devices = _create_scalar_rollout_lanes(
        model,
        processor,
        args.cache_size,
        args.scalar_rollout_lanes,
        lane_processors=lane_processors,
    )
  rollout_config = _make_rollout_config(args)
  manager = (
      None
      if args.base_model_only
      else ocp.CheckpointManager(directory=args.checkpoint_dir)
  )
  owned_shards = [
      shard_id
      for shard_id in _task_module(args.task).worker_shard_ids(
          args.total_shards, args.worker_index, args.worker_count
      )
      if shard_id < shard_stop
  ]
  try:
    for step in steps:
      step_success = f'{args.gcs_output.rstrip("/")}/step_{step:04d}/_SUCCESS'
      if _gcs_exists(step_success):
        step_prefix = f'{args.gcs_output.rstrip("/")}/step_{step:04d}'
        merged = json.loads(_download_text(f'{step_prefix}/merged_results.json'))
        if _has_current_metric_semantics(merged, args.task):
          logger.info('[step %d] merged output already complete', step)
          continue
        logger.info(
            '[step %d] completed output uses old metric semantics; rescoring',
            step,
        )
      if args.base_model_only:
        logger.info('[step 0] evaluating untouched base-model safetensors')
        restored_state = base_model_state
      else:
        logger.info(
            '[step %d] restoring %s actor params', step, args.rollout_engine
        )
        assert manager is not None
        restored_state = _restore_model_state(
            manager, step, nnx.state(model, nnx.Param)
        )
      if args.rollout_engine == 'vllm':
        rollouts[0].update_params(restored_state)
      else:
        _sync_scalar_rollout_lanes(rollouts, lane_devices, restored_state)
      for shard_id in owned_shards:
        _evaluate_shard(
            args=args,
            dataset=dataset,
            rollouts=rollouts,
            rollout_config=rollout_config,
            processor=processor,
            checkpoint_step=step,
            shard_id=shard_id,
            local_root=local_root,
        )
      if args.merge_on_worker_zero and args.worker_index == 0:
        _wait_and_merge(args, step, local_root)
  finally:
    if manager is not None:
      manager.close()


if __name__ == '__main__':
  main()
