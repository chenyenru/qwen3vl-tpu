#!/usr/bin/env python3
"""Resumable ChartQAPro/ChartQA base-versus-GRPO token-shift evaluation.

Phases are intentionally explicit: import immutable trajectories, score one
base/checkpoint pair on one host-local shard, merge audited shards, and build
the deterministic descriptive report.
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pandas as pd

from datasets import Dataset, load_dataset, load_from_disk

from qwen3vl import chartqapro_passk
from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.grpo import runtime as runtime_lib
from qwen3vl.token_shift import checkpoints as checkpoint_lib
from qwen3vl.token_shift import decoder
from qwen3vl.token_shift import trajectories as trajectory_lib
from qwen3vl.utils import encode_batch, load_processor


BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192)
TOP_KS = (1, 2, 3, 5, 10, 20)


def _task_expected(task: str) -> dict[str, Any]:
  if task == 'chartqapro':
    return {
        'source_documents': trajectory_lib.EXPECTED_HELDOUT_ROWS,
        'trajectories': trajectory_lib.EXPECTED_HELDOUT_ROWS,
        'source_ids_sha256': trajectory_lib.EXPECTED_SOURCE_ID_HASH,
    }
  if task == 'chartqa':
    return {
        'source_documents': trajectory_lib.CHARTQA_EXPECTED_ROWS,
        'trajectories': trajectory_lib.CHARTQA_EXPECTED_TRAJECTORIES,
        'source_ids_sha256': trajectory_lib.CHARTQA_SOURCE_ID_HASH,
    }
  raise ValueError(f'unsupported token-shift task {task!r}.')


def _load_task_dataset(task: str, path: str):
  if task == 'chartqapro':
    return load_from_disk(path)
  if task == 'chartqa':
    dataset = Dataset.from_parquet(path)
    if len(dataset) != trajectory_lib.CHARTQA_EXPECTED_ROWS:
      raise ValueError(
          f'ChartQA parquet has {len(dataset)} rows; expected '
          f'{trajectory_lib.CHARTQA_EXPECTED_ROWS}.'
      )
    return dataset
  raise ValueError(f'unsupported token-shift task {task!r}.')


def _source_document_id(trajectory: Mapping[str, Any]) -> int:
  return int(trajectory.get('source_doc_id', trajectory['doc_id']))


def _sha256(path: Path) -> str:
  return trajectory_lib.sha256_file(path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
  trajectory_lib.write_json(path, value)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
  rows = []
  with path.open(encoding='utf-8') as stream:
    for line_number, line in enumerate(stream, start=1):
      if not line.strip():
        continue
      try:
        value = json.loads(line)
      except json.JSONDecodeError as error:
        raise ValueError(f'invalid JSON at {path}:{line_number}.') from error
      if not isinstance(value, Mapping):
        raise ValueError(f'non-object JSON at {path}:{line_number}.')
      rows.append(dict(value))
  return rows


def _source_revision() -> str:
  configured = os.environ.get('TOKEN_SHIFT_SOURCE_REVISION')
  if configured:
    return configured
  result = subprocess.run(
      ['git', 'rev-parse', 'HEAD'],
      cwd=Path(__file__).resolve().parents[1],
      check=False,
      text=True,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
  )
  return result.stdout.strip() if result.returncode == 0 else 'unknown'


def _model_identity(model_dir: Path) -> dict[str, Any]:
  required = [
      model_dir / 'config.json',
      model_dir / 'model.safetensors.index.json',
      *sorted(model_dir.glob('model-*-of-*.safetensors')),
  ]
  if len(required) != 6 or not all(path.is_file() for path in required):
    raise FileNotFoundError(f'incomplete Qwen3-VL-8B model closure: {required}.')
  return {
      'path': str(model_dir.resolve()),
      'config_sha256': _sha256(required[0]),
      'index_sha256': _sha256(required[1]),
      'weight_sizes': {path.name: path.stat().st_size for path in required[2:]},
  }


def _completion_bucket(length: int) -> int:
  for bucket in BUCKETS:
    if length <= bucket:
      return bucket
  raise ValueError(f'completion length {length} exceeds {BUCKETS[-1]}.')


def _device_tree(value):
  return jax.tree.map(
      lambda leaf: jnp.asarray(leaf) if hasattr(leaf, 'shape') else leaf,
      value,
  )


def _prepare_inputs(
    trajectory: Mapping[str, Any],
    task_document: Mapping[str, Any],
    processor,
    model_config: model_lib.ModelConfig,
    *,
    prompt_length: int,
    image_size: int,
) -> dict[str, Any]:
  task = str(trajectory.get('task', 'chartqapro'))
  source_doc_id = _source_document_id(trajectory)
  if task == 'chartqapro':
    source_id = str(task_document['id'])
    question = chartqapro_passk.render_question(dict(task_document))
    prompt = chartqapro_passk.render_prompt(processor, question)
  elif task == 'chartqa':
    source_id = str(source_doc_id)
    question = str(task_document['query'])
    prompt = trajectory_lib.render_chartqa_prompt(processor, question)
  else:
    raise ValueError(f'unsupported trajectory task {task!r}.')
  if source_id != trajectory['source_id']:
    raise ValueError(f'document {trajectory["doc_id"]} source ID changed.')
  if question != trajectory['question'] or prompt != trajectory['prompt']:
    raise ValueError(f'document {trajectory["doc_id"]} prompt text changed.')
  image_hash = trajectory_lib.data_lib._chart_image_hash(task_document['image'])
  if image_hash != trajectory['image_sha256']:
    raise ValueError(f'document {trajectory["doc_id"]} image hash changed.')
  image = trajectory_lib.data_lib._decode_image(task_document['image'])
  if task == 'chartqa':
    image = image.convert('RGB')
  image = image.resize((image_size, image_size))
  encoded = encode_batch(
      processor,
      [prompt],
      [[image]],
      vcfg=model_config.vision_config,
      max_length=prompt_length,
      padding='max_length',
      truncation=False,
      padding_side='left',
  )
  prompt_tokens = np.asarray(encoded.input_tokens, dtype=np.int32)
  if not np.array_equal(
      prompt_tokens[0], np.asarray(trajectory['prompt_token_ids'], dtype=np.int32)
  ):
    raise ValueError(f'document {trajectory["doc_id"]} prompt tokens changed.')
  return {
      'prompt_tokens': jnp.asarray(prompt_tokens),
      'prompt_positions': jnp.asarray(encoded.positions, dtype=jnp.int32),
      'prompt_mask': jnp.asarray(encoded.input_mask, dtype=jnp.bool_),
      'pixel_values': jnp.asarray(encoded.pixel_values, dtype=jnp.bfloat16),
      'vision_grid': _device_tree(encoded.vision_grid),
  }


def _token_region(pieces: Sequence[str]) -> list[str]:
  regions = []
  state = 'response'
  recent = ''
  for piece in pieces:
    recent = (recent + piece)[-64:]
    if '<think>' in recent:
      state = 'reasoning'
    if '</think>' in recent:
      state = 'between'
    if '<answer>' in recent or '\\boxed{' in recent:
      state = 'answer'
    regions.append(state)
  return regions


def _flatten_metrics(
    metrics: Mapping[str, Any],
    trajectory: Mapping[str, Any],
    processor,
    *,
    checkpoint_step: int,
) -> list[dict[str, Any]]:
  length = int(trajectory['completion_length'])
  arrays = {
      name: np.asarray(value)[0, :length]
      for name, value in metrics.items()
  }
  token_ids = np.asarray(trajectory['completion_token_ids'], dtype=np.int32)
  if token_ids.shape != (length,):
    raise ValueError('completion length and token IDs disagree.')
  token_texts = [str(processor.tokenizer.convert_ids_to_tokens(int(token))) for token in token_ids]
  token_pieces = [
      processor.tokenizer.decode(
          [int(token)],
          skip_special_tokens=False,
          clean_up_tokenization_spaces=False,
      )
      for token in token_ids
  ]
  regions = _token_region(token_pieces)
  rows = []
  for position, token_id in enumerate(token_ids.tolist()):
    row = {
        'task': trajectory.get('task', 'chartqapro'),
        'conditioning_policy': trajectory.get(
            'conditioning_policy', 'lr3e5_checkpoint_40_greedy'
        ),
        'checkpoint_step': checkpoint_step,
        'doc_id': int(trajectory['doc_id']),
        'source_doc_id': _source_document_id(trajectory),
        'source_id': trajectory['source_id'],
        'trajectory_id': trajectory['trajectory_id'],
        'candidate_index': trajectory.get('candidate_index', 0),
        'position': position,
        'normalized_position': (
            position / (length - 1) if length > 1 else 0.0
        ),
        'response_length': length,
        'token_id': token_id,
        'token_text': token_texts[position],
        'token_piece': token_pieces[position],
        'token_region': regions[position],
        'question_type': trajectory['question_type'],
        'relaxed_score': float(trajectory['relaxed_score']),
        'full_correct': bool(trajectory['full_correct']),
        'truncated_response': bool(trajectory['truncated']),
        'prompt_image_sha256': trajectory['prompt_image_sha256'],
    }
    for name in (
        'js_full', 'js_truncated', 'base_entropy', 'grpo_entropy',
        'base_nucleus_size', 'grpo_nucleus_size',
        'base_candidate_covered_mass', 'grpo_candidate_covered_mass',
        'nucleus_covered', 'base_top1_token_id', 'grpo_top1_token_id',
        'top1_changed', 'target_base_probability', 'target_grpo_probability',
        'target_base_logprob', 'target_grpo_logprob',
        'target_base_rank', 'target_grpo_rank',
    ):
      value = arrays[name][position]
      row[name] = value.item() if hasattr(value, 'item') else value
    for rank in range(3):
      row[f'grpo_top{rank + 1}_token_id'] = int(
          arrays['grpo_top_token_ids'][position, rank]
      )
      row[f'grpo_top{rank + 1}_base_probability'] = float(
          arrays['grpo_top_base_probabilities'][position, rank]
      )
      row[f'grpo_top{rank + 1}_base_rank'] = int(
          arrays['grpo_top_base_ranks'][position, rank]
      )
    for index, k in enumerate(TOP_KS):
      row[f'top{k}_overlap'] = float(arrays['topk_overlap'][position, index])
    rows.append(row)
  return rows


def materialize_heldout_command(args: argparse.Namespace) -> None:
  """Materialize the deterministic seed-42 chart-disjoint held-out split."""
  source = load_dataset(
      args.source_dataset,
      split=args.source_split,
      cache_dir=args.dataset_cache,
  )
  train_ids, heldout_ids = trajectory_lib.data_lib.chartqapro_partition_indices(
      source, train_fraction=args.train_fraction, seed=args.split_seed
  )
  if len(source) != 1948 or len(train_ids) != 1559 or len(heldout_ids) != 389:
    raise ValueError(
        'ChartQAPro partition cardinality changed: '
        f'source={len(source)} train={len(train_ids)} heldout={len(heldout_ids)}.'
    )
  ids_hash = trajectory_lib.source_ids_hash(heldout_ids)
  if ids_hash != trajectory_lib.EXPECTED_SOURCE_ID_HASH:
    raise ValueError(f'ChartQAPro held-out source-ID hash changed: {ids_hash}.')
  metadata = {
      'dataset_id': args.source_dataset,
      'dataset_split': args.source_split,
      'source_rows': len(source),
      'train_rows': len(train_ids),
      'heldout_rows': len(heldout_ids),
      'train_fraction': args.train_fraction,
      'split_seed': args.split_seed,
      'heldout_source_ids': heldout_ids,
      'heldout_source_ids_sha256': ids_hash,
  }
  output_dir = Path(args.output_dir)
  metadata_path = output_dir / 'split_metadata.json'
  if not output_dir.exists():
    temporary = output_dir.with_name(f'{output_dir.name}.tmp-{os.getpid()}')
    if temporary.exists():
      raise FileExistsError(f'stale held-out temporary directory: {temporary}.')
    selected = source.select(heldout_ids)
    if 'id' in selected.column_names:
      selected = selected.remove_columns('id')
    selected = selected.add_column('id', [str(value) for value in heldout_ids])
    selected.save_to_disk(str(temporary))
    _write_json(temporary / 'split_metadata.json', metadata)
    os.replace(temporary, output_dir)
  if not metadata_path.is_file():
    raise FileNotFoundError(f'incomplete held-out materialization: {output_dir}.')
  saved_metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
  if saved_metadata != metadata:
    raise ValueError('existing held-out split metadata changed.')
  heldout = load_from_disk(str(output_dir))
  if len(heldout) != 389 or heldout['id'] != [str(value) for value in heldout_ids]:
    raise ValueError('materialized held-out rows or IDs changed.')
  print(json.dumps({
      'status': 'HELDOUT_READY',
      'rows': len(heldout),
      'source_ids_sha256': ids_hash,
      'output': str(output_dir),
  }, sort_keys=True), flush=True)


def import_command(args: argparse.Namespace) -> None:
  result_paths = trajectory_lib.expand_result_paths(args.results)
  documents = trajectory_lib.load_result_documents(result_paths)
  heldout = _load_task_dataset(args.task, args.heldout_dir)
  model_dir = Path(args.model_dir)
  processor = load_processor(str(model_dir))
  config = model_lib.ModelConfig.qwen3vl_8b()
  if args.task == 'chartqapro':
    trajectories, manifest = trajectory_lib.import_trajectories(
        documents,
        heldout,
        processor,
        config,
        checkpoint_step=args.checkpoint_step,
        prompt_length=args.prompt_length,
        image_size=args.image_size,
    )
  else:
    trajectories, manifest = trajectory_lib.import_chartqa_trajectories(
        documents,
        heldout,
        processor,
        config,
        checkpoint_step=args.checkpoint_step,
        prompt_length=args.prompt_length,
        image_size=args.image_size,
    )
  split_audit = None
  if args.task == 'chartqapro' and args.audit_source_dataset:
    source = load_dataset(
        args.source_dataset,
        split=args.source_split,
        cache_dir=args.dataset_cache,
    )
    split_audit = trajectory_lib.audit_chart_disjoint_split(source, heldout)
    if split_audit['heldout_source_ids_sha256'] != trajectory_lib.EXPECTED_SOURCE_ID_HASH:
      raise ValueError('chart-disjoint audit returned the wrong source-ID hash.')
  output_dir = Path(args.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  trajectory_path = output_dir / 'trajectories.jsonl'
  trajectory_lib.write_jsonl(trajectory_path, trajectories)
  manifest.update({
      'source_revision': _source_revision(),
      'input_results': {
          str(path): _sha256(path) for path in result_paths
      },
      'model_identity': _model_identity(model_dir),
      'chart_disjoint_split_audit': split_audit,
      'trajectories_jsonl_sha256': _sha256(trajectory_path),
  })
  _write_json(output_dir / 'import_manifest.json', manifest)
  print(json.dumps({
      'status': 'IMPORTED',
      'task': args.task,
      'source_documents': manifest['num_documents'],
      'trajectories': len(trajectories),
      'tokens': manifest['num_tokens'],
      'source_ids_sha256': manifest['source_ids_sha256'],
  }, sort_keys=True), flush=True)


def score_command(args: argparse.Namespace) -> None:
  if not 0 <= args.worker_index < args.worker_count:
    raise ValueError('worker_index must be in [0, worker_count).')
  if not 0 <= args.control_worker_index < args.worker_count:
    raise ValueError('control_worker_index must be in [0, worker_count).')
  # This must precede dataset loading, mesh construction, model creation, and
  # CheckpointManager construction.  Both PJRT and Orbax bind to the process
  # topology on first use and cannot be initialized safely afterward.
  vm_worker_index = args.worker_index
  args.worker_index = checkpoint_lib.initialize_distributed(
      args.worker_count, timeout_seconds=600
  )
  trajectory_path = Path(args.trajectories)
  trajectories = _load_jsonl(trajectory_path)
  expected = _task_expected(args.task)
  if len(trajectories) != expected['trajectories']:
    raise ValueError(
        f'score phase requires exactly {expected["trajectories"]} imported '
        f'{args.task} trajectories.'
    )
  if [int(row['doc_id']) for row in trajectories] != list(
      range(expected['trajectories'])
  ):
    raise ValueError('imported trajectory IDs changed before scoring.')
  if {str(row.get('task', 'chartqapro')) for row in trajectories} != {args.task}:
    raise ValueError('imported trajectory task differs from --task.')
  heldout = _load_task_dataset(args.task, args.heldout_dir)
  if len(heldout) != expected['source_documents']:
    raise ValueError('source dataset cardinality differs from imported trajectories.')
  if args.task == 'chartqapro':
    observed_source_ids = [str(value) for value in heldout['id']]
  else:
    observed_source_ids = [str(value) for value in range(len(heldout))]
  imported_source_ids = sorted(
      {row['source_id'] for row in trajectories}, key=int
  )
  if observed_source_ids != imported_source_ids:
    raise ValueError('source dataset IDs differ from imported trajectories.')
  owned_ids = chartqapro_passk.shard_doc_ids(
      len(trajectories), args.worker_count, args.worker_index
  )
  model_dir = Path(args.model_dir)
  model_identity = _model_identity(model_dir)
  processor = load_processor(str(model_dir))
  config = model_lib.ModelConfig.qwen3vl_8b()
  config.remat_config = model_lib.RematConfig.NONE
  mesh = runtime_lib.make_local_tensor_parallel_mesh()
  with mesh:
    base_model = params_lib.create_model_from_safe_tensors(
        str(model_dir), config, mesh=mesh, dtype=jnp.bfloat16
    )
    grpo_model = params_lib.create_model_from_safe_tensors(
        str(model_dir), config, mesh=mesh, dtype=jnp.bfloat16
    )
  for model in (base_model, grpo_model):
    for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)):
      block = getattr(leaf, 'block_until_ready', None)
      if block is not None:
        block()
  jax.effects_barrier()

  # Exactly one designated host runs the acceptance controls. The identity
  # control passes the same base policy in both decoder slots; a second,
  # independently loaded base copy measures the TPU/BF16 execution floor.
  # Running these on every host created 16 independent opportunities for a
  # local eager-inference stall and then required a device all-gather solely
  # to compute a two-number maximum. The merge already requires exactly one
  # control-bearing shard, so keep the control local and use only the host
  # coordination service before Orbax's distributed restore.
  identity_sentinel_max = None
  independent_base_copy_js_max = None
  if args.worker_index == args.control_worker_index:
    sentinel_doc_id = owned_ids[0]
    sentinel_trajectory = trajectories[sentinel_doc_id]
    sentinel_source_doc_id = _source_document_id(sentinel_trajectory)
    sentinel_inputs = _prepare_inputs(
        sentinel_trajectory,
        heldout[sentinel_source_doc_id],
        processor,
        config,
        prompt_length=args.prompt_length,
        image_size=args.image_size,
    )

    def _sentinel(second_model) -> float:
      with mesh:
        observed = decoder.score_forced_trajectory(
            base_model,
            second_model,
            **sentinel_inputs,
            completion_tokens=jnp.asarray(
                sentinel_trajectory['completion_token_ids'][:1],
                dtype=jnp.int32,
            ),
            cache_size=args.cache_size,
            top_p=args.top_p,
            candidate_cap=args.candidate_cap,
        )
      return max(
          float(np.max(np.asarray(observed['js_full']))),
          float(np.max(np.asarray(observed['js_truncated']))),
      )

    identity_sentinel_max = _sentinel(base_model)
    independent_base_copy_js_max = _sentinel(grpo_model)
    if identity_sentinel_max > args.base_vs_base_tolerance:
      raise ValueError(
          f'base-vs-base identity JS sentinel {identity_sentinel_max} exceeds '
          f'{args.base_vs_base_tolerance}.'
      )
    if independent_base_copy_js_max > args.independent_base_copy_tolerance:
      raise ValueError(
          'independent base-copy numerical control '
          f'{independent_base_copy_js_max} exceeds '
          f'{args.independent_base_copy_tolerance}.'
      )

  checkpoint_lib.wait_at_host_barrier(
      f'{args.finalization_barrier_key}_sentinels_ready',
      timeout_seconds=args.finalization_timeout_seconds,
  )

  checkpoint_counters = checkpoint_lib.validate_checkpoint_counters(
      args.checkpoint_dir, args.checkpoint_step
  )
  manager = ocp.CheckpointManager(directory=args.checkpoint_dir)
  try:
    restored = checkpoint_lib.restore_model_state(
        manager, args.checkpoint_step, grpo_model
    )
    checkpoint_lib.update_model(grpo_model, restored)
  finally:
    manager.close()
  del restored
  gc.collect()

  token_rows: list[dict[str, Any]] = []
  trajectory_summaries = []
  for ordinal, doc_id in enumerate(owned_ids, start=1):
    trajectory = trajectories[doc_id]
    source_doc_id = _source_document_id(trajectory)
    inputs = _prepare_inputs(
        trajectory,
        heldout[source_doc_id],
        processor,
        config,
        prompt_length=args.prompt_length,
        image_size=args.image_size,
    )
    completion = np.asarray(trajectory['completion_token_ids'], dtype=np.int32)
    bucket = _completion_bucket(len(completion))
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
      pad_token_id = processor.tokenizer.eos_token_id
    padded = np.full((bucket,), int(pad_token_id), dtype=np.int32)
    padded[:len(completion)] = completion
    with mesh:
      observed = decoder.score_forced_trajectory(
          base_model,
          grpo_model,
          **inputs,
          completion_tokens=jnp.asarray(padded),
          cache_size=args.cache_size,
          top_p=args.top_p,
          candidate_cap=args.candidate_cap,
      )
    rows = _flatten_metrics(
        observed,
        trajectory,
        processor,
        checkpoint_step=args.checkpoint_step,
    )
    if not all(row['nucleus_covered'] for row in rows):
      raise ValueError(
          f'document {doc_id} exceeded nucleus candidate cap '
          f'{args.candidate_cap}.'
      )
    if not np.isfinite(pd.DataFrame(rows).select_dtypes(include=[np.number])).all().all():
      raise ValueError(f'document {doc_id} contains a non-finite token metric.')
    token_rows.extend(rows)
    trajectory_summaries.append({
        'doc_id': doc_id,
        'source_doc_id': source_doc_id,
        'source_id': trajectory['source_id'],
        'trajectory_id': trajectory['trajectory_id'],
        'candidate_index': trajectory.get('candidate_index'),
        'prompt_image_sha256': trajectory['prompt_image_sha256'],
        'completion_length': len(completion),
        'bucket': bucket,
        'relaxed_score': trajectory['relaxed_score'],
        'full_correct': trajectory['full_correct'],
        'js_full_mean': float(np.mean([row['js_full'] for row in rows])),
        'js_truncated_mean': float(np.mean([
            row['js_truncated'] for row in rows
        ])),
    })
    print(
        f'[token-shift] worker={args.worker_index} document={doc_id} '
        f'ordinal={ordinal}/{len(owned_ids)} tokens={len(completion)} '
        f'bucket={bucket}',
        flush=True,
    )

  output_dir = Path(args.output_dir) / f'shard_{args.worker_index:05d}'
  output_dir.mkdir(parents=True, exist_ok=True)
  token_path = output_dir / 'token_metrics.parquet'
  temporary = output_dir / 'token_metrics.parquet.tmp'
  token_frame = pd.DataFrame(token_rows).sort_values(
      ['doc_id', 'position'], kind='stable'
  )
  token_frame.to_parquet(temporary, index=False, compression='zstd')
  temporary.replace(token_path)
  trajectory_path_out = output_dir / 'trajectory_summary.jsonl'
  trajectory_lib.write_jsonl(trajectory_path_out, trajectory_summaries)
  manifest = {
      'shard_schema_version': 1,
      'source_revision': _source_revision(),
      'worker_index': args.worker_index,
      'vm_worker_index': vm_worker_index,
      'worker_count': args.worker_count,
      'doc_ids': owned_ids,
      'trajectories': len(owned_ids),
      'source_documents': len({
          _source_document_id(trajectories[index]) for index in owned_ids
      }),
      'tokens': len(token_frame),
      'trajectory_input_sha256': _sha256(trajectory_path),
      'task': args.task,
      'conditioning_policy': trajectories[0].get(
          'conditioning_policy', 'lr3e5_checkpoint_40_greedy'
      ),
      'source_ids_sha256': expected['source_ids_sha256'],
      'model_identity': model_identity,
      'checkpoint_step': args.checkpoint_step,
      'checkpoint_counters': checkpoint_counters,
      'prompt_length': args.prompt_length,
      'cache_size': args.cache_size,
      'image_size': args.image_size,
      'top_p': args.top_p,
      'candidate_cap': args.candidate_cap,
      'control_worker_index': args.control_worker_index,
      'base_vs_base_js_max': identity_sentinel_max,
      'independent_base_copy_js_max': independent_base_copy_js_max,
      'artifacts_sha256': {
          'token_metrics.parquet': _sha256(token_path),
          'trajectory_summary.jsonl': _sha256(trajectory_path_out),
      },
  }
  _write_json(output_dir / 'shard_manifest.json', manifest)
  manifest['artifacts_sha256']['shard_manifest.json'] = _sha256(
      output_dir / 'shard_manifest.json'
  )
  _write_json(output_dir / '_SUCCESS', manifest)
  checkpoint_lib.finalize_distributed(
      args.finalization_barrier_key,
      timeout_seconds=args.finalization_timeout_seconds,
  )
  print(json.dumps({
      'status': 'SCORED',
      'worker_index': args.worker_index,
      'trajectories': len(owned_ids),
      'tokens': len(token_frame),
  }, sort_keys=True), flush=True)


def merge_command(args: argparse.Namespace) -> None:
  expected = _task_expected(args.task)
  roots = [Path(value) for value in sorted(glob.glob(args.shard_glob))]
  if len(roots) != args.expected_shards:
    raise ValueError(
        f'expected {args.expected_shards} shard directories, found {len(roots)}.'
    )
  frames = []
  manifests = []
  for expected_index, root in enumerate(roots):
    success_path = root / '_SUCCESS'
    token_path = root / 'token_metrics.parquet'
    if not success_path.is_file() or not token_path.is_file():
      raise FileNotFoundError(f'incomplete token-shift shard: {root}.')
    manifest = json.loads(success_path.read_text(encoding='utf-8'))
    if int(manifest['worker_index']) != expected_index:
      raise ValueError(f'shard ordering/index mismatch at {root}.')
    if manifest['artifacts_sha256']['token_metrics.parquet'] != _sha256(token_path):
      raise ValueError(f'shard Parquet hash mismatch at {root}.')
    manifests.append(manifest)
    frames.append(pd.read_parquet(token_path))
  if len({manifest['source_revision'] for manifest in manifests}) != 1:
    raise ValueError('shards were produced by different source revisions.')
  if {manifest.get('task', 'chartqapro') for manifest in manifests} != {
      args.task
  }:
    raise ValueError('shards contain a different token-shift task.')
  if len({manifest['trajectory_input_sha256'] for manifest in manifests}) != 1:
    raise ValueError('shards used different imported trajectories.')
  if len({json.dumps(manifest['model_identity'], sort_keys=True) for manifest in manifests}) != 1:
    raise ValueError('shards used different base models.')
  if len({json.dumps(manifest['checkpoint_counters'], sort_keys=True) for manifest in manifests}) != 1:
    raise ValueError('shards used different checkpoints.')
  control_worker_indices = {
      int(manifest.get('control_worker_index', 0)) for manifest in manifests
  }
  if len(control_worker_indices) != 1:
    raise ValueError('shards used different control workers.')
  control_worker_index = control_worker_indices.pop()
  sentinels = [
      manifest['base_vs_base_js_max'] for manifest in manifests
      if manifest['base_vs_base_js_max'] is not None
  ]
  if len(sentinels) != 1 or sentinels[0] > args.base_vs_base_tolerance:
    raise ValueError('exactly one valid base-vs-base sentinel is required.')
  numerical_controls = [
      manifest['independent_base_copy_js_max'] for manifest in manifests
      if manifest['independent_base_copy_js_max'] is not None
  ]
  if len(numerical_controls) != 1:
    raise ValueError('exactly one independent base-copy control is required.')
  control_manifests = [
      manifest for manifest in manifests
      if manifest['base_vs_base_js_max'] is not None
      or manifest['independent_base_copy_js_max'] is not None
  ]
  if (
      len(control_manifests) != 1
      or int(control_manifests[0]['worker_index']) != control_worker_index
  ):
    raise ValueError('controls were not produced by the designated worker.')
  merged = pd.concat(frames, ignore_index=True).sort_values(
      ['doc_id', 'position'], kind='stable'
  ).reset_index(drop=True)
  if sorted(merged['doc_id'].unique().tolist()) != list(
      range(expected['trajectories'])
  ):
    raise ValueError(
        f'merged token rows do not cover all {expected["trajectories"]} '
        'trajectory IDs.'
    )
  if merged.duplicated(['doc_id', 'position']).any():
    raise ValueError('merged token rows contain duplicate positions.')
  observed_lengths = merged.groupby('doc_id')['position'].agg(
      lambda values: sorted(values.tolist())
  )
  for doc_id, positions in observed_lengths.items():
    if positions != list(range(len(positions))):
      raise ValueError(f'document {doc_id} token positions are not contiguous.')
  if not merged['nucleus_covered'].all():
    raise ValueError('merged output contains an uncovered top-p nucleus.')
  numeric = merged.select_dtypes(include=[np.number])
  if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
    raise ValueError('merged token metrics contain non-finite values.')
  trajectory_grid = merged[[
      'doc_id', 'source_doc_id', 'source_id', 'trajectory_id', 'candidate_index'
  ]].drop_duplicates()
  if len(trajectory_grid) != expected['trajectories']:
    raise ValueError('merged trajectory identity grid is not one-to-one.')
  if trajectory_grid['source_doc_id'].nunique() != expected['source_documents']:
    raise ValueError('merged output omits source documents.')
  if args.task == 'chartqa':
    expected_grid = {
        (source_doc_id, candidate_index)
        for source_doc_id in range(expected['source_documents'])
        for candidate_index in range(
            trajectory_lib.CHARTQA_CANDIDATES_PER_DOCUMENT
        )
    }
    observed_grid = set(zip(
        trajectory_grid['source_doc_id'].astype(int),
        trajectory_grid['candidate_index'].astype(int),
    ))
    if observed_grid != expected_grid:
      raise ValueError('ChartQA document/candidate trajectory grid is incomplete.')
  output_dir = Path(args.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  token_path = output_dir / 'per_token_metrics.parquet'
  temporary = output_dir / 'per_token_metrics.parquet.tmp'
  merged.to_parquet(temporary, index=False, compression='zstd')
  temporary.replace(token_path)
  manifest = {
      'merge_schema_version': 1,
      'source_revision': manifests[0]['source_revision'],
      'task': args.task,
      'conditioning_policy': manifests[0]['conditioning_policy'],
      'documents': expected['source_documents'],
      'source_documents': expected['source_documents'],
      'trajectories': expected['trajectories'],
      'tokens': len(merged),
      'doc_ids': list(range(expected['trajectories'])),
      'source_ids_sha256': expected['source_ids_sha256'],
      'trajectory_input_sha256': manifests[0]['trajectory_input_sha256'],
      'model_identity': manifests[0]['model_identity'],
      'checkpoint_step': manifests[0]['checkpoint_step'],
      'checkpoint_counters': manifests[0]['checkpoint_counters'],
      'control_worker_index': control_worker_index,
      'base_vs_base_js_max': sentinels[0],
      'independent_base_copy_js_max': numerical_controls[0],
      'shard_success_sha256': {
          root.name: _sha256(root / '_SUCCESS') for root in roots
      },
      'per_token_metrics_sha256': _sha256(token_path),
  }
  _write_json(output_dir / 'merge_manifest.json', manifest)
  print(json.dumps({
      'status': 'MERGED',
      'task': args.task,
      'documents': expected['source_documents'],
      'trajectories': expected['trajectories'],
      'tokens': len(merged),
  }, sort_keys=True), flush=True)


def report_command(args: argparse.Namespace) -> None:
  # Keep plotting dependencies off the TPU scoring/import path. Production
  # scorer venvs intentionally contain only model/evaluation dependencies.
  from qwen3vl.token_shift import report as report_lib

  merge_manifest = json.loads(Path(args.merge_manifest).read_text(encoding='utf-8'))
  report_lib.build_quick_report(
      Path(args.token_parquet),
      Path(args.output_dir),
      input_manifest=merge_manifest,
  )
  print(json.dumps({'status': 'REPORTED', 'output': args.output_dir}, sort_keys=True))


def _parse_checkpoint_paths(values: Sequence[str]) -> dict[int, Path]:
  result = {}
  for value in values:
    step_text, separator, path_text = value.partition('=')
    if not separator or not step_text.isdigit() or not path_text:
      raise ValueError(
          f'checkpoint path must have STEP=PATH form; got {value!r}.'
      )
    step = int(step_text)
    if step in result:
      raise ValueError(f'duplicate checkpoint path for step {step}.')
    result[step] = Path(path_text)
  return result


def evolution_report_command(args: argparse.Namespace) -> None:
  from qwen3vl.token_shift import report as report_lib

  parquets = _parse_checkpoint_paths(args.checkpoint_parquet)
  manifest_paths = _parse_checkpoint_paths(args.merge_manifest)
  manifests = {
      step: json.loads(path.read_text(encoding='utf-8'))
      for step, path in manifest_paths.items()
  }
  report_lib.build_checkpoint_evolution_report(
      parquets,
      Path(args.output_dir),
      merge_manifests=manifests,
  )
  print(json.dumps({
      'status': 'EVOLUTION_REPORTED', 'output': args.output_dir
  }, sort_keys=True))


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  subparsers = parser.add_subparsers(dest='phase', required=True)

  materializer = subparsers.add_parser('materialize-heldout')
  materializer.add_argument('--source-dataset', default='ahmed-masry/ChartQAPro')
  materializer.add_argument('--source-split', default='test')
  materializer.add_argument('--dataset-cache', required=True)
  materializer.add_argument('--output-dir', required=True)
  materializer.add_argument('--train-fraction', type=float, default=0.8)
  materializer.add_argument('--split-seed', type=int, default=42)
  materializer.set_defaults(func=materialize_heldout_command)

  importer = subparsers.add_parser('import')
  importer.add_argument(
      '--task', choices=('chartqapro', 'chartqa'), default='chartqapro'
  )
  importer.add_argument('--results', action='append', required=True)
  importer.add_argument('--heldout-dir', required=True)
  importer.add_argument('--model-dir', required=True)
  importer.add_argument('--output-dir', required=True)
  importer.add_argument('--checkpoint-step', type=int, default=40)
  importer.add_argument('--prompt-length', type=int, default=768)
  importer.add_argument('--image-size', type=int, default=512)
  importer.add_argument('--audit-source-dataset', action='store_true')
  importer.add_argument('--source-dataset', default='ahmed-masry/ChartQAPro')
  importer.add_argument('--source-split', default='test')
  importer.add_argument('--dataset-cache')
  importer.set_defaults(func=import_command)

  scorer = subparsers.add_parser('score-forced')
  scorer.add_argument(
      '--task', choices=('chartqapro', 'chartqa'), default='chartqapro'
  )
  scorer.add_argument('--trajectories', required=True)
  scorer.add_argument('--heldout-dir', required=True)
  scorer.add_argument('--model-dir', required=True)
  scorer.add_argument('--checkpoint-dir', required=True)
  scorer.add_argument('--checkpoint-step', type=int, required=True)
  scorer.add_argument('--worker-index', type=int, required=True)
  scorer.add_argument('--worker-count', type=int, required=True)
  scorer.add_argument('--control-worker-index', type=int, default=9)
  scorer.add_argument('--output-dir', required=True)
  scorer.add_argument('--finalization-barrier-key', required=True)
  scorer.add_argument(
      '--finalization-timeout-seconds', type=int, default=1800
  )
  scorer.add_argument('--prompt-length', type=int, default=768)
  scorer.add_argument('--cache-size', type=int, default=8960)
  scorer.add_argument('--image-size', type=int, default=512)
  scorer.add_argument('--top-p', type=float, default=0.7)
  scorer.add_argument('--candidate-cap', type=int, default=4096)
  scorer.add_argument('--base-vs-base-tolerance', type=float, default=1e-7)
  scorer.add_argument(
      '--independent-base-copy-tolerance', type=float, default=1e-2
  )
  scorer.set_defaults(func=score_command)

  merger = subparsers.add_parser('merge')
  merger.add_argument(
      '--task', choices=('chartqapro', 'chartqa'), default='chartqapro'
  )
  merger.add_argument('--shard-glob', required=True)
  merger.add_argument('--expected-shards', type=int, default=16)
  merger.add_argument('--output-dir', required=True)
  merger.add_argument('--base-vs-base-tolerance', type=float, default=1e-7)
  merger.set_defaults(func=merge_command)

  reporter = subparsers.add_parser('report')
  reporter.add_argument('--token-parquet', required=True)
  reporter.add_argument('--merge-manifest', required=True)
  reporter.add_argument('--output-dir', required=True)
  reporter.set_defaults(func=report_command)

  evolution = subparsers.add_parser('report-evolution')
  evolution.add_argument(
      '--checkpoint-parquet', action='append', required=True,
      help='Repeated STEP=PATH mapping for checkpoints 10,20,30,40.',
  )
  evolution.add_argument(
      '--merge-manifest', action='append', required=True,
      help='Repeated STEP=PATH mapping for matching merge manifests.',
  )
  evolution.add_argument('--output-dir', required=True)
  evolution.set_defaults(func=evolution_report_command)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  args.func(args)


if __name__ == '__main__':
  main()
