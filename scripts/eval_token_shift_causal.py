#!/usr/bin/env python3
"""Resumable ChartQAPro reference sampling and causal cross-sampling."""

from __future__ import annotations

import argparse
import gc
import glob
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping, Sequence

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pandas as pd
from datasets import load_from_disk

from qwen3vl import chartqapro_passk
from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.grpo import runtime as runtime_lib
from qwen3vl.token_shift import causal
from qwen3vl.token_shift import checkpoints as checkpoint_lib
from qwen3vl.token_shift import decoder
from qwen3vl.token_shift import interventions
from qwen3vl.token_shift import trajectories as trajectory_lib
from qwen3vl.utils import encode_batch, load_processor


def _sha256(path: Path) -> str:
  return trajectory_lib.sha256_file(path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
  trajectory_lib.write_json(path, value)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
  return trajectory_lib.load_result_documents([path])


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


def _logical_shard_identity(
    *,
    local_worker_index: int,
    workers_per_pod: int,
    pod_index: int,
    pod_count: int,
) -> tuple[int, int]:
  if workers_per_pod <= 0 or pod_count <= 0:
    raise ValueError('workers_per_pod and pod_count must be positive.')
  if not 0 <= local_worker_index < workers_per_pod:
    raise ValueError('local worker index is outside its pod.')
  if not 0 <= pod_index < pod_count:
    raise ValueError('pod index is outside the requested pod count.')
  return (
      pod_index * workers_per_pod + local_worker_index,
      pod_count * workers_per_pod,
  )


def _initialize_logical_shard(
    args: argparse.Namespace,
) -> tuple[int, int, int]:
  """Initialize one physical pod and expose its global artifact shard."""
  vm_worker_index = args.worker_index
  physical_worker_count = args.worker_count
  workers_per_pod = (
      args.logical_workers_per_pod
      if args.logical_workers_per_pod is not None
      else physical_worker_count
  )
  logical_worker_offset = args.logical_worker_offset
  if (
      logical_worker_offset < 0
      or logical_worker_offset + physical_worker_count > workers_per_pod
  ):
    raise ValueError(
        'logical worker offset plus physical worker count exceeds the '
        'logical workers per pod.'
    )
  if args.independent_host:
    # A v6e-4 owns one logical shard but is intentionally not a member of a
    # cross-host JAX process group.  Keep the historical pod/shard coordinates
    # so its artifacts remain topology-compatible with the 3 x 16 layout.
    if jax.distributed.is_initialized() or jax.process_count() != 1:
      raise ValueError(
          'independent_host requires exactly one non-distributed JAX process.'
      )
    local_worker_index = vm_worker_index
  else:
    local_worker_index = checkpoint_lib.initialize_distributed(
        physical_worker_count, timeout_seconds=600
    )
  local_worker_index += logical_worker_offset
  global_worker_index, global_worker_count = _logical_shard_identity(
      local_worker_index=local_worker_index,
      workers_per_pod=workers_per_pod,
      pod_index=args.pod_index,
      pod_count=args.pod_count,
  )
  args.worker_index = global_worker_index
  args.worker_count = global_worker_count
  return vm_worker_index, local_worker_index, workers_per_pod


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


def _canonical_hash(value: Mapping[str, Any]) -> str:
  return hashlib.sha256(
      trajectory_lib.canonical_json(value).encode('utf-8')
  ).hexdigest()


def _legacy_cross_sample_run_config(
    run_config: Mapping[str, Any], source_revision: str
) -> dict[str, Any]:
  """Reconstruct the exact pre-checkpoint document-bundle configuration."""
  compatible = dict(run_config)
  compatible['source_revision'] = source_revision
  compatible['resume_artifact_layout'] = (
      'gzip_jsonl_one_bundle_per_document'
  )
  compatible['bucket_uploads_per_document'] = 1
  compatible.pop('checkpoint_samples')
  counters = compatible.get('checkpoint_counters')
  if not isinstance(counters, Mapping):
    raise ValueError('checkpoint counters are missing from the run configuration.')
  legacy_counter_keys = (
      'total_updates',
      'optimizer_step',
      'rollout_step',
      'checkpoint_metadata_sha256',
      'pytree_metadata_sha256',
  )
  try:
    compatible['checkpoint_counters'] = {
        name: counters[name] for name in legacy_counter_keys
    }
  except KeyError as error:
    raise ValueError(
        f'checkpoint counter {error.args[0]!r} is missing.'
    ) from error
  return compatible


def _same_layout_cross_sample_run_config(
    run_config: Mapping[str, Any], source_revision: str
) -> dict[str, Any]:
  """Rebind only provenance for a scientifically identical resume layout."""
  compatible = dict(run_config)
  compatible['source_revision'] = source_revision
  return compatible


def _scientific_cross_sample_run_config(
    run_config: Mapping[str, Any],
) -> dict[str, Any]:
  """Remove provenance and transport choices from a causal configuration.

  Shards may be produced either by one host generating all samples for its
  documents or by eight hosts generating one sample each and assembling on
  worker 0.  Those layouts are scientifically interchangeable only when all
  remaining fields (model/checkpoint identity, inputs, seeds, thresholds,
  budgets, and decoding parameters) are byte-for-byte identical.
  """
  scientific = dict(run_config)
  for name in (
      'source_revision',
      'resume_artifact_layout',
      'bucket_uploads_per_document',
      'checkpoint_samples',
      'execution_layout',
  ):
    scientific.pop(name, None)
  return scientific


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
  if str(task_document['id']) != trajectory['source_id']:
    raise ValueError(f'document {trajectory["doc_id"]} source ID changed.')
  question = chartqapro_passk.render_question(dict(task_document))
  prompt = chartqapro_passk.render_prompt(processor, question)
  if question != trajectory['question'] or prompt != trajectory['prompt']:
    raise ValueError(f'document {trajectory["doc_id"]} prompt text changed.')
  image_hash = trajectory_lib.data_lib._chart_image_hash(task_document['image'])
  if image_hash != trajectory['image_sha256']:
    raise ValueError(f'document {trajectory["doc_id"]} image hash changed.')
  image = trajectory_lib.data_lib._decode_image(task_document['image']).resize(
      (image_size, image_size)
  )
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


def _load_inputs(args: argparse.Namespace):
  trajectory_path = Path(args.trajectories)
  trajectories = _load_jsonl(trajectory_path)
  if (
      len(trajectories) != causal.EXPECTED_DOCUMENTS
      or [int(row['doc_id']) for row in trajectories]
      != list(range(causal.EXPECTED_DOCUMENTS))
  ):
    raise ValueError('causal phase requires the exact 389 imported trajectories.')
  heldout = load_from_disk(args.heldout_dir)
  if [str(value) for value in heldout['id']] != [
      row['source_id'] for row in trajectories
  ]:
    raise ValueError('held-out IDs differ from imported trajectories.')
  return trajectory_path, trajectories, heldout


def _load_models(args: argparse.Namespace):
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
  checkpoint_lib.wait_at_host_barrier(
      f'{args.finalization_barrier_key}_models_ready',
      timeout_seconds=args.startup_barrier_timeout_seconds,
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
  return (
      processor, config, mesh, base_model, grpo_model,
      checkpoint_counters, model_identity,
  )


def _tokenizer_contract(processor) -> tuple[jax.Array, int]:
  eos_id = processor.tokenizer.eos_token_id
  if eos_id is None:
    raise ValueError('tokenizer has no EOS token ID.')
  pad_id = processor.tokenizer.pad_token_id
  if pad_id is None:
    pad_id = eos_id
  return jnp.asarray([int(eos_id)], dtype=jnp.int32), int(pad_id)


def _seeds(doc_id: int, sample_index: int, namespace: str):
  base_seed = interventions.trajectory_seed(
      'base', doc_id, sample_index, namespace=namespace
  )
  grpo_seed = interventions.trajectory_seed(
      'grpo', doc_id, sample_index, namespace=namespace
  )
  return base_seed, grpo_seed


def _run_crosssample(
    base_model,
    grpo_model,
    mesh,
    inputs: Mapping[str, Any],
    *,
    base_seed: int,
    grpo_seed: int,
    primary_is_grpo: bool,
    threshold: float,
    budget: int,
    stop_token_ids: jax.Array,
    pad_token_id: int,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
  with mesh:
    result = decoder.crosssample_trajectory(
        base_model,
        grpo_model,
        **inputs,
        base_key=jax.random.PRNGKey(base_seed),
        grpo_key=jax.random.PRNGKey(grpo_seed),
        primary_is_grpo=primary_is_grpo,
        threshold=threshold,
        budget=budget,
        stop_token_ids=stop_token_ids,
        pad_token_id=pad_token_id,
        cache_size=args.cache_size,
        max_new_tokens=args.max_new_tokens,
        top_p=args.top_p,
        candidate_cap=args.candidate_cap,
    )
  return {name: np.asarray(value)[0] for name, value in result.items()}


def _run_primary_branch(
    model,
    mesh,
    inputs: Mapping[str, Any],
    *,
    prefix_tokens: np.ndarray,
    prefix_length: int,
    seed: int,
    stop_token_ids: jax.Array,
    pad_token_id: int,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
  with mesh:
    result = decoder.sample_primary_from_prefix(
        model,
        **inputs,
        prefix_tokens=jnp.asarray(prefix_tokens, dtype=jnp.int32),
        prefix_length=jnp.asarray(prefix_length, dtype=jnp.int32),
        key=jax.random.PRNGKey(seed),
        stop_token_ids=stop_token_ids,
        pad_token_id=pad_token_id,
        cache_size=args.cache_size,
        max_new_tokens=args.max_new_tokens,
        top_p=args.top_p,
        candidate_cap=args.candidate_cap,
    )
  return {name: np.asarray(value)[0] for name, value in result.items()}


def _compose_dense_branch_result(
    unlimited: Mapping[str, np.ndarray],
    branch: Mapping[str, np.ndarray],
    *,
    prefix_length: int,
    budget: int,
) -> dict[str, np.ndarray]:
  """Attach the kth-intervention prefix metrics to a primary completion."""
  width = len(np.asarray(unlimited['selected_token']))
  prefix = np.arange(width) < prefix_length
  if not np.array_equal(
      np.asarray(branch['selected_token'])[prefix],
      np.asarray(unlimited['selected_token'])[prefix],
  ):
    raise ValueError('dense primary branch did not preserve its forced prefix.')
  triggered = (
      np.asarray(unlimited['triggered'], dtype=bool)
      & prefix
      & np.asarray(branch['decision_valid'], dtype=bool)
  )
  if int(triggered.sum()) != budget:
    raise ValueError(
        f'dense branch budget {budget} preserved {int(triggered.sum())} '
        'intervention positions.'
    )
  effective = (
      np.asarray(unlimited['effective'], dtype=bool) & triggered
  )
  selected = np.asarray(branch['selected_token'], dtype=np.int32)
  result = {
      'selected_token': selected,
      'decision_valid': np.asarray(branch['decision_valid'], dtype=bool),
      'output_valid': np.asarray(branch['output_valid'], dtype=bool),
      'nucleus_covered': np.where(
          prefix,
          np.asarray(unlimited['nucleus_covered'], dtype=bool),
          np.asarray(branch['nucleus_covered'], dtype=bool),
      ),
      'triggered': triggered,
      'effective': effective,
      'interventions_used': np.cumsum(triggered, dtype=np.int32),
  }
  for name in ('js_truncated', 'js_full'):
    result[name] = np.where(
        prefix, np.asarray(unlimited[name]), np.float32(0.0)
    )
  for name in ('base_sample', 'grpo_sample'):
    result[name] = np.where(
        prefix, np.asarray(unlimited[name], dtype=np.int32), selected
    )
  return result


def _decode_result(
    result: Mapping[str, np.ndarray], processor, task_document: Mapping[str, Any]
) -> dict[str, Any]:
  decision_valid = np.asarray(result['decision_valid'], dtype=bool)
  output_valid = np.asarray(result['output_valid'], dtype=bool)
  if not np.asarray(result['nucleus_covered'])[decision_valid].all():
    raise ValueError('configured nucleus candidate cap did not cover top-p mass.')
  token_ids = np.asarray(result['selected_token'], dtype=np.int32)[output_valid]
  text = processor.tokenizer.decode(
      token_ids.tolist(),
      skip_special_tokens=True,
      clean_up_tokenization_spaces=False,
  )
  parsed_answer, relaxed_score = chartqapro_passk.score_completion(
      text, dict(task_document)
  )
  decision_count = int(decision_valid.sum())
  terminated = decision_count > int(output_valid.sum())
  return {
      'completion_token_ids': token_ids.tolist(),
      'text': text,
      'parsed_answer': parsed_answer,
      'relaxed_score': float(relaxed_score),
      'full_correct': bool(np.isclose(relaxed_score, 1.0, rtol=1e-9, atol=1e-9)),
      'response_length': int(output_valid.sum()),
      'decision_count': decision_count,
      'terminated': terminated,
      'truncated': bool(not terminated and decision_count >= len(decision_valid)),
  }


def _reference_part_valid(
    path: Path, *, config_sha256: str, doc_id: int, samples: int
) -> bool:
  if not path.is_file():
    return False
  value = json.loads(path.read_text(encoding='utf-8'))
  return (
      value.get('config_sha256') == config_sha256
      and int(value.get('doc_id', -1)) == doc_id
      and len(value.get('references', [])) == samples
  )


def sample_references_command(args: argparse.Namespace) -> None:
  vm_worker_index, pod_worker_index, workers_per_pod = (
      _initialize_logical_shard(args)
  )
  trajectory_path, trajectories, heldout = _load_inputs(args)
  owned_ids = chartqapro_passk.shard_doc_ids(
      len(trajectories), args.worker_count, args.worker_index
  )
  (
      processor, config, mesh, base_model, grpo_model,
      checkpoint_counters, model_identity,
  ) = _load_models(args)
  stop_token_ids, pad_token_id = _tokenizer_contract(processor)
  shard_root = Path(args.output_dir) / f'shard_{args.worker_index:05d}'
  parts_dir = shard_root / 'parts'
  parts_dir.mkdir(parents=True, exist_ok=True)
  run_config = {
      'phase': 'sample_references',
      'source_revision': _source_revision(),
      'trajectory_input_sha256': _sha256(trajectory_path),
      'checkpoint_step': args.checkpoint_step,
      'checkpoint_counters': checkpoint_counters,
      'model_identity': model_identity,
      'namespace': args.seed_namespace,
      'samples_per_document': args.samples_per_document,
      'pod_count': args.pod_count,
      'workers_per_pod': workers_per_pod,
      'max_new_tokens': args.max_new_tokens,
      'cache_size': args.cache_size,
      'top_p': args.top_p,
      'temperature': 1.0,
      'top_k': None,
      'presence_penalty': 0.0,
      'candidate_cap': args.candidate_cap,
  }
  config_sha256 = _canonical_hash(run_config)
  for ordinal, doc_id in enumerate(owned_ids, start=1):
    part_path = parts_dir / f'doc_{doc_id:05d}.json'
    if _reference_part_valid(
        part_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        samples=args.samples_per_document,
    ):
      print(
          f'[reference] worker={args.worker_index} document={doc_id} '
          f'ordinal={ordinal}/{len(owned_ids)} status=resume-skip',
          flush=True,
      )
      continue
    trajectory = trajectories[doc_id]
    inputs = _prepare_inputs(
        trajectory,
        heldout[doc_id],
        processor,
        config,
        prompt_length=args.prompt_length,
        image_size=args.image_size,
    )
    references = []
    token_metrics = []
    for sample_index in range(args.samples_per_document):
      base_seed, grpo_seed = _seeds(
          doc_id, sample_index, args.seed_namespace
      )
      result = _run_crosssample(
          base_model,
          grpo_model,
          mesh,
          inputs,
          base_seed=base_seed,
          grpo_seed=grpo_seed,
          primary_is_grpo=True,
          threshold=0.0,
          budget=0,
          stop_token_ids=stop_token_ids,
          pad_token_id=pad_token_id,
          args=args,
      )
      decoded = _decode_result(result, processor, heldout[doc_id])
      reference = {
          'task': 'chartqapro',
          'doc_id': doc_id,
          'source_id': trajectory['source_id'],
          'sample_index': sample_index,
          'trajectory_id': f'{doc_id}_{sample_index}',
          'policy': 'grpo_checkpoint_40',
          'base_seed': base_seed,
          'grpo_seed': grpo_seed,
          'prompt_image_sha256': trajectory['prompt_image_sha256'],
          'question_type': trajectory['question_type'],
          **decoded,
      }
      references.append(reference)
      output_positions = np.flatnonzero(result['output_valid'])
      for position in output_positions.tolist():
        token_metrics.append({
            'doc_id': doc_id,
            'source_id': trajectory['source_id'],
            'sample_index': sample_index,
            'position': position,
            'token_id': int(result['selected_token'][position]),
            'js_truncated': float(result['js_truncated'][position]),
            'js_full': float(result['js_full'][position]),
            'nucleus_covered': bool(result['nucleus_covered'][position]),
            'prompt_image_sha256': trajectory['prompt_image_sha256'],
        })
    _write_json(part_path, {
        'config_sha256': config_sha256,
        'doc_id': doc_id,
        'references': references,
        'token_metrics': token_metrics,
    })
    print(
        f'[reference] worker={args.worker_index} document={doc_id} '
        f'ordinal={ordinal}/{len(owned_ids)} samples={len(references)} '
        f'tokens={len(token_metrics)}',
        flush=True,
    )

  parts = [
      json.loads((parts_dir / f'doc_{doc_id:05d}.json').read_text(encoding='utf-8'))
      for doc_id in owned_ids
  ]
  if any(part['config_sha256'] != config_sha256 for part in parts):
    raise ValueError('resumed reference parts used a different configuration.')
  references = [row for part in parts for row in part['references']]
  token_metrics = [row for part in parts for row in part['token_metrics']]
  reference_path = shard_root / 'references.jsonl'
  trajectory_lib.write_jsonl(reference_path, references)
  token_path = shard_root / 'reference_token_metrics.parquet'
  pd.DataFrame(token_metrics).sort_values(
      ['doc_id', 'sample_index', 'position'], kind='stable'
  ).to_parquet(token_path, index=False, compression='zstd')
  manifest = {
      'shard_schema_version': 1,
      'phase': 'sample_references',
      'source_revision': _source_revision(),
      'worker_index': args.worker_index,
      'vm_worker_index': vm_worker_index,
      'pod_worker_index': pod_worker_index,
      'pod_index': args.pod_index,
      'pod_count': args.pod_count,
      'workers_per_pod': workers_per_pod,
      'worker_count': args.worker_count,
      'doc_ids': owned_ids,
      'documents': len(owned_ids),
      'references': len(references),
      'tokens': len(token_metrics),
      'config': run_config,
      'config_sha256': config_sha256,
      'artifacts_sha256': {
          'references.jsonl': _sha256(reference_path),
          'reference_token_metrics.parquet': _sha256(token_path),
          'parts': {
              f'doc_{doc_id:05d}.json': _sha256(
                  parts_dir / f'doc_{doc_id:05d}.json'
              ) for doc_id in owned_ids
          },
      },
  }
  _write_json(shard_root / '_SUCCESS', manifest)
  checkpoint_lib.finalize_distributed(
      args.finalization_barrier_key,
      timeout_seconds=args.finalization_timeout_seconds,
  )
  print(json.dumps({
      'status': 'REFERENCES_SAMPLED',
      'worker_index': args.worker_index,
      'documents': len(owned_ids),
      'references': len(references),
  }, sort_keys=True), flush=True)


def merge_references_command(args: argparse.Namespace) -> None:
  roots = [Path(value) for value in sorted(glob.glob(args.shard_glob))]
  if len(roots) != args.expected_shards:
    raise ValueError(
        f'expected {args.expected_shards} reference shards, found {len(roots)}.'
    )
  manifests = []
  references = []
  token_frames = []
  for expected_index, root in enumerate(roots):
    success_path = root / '_SUCCESS'
    reference_path = root / 'references.jsonl'
    token_path = root / 'reference_token_metrics.parquet'
    if not all(path.is_file() for path in (success_path, reference_path, token_path)):
      raise FileNotFoundError(f'incomplete reference shard: {root}.')
    manifest = json.loads(success_path.read_text(encoding='utf-8'))
    if int(manifest['worker_index']) != expected_index:
      raise ValueError(f'reference shard ordering mismatch at {root}.')
    if (
        manifest['artifacts_sha256']['references.jsonl'] != _sha256(reference_path)
        or manifest['artifacts_sha256']['reference_token_metrics.parquet']
        != _sha256(token_path)
    ):
      raise ValueError(f'reference artifact hash mismatch at {root}.')
    manifests.append(manifest)
    references.extend(_load_jsonl(reference_path))
    token_frames.append(pd.read_parquet(token_path))
  if len({manifest['source_revision'] for manifest in manifests}) != 1:
    raise ValueError('reference shards used different source revisions.')
  if len({manifest['config_sha256'] for manifest in manifests}) != 1:
    raise ValueError('reference shards used different sampling configurations.')
  expected_rows = causal.EXPECTED_DOCUMENTS * args.samples_per_document
  if len(references) != expected_rows:
    raise ValueError(f'expected {expected_rows} reference trajectories.')
  keys = [(int(row['doc_id']), int(row['sample_index'])) for row in references]
  expected_keys = [
      (doc_id, sample_index)
      for doc_id in range(causal.EXPECTED_DOCUMENTS)
      for sample_index in range(args.samples_per_document)
  ]
  if sorted(keys) != expected_keys or len(set(keys)) != expected_rows:
    raise ValueError('reference trajectories do not cover the exact sample grid.')
  per_doc_source = {}
  per_doc_prompt = {}
  for row in references:
    doc_id = int(row['doc_id'])
    per_doc_source.setdefault(doc_id, set()).add(str(row['source_id']))
    per_doc_prompt.setdefault(doc_id, set()).add(row['prompt_image_sha256'])
  if any(len(values) != 1 for values in per_doc_source.values()):
    raise ValueError('reference source IDs changed across samples.')
  if any(len(values) != 1 for values in per_doc_prompt.values()):
    raise ValueError('reference prompt/image hashes changed across samples.')
  observed_source_hash = trajectory_lib.source_ids_hash([
      next(iter(per_doc_source[doc_id]))
      for doc_id in range(causal.EXPECTED_DOCUMENTS)
  ])
  if observed_source_hash != trajectory_lib.EXPECTED_SOURCE_ID_HASH:
    raise ValueError('reference held-out source-ID hash changed.')
  tokens = pd.concat(token_frames, ignore_index=True).sort_values(
      ['doc_id', 'sample_index', 'position'], kind='stable'
  ).reset_index(drop=True)
  if tokens.duplicated(['doc_id', 'sample_index', 'position']).any():
    raise ValueError('reference token rows contain duplicate positions.')
  if not tokens['nucleus_covered'].all():
    raise ValueError('reference token rows contain an uncovered nucleus.')
  numeric = tokens.select_dtypes(include=[np.number])
  if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
    raise ValueError('reference token rows contain non-finite values.')
  for (doc_id, sample_index), group in tokens.groupby(
      ['doc_id', 'sample_index'], sort=True
  ):
    expected_length = next(
        int(row['response_length']) for row in references
        if int(row['doc_id']) == int(doc_id)
        and int(row['sample_index']) == int(sample_index)
    )
    if group['position'].tolist() != list(range(expected_length)):
      raise ValueError(
          f'reference positions changed for {doc_id}/{sample_index}.'
      )
  threshold = causal.reference_threshold(
      tokens['js_truncated'].to_numpy(dtype=np.float64),
      percentile=args.percentile,
  )
  output_dir = Path(args.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  references = sorted(
      references, key=lambda row: (int(row['doc_id']), int(row['sample_index']))
  )
  reference_path = output_dir / 'reference_trajectories.jsonl'
  trajectory_lib.write_jsonl(reference_path, references)
  token_path = output_dir / 'reference_token_metrics.parquet'
  tokens.to_parquet(token_path, index=False, compression='zstd')
  summary_path = output_dir / 'reference_summary.csv'
  pd.DataFrame([{
      'documents': causal.EXPECTED_DOCUMENTS,
      'samples_per_document': args.samples_per_document,
      'trajectories': len(references),
      'tokens': len(tokens),
      'relaxed_score_mean': float(np.mean([
          row['relaxed_score'] for row in references
      ])),
      'full_correct_accuracy': float(np.mean([
          row['full_correct'] for row in references
      ])),
      'response_length_mean': float(np.mean([
          row['response_length'] for row in references
      ])),
      'truncated_fraction': float(np.mean([
          row['truncated'] for row in references
      ])),
      'truncated_js_p95': threshold,
  }]).to_csv(summary_path, index=False, float_format='%.12g')
  threshold_manifest = {
      'threshold_schema_version': 1,
      'task': 'chartqapro',
      'checkpoint_step': manifests[0]['config']['checkpoint_step'],
      'reference_policy': 'grpo_checkpoint_40',
      'documents': causal.EXPECTED_DOCUMENTS,
      'samples_per_document': args.samples_per_document,
      'reference_trajectories': len(references),
      'reference_tokens': len(tokens),
      'percentile': args.percentile,
      'distribution': 'independently_top_p_truncated_and_renormalized',
      'top_p': manifests[0]['config']['top_p'],
      'truncated_js_percentile_value': threshold,
      'seed_namespace': manifests[0]['config']['namespace'],
      'source_ids_sha256': observed_source_hash,
      'reference_trajectories_sha256': _sha256(reference_path),
      'reference_token_metrics_sha256': _sha256(token_path),
  }
  _write_json(output_dir / 'threshold_manifest.json', threshold_manifest)
  merge_manifest = {
      'merge_schema_version': 1,
      'phase': 'merge_references',
      'source_revision': manifests[0]['source_revision'],
      'config': manifests[0]['config'],
      'config_sha256': manifests[0]['config_sha256'],
      'documents': causal.EXPECTED_DOCUMENTS,
      'samples_per_document': args.samples_per_document,
      'trajectories': len(references),
      'tokens': len(tokens),
      'source_ids_sha256': observed_source_hash,
      'shard_success_sha256': {
          root.name: _sha256(root / '_SUCCESS') for root in roots
      },
      'artifacts_sha256': {
          reference_path.name: _sha256(reference_path),
          token_path.name: _sha256(token_path),
          summary_path.name: _sha256(summary_path),
          'threshold_manifest.json': _sha256(
              output_dir / 'threshold_manifest.json'
          ),
      },
  }
  _write_json(output_dir / 'reference_merge_manifest.json', merge_manifest)
  print(json.dumps({
      'status': 'REFERENCES_MERGED',
      'trajectories': len(references),
      'tokens': len(tokens),
      'truncated_js_p95': threshold,
  }, sort_keys=True), flush=True)


def _cross_part_valid(
    path: Path,
    *,
    config_sha256: str,
    doc_id: int,
    sample_index: int,
    direction: str,
    budgets: Sequence[int],
) -> bool:
  if not path.is_file():
    return False
  value = json.loads(path.read_text(encoding='utf-8'))
  return _cross_part_value_valid(
      value,
      config_sha256=config_sha256,
      doc_id=doc_id,
      sample_index=sample_index,
      direction=direction,
      budgets=budgets,
  )


def _cross_part_value_valid(
    value: Mapping[str, Any],
    *,
    config_sha256: str,
    doc_id: int,
    sample_index: int,
    direction: str,
    budgets: Sequence[int],
) -> bool:
  return (
      value.get('config_sha256') == config_sha256
      and int(value.get('doc_id', -1)) == doc_id
      and int(value.get('sample_index', -1)) == sample_index
      and value.get('direction') == direction
      and [int(row['budget']) for row in value.get('rows', [])]
      == [int(budget) for budget in budgets]
  )


def _cross_bundle_header(
    *,
    config_sha256: str,
    doc_id: int,
    samples_per_document: int,
    budgets: Sequence[int],
) -> dict[str, Any]:
  return {
      'bundle_schema_version': 1,
      'kind': 'cross_sample_document_bundle',
      'config_sha256': config_sha256,
      'doc_id': doc_id,
      'samples_per_document': samples_per_document,
      'directions': list(causal.DIRECTIONS),
      'budgets': [int(value) for value in budgets],
      'parts': samples_per_document * len(causal.DIRECTIONS),
  }


def _write_cross_bundle(
    path: Path,
    *,
    config_sha256: str,
    doc_id: int,
    samples_per_document: int,
    budgets: Sequence[int],
    part_paths: Sequence[Path],
) -> None:
  """Write one compressed local resume object for a complete document."""
  expected_parts = samples_per_document * len(causal.DIRECTIONS)
  if len(part_paths) != expected_parts:
    raise ValueError(
        f'document bundle expected {expected_parts} parts, got {len(part_paths)}.'
    )
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(path.suffix + '.tmp')
  header = _cross_bundle_header(
      config_sha256=config_sha256,
      doc_id=doc_id,
      samples_per_document=samples_per_document,
      budgets=budgets,
  )
  with gzip.open(
      temporary, mode='wt', encoding='utf-8', compresslevel=6, newline='\n'
  ) as stream:
    stream.write(trajectory_lib.canonical_json(header) + '\n')
    for part_path in part_paths:
      value = json.loads(part_path.read_text(encoding='utf-8'))
      stream.write(trajectory_lib.canonical_json(value) + '\n')
  temporary.replace(path)


def _iter_cross_bundle_parts(path: Path):
  with gzip.open(path, mode='rt', encoding='utf-8') as stream:
    header_line = stream.readline()
    if not header_line:
      raise ValueError(f'empty cross-sampling bundle: {path}.')
    header = json.loads(header_line)
    for line in stream:
      if line.strip():
        yield header, json.loads(line)


def _cross_bundle_valid(
    path: Path,
    *,
    config_sha256: str,
    doc_id: int,
    samples_per_document: int,
    budgets: Sequence[int],
    compatible_config_sha256s: Sequence[str] = (),
) -> bool:
  if not path.is_file():
    return False
  allowed_config_sha256s = {
      config_sha256, *map(str, compatible_config_sha256s)
  }
  observed_keys: set[tuple[int, str]] = set()
  try:
    observed_parts = 0
    for header, part in _iter_cross_bundle_parts(path):
      header_config_sha256 = str(header.get('config_sha256', ''))
      if header_config_sha256 not in allowed_config_sha256s:
        return False
      expected_header = _cross_bundle_header(
          config_sha256=header_config_sha256,
          doc_id=doc_id,
          samples_per_document=samples_per_document,
          budgets=budgets,
      )
      if header != expected_header:
        return False
      sample_index = int(part.get('sample_index', -1))
      direction = str(part.get('direction', ''))
      if not _cross_part_value_valid(
          part,
          config_sha256=header_config_sha256,
          doc_id=doc_id,
          sample_index=sample_index,
          direction=direction,
          budgets=budgets,
      ):
        return False
      key = (sample_index, direction)
      if key in observed_keys:
        return False
      observed_keys.add(key)
      observed_parts += 1
  except (EOFError, OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
    return False
  expected_keys = {
      (sample_index, direction)
      for sample_index in range(samples_per_document)
      for direction in causal.DIRECTIONS
  }
  return (
      observed_parts == samples_per_document * len(causal.DIRECTIONS)
      and observed_keys == expected_keys
  )


def _cross_checkpoint_ranges(
    samples_per_document: int, checkpoint_samples: int
) -> tuple[tuple[int, int], ...]:
  """Return half-open sample ranges for immutable partial checkpoints."""
  if samples_per_document <= 0:
    raise ValueError('samples_per_document must be positive.')
  if checkpoint_samples <= 0:
    raise ValueError('checkpoint_samples must be positive.')
  return tuple(
      (start, min(start + checkpoint_samples, samples_per_document))
      for start in range(0, samples_per_document, checkpoint_samples)
  )


def _cross_checkpoint_header(
    *,
    config_sha256: str,
    doc_id: int,
    samples_per_document: int,
    sample_start: int,
    sample_end: int,
    budgets: Sequence[int],
) -> dict[str, Any]:
  if not 0 <= sample_start < sample_end <= samples_per_document:
    raise ValueError('invalid partial-checkpoint sample range.')
  return {
      'checkpoint_schema_version': 1,
      'kind': 'cross_sample_document_checkpoint',
      'config_sha256': config_sha256,
      'doc_id': doc_id,
      'samples_per_document': samples_per_document,
      'sample_start': sample_start,
      'sample_end': sample_end,
      'directions': list(causal.DIRECTIONS),
      'budgets': [int(value) for value in budgets],
      'parts': (sample_end - sample_start) * len(causal.DIRECTIONS),
  }


def _write_cross_checkpoint(
    path: Path,
    *,
    config_sha256: str,
    doc_id: int,
    samples_per_document: int,
    sample_start: int,
    sample_end: int,
    budgets: Sequence[int],
    part_paths: Sequence[Path],
) -> None:
  """Write one compressed checkpoint for a complete sample-index chunk."""
  header = _cross_checkpoint_header(
      config_sha256=config_sha256,
      doc_id=doc_id,
      samples_per_document=samples_per_document,
      sample_start=sample_start,
      sample_end=sample_end,
      budgets=budgets,
  )
  if len(part_paths) != header['parts']:
    raise ValueError(
        f'partial checkpoint expected {header["parts"]} parts, '
        f'got {len(part_paths)}.'
    )
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(path.suffix + '.tmp')
  with gzip.open(
      temporary, mode='wt', encoding='utf-8', compresslevel=6, newline='\n'
  ) as stream:
    stream.write(trajectory_lib.canonical_json(header) + '\n')
    for part_path in part_paths:
      value = json.loads(part_path.read_text(encoding='utf-8'))
      stream.write(trajectory_lib.canonical_json(value) + '\n')
  temporary.replace(path)


def _cross_checkpoint_valid(
    path: Path,
    *,
    config_sha256: str,
    doc_id: int,
    samples_per_document: int,
    sample_start: int,
    sample_end: int,
    budgets: Sequence[int],
) -> bool:
  if not path.is_file():
    return False
  expected_header = _cross_checkpoint_header(
      config_sha256=config_sha256,
      doc_id=doc_id,
      samples_per_document=samples_per_document,
      sample_start=sample_start,
      sample_end=sample_end,
      budgets=budgets,
  )
  expected_keys = {
      (sample_index, direction)
      for sample_index in range(sample_start, sample_end)
      for direction in causal.DIRECTIONS
  }
  observed_keys: set[tuple[int, str]] = set()
  try:
    for header, part in _iter_cross_bundle_parts(path):
      if header != expected_header:
        return False
      sample_index = int(part.get('sample_index', -1))
      direction = str(part.get('direction', ''))
      if not _cross_part_value_valid(
          part,
          config_sha256=config_sha256,
          doc_id=doc_id,
          sample_index=sample_index,
          direction=direction,
          budgets=budgets,
      ):
        return False
      key = (sample_index, direction)
      if key in observed_keys:
        return False
      observed_keys.add(key)
  except (EOFError, OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
    return False
  return observed_keys == expected_keys


def _restore_cross_checkpoint_parts(
    checkpoint_path: Path,
    parts_dir: Path,
    *,
    config_sha256: str,
    doc_id: int,
    samples_per_document: int,
    sample_start: int,
    sample_end: int,
    budgets: Sequence[int],
) -> list[Path]:
  """Validate a published checkpoint and materialize its local part files."""
  if not _cross_checkpoint_valid(
      checkpoint_path,
      config_sha256=config_sha256,
      doc_id=doc_id,
      samples_per_document=samples_per_document,
      sample_start=sample_start,
      sample_end=sample_end,
      budgets=budgets,
  ):
    raise ValueError(f'invalid partial checkpoint: {checkpoint_path}.')
  restored = []
  for _, part in _iter_cross_bundle_parts(checkpoint_path):
    part_path = parts_dir / (
        f'doc_{doc_id:05d}_sample_{int(part["sample_index"]):03d}_'
        f'{part["direction"]}.json'
    )
    _write_json(part_path, part)
    restored.append(part_path)
  return restored


def _publish_file_once(local_path: Path, output_path: Path) -> None:
  """Copy a completed local artifact to the bucket with one open/close cycle."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  with local_path.open('rb') as source, output_path.open('wb') as destination:
    shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
  if (
      local_path.stat().st_size != output_path.stat().st_size
      or _sha256(local_path) != _sha256(output_path)
  ):
    raise ValueError(f'published artifact checksum mismatch: {output_path}.')


def _parse_selected_dense_budgets(value: str) -> tuple[int, ...]:
  try:
    parsed = tuple(int(item.strip()) for item in value.split(','))
  except ValueError as error:
    raise argparse.ArgumentTypeError(
        'selected dense budgets must be comma-separated integers.'
    ) from error
  try:
    return causal.selected_dense_budgets(parsed)
  except ValueError as error:
    raise argparse.ArgumentTypeError(str(error)) from error


def _uses_dense_reuse(args: argparse.Namespace) -> bool:
  return args.budget_mode in ('dense', 'selected_dense')


def _crosssample_budgets(args: argparse.Namespace) -> tuple[int, ...]:
  if args.budget_mode == 'sparse':
    return causal.BUDGETS
  if args.budget_mode == 'dense':
    return causal.dense_budgets(args.dense_max_budget)
  if args.budget_mode == 'selected_dense':
    if args.selected_dense_budgets is None:
      raise ValueError(
          'selected_dense mode requires --selected-dense-budgets.'
      )
    return causal.selected_dense_budgets(args.selected_dense_budgets)
  raise ValueError(f'unknown cross-sampling budget mode: {args.budget_mode!r}.')


def _crosssample_thresholds(
    args: argparse.Namespace,
    threshold_manifest: Mapping[str, Any],
) -> dict[str, float]:
  """Resolve either the reference p95 or an explicit directional pair."""
  forward = args.forward_threshold
  reverse = args.reverse_threshold
  if (forward is None) != (reverse is None):
    raise ValueError(
        'forward_threshold and reverse_threshold must be set together.'
    )
  if forward is None:
    scalar = float(threshold_manifest['truncated_js_percentile_value'])
    return causal.validate_directional_thresholds({
        direction: scalar for direction in causal.DIRECTIONS
    })
  return causal.validate_directional_thresholds({
      'forward': forward,
      'reverse': reverse,
  })


def _reference_rows_for_samples(
    references: Sequence[Mapping[str, Any]],
    *,
    samples_per_document: int,
    allow_audited_prefix: bool,
) -> dict[tuple[int, int], Mapping[str, Any]]:
  """Select an exact grid or a fixed-threshold prefix of an audited grid."""
  rows = {
      (int(row['doc_id']), int(row['sample_index'])): row
      for row in references
  }
  if len(rows) != len(references):
    raise ValueError('reference trajectories contain duplicate keys.')
  expected = {
      (doc_id, sample_index)
      for doc_id in range(causal.EXPECTED_DOCUMENTS)
      for sample_index in range(samples_per_document)
  }
  if set(rows) == expected:
    return rows
  if allow_audited_prefix and expected < set(rows):
    return {key: rows[key] for key in expected}
  raise ValueError('reference trajectories do not cover the causal sample grid.')


def _endpoint_equal(
    first: Mapping[str, np.ndarray], second: Mapping[str, np.ndarray]
) -> bool:
  return all(
      np.array_equal(first[name], second[name])
      for name in ('selected_token', 'decision_valid', 'output_valid')
  )


def _causal_row(
    *,
    result: Mapping[str, np.ndarray],
    decoded: Mapping[str, Any],
    trajectory: Mapping[str, Any],
    doc_id: int,
    sample_index: int,
    direction: str,
    budget: int,
    base_seed: int,
    grpo_seed: int,
    threshold: float,
) -> dict[str, Any]:
  decision_valid = np.asarray(result['decision_valid'], dtype=bool)
  triggered = np.asarray(result['triggered'], dtype=bool) & decision_valid
  effective = np.asarray(result['effective'], dtype=bool) & decision_valid
  positions = np.flatnonzero(triggered)
  if budget >= 0 and len(positions) > budget:
    raise ValueError('cross-sampling exceeded its intervention budget.')
  primary_key = 'base_sample' if direction == 'forward' else 'grpo_sample'
  intervention_key = 'grpo_sample' if direction == 'forward' else 'base_sample'
  return {
      'task': 'chartqapro',
      'doc_id': doc_id,
      'source_id': trajectory['source_id'],
      'sample_index': sample_index,
      'trajectory_id': (
          f'{doc_id}_{sample_index}_{direction}_{causal.budget_label(budget)}'
      ),
      'direction': direction,
      'primary_policy': 'base' if direction == 'forward' else 'grpo',
      'intervention_policy': 'grpo' if direction == 'forward' else 'base',
      'budget': budget,
      'budget_label': causal.budget_label(budget),
      'threshold': threshold,
      'base_seed': base_seed,
      'grpo_seed': grpo_seed,
      'prompt_image_sha256': trajectory['prompt_image_sha256'],
      'question_type': trajectory['question_type'],
      'intervention_count': int(triggered.sum()),
      'effective_count': int(effective.sum()),
      'intervention_positions': positions.tolist(),
      'effective_positions': np.flatnonzero(effective).tolist(),
      'primary_tokens_at_interventions': np.asarray(
          result[primary_key], dtype=np.int32
      )[positions].tolist(),
      'intervention_tokens_at_interventions': np.asarray(
          result[intervention_key], dtype=np.int32
      )[positions].tolist(),
      'truncated_js_at_interventions': np.asarray(
          result['js_truncated'], dtype=np.float64
      )[positions].tolist(),
      **decoded,
  }


def cross_sample_command(args: argparse.Namespace) -> None:
  vm_worker_index, pod_worker_index, workers_per_pod = (
      _initialize_logical_shard(args)
  )
  trajectory_path, trajectories, heldout = _load_inputs(args)
  reference_path = Path(args.reference_trajectories)
  references = _load_jsonl(reference_path)
  threshold_path = Path(args.threshold_manifest)
  threshold_manifest = json.loads(threshold_path.read_text(encoding='utf-8'))
  thresholds = _crosssample_thresholds(args, threshold_manifest)
  fixed_directional = args.forward_threshold is not None
  reference_rows = _reference_rows_for_samples(
      references,
      samples_per_document=args.samples_per_document,
      allow_audited_prefix=fixed_directional,
  )
  reference_samples = int(threshold_manifest['samples_per_document'])
  if (
      float(threshold_manifest['percentile']) != 95.0
      or (
          reference_samples < args.samples_per_document
          if fixed_directional
          else reference_samples != args.samples_per_document
      )
      or threshold_manifest['reference_trajectories_sha256']
      != _sha256(reference_path)
  ):
    raise ValueError('cross-sampling threshold/reference contract changed.')
  owned_ids = chartqapro_passk.shard_doc_ids(
      len(trajectories), args.worker_count, args.worker_index
  )
  (
      processor, config, mesh, base_model, grpo_model,
      checkpoint_counters, model_identity,
  ) = _load_models(args)
  stop_token_ids, pad_token_id = _tokenizer_contract(processor)
  budgets = _crosssample_budgets(args)
  checkpoint_ranges = _cross_checkpoint_ranges(
      args.samples_per_document, args.checkpoint_samples
  )
  dense_reuse = _uses_dense_reuse(args)
  run_config = {
      'phase': 'cross_sample',
      'source_revision': _source_revision(),
      'trajectory_input_sha256': _sha256(trajectory_path),
      'reference_trajectories_sha256': _sha256(reference_path),
      'threshold_manifest_sha256': _sha256(threshold_path),
      'checkpoint_step': args.checkpoint_step,
      'checkpoint_counters': checkpoint_counters,
      'model_identity': model_identity,
      'namespace': args.seed_namespace,
      'samples_per_document': args.samples_per_document,
      'pod_count': args.pod_count,
      'workers_per_pod': workers_per_pod,
      'budget_mode': args.budget_mode,
      'dense_max_budget': (
          args.dense_max_budget if args.budget_mode == 'dense' else None
      ),
      'dense_execution': (
          'unlimited_dual_policy_trunk_then_primary_prefix_branches'
          if dense_reuse else None
      ),
      'resume_artifact_layout': (
          'gzip_jsonl_sample_checkpoints_plus_one_bundle_per_document'
      ),
      'bucket_uploads_per_document': len(checkpoint_ranges) + 1,
      'checkpoint_samples': args.checkpoint_samples,
      'budgets': list(budgets),
      'directions': list(causal.DIRECTIONS),
      'max_new_tokens': args.max_new_tokens,
      'cache_size': args.cache_size,
      'top_p': args.top_p,
      'temperature': 1.0,
      'top_k': None,
      'presence_penalty': 0.0,
      'candidate_cap': args.candidate_cap,
  }
  if args.budget_mode == 'selected_dense':
    run_config['selected_dense_budgets'] = list(budgets)
  if args.forward_threshold is None:
    # Preserve the legacy scalar schema exactly so the existing p95 artifacts
    # remain compatible when this revision is used for a resume.
    run_config['threshold'] = thresholds['forward']
  else:
    run_config['threshold_protocol'] = 'fixed_directional'
    run_config['thresholds'] = thresholds
    if reference_samples != args.samples_per_document:
      run_config['reference_sample_selection'] = {
          'kind': 'zero_based_prefix',
          'selected_samples_per_document': args.samples_per_document,
          'audited_reference_samples_per_document': reference_samples,
      }
  if args.seed_namespace != threshold_manifest['seed_namespace']:
    raise ValueError('cross-sampling seed namespace differs from references.')
  config_sha256 = _canonical_hash(run_config)
  compatible_config_sha256s = []
  for source_revision in args.compatible_resume_source_revision:
    compatible_run_config = _legacy_cross_sample_run_config(
        run_config, source_revision
    )
    compatible_config_sha256s.append(_canonical_hash(compatible_run_config))
  for source_revision in args.compatible_checkpoint_source_revision:
    compatible_config_sha256s.append(_canonical_hash(
        _same_layout_cross_sample_run_config(run_config, source_revision)
    ))
  compatible_config_sha256s = sorted(set(compatible_config_sha256s))
  local_staging_root = Path(args.local_staging_root).resolve()
  if (
      local_staging_root != Path('/tmp')
      and Path('/tmp') not in local_staging_root.parents
  ):
    raise ValueError('local_staging_root must be located under /tmp.')
  local_shard_root = (
      local_staging_root / config_sha256 / f'shard_{args.worker_index:05d}'
  )
  local_parts_dir = local_shard_root / 'parts'
  local_bundles_dir = local_shard_root / 'bundles'
  local_checkpoints_dir = local_shard_root / 'checkpoints'
  local_parts_dir.mkdir(parents=True, exist_ok=True)
  local_bundles_dir.mkdir(parents=True, exist_ok=True)
  local_checkpoints_dir.mkdir(parents=True, exist_ok=True)

  endpoint_control = None
  if args.worker_index == args.control_worker_index:
    control_doc_id = owned_ids[0]
    inputs = _prepare_inputs(
        trajectories[control_doc_id],
        heldout[control_doc_id],
        processor,
        config,
        prompt_length=args.prompt_length,
        image_size=args.image_size,
    )
    base_seed, grpo_seed = _seeds(
        control_doc_id, 0, args.seed_namespace
    )
    common = dict(
        base_model=base_model,
        grpo_model=grpo_model,
        mesh=mesh,
        inputs=inputs,
        base_seed=base_seed,
        grpo_seed=grpo_seed,
        stop_token_ids=stop_token_ids,
        pad_token_id=pad_token_id,
        args=args,
    )
    base_primary = _run_crosssample(
        **common,
        primary_is_grpo=False,
        threshold=thresholds['forward'],
        budget=0,
    )
    grpo_primary = _run_crosssample(
        **common,
        primary_is_grpo=True,
        threshold=thresholds['reverse'],
        budget=0,
    )
    always_grpo = _run_crosssample(
        **common, primary_is_grpo=False, threshold=-1.0, budget=-1
    )
    always_base = _run_crosssample(
        **common, primary_is_grpo=True, threshold=-1.0, budget=-1
    )
    endpoint_control = {
        'worker_index': args.worker_index,
        'doc_id': control_doc_id,
        'sample_index': 0,
        'budget_zero_base_primary_exact': _endpoint_equal(
            base_primary, always_base
        ),
        'budget_zero_grpo_primary_exact': _endpoint_equal(
            grpo_primary, always_grpo
        ),
    }
    if not all(
        value for key, value in endpoint_control.items() if key.endswith('_exact')
    ):
      raise ValueError('production always-switch endpoint invariant failed.')

  shard_root = Path(args.output_dir) / f'shard_{args.worker_index:05d}'
  bundles_dir = shard_root / 'document_bundles'
  checkpoints_dir = shard_root / 'document_checkpoints'
  bundles_dir.mkdir(parents=True, exist_ok=True)
  checkpoints_dir.mkdir(parents=True, exist_ok=True)
  for ordinal, doc_id in enumerate(owned_ids, start=1):
    bundle_path = bundles_dir / f'doc_{doc_id:05d}.jsonl.gz'
    if _cross_bundle_valid(
        bundle_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        samples_per_document=args.samples_per_document,
        budgets=budgets,
        compatible_config_sha256s=compatible_config_sha256s,
    ):
      print(
          f'[cross-sample] worker={args.worker_index} document={doc_id} '
          f'ordinal={ordinal}/{len(owned_ids)} status=bundle-resume-skip',
          flush=True,
      )
      continue
    checkpoint_paths = {
        (sample_start, sample_end): (
            checkpoints_dir
            / f'doc_{doc_id:05d}'
            / f'samples_{sample_start:03d}_{sample_end - 1:03d}.jsonl.gz'
        )
        for sample_start, sample_end in checkpoint_ranges
    }
    for (sample_start, sample_end), checkpoint_path in checkpoint_paths.items():
      if not _cross_checkpoint_valid(
          checkpoint_path,
          config_sha256=config_sha256,
          doc_id=doc_id,
          samples_per_document=args.samples_per_document,
          sample_start=sample_start,
          sample_end=sample_end,
          budgets=budgets,
      ):
        continue
      _restore_cross_checkpoint_parts(
          checkpoint_path,
          local_parts_dir,
          config_sha256=config_sha256,
          doc_id=doc_id,
          samples_per_document=args.samples_per_document,
          sample_start=sample_start,
          sample_end=sample_end,
          budgets=budgets,
      )
      print(
          f'[cross-sample] worker={args.worker_index} document={doc_id} '
          f'ordinal={ordinal}/{len(owned_ids)} samples={sample_start}-'
          f'{sample_end - 1} status=checkpoint-resume-skip',
          flush=True,
      )
    trajectory = trajectories[doc_id]
    inputs = _prepare_inputs(
        trajectory,
        heldout[doc_id],
        processor,
        config,
        prompt_length=args.prompt_length,
        image_size=args.image_size,
    )
    for sample_index in range(args.samples_per_document):
      base_seed, grpo_seed = _seeds(
          doc_id, sample_index, args.seed_namespace
      )
      reference = reference_rows[(doc_id, sample_index)]
      if (
          int(reference['base_seed']) != base_seed
          or int(reference['grpo_seed']) != grpo_seed
          or reference['prompt_image_sha256']
          != trajectory['prompt_image_sha256']
      ):
        raise ValueError(f'reference seed/prompt drift at {doc_id}/{sample_index}.')
      for direction in causal.DIRECTIONS:
        threshold = thresholds[direction]
        part_path = local_parts_dir / (
            f'doc_{doc_id:05d}_sample_{sample_index:03d}_{direction}.json'
        )
        if _cross_part_valid(
            part_path,
            config_sha256=config_sha256,
            doc_id=doc_id,
            sample_index=sample_index,
            direction=direction,
            budgets=budgets,
        ):
          print(
              f'[cross-sample] worker={args.worker_index} document={doc_id} '
              f'ordinal={ordinal}/{len(owned_ids)} sample={sample_index} '
              f'direction={direction} status=resume-skip',
              flush=True,
          )
          continue
        rows = []
        unlimited_result = None
        unlimited_decoded = None
        trigger_positions = np.empty((0,), dtype=np.int64)
        if _uses_dense_reuse(args):
          unlimited_result = _run_crosssample(
              base_model,
              grpo_model,
              mesh,
              inputs,
              base_seed=base_seed,
              grpo_seed=grpo_seed,
              primary_is_grpo=(direction == 'reverse'),
              threshold=threshold,
              budget=-1,
              stop_token_ids=stop_token_ids,
              pad_token_id=pad_token_id,
              args=args,
          )
          trigger_positions = np.flatnonzero(
              np.asarray(unlimited_result['triggered'], dtype=bool)
              & np.asarray(unlimited_result['decision_valid'], dtype=bool)
          )
          unlimited_decoded = _decode_result(
              unlimited_result, processor, heldout[doc_id]
          )
        for budget in budgets:
          if direction == 'reverse' and budget == 0:
            # This is the primary-policy endpoint generated in the reference
            # phase with identical RNG streams. Reuse it byte-for-byte rather
            # than spending another dual-policy decoding pass.
            rows.append({
                'task': 'chartqapro',
                'doc_id': doc_id,
                'source_id': trajectory['source_id'],
                'sample_index': sample_index,
                'trajectory_id': (
                    f'{doc_id}_{sample_index}_reverse_0'
                ),
                'direction': 'reverse',
                'primary_policy': 'grpo',
                'intervention_policy': 'base',
                'budget': 0,
                'budget_label': '0',
                'threshold': threshold,
                'base_seed': base_seed,
                'grpo_seed': grpo_seed,
                'prompt_image_sha256': trajectory['prompt_image_sha256'],
                'question_type': trajectory['question_type'],
                'intervention_count': 0,
                'effective_count': 0,
                'intervention_positions': [],
                'effective_positions': [],
                'primary_tokens_at_interventions': [],
                'intervention_tokens_at_interventions': [],
                'truncated_js_at_interventions': [],
                'completion_token_ids': reference['completion_token_ids'],
                'text': reference['text'],
                'parsed_answer': reference['parsed_answer'],
                'relaxed_score': float(reference['relaxed_score']),
                'full_correct': bool(reference['full_correct']),
                'response_length': int(reference['response_length']),
                'decision_count': int(reference['decision_count']),
                'terminated': bool(reference['terminated']),
                'truncated': bool(reference['truncated']),
                'reference_content_sha256': _canonical_hash(reference),
            })
            continue
          if _uses_dense_reuse(args):
            assert unlimited_result is not None
            assert unlimited_decoded is not None
            if budget == -1 or budget >= len(trigger_positions):
              result = unlimited_result
              decoded = unlimited_decoded
            else:
              prefix_length = (
                  0 if budget == 0
                  else int(trigger_positions[budget - 1]) + 1
              )
              primary_model = grpo_model if direction == 'reverse' else base_model
              primary_seed = grpo_seed if direction == 'reverse' else base_seed
              branch = _run_primary_branch(
                  primary_model,
                  mesh,
                  inputs,
                  prefix_tokens=np.asarray(
                      unlimited_result['selected_token'], dtype=np.int32
                  ),
                  prefix_length=prefix_length,
                  seed=primary_seed,
                  stop_token_ids=stop_token_ids,
                  pad_token_id=pad_token_id,
                  args=args,
              )
              result = _compose_dense_branch_result(
                  unlimited_result,
                  branch,
                  prefix_length=prefix_length,
                  budget=budget,
              )
              decoded = _decode_result(result, processor, heldout[doc_id])
          else:
            result = _run_crosssample(
                base_model,
                grpo_model,
                mesh,
                inputs,
                base_seed=base_seed,
                grpo_seed=grpo_seed,
                primary_is_grpo=(direction == 'reverse'),
                threshold=threshold,
                budget=budget,
                stop_token_ids=stop_token_ids,
                pad_token_id=pad_token_id,
                args=args,
            )
            decoded = _decode_result(result, processor, heldout[doc_id])
          rows.append(_causal_row(
              result=result,
              decoded=decoded,
              trajectory=trajectory,
              doc_id=doc_id,
              sample_index=sample_index,
              direction=direction,
              budget=budget,
              base_seed=base_seed,
              grpo_seed=grpo_seed,
              threshold=threshold,
          ))
        if len(rows) != len(budgets):
          raise ValueError(
              f'causal condition {doc_id}/{sample_index}/{direction} '
              'has an incomplete budget grid.'
          )
        _write_json(part_path, {
            'config_sha256': config_sha256,
            'doc_id': doc_id,
            'sample_index': sample_index,
            'direction': direction,
            'rows': rows,
        })
        print(
            f'[cross-sample] worker={args.worker_index} document={doc_id} '
            f'ordinal={ordinal}/{len(owned_ids)} sample={sample_index} '
            f'direction={direction} rows={len(rows)}',
            flush=True,
        )

      completed_sample_end = sample_index + 1
      completed_range = next(
          (
              (sample_start, sample_end)
              for sample_start, sample_end in checkpoint_ranges
              if sample_end == completed_sample_end
          ),
          None,
      )
      if completed_range is None:
        continue
      sample_start, sample_end = completed_range
      checkpoint_path = checkpoint_paths[completed_range]
      if _cross_checkpoint_valid(
          checkpoint_path,
          config_sha256=config_sha256,
          doc_id=doc_id,
          samples_per_document=args.samples_per_document,
          sample_start=sample_start,
          sample_end=sample_end,
          budgets=budgets,
      ):
        continue
      checkpoint_part_paths = [
          local_parts_dir
          / f'doc_{doc_id:05d}_sample_{chunk_sample_index:03d}_{direction}.json'
          for chunk_sample_index in range(sample_start, sample_end)
          for direction in causal.DIRECTIONS
      ]
      local_checkpoint_path = (
          local_checkpoints_dir
          / f'doc_{doc_id:05d}_samples_{sample_start:03d}_'
          f'{sample_end - 1:03d}.jsonl.gz'
      )
      _write_cross_checkpoint(
          local_checkpoint_path,
          config_sha256=config_sha256,
          doc_id=doc_id,
          samples_per_document=args.samples_per_document,
          sample_start=sample_start,
          sample_end=sample_end,
          budgets=budgets,
          part_paths=checkpoint_part_paths,
      )
      if not _cross_checkpoint_valid(
          local_checkpoint_path,
          config_sha256=config_sha256,
          doc_id=doc_id,
          samples_per_document=args.samples_per_document,
          sample_start=sample_start,
          sample_end=sample_end,
          budgets=budgets,
      ):
        raise ValueError(
            f'local partial checkpoint failed validation: {doc_id}/'
            f'{sample_start}-{sample_end - 1}.'
        )
      _publish_file_once(local_checkpoint_path, checkpoint_path)
      if not _cross_checkpoint_valid(
          checkpoint_path,
          config_sha256=config_sha256,
          doc_id=doc_id,
          samples_per_document=args.samples_per_document,
          sample_start=sample_start,
          sample_end=sample_end,
          budgets=budgets,
      ):
        raise ValueError(
            f'published partial checkpoint failed validation: {doc_id}/'
            f'{sample_start}-{sample_end - 1}.'
        )
      local_checkpoint_path.unlink()
      print(
          f'[cross-sample-checkpoint-upload] worker={args.worker_index} '
          f'document={doc_id} samples={sample_start}-{sample_end - 1} '
          'objects=1 conditions='
          f'{(sample_end - sample_start) * len(causal.DIRECTIONS)}',
          flush=True,
      )

    document_part_paths = [
        local_parts_dir
        / f'doc_{doc_id:05d}_sample_{sample_index:03d}_{direction}.json'
        for sample_index in range(args.samples_per_document)
        for direction in causal.DIRECTIONS
    ]
    local_bundle_path = local_bundles_dir / bundle_path.name
    _write_cross_bundle(
        local_bundle_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        samples_per_document=args.samples_per_document,
        budgets=budgets,
        part_paths=document_part_paths,
    )
    if not _cross_bundle_valid(
        local_bundle_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        samples_per_document=args.samples_per_document,
        budgets=budgets,
    ):
      raise ValueError(f'local document bundle failed validation: {doc_id}.')
    _publish_file_once(local_bundle_path, bundle_path)
    if not _cross_bundle_valid(
        bundle_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        samples_per_document=args.samples_per_document,
        budgets=budgets,
    ):
      raise ValueError(f'published document bundle failed validation: {doc_id}.')
    for path in document_part_paths:
      path.unlink()
    local_bundle_path.unlink()
    print(
        f'[cross-sample-upload] worker={args.worker_index} document={doc_id} '
        'objects=1 conditions='
        f'{args.samples_per_document * len(causal.DIRECTIONS)}',
        flush=True,
    )

  bundle_paths = [
      bundles_dir / f'doc_{doc_id:05d}.jsonl.gz' for doc_id in owned_ids
  ]
  if not all(
      _cross_bundle_valid(
          path,
          config_sha256=config_sha256,
          doc_id=doc_id,
          samples_per_document=args.samples_per_document,
          budgets=budgets,
          compatible_config_sha256s=compatible_config_sha256s,
      )
      for doc_id, path in zip(owned_ids, bundle_paths, strict=True)
  ):
    raise ValueError('resumed cross-sampling bundles are incomplete or invalid.')
  local_final_dir = local_shard_root / 'final'
  local_final_dir.mkdir(parents=True, exist_ok=True)
  local_response_path = local_final_dir / 'causal_trajectories.jsonl'
  local_response_temporary = local_response_path.with_suffix('.jsonl.tmp')
  metric_rows = []
  scalar_drop = {
      'completion_token_ids', 'intervention_positions', 'effective_positions',
      'primary_tokens_at_interventions', 'intervention_tokens_at_interventions',
      'truncated_js_at_interventions', 'text', 'parsed_answer',
  }
  row_count = 0
  with local_response_temporary.open('w', encoding='utf-8') as stream:
    for bundle_path in bundle_paths:
      for _, part in _iter_cross_bundle_parts(bundle_path):
        for row in part['rows']:
          stream.write(trajectory_lib.canonical_json(row) + '\n')
          metric_rows.append({
              key: value for key, value in row.items() if key not in scalar_drop
          })
          row_count += 1
  local_response_temporary.replace(local_response_path)
  response_path = shard_root / 'causal_trajectories.jsonl'
  _publish_file_once(local_response_path, response_path)
  metrics = pd.DataFrame(metric_rows).sort_values(
      ['doc_id', 'sample_index', 'direction', 'budget'], kind='stable'
  )
  local_metrics_path = local_final_dir / 'causal_metrics.parquet'
  metrics.to_parquet(local_metrics_path, index=False, compression='zstd')
  metrics_path = shard_root / 'causal_metrics.parquet'
  _publish_file_once(local_metrics_path, metrics_path)
  partial_checkpoint_objects = sum(
      path.is_file()
      for doc_id in owned_ids
      for path in (
          checkpoints_dir
          / f'doc_{doc_id:05d}'
          / f'samples_{sample_start:03d}_{sample_end - 1:03d}.jsonl.gz'
          for sample_start, sample_end in checkpoint_ranges
      )
  )
  legacy_condition_objects = (
      len(owned_ids)
      * args.samples_per_document
      * len(causal.DIRECTIONS)
  )
  resume_objects = len(bundle_paths) + partial_checkpoint_objects
  manifest = {
      'shard_schema_version': 3,
      'phase': 'cross_sample',
      'source_revision': _source_revision(),
      'worker_index': args.worker_index,
      'vm_worker_index': vm_worker_index,
      'pod_worker_index': pod_worker_index,
      'pod_index': args.pod_index,
      'pod_count': args.pod_count,
      'workers_per_pod': workers_per_pod,
      'worker_count': args.worker_count,
      'control_worker_index': args.control_worker_index,
      'endpoint_control': endpoint_control,
      'doc_ids': owned_ids,
      'documents': len(owned_ids),
      'rows': row_count,
      'config': run_config,
      'config_sha256': config_sha256,
      'compatible_resume_config_sha256s': compatible_config_sha256s,
      'artifacts_sha256': {
          response_path.name: _sha256(response_path),
          metrics_path.name: _sha256(metrics_path),
          'document_bundles': {
              path.name: _sha256(path) for path in bundle_paths
          },
      },
      'upload_summary': {
          'resume_objects': resume_objects,
          'final_document_objects': len(bundle_paths),
          'partial_checkpoint_samples': args.checkpoint_samples,
          'partial_checkpoint_objects': partial_checkpoint_objects,
          'maximum_completed_sample_indices_at_risk': (
              args.checkpoint_samples - 1
          ),
          'legacy_condition_objects': legacy_condition_objects,
          'resume_object_reduction_factor': (
              legacy_condition_objects / resume_objects
          ),
      },
  }
  _write_json(shard_root / '_SUCCESS', manifest)
  checkpoint_lib.finalize_distributed(
      args.finalization_barrier_key,
      timeout_seconds=args.finalization_timeout_seconds,
  )
  print(json.dumps({
      'status': 'CROSS_SAMPLED',
      'worker_index': args.worker_index,
      'documents': len(owned_ids),
      'rows': row_count,
  }, sort_keys=True), flush=True)


def merge_causal_command(args: argparse.Namespace) -> None:
  roots = [Path(value) for value in sorted(glob.glob(args.shard_glob))]
  if len(roots) != args.expected_shards:
    raise ValueError(
        f'expected {args.expected_shards} causal shards, found {len(roots)}.'
    )
  manifests = []
  trajectory_rows = []
  metric_frames = []
  for expected_index, root in enumerate(roots):
    success_path = root / '_SUCCESS'
    trajectory_path = root / 'causal_trajectories.jsonl'
    metrics_path = root / 'causal_metrics.parquet'
    if not all(
        path.is_file() for path in (success_path, trajectory_path, metrics_path)
    ):
      raise FileNotFoundError(f'incomplete causal shard: {root}.')
    manifest = json.loads(success_path.read_text(encoding='utf-8'))
    if int(manifest['worker_index']) != expected_index:
      raise ValueError(f'causal shard ordering mismatch at {root}.')
    if (
        manifest['artifacts_sha256'][trajectory_path.name] != _sha256(trajectory_path)
        or manifest['artifacts_sha256'][metrics_path.name] != _sha256(metrics_path)
    ):
      raise ValueError(f'causal artifact hash mismatch at {root}.')
    manifests.append(manifest)
    trajectory_rows.extend(_load_jsonl(trajectory_path))
    metric_frames.append(pd.read_parquet(metrics_path))
  source_revisions = sorted({
      str(manifest['source_revision']) for manifest in manifests
  })
  config_sha256s = sorted({
      str(manifest['config_sha256']) for manifest in manifests
  })
  scientific_configs = [
      _scientific_cross_sample_run_config(manifest['config'])
      for manifest in manifests
  ]
  scientific_config_sha256s = {
      _canonical_hash(config) for config in scientific_configs
  }
  if len(scientific_config_sha256s) != 1:
    raise ValueError(
        'causal shards used scientifically different configurations.'
    )
  controls = [
      manifest['endpoint_control'] for manifest in manifests
      if manifest['endpoint_control'] is not None
  ]
  if len(controls) != 1:
    raise ValueError('exactly one production endpoint control is required.')
  control = controls[0]
  if (
      int(control['worker_index'])
      != int(manifests[0]['control_worker_index'])
      or not control['budget_zero_base_primary_exact']
      or not control['budget_zero_grpo_primary_exact']
  ):
    raise ValueError('production endpoint controls did not pass exactly.')
  metrics = pd.concat(metric_frames, ignore_index=True)
  config = manifests[0]['config']
  scientific_config = scientific_configs[0]
  samples_per_document = int(config['samples_per_document'])
  budgets = tuple(int(value) for value in config['budgets'])
  metrics = causal.validate_causal_rows(
      metrics,
      samples_per_document=samples_per_document,
      budgets=budgets,
  ).sort_values(
      ['doc_id', 'sample_index', 'direction', 'budget'], kind='stable'
  ).reset_index(drop=True)
  dense_budget_coverage = None
  if config.get('budget_mode') in ('dense', 'selected_dense'):
    finite_budgets = [int(value) for value in budgets if int(value) >= 0]
    max_budget = max(finite_budgets)
    unlimited = metrics[metrics['budget'] == -1]
    maximum_needed = int(unlimited['intervention_count'].max())
    dense_budget_coverage = {
        'finite_max_budget': max_budget,
        'finite_budget_grid': finite_budgets,
        'maximum_unlimited_intervention_count': maximum_needed,
        'unlimited_trajectories_saturated_by_finite_grid': int(
            (unlimited['intervention_count'] <= max_budget).sum()
        ),
        'unlimited_trajectories': len(unlimited),
        'saturated_fraction': float(
            np.mean(unlimited['intervention_count'] <= max_budget)
        ),
    }
  if len(trajectory_rows) != len(metrics):
    raise ValueError('causal response and metric row counts differ.')
  trajectory_keys = {
      (
          int(row['doc_id']), int(row['sample_index']),
          row['direction'], int(row['budget'])
      ) for row in trajectory_rows
  }
  metric_keys = set(zip(
      metrics['doc_id'].astype(int),
      metrics['sample_index'].astype(int),
      metrics['direction'].astype(str),
      metrics['budget'].astype(int),
  ))
  if trajectory_keys != metric_keys or len(trajectory_keys) != len(trajectory_rows):
    raise ValueError('causal response/metric condition grids differ.')
  prompt_hashes = metrics.groupby('doc_id')['prompt_image_sha256'].nunique()
  source_ids = metrics.groupby('doc_id')['source_id'].nunique()
  if (prompt_hashes != 1).any() or (source_ids != 1).any():
    raise ValueError('prompt/image hashes or source IDs changed across conditions.')
  observed_source_hash = trajectory_lib.source_ids_hash(
      metrics.groupby('doc_id', sort=True)['source_id'].first().astype(str).tolist()
  )
  if observed_source_hash != trajectory_lib.EXPECTED_SOURCE_ID_HASH:
    raise ValueError('causal held-out source-ID hash changed.')
  reference_rows = [
      row for row in trajectory_rows
      if row['direction'] == 'reverse' and int(row['budget']) == 0
  ]
  if len(reference_rows) != (
      causal.EXPECTED_DOCUMENTS * samples_per_document
  ):
    raise ValueError('causal GRPO budget-zero endpoint is incomplete.')
  if any('reference_content_sha256' not in row for row in reference_rows):
    raise ValueError('GRPO budget-zero rows were not imported from references.')
  output_dir = Path(args.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  trajectory_rows = sorted(
      trajectory_rows,
      key=lambda row: (
          int(row['doc_id']), int(row['sample_index']),
          causal.DIRECTIONS.index(row['direction']),
          budgets.index(int(row['budget'])),
      ),
  )
  trajectory_path = output_dir / 'causal_trajectories.jsonl'
  trajectory_lib.write_jsonl(trajectory_path, trajectory_rows)
  metrics_path = output_dir / 'causal_metrics.parquet'
  metrics.to_parquet(metrics_path, index=False, compression='zstd')
  manifest = {
      'merge_schema_version': 2,
      'phase': 'merge_causal',
      'source_revision': (
          source_revisions[0] if len(source_revisions) == 1 else None
      ),
      'source_revisions': source_revisions,
      'config': manifests[0]['config'],
      'config_sha256': (
          config_sha256s[0] if len(config_sha256s) == 1 else None
      ),
      'config_sha256s': config_sha256s,
      'scientific_config': scientific_config,
      'scientific_config_sha256': next(iter(scientific_config_sha256s)),
      'documents': causal.EXPECTED_DOCUMENTS,
      'samples_per_document': samples_per_document,
      'directions': list(causal.DIRECTIONS),
      'budgets': list(budgets),
      'dense_budget_coverage': dense_budget_coverage,
      'rows': len(metrics),
      'source_ids_sha256': observed_source_hash,
      'endpoint_control': control,
      'shard_success_sha256': {
          root.name: _sha256(root / '_SUCCESS') for root in roots
      },
      'artifacts_sha256': {
          trajectory_path.name: _sha256(trajectory_path),
          metrics_path.name: _sha256(metrics_path),
      },
  }
  _write_json(output_dir / 'causal_merge_manifest.json', manifest)
  print(json.dumps({
      'status': 'CAUSAL_MERGED',
      'documents': causal.EXPECTED_DOCUMENTS,
      'rows': len(metrics),
  }, sort_keys=True), flush=True)


def report_causal_command(args: argparse.Namespace) -> None:
  merge_manifest = json.loads(
      Path(args.merge_manifest).read_text(encoding='utf-8')
  )
  threshold_manifest = json.loads(
      Path(args.threshold_manifest).read_text(encoding='utf-8')
  )
  causal.build_causal_report(
      Path(args.causal_parquet),
      Path(args.output_dir),
      merge_manifest=merge_manifest,
      threshold_manifest=threshold_manifest,
      resamples=args.bootstrap_resamples,
      bootstrap_seed=args.bootstrap_seed,
  )
  print(json.dumps({
      'status': 'CAUSAL_REPORTED', 'output': args.output_dir
  }, sort_keys=True), flush=True)


def _add_distributed_sampling_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument('--trajectories', required=True)
  parser.add_argument('--heldout-dir', required=True)
  parser.add_argument('--model-dir', required=True)
  parser.add_argument('--checkpoint-dir', required=True)
  parser.add_argument('--checkpoint-step', type=int, default=40)
  parser.add_argument('--worker-index', type=int, required=True)
  parser.add_argument('--worker-count', type=int, required=True)
  parser.add_argument('--pod-index', type=int, default=0)
  parser.add_argument('--pod-count', type=int, default=1)
  parser.add_argument(
      '--logical-workers-per-pod',
      type=int,
      default=None,
      help=(
          'Artifact-topology width when it differs from the physical JAX '
          'process count, for example 16 logical shards on an 8-host slice.'
      ),
  )
  parser.add_argument(
      '--logical-worker-offset',
      type=int,
      default=0,
      help='Offset of this physical process group inside the logical pod.',
  )
  parser.add_argument(
      '--independent-host',
      action='store_true',
      help=(
          'Do not form a multi-host JAX process group. The supplied worker '
          'index still selects one logical shard within pod-index/pod-count.'
      ),
  )
  parser.add_argument('--output-dir', required=True)
  parser.add_argument('--finalization-barrier-key', required=True)
  parser.add_argument('--startup-barrier-timeout-seconds', type=int, default=1800)
  parser.add_argument('--finalization-timeout-seconds', type=int, default=21600)
  parser.add_argument('--prompt-length', type=int, default=768)
  parser.add_argument('--max-new-tokens', type=int, default=8192)
  parser.add_argument('--cache-size', type=int, default=8960)
  parser.add_argument('--image-size', type=int, default=512)
  parser.add_argument('--top-p', type=float, default=0.7)
  parser.add_argument('--candidate-cap', type=int, default=4096)
  parser.add_argument('--samples-per-document', type=int, default=4)
  parser.add_argument(
      '--seed-namespace',
      default='chartqapro-lr3e5-step40-causal-v1',
  )


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  subparsers = parser.add_subparsers(dest='phase', required=True)

  references = subparsers.add_parser('sample-references')
  _add_distributed_sampling_arguments(references)
  references.set_defaults(func=sample_references_command)

  reference_merger = subparsers.add_parser('merge-references')
  reference_merger.add_argument('--shard-glob', required=True)
  reference_merger.add_argument('--expected-shards', type=int, default=16)
  reference_merger.add_argument('--samples-per-document', type=int, default=4)
  reference_merger.add_argument('--percentile', type=float, default=95.0)
  reference_merger.add_argument('--output-dir', required=True)
  reference_merger.set_defaults(func=merge_references_command)

  cross_sampler = subparsers.add_parser('cross-sample')
  _add_distributed_sampling_arguments(cross_sampler)
  cross_sampler.add_argument('--reference-trajectories', required=True)
  cross_sampler.add_argument('--threshold-manifest', required=True)
  cross_sampler.add_argument(
      '--forward-threshold', type=float, default=None,
      help=(
          'Optional fixed forward JS threshold. Must be supplied together '
          'with --reverse-threshold; otherwise the reference p95 is used.'
      ),
  )
  cross_sampler.add_argument(
      '--reverse-threshold', type=float, default=None,
      help=(
          'Optional fixed reverse JS threshold. Must be supplied together '
          'with --forward-threshold; otherwise the reference p95 is used.'
      ),
  )
  cross_sampler.add_argument('--control-worker-index', type=int, default=9)
  cross_sampler.add_argument(
      '--budget-mode',
      choices=('sparse', 'dense', 'selected_dense'),
      default='sparse',
  )
  cross_sampler.add_argument('--dense-max-budget', type=int, default=100)
  cross_sampler.add_argument(
      '--selected-dense-budgets',
      type=_parse_selected_dense_budgets,
      default=None,
      help=(
          'Comma-separated selected budgets for selected_dense mode. The '
          'grid must start at 0 and end with -1 for unlimited.'
      ),
  )
  cross_sampler.add_argument(
      '--local-staging-root',
      default='/tmp/qwen3vl_token_shift_causal_staging',
  )
  cross_sampler.add_argument('--checkpoint-samples', type=int, default=4)
  cross_sampler.add_argument(
      '--compatible-resume-source-revision',
      action='append',
      default=[],
      help=(
          'Explicit prior source revision whose otherwise-identical completed '
          'document bundles may be reused. Repeat for multiple revisions.'
      ),
  )
  cross_sampler.add_argument(
      '--compatible-checkpoint-source-revision',
      action='append',
      default=[],
      help=(
          'Prior source revision with the same checkpointed bundle layout '
          'whose completed document bundles may be reused. Repeatable.'
      ),
  )
  cross_sampler.set_defaults(func=cross_sample_command)

  causal_merger = subparsers.add_parser('merge-causal')
  causal_merger.add_argument('--shard-glob', required=True)
  causal_merger.add_argument('--expected-shards', type=int, default=16)
  causal_merger.add_argument('--output-dir', required=True)
  causal_merger.set_defaults(func=merge_causal_command)

  reporter = subparsers.add_parser('report-causal')
  reporter.add_argument('--causal-parquet', required=True)
  reporter.add_argument('--merge-manifest', required=True)
  reporter.add_argument('--threshold-manifest', required=True)
  reporter.add_argument('--output-dir', required=True)
  reporter.add_argument('--bootstrap-resamples', type=int, default=100_000)
  reporter.add_argument('--bootstrap-seed', type=int, default=42)
  reporter.set_defaults(func=report_causal_command)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  if getattr(args, 'samples_per_document', 4) <= 0:
    raise ValueError('samples_per_document must be positive.')
  if getattr(args, 'pod_count', 1) <= 0:
    raise ValueError('pod_count must be positive.')
  if not 0 <= getattr(args, 'pod_index', 0) < getattr(args, 'pod_count', 1):
    raise ValueError('pod_index must be in [0, pod_count).')
  if getattr(args, 'checkpoint_step', 40) != 40:
    raise ValueError('the ChartQAPro causal reference policy must be checkpoint 40.')
  if hasattr(args, 'cache_size') and (
      args.prompt_length + args.max_new_tokens > args.cache_size
  ):
    raise ValueError('prompt plus generation cap exceeds cache size.')
  if hasattr(args, 'top_p') and args.top_p != 0.7:
    raise ValueError('the audited causal protocol requires top-p 0.7.')
  if getattr(args, 'dense_max_budget', 0) < 0:
    raise ValueError('dense_max_budget must be non-negative.')
  if (
      getattr(args, 'budget_mode', None) == 'selected_dense'
      and getattr(args, 'selected_dense_budgets', None) is None
  ):
    raise ValueError(
        'selected_dense mode requires --selected-dense-budgets.'
    )
  if (
      getattr(args, 'budget_mode', None) != 'selected_dense'
      and getattr(args, 'selected_dense_budgets', None) is not None
  ):
    raise ValueError(
        '--selected-dense-budgets requires --budget-mode selected_dense.'
    )
  if getattr(args, 'checkpoint_samples', 1) <= 0:
    raise ValueError('checkpoint_samples must be positive.')
  for source_revision in getattr(
      args, 'compatible_resume_source_revision', ()
  ):
    if (
        len(source_revision) != 40
        or any(character not in '0123456789abcdef' for character in source_revision)
    ):
      raise ValueError(
          'compatible resume source revisions must be full lowercase Git SHAs.'
      )
  args.func(args)


if __name__ == '__main__':
  main()
