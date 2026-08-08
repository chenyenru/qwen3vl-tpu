#!/usr/bin/env python3
"""Generate one causal sample per TPU host and assemble on worker 0.

The generator keeps all model execution local to each of the eight v5p hosts.
Every host owns the same logical artifact shard and document sequence, while
its explicit physical host index selects exactly one of eight sample indices.
JAX process indices may be a permutation of the physical host indices.
No generator writes to Cloud Storage.  After the launcher transfers the eight
validated partial trees to worker 0, the assembler writes the ordinary causal
shard layout and a local ``_SUCCESS`` marker for one final batch upload.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from qwen3vl import chartqapro_passk
from qwen3vl.token_shift import causal
from qwen3vl.token_shift import checkpoints as checkpoint_lib
from qwen3vl.token_shift import trajectories as trajectory_lib
from scripts import eval_token_shift_causal as causal_worker


PARTIAL_SCHEMA_VERSION = 1
ASSEMBLED_SHARD_SCHEMA_VERSION = 4


def _sample_parallel_run_config(
    args: argparse.Namespace,
    *,
    trajectory_path: Path,
    reference_path: Path,
    threshold_path: Path,
    threshold_manifest: Mapping[str, Any],
    thresholds: Mapping[str, float],
    checkpoint_counters: Mapping[str, Any],
    model_identity: Mapping[str, Any],
    budgets: Sequence[int],
) -> dict[str, Any]:
  """Build the causal contract plus explicit operational provenance."""
  dense_reuse = causal_worker._uses_dense_reuse(args)
  run_config = {
      'phase': 'cross_sample',
      'source_revision': causal_worker._source_revision(),
      'trajectory_input_sha256': causal_worker._sha256(trajectory_path),
      'reference_trajectories_sha256': causal_worker._sha256(reference_path),
      'threshold_manifest_sha256': causal_worker._sha256(threshold_path),
      'checkpoint_step': args.checkpoint_step,
      'checkpoint_counters': checkpoint_counters,
      'model_identity': model_identity,
      'namespace': args.seed_namespace,
      'samples_per_document': args.samples_per_document,
      'pod_count': args.pod_count,
      'workers_per_pod': args.logical_workers_per_pod,
      'budget_mode': args.budget_mode,
      'dense_max_budget': (
          args.dense_max_budget if args.budget_mode == 'dense' else None
      ),
      'dense_execution': (
          'unlimited_dual_policy_trunk_then_primary_prefix_branches'
          if dense_reuse else None
      ),
      'resume_artifact_layout': (
          'eight_host_sample_parts_then_worker0_document_bundles'
      ),
      'bucket_uploads_per_document': 0,
      'execution_layout': (
          'eight_physical_hosts_one_sample_each_worker0_shard_commit_v1'
      ),
      'budgets': [int(value) for value in budgets],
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
    run_config['selected_dense_budgets'] = [int(value) for value in budgets]
  reference_samples = int(threshold_manifest['samples_per_document'])
  if args.forward_threshold is None:
    run_config['threshold'] = thresholds['forward']
  else:
    run_config['threshold_protocol'] = 'fixed_directional'
    run_config['thresholds'] = dict(thresholds)
    if reference_samples != args.samples_per_document:
      run_config['reference_sample_selection'] = {
          'kind': 'zero_based_prefix',
          'selected_samples_per_document': args.samples_per_document,
          'audited_reference_samples_per_document': reference_samples,
      }
  return run_config


def _initialize_generator(args: argparse.Namespace) -> int:
  physical_worker_index = args.worker_index
  if args.worker_count != args.samples_per_document:
    raise ValueError(
        'sample-parallel generation requires one physical worker per sample.'
    )
  if not 0 <= physical_worker_index < args.worker_count:
    raise ValueError('physical worker index is outside the v5p slice.')
  if not 0 <= args.shared_shard_index < args.shared_shard_count:
    raise ValueError('shared shard index is outside the artifact topology.')
  if args.logical_workers_per_pod <= 0 or args.pod_count <= 0:
    raise ValueError('logical pod topology must be positive.')
  if (
      args.logical_workers_per_pod * args.pod_count
      != args.shared_shard_count
  ):
    raise ValueError('logical pod topology does not match shared shard count.')
  process_index = checkpoint_lib.initialize_distributed(
      args.worker_count, timeout_seconds=args.startup_barrier_timeout_seconds
  )
  if not 0 <= process_index < args.worker_count:
    raise ValueError('JAX process index is outside the v5p slice.')
  print(
      'SAMPLE_PARALLEL_PROCESS_MAPPING '
      f'physical_worker={physical_worker_index} jax_process={process_index}',
      flush=True,
  )
  return physical_worker_index


def _endpoint_control(
    args: argparse.Namespace,
    *,
    physical_worker_index: int,
    owned_ids: Sequence[int],
    trajectories: Sequence[Mapping[str, Any]],
    heldout,
    processor,
    config,
    mesh,
    base_model,
    grpo_model,
    thresholds: Mapping[str, float],
    stop_token_ids,
    pad_token_id: int,
) -> dict[str, Any] | None:
  if (
      args.shared_shard_index != args.control_worker_index
      or physical_worker_index != 0
  ):
    return None
  control_doc_id = owned_ids[0]
  inputs = causal_worker._prepare_inputs(
      trajectories[control_doc_id],
      heldout[control_doc_id],
      processor,
      config,
      prompt_length=args.prompt_length,
      image_size=args.image_size,
  )
  base_seed, grpo_seed = causal_worker._seeds(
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
  base_primary = causal_worker._run_crosssample(
      **common,
      primary_is_grpo=False,
      threshold=thresholds['forward'],
      budget=0,
  )
  grpo_primary = causal_worker._run_crosssample(
      **common,
      primary_is_grpo=True,
      threshold=thresholds['reverse'],
      budget=0,
  )
  always_grpo = causal_worker._run_crosssample(
      **common, primary_is_grpo=False, threshold=-1.0, budget=-1
  )
  always_base = causal_worker._run_crosssample(
      **common, primary_is_grpo=True, threshold=-1.0, budget=-1
  )
  control = {
      'worker_index': args.shared_shard_index,
      'doc_id': control_doc_id,
      'sample_index': 0,
      'budget_zero_base_primary_exact': causal_worker._endpoint_equal(
          base_primary, always_base
      ),
      'budget_zero_grpo_primary_exact': causal_worker._endpoint_equal(
          grpo_primary, always_grpo
      ),
  }
  if not all(
      value for key, value in control.items() if key.endswith('_exact')
  ):
    raise ValueError('production always-switch endpoint invariant failed.')
  return control


def _generate_sample_parts(
    args: argparse.Namespace,
    *,
    physical_worker_index: int,
    doc_id: int,
    ordinal: int,
    owned_documents: int,
    trajectory: Mapping[str, Any],
    task_document: Mapping[str, Any],
    reference: Mapping[str, Any],
    processor,
    config,
    mesh,
    base_model,
    grpo_model,
    stop_token_ids,
    pad_token_id: int,
    thresholds: Mapping[str, float],
    budgets: Sequence[int],
    config_sha256: str,
    parts_dir: Path,
) -> list[Path]:
  sample_index = physical_worker_index
  inputs = causal_worker._prepare_inputs(
      trajectory,
      task_document,
      processor,
      config,
      prompt_length=args.prompt_length,
      image_size=args.image_size,
  )
  base_seed, grpo_seed = causal_worker._seeds(
      doc_id, sample_index, args.seed_namespace
  )
  if (
      int(reference['base_seed']) != base_seed
      or int(reference['grpo_seed']) != grpo_seed
      or reference['prompt_image_sha256'] != trajectory['prompt_image_sha256']
  ):
    raise ValueError(f'reference seed/prompt drift at {doc_id}/{sample_index}.')
  completed = []
  for direction in causal.DIRECTIONS:
    threshold = thresholds[direction]
    part_path = parts_dir / (
        f'doc_{doc_id:05d}_sample_{sample_index:03d}_{direction}.json'
    )
    if causal_worker._cross_part_valid(
        part_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        sample_index=sample_index,
        direction=direction,
        budgets=budgets,
    ):
      print(
          f'[sample-parallel] physical_worker={physical_worker_index} '
          f'shard={args.shared_shard_index} document={doc_id} '
          f'ordinal={ordinal}/{owned_documents} sample={sample_index} '
          f'direction={direction} status=resume-skip',
          flush=True,
      )
      completed.append(part_path)
      continue
    rows = []
    unlimited_result = None
    unlimited_decoded = None
    trigger_positions = np.empty((0,), dtype=np.int64)
    if causal_worker._uses_dense_reuse(args):
      unlimited_result = causal_worker._run_crosssample(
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
      unlimited_decoded = causal_worker._decode_result(
          unlimited_result, processor, task_document
      )
    for budget in budgets:
      if direction == 'reverse' and budget == 0:
        rows.append({
            'task': 'chartqapro',
            'doc_id': doc_id,
            'source_id': trajectory['source_id'],
            'sample_index': sample_index,
            'trajectory_id': f'{doc_id}_{sample_index}_reverse_0',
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
            'reference_content_sha256': causal_worker._canonical_hash(reference),
        })
        continue
      if causal_worker._uses_dense_reuse(args):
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
          primary_model = (
              grpo_model if direction == 'reverse' else base_model
          )
          primary_seed = grpo_seed if direction == 'reverse' else base_seed
          branch = causal_worker._run_primary_branch(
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
          result = causal_worker._compose_dense_branch_result(
              unlimited_result,
              branch,
              prefix_length=prefix_length,
              budget=budget,
          )
          decoded = causal_worker._decode_result(
              result, processor, task_document
          )
      else:
        result = causal_worker._run_crosssample(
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
        decoded = causal_worker._decode_result(
            result, processor, task_document
        )
      rows.append(causal_worker._causal_row(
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
          f'causal condition {doc_id}/{sample_index}/{direction} has an '
          'incomplete budget grid.'
      )
    causal_worker._write_json(part_path, {
        'config_sha256': config_sha256,
        'doc_id': doc_id,
        'sample_index': sample_index,
        'direction': direction,
        'rows': rows,
    })
    if not causal_worker._cross_part_valid(
        part_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        sample_index=sample_index,
        direction=direction,
        budgets=budgets,
    ):
      raise ValueError(f'generated partial failed validation: {part_path}.')
    print(
        f'[sample-parallel] physical_worker={physical_worker_index} '
        f'shard={args.shared_shard_index} document={doc_id} '
        f'ordinal={ordinal}/{owned_documents} sample={sample_index} '
        f'direction={direction} rows={len(rows)}',
        flush=True,
    )
    completed.append(part_path)
  return completed


def generate_command(args: argparse.Namespace) -> None:
  physical_worker_index = _initialize_generator(args)
  trajectory_path, trajectories, heldout = causal_worker._load_inputs(args)
  reference_path = Path(args.reference_trajectories)
  references = causal_worker._load_jsonl(reference_path)
  threshold_path = Path(args.threshold_manifest)
  threshold_manifest = json.loads(threshold_path.read_text(encoding='utf-8'))
  thresholds = causal_worker._crosssample_thresholds(args, threshold_manifest)
  fixed_directional = args.forward_threshold is not None
  reference_rows = causal_worker._reference_rows_for_samples(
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
      != causal_worker._sha256(reference_path)
  ):
    raise ValueError('cross-sampling threshold/reference contract changed.')
  if args.seed_namespace != threshold_manifest['seed_namespace']:
    raise ValueError('cross-sampling seed namespace differs from references.')
  owned_ids = chartqapro_passk.shard_doc_ids(
      len(trajectories), args.shared_shard_count, args.shared_shard_index
  )
  (
      processor,
      config,
      mesh,
      base_model,
      grpo_model,
      checkpoint_counters,
      model_identity,
  ) = causal_worker._load_models(args)
  stop_token_ids, pad_token_id = causal_worker._tokenizer_contract(processor)
  budgets = causal_worker._crosssample_budgets(args)
  run_config = _sample_parallel_run_config(
      args,
      trajectory_path=trajectory_path,
      reference_path=reference_path,
      threshold_path=threshold_path,
      threshold_manifest=threshold_manifest,
      thresholds=thresholds,
      checkpoint_counters=checkpoint_counters,
      model_identity=model_identity,
      budgets=budgets,
  )
  config_sha256 = causal_worker._canonical_hash(run_config)
  worker_root = (
      Path(args.partial_root).resolve()
      / f'worker_{physical_worker_index:02d}'
  )
  if worker_root != Path('/tmp') and Path('/tmp') not in worker_root.parents:
    raise ValueError('partial_root must be located under /tmp.')
  parts_dir = worker_root / 'parts'
  parts_dir.mkdir(parents=True, exist_ok=True)
  endpoint_control = _endpoint_control(
      args,
      physical_worker_index=physical_worker_index,
      owned_ids=owned_ids,
      trajectories=trajectories,
      heldout=heldout,
      processor=processor,
      config=config,
      mesh=mesh,
      base_model=base_model,
      grpo_model=grpo_model,
      thresholds=thresholds,
      stop_token_ids=stop_token_ids,
      pad_token_id=pad_token_id,
  )
  part_paths = []
  for ordinal, doc_id in enumerate(owned_ids, start=1):
    part_paths.extend(_generate_sample_parts(
        args,
        physical_worker_index=physical_worker_index,
        doc_id=doc_id,
        ordinal=ordinal,
        owned_documents=len(owned_ids),
        trajectory=trajectories[doc_id],
        task_document=heldout[doc_id],
        reference=reference_rows[(doc_id, physical_worker_index)],
        processor=processor,
        config=config,
        mesh=mesh,
        base_model=base_model,
        grpo_model=grpo_model,
        stop_token_ids=stop_token_ids,
        pad_token_id=pad_token_id,
        thresholds=thresholds,
        budgets=budgets,
        config_sha256=config_sha256,
        parts_dir=parts_dir,
    ))
  expected_parts = len(owned_ids) * len(causal.DIRECTIONS)
  if len(part_paths) != expected_parts or len(set(part_paths)) != expected_parts:
    raise ValueError('sample worker did not produce its exact partial grid.')
  artifacts_sha256 = {
      path.name: causal_worker._sha256(path) for path in sorted(part_paths)
  }
  manifest = {
      'partial_schema_version': PARTIAL_SCHEMA_VERSION,
      'phase': 'cross_sample_partial',
      'source_revision': causal_worker._source_revision(),
      'physical_worker_index': physical_worker_index,
      'physical_worker_count': args.worker_count,
      'sample_index': physical_worker_index,
      'shared_shard_index': args.shared_shard_index,
      'shared_shard_count': args.shared_shard_count,
      'control_worker_index': args.control_worker_index,
      'endpoint_control': endpoint_control,
      'doc_ids': list(owned_ids),
      'documents': len(owned_ids),
      'directions': list(causal.DIRECTIONS),
      'budgets': [int(value) for value in budgets],
      'config': run_config,
      'config_sha256': config_sha256,
      'artifacts_sha256': artifacts_sha256,
  }
  causal_worker._write_json(worker_root / 'manifest.json', manifest)
  checkpoint_lib.finalize_distributed(
      f'{args.finalization_barrier_key}_partials_ready',
      timeout_seconds=args.finalization_timeout_seconds,
  )
  print(json.dumps({
      'status': 'SAMPLE_PARALLEL_PARTIALS_READY',
      'physical_worker_index': physical_worker_index,
      'sample_index': physical_worker_index,
      'shared_shard_index': args.shared_shard_index,
      'documents': len(owned_ids),
      'parts': len(part_paths),
  }, sort_keys=True), flush=True)


def _load_partial_manifests(
    partial_root: Path, expected_workers: int
) -> list[tuple[Path, dict[str, Any]]]:
  manifest_paths = sorted(partial_root.glob('worker_*/manifest.json'))
  if len(manifest_paths) != expected_workers:
    raise ValueError(
        f'expected {expected_workers} worker manifests, found '
        f'{len(manifest_paths)}.'
    )
  observed = []
  for path in manifest_paths:
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if int(manifest.get('partial_schema_version', -1)) != PARTIAL_SCHEMA_VERSION:
      raise ValueError(f'unsupported partial manifest: {path}.')
    observed.append((path.parent, manifest))
  observed.sort(key=lambda item: int(item[1]['physical_worker_index']))
  return observed


def assemble_command(args: argparse.Namespace) -> None:
  partial_root = Path(args.partial_root).resolve()
  output_root = Path(args.output_dir).resolve()
  if partial_root != Path('/tmp') and Path('/tmp') not in partial_root.parents:
    raise ValueError('partial_root must be located under /tmp.')
  if output_root != Path('/tmp') and Path('/tmp') not in output_root.parents:
    raise ValueError('output_dir must be located under /tmp.')
  observed = _load_partial_manifests(partial_root, args.expected_workers)
  manifests = [manifest for _, manifest in observed]
  expected_indices = list(range(args.expected_workers))
  if [int(value['physical_worker_index']) for value in manifests] != expected_indices:
    raise ValueError('physical worker manifests are not an exact zero-based grid.')
  if [int(value['sample_index']) for value in manifests] != expected_indices:
    raise ValueError('sample ownership is not an exact zero-based grid.')
  if any(
      int(value['physical_worker_count']) != args.expected_workers
      for value in manifests
  ):
    raise ValueError('partial manifests disagree on physical worker count.')
  shared_shards = {int(value['shared_shard_index']) for value in manifests}
  shared_counts = {int(value['shared_shard_count']) for value in manifests}
  if shared_shards != {args.shared_shard_index}:
    raise ValueError('partial manifests disagree on shared shard index.')
  if shared_counts != {args.shared_shard_count}:
    raise ValueError('partial manifests disagree on shared shard count.')
  config_sha256s = {str(value['config_sha256']) for value in manifests}
  if len(config_sha256s) != 1:
    raise ValueError('partial workers used different configurations.')
  config_sha256 = next(iter(config_sha256s))
  run_configs = [value['config'] for value in manifests]
  if any(causal_worker._canonical_hash(config) != config_sha256 for config in run_configs):
    raise ValueError('partial manifest configuration hash mismatch.')
  run_config = run_configs[0]
  if any(config != run_config for config in run_configs[1:]):
    raise ValueError('partial worker configuration payloads differ.')
  samples_per_document = int(run_config['samples_per_document'])
  if samples_per_document != args.expected_workers:
    raise ValueError('assembler requires one worker per configured sample.')
  budgets = tuple(int(value) for value in run_config['budgets'])
  doc_ids = [int(value) for value in manifests[0]['doc_ids']]
  if any([int(item) for item in value['doc_ids']] != doc_ids for value in manifests):
    raise ValueError('partial workers used different document ownership.')
  expected_doc_ids = chartqapro_passk.shard_doc_ids(
      causal.EXPECTED_DOCUMENTS,
      args.shared_shard_count,
      args.shared_shard_index,
  )
  if doc_ids != expected_doc_ids:
    raise ValueError('partial document ownership differs from the shard map.')

  part_paths: dict[tuple[int, int, str], Path] = {}
  for worker_root, manifest in observed:
    sample_index = int(manifest['sample_index'])
    artifacts = manifest['artifacts_sha256']
    expected_names = {
        f'doc_{doc_id:05d}_sample_{sample_index:03d}_{direction}.json'
        for doc_id in doc_ids
        for direction in causal.DIRECTIONS
    }
    if set(artifacts) != expected_names:
      raise ValueError(
          f'worker {sample_index} partial manifest has an incomplete grid.'
      )
    for name in sorted(expected_names):
      path = worker_root / 'parts' / name
      if (
          not path.is_file()
          or causal_worker._sha256(path) != artifacts[name]
      ):
        raise ValueError(f'partial artifact checksum mismatch: {path}.')
      doc_id = int(name.split('_')[1])
      direction = name.rsplit('_', maxsplit=1)[1].removesuffix('.json')
      if not causal_worker._cross_part_valid(
          path,
          config_sha256=config_sha256,
          doc_id=doc_id,
          sample_index=sample_index,
          direction=direction,
          budgets=budgets,
      ):
        raise ValueError(f'partial artifact failed semantic validation: {path}.')
      key = (doc_id, sample_index, direction)
      if key in part_paths:
        raise ValueError(f'duplicate partial ownership: {key}.')
      part_paths[key] = path

  shard_root = output_root / f'shard_{args.shared_shard_index:05d}'
  bundles_dir = shard_root / 'document_bundles'
  bundles_dir.mkdir(parents=True, exist_ok=True)
  bundle_paths = []
  for doc_id in doc_ids:
    bundle_path = bundles_dir / f'doc_{doc_id:05d}.jsonl.gz'
    ordered_parts = [
        part_paths[(doc_id, sample_index, direction)]
        for sample_index in range(samples_per_document)
        for direction in causal.DIRECTIONS
    ]
    causal_worker._write_cross_bundle(
        bundle_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        samples_per_document=samples_per_document,
        budgets=budgets,
        part_paths=ordered_parts,
    )
    if not causal_worker._cross_bundle_valid(
        bundle_path,
        config_sha256=config_sha256,
        doc_id=doc_id,
        samples_per_document=samples_per_document,
        budgets=budgets,
    ):
      raise ValueError(f'assembled document bundle failed validation: {doc_id}.')
    bundle_paths.append(bundle_path)

  response_path = shard_root / 'causal_trajectories.jsonl'
  response_temporary = response_path.with_suffix('.jsonl.tmp')
  metric_rows = []
  scalar_drop = {
      'completion_token_ids', 'intervention_positions', 'effective_positions',
      'primary_tokens_at_interventions', 'intervention_tokens_at_interventions',
      'truncated_js_at_interventions', 'text', 'parsed_answer',
  }
  row_count = 0
  with response_temporary.open('w', encoding='utf-8') as stream:
    for bundle_path in bundle_paths:
      for _, part in causal_worker._iter_cross_bundle_parts(bundle_path):
        for row in part['rows']:
          stream.write(trajectory_lib.canonical_json(row) + '\n')
          metric_rows.append({
              key: value for key, value in row.items() if key not in scalar_drop
          })
          row_count += 1
  response_temporary.replace(response_path)
  metrics = pd.DataFrame(metric_rows).sort_values(
      ['doc_id', 'sample_index', 'direction', 'budget'], kind='stable'
  )
  metrics_path = shard_root / 'causal_metrics.parquet'
  metrics.to_parquet(metrics_path, index=False, compression='zstd')
  controls = [
      value['endpoint_control'] for value in manifests
      if value['endpoint_control'] is not None
  ]
  expected_controls = 1 if args.shared_shard_index == args.control_worker_index else 0
  if len(controls) != expected_controls:
    raise ValueError('sample-parallel endpoint-control ownership is invalid.')
  endpoint_control = controls[0] if controls else None
  pod_index, pod_worker_index = divmod(
      args.shared_shard_index, args.logical_workers_per_pod
  )
  manifest = {
      'shard_schema_version': ASSEMBLED_SHARD_SCHEMA_VERSION,
      'phase': 'cross_sample',
      'source_revision': str(manifests[0]['source_revision']),
      'worker_index': args.shared_shard_index,
      'vm_worker_index': 0,
      'pod_worker_index': pod_worker_index,
      'pod_index': pod_index,
      'pod_count': args.pod_count,
      'workers_per_pod': args.logical_workers_per_pod,
      'worker_count': args.shared_shard_count,
      'control_worker_index': args.control_worker_index,
      'endpoint_control': endpoint_control,
      'doc_ids': doc_ids,
      'documents': len(doc_ids),
      'rows': row_count,
      'config': run_config,
      'config_sha256': config_sha256,
      'compatible_resume_config_sha256s': [],
      'sample_parallel': {
          'physical_workers': args.expected_workers,
          'sample_index_by_physical_worker': {
              str(index): index for index in expected_indices
          },
          'assembly_worker': 0,
          'worker_transfer_objects': args.expected_workers,
          'partial_objects': len(part_paths),
          'bucket_writer_workers': [0],
      },
      'artifacts_sha256': {
          response_path.name: causal_worker._sha256(response_path),
          metrics_path.name: causal_worker._sha256(metrics_path),
          'document_bundles': {
              path.name: causal_worker._sha256(path) for path in bundle_paths
          },
      },
      'upload_summary': {
          'resume_objects': len(bundle_paths),
          'final_document_objects': len(bundle_paths),
          'partial_checkpoint_samples': None,
          'partial_checkpoint_objects': 0,
          'maximum_completed_sample_indices_at_risk': samples_per_document,
          'legacy_condition_objects': (
              len(doc_ids) * samples_per_document * len(causal.DIRECTIONS)
          ),
          'resume_object_reduction_factor': (
              samples_per_document * len(causal.DIRECTIONS)
          ),
      },
  }
  causal_worker._write_json(shard_root / '_SUCCESS', manifest)
  print(json.dumps({
      'status': 'SAMPLE_PARALLEL_SHARD_ASSEMBLED',
      'shared_shard_index': args.shared_shard_index,
      'documents': len(doc_ids),
      'rows': row_count,
      'output': str(shard_root),
  }, sort_keys=True), flush=True)


def _add_common_generation_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument('--trajectories', required=True)
  parser.add_argument('--heldout-dir', required=True)
  parser.add_argument('--model-dir', required=True)
  parser.add_argument('--checkpoint-dir', required=True)
  parser.add_argument('--checkpoint-step', type=int, default=40)
  parser.add_argument('--worker-index', type=int, required=True)
  parser.add_argument('--worker-count', type=int, required=True)
  parser.add_argument('--shared-shard-index', type=int, required=True)
  parser.add_argument('--shared-shard-count', type=int, default=48)
  parser.add_argument('--logical-workers-per-pod', type=int, default=16)
  parser.add_argument('--pod-count', type=int, default=3)
  parser.add_argument('--partial-root', required=True)
  parser.add_argument('--reference-trajectories', required=True)
  parser.add_argument('--threshold-manifest', required=True)
  parser.add_argument('--forward-threshold', type=float, default=None)
  parser.add_argument('--reverse-threshold', type=float, default=None)
  parser.add_argument('--control-worker-index', type=int, default=9)
  parser.add_argument(
      '--budget-mode',
      choices=('sparse', 'dense', 'selected_dense'),
      default='sparse',
  )
  parser.add_argument('--dense-max-budget', type=int, default=100)
  parser.add_argument(
      '--selected-dense-budgets',
      type=causal_worker._parse_selected_dense_budgets,
      default=None,
      help=(
          'Comma-separated selected budgets for selected_dense mode. The '
          'grid must start at 0 and end with -1 for unlimited.'
      ),
  )
  parser.add_argument('--finalization-barrier-key', required=True)
  parser.add_argument('--startup-barrier-timeout-seconds', type=int, default=1800)
  parser.add_argument('--finalization-timeout-seconds', type=int, default=21600)
  parser.add_argument('--prompt-length', type=int, default=768)
  parser.add_argument('--max-new-tokens', type=int, default=8192)
  parser.add_argument('--cache-size', type=int, default=8960)
  parser.add_argument('--image-size', type=int, default=512)
  parser.add_argument('--top-p', type=float, default=0.7)
  parser.add_argument('--candidate-cap', type=int, default=4096)
  parser.add_argument('--samples-per-document', type=int, default=8)
  parser.add_argument(
      '--seed-namespace',
      default='chartqapro-lr3e5-step40-causal-paper32-v1',
  )


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  subparsers = parser.add_subparsers(dest='command', required=True)
  generator = subparsers.add_parser('generate')
  _add_common_generation_arguments(generator)
  generator.set_defaults(func=generate_command)
  assembler = subparsers.add_parser('assemble')
  assembler.add_argument('--partial-root', required=True)
  assembler.add_argument('--output-dir', required=True)
  assembler.add_argument('--expected-workers', type=int, default=8)
  assembler.add_argument('--shared-shard-index', type=int, required=True)
  assembler.add_argument('--shared-shard-count', type=int, default=48)
  assembler.add_argument('--logical-workers-per-pod', type=int, default=16)
  assembler.add_argument('--pod-count', type=int, default=3)
  assembler.add_argument('--control-worker-index', type=int, default=9)
  assembler.set_defaults(func=assemble_command)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  if (
      args.command == 'generate'
      and args.budget_mode != 'selected_dense'
      and args.selected_dense_budgets is not None
  ):
    raise ValueError(
        '--selected-dense-budgets requires --budget-mode selected_dense.'
    )
  args.func(args)


if __name__ == '__main__':
  main()
