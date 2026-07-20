#!/usr/bin/env python3
"""Resumable ChartQA pass@k evaluation with the training vanilla sampler.

This intentionally bypasses lmms-eval's vLLM model adapter. It restores the
actor parameter subtree from a full-state GRPO Orbax checkpoint directly into
the same ``Qwen3VLVanillaRollout`` / ``Qwen3VLSampler`` stack used by
``qwen3vl.grpo_example``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Mapping

import datasets
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from tunix.rl.rollout import base_rollout

from qwen3vl import chartqa_passk
from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.train_example import resolve_model_dir
from qwen3vl.utils import load_processor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    'You are given a chart image and a question about it. Think step by '
    'step inside <think>...</think> tags, then give only the final answer '
    'inside <answer>...</answer> tags.'
)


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


def _render_prompt(processor, question: str) -> str:
  return processor.apply_chat_template(
      [
          {'role': 'system', 'content': SYSTEM_PROMPT},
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
  # on-disk layout produced by grpo_example.py (step/default/_METADATA). If we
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


def _local_rollout_mesh() -> jax.sharding.Mesh:
  # This is the active training run's QWEN3VL_ROLLOUT_FSDP=0 behavior.
  device = jax.local_devices()[0]
  return jax.sharding.Mesh(
      np.asarray([device], dtype=object).reshape((1, 1)), ('fsdp', 'tp')
  )


def _dataset_split_name(item: dict[str, Any]) -> str:
  value = item['human_or_machine']
  if isinstance(value, str):
    return 'human' if value == 'human' else 'augmented'
  return 'human' if int(value) == 0 else 'augmented'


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


def _evaluate_document(
    *,
    rollout: qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout,
    rollout_config: base_rollout.RolloutConfig,
    processor,
    item: dict[str, Any],
    doc_id: int,
    checkpoint_step: int,
    num_candidates: int,
    image_size: int,
) -> dict:
  question = str(item['query'])
  labels = list(item['label'])
  image = item['image'].convert('RGB').resize((image_size, image_size))
  prompt = _render_prompt(processor, question)
  candidates = []
  prompt_token_ids = None
  decoded = []
  pad_id = rollout.pad_id()
  eos_id = rollout.eos_id()

  # Equivalent ordering to Tunix's np.repeat(prompt, G): all candidates for a
  # prompt are contiguous. Batch size one matches QWEN3VL_ROLLOUT_BATCH_SIZE=1.
  for candidate_index in range(num_candidates):
    rollout_config.seed = chartqa_passk.candidate_seed(
        checkpoint_step, doc_id, candidate_index
    )
    output = rollout.generate(
        prompts=[prompt], rollout_config=rollout_config, images=[image]
    )
    _validate_rollout_output(output, 1, rollout_config.max_prompt_length)
    raw_tokens = [int(x) for x in np.asarray(output.tokens[0]).reshape(-1)]
    # Qwen3VLSampler already strips EOS/pad. Right-padding here is solely the
    # Tunix-compatible metric/storage shape check; raw tokens remain untouched.
    padded = chartqa_passk.right_pad_completion_tokens(
        raw_tokens, rollout_config.max_tokens_to_generate, pad_id
    )
    if len(padded) != rollout_config.max_tokens_to_generate:
      raise AssertionError('right-padded completion has the wrong length.')
    terminated_values = getattr(output, 'terminated', None)
    if terminated_values is None:
      _, terminated = chartqa_passk.trim_completion_tokens(
          raw_tokens, pad_id, eos_id
      )
    else:
      terminated = bool(terminated_values[0])
    text = output.text[0]
    decoded.append(text)
    current_prompt_ids = [
        int(x)
        for x in np.asarray(output.left_padded_prompt_tokens[0]).reshape(-1)
    ]
    if prompt_token_ids is None:
      prompt_token_ids = current_prompt_ids
    elif prompt_token_ids != current_prompt_ids:
      raise ValueError('prompt token ids changed across pass@k candidates.')
    candidates.append({
        'candidate_index': candidate_index,
        'trajectory_id': f'{doc_id}_{candidate_index}',
        'seed': int(rollout_config.seed),
        'text': text,
        'completion_token_ids': raw_tokens,
        'token_count': len(raw_tokens),
        'terminated': terminated,
        'truncated': (
            not terminated
            and len(raw_tokens) >= rollout_config.max_tokens_to_generate
        ),
    })

  standard, strict = chartqa_passk.score_completions(decoded, labels)
  for candidate, standard_value, strict_value in zip(
      candidates, standard, strict
  ):
    candidate['standard_correct'] = standard_value
    candidate['train_strict_correct'] = strict_value
  return {
      'checkpoint_step': checkpoint_step,
      'doc_id': doc_id,
      'split': _dataset_split_name(item),
      'question': question,
      'labels': labels,
      'prompt': prompt,
      'left_padded_prompt_token_ids': prompt_token_ids,
      'metrics': chartqa_passk.document_metrics(standard, strict),
      'candidates': candidates,
  }


def _shard_prefix(gcs_output: str, step: int, shard_id: int) -> str:
  return f'{gcs_output.rstrip("/")}/step_{step:04d}/shard_{shard_id:05d}'


def _evaluate_shard(
    *,
    args,
    dataset,
    rollout,
    rollout_config,
    processor,
    checkpoint_step: int,
    shard_id: int,
    local_root: Path,
) -> None:
  prefix = _shard_prefix(args.gcs_output, checkpoint_step, shard_id)
  if _gcs_exists(f'{prefix}/_SUCCESS'):
    logger.info('[step %d shard %d] already complete', checkpoint_step, shard_id)
    return
  doc_ids = chartqa_passk.shard_doc_ids(
      len(dataset), args.total_shards, shard_id
  )
  shard_dir = local_root / f'step_{checkpoint_step:04d}' / f'shard_{shard_id:05d}'
  shard_dir.mkdir(parents=True, exist_ok=True)
  results_path = shard_dir / 'results.jsonl'
  documents = []
  with results_path.open('w', encoding='utf-8') as f:
    for doc_id in doc_ids:
      document = _evaluate_document(
          rollout=rollout,
          rollout_config=rollout_config,
          processor=processor,
          item=dataset[doc_id],
          doc_id=doc_id,
          checkpoint_step=checkpoint_step,
          num_candidates=args.num_candidates,
          image_size=args.image_size,
      )
      documents.append(document)
      f.write(json.dumps(document, ensure_ascii=False) + '\n')
      f.flush()
  summary = chartqa_passk.aggregate_documents(documents)
  summary.update({
      'checkpoint_step': checkpoint_step,
      'shard_id': shard_id,
      'total_shards': args.total_shards,
      'num_candidates': args.num_candidates,
      'doc_ids': doc_ids,
      'rollout_config': {
          'max_tokens_to_generate': rollout_config.max_tokens_to_generate,
          'max_prompt_length': rollout_config.max_prompt_length,
          'temperature': rollout_config.temperature,
          'top_p': rollout_config.top_p,
          'top_k': rollout_config.top_k,
          'cache_size': args.cache_size,
          'image_size': args.image_size,
          'rollout_batch_size': 1,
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
    if complete == args.total_shards:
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

  summaries = []
  for shard_id in range(args.total_shards):
    uri = f'{_shard_prefix(args.gcs_output, checkpoint_step, shard_id)}/summary.json'
    summaries.append(json.loads(_download_text(uri)))
  merged = chartqa_passk.merge_aggregate_summaries(summaries)
  merged.update({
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
  parser.add_argument('--checkpoint-dir', required=True)
  parser.add_argument('--checkpoint-steps', default='224,448,672,896,1120')
  parser.add_argument('--model-dir', required=True)
  parser.add_argument('--model-size', default='8b')
  parser.add_argument('--dataset', default='HuggingFaceM4/ChartQA')
  parser.add_argument('--dataset-split', default='test')
  parser.add_argument('--gcs-output', required=True)
  parser.add_argument('--local-output', default=None)
  parser.add_argument('--worker-index', type=int, required=True)
  parser.add_argument('--worker-count', type=int, default=8)
  parser.add_argument('--total-shards', type=int, default=256)
  parser.add_argument('--shard-stop', type=int, default=None)
  parser.add_argument('--num-candidates', type=int, default=64)
  parser.add_argument('--max-new-tokens', type=int, default=128)
  parser.add_argument('--prompt-length', type=int, default=768)
  parser.add_argument('--cache-size', type=int, default=1536)
  parser.add_argument('--image-size', type=int, default=512)
  parser.add_argument('--temperature', type=float, default=1.0)
  parser.add_argument('--top-p', type=float, default=0.95)
  parser.add_argument('--merge-on-worker-zero', action='store_true')
  parser.add_argument('--merge-timeout-sec', type=int, default=7 * 24 * 3600)
  parser.add_argument('--merge-poll-sec', type=int, default=60)
  return parser.parse_args()


def main() -> None:
  args = _parse_args()
  steps = [int(x) for x in args.checkpoint_steps.split(',') if x]
  if not steps:
    raise ValueError('at least one checkpoint step is required.')
  if args.num_candidates < 1 or args.num_candidates > 64:
    raise ValueError('--num-candidates must be in [1, 64].')
  if args.prompt_length + args.max_new_tokens > args.cache_size:
    raise ValueError('prompt length + max new tokens exceeds cache size.')
  shard_stop = args.shard_stop or args.total_shards
  if not 0 < shard_stop <= args.total_shards:
    raise ValueError('--shard-stop must be in (0, total-shards].')
  local_root = Path(
      args.local_output
      or tempfile.mkdtemp(prefix=f'chartqa_vanilla_rank{args.worker_index}_')
  )
  local_root.mkdir(parents=True, exist_ok=True)

  logger.info(
      'worker=%d/%d steps=%s total_shards=%d shard_stop=%d output=%s',
      args.worker_index,
      args.worker_count,
      steps,
      args.total_shards,
      shard_stop,
      args.gcs_output,
  )
  model_dir = resolve_model_dir(args.model_dir)
  processor = load_processor(model_dir)
  dataset = datasets.load_dataset(args.dataset, split=args.dataset_split)
  args.expected_num_documents = len(dataset)
  config = getattr(model_lib.ModelConfig, f'qwen3vl_{args.model_size}')()
  config.remat_config = model_lib.RematConfig.NONE
  mesh = _local_rollout_mesh()
  with mesh:
    model = params_lib.create_model_from_safe_tensors(
        model_dir, config, mesh=mesh, dtype=jnp.bfloat16
    )
  _block_until_ready(nnx.state(model, nnx.Param))
  rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
      model=model,
      processor=processor,
      cache_config_or_size=args.cache_size,
  )
  rollout_config = _make_rollout_config(args)
  manager = ocp.CheckpointManager(directory=args.checkpoint_dir)
  owned_shards = [
      shard_id
      for shard_id in chartqa_passk.worker_shard_ids(
          args.total_shards, args.worker_index, args.worker_count
      )
      if shard_id < shard_stop
  ]
  try:
    for step in steps:
      step_success = f'{args.gcs_output.rstrip("/")}/step_{step:04d}/_SUCCESS'
      if _gcs_exists(step_success):
        logger.info('[step %d] merged output already complete', step)
        continue
      logger.info('[step %d] restoring vanilla actor params', step)
      restored_state = _restore_model_state(
          manager, step, nnx.state(rollout.model(), nnx.Param)
      )
      rollout.update_params(restored_state)
      _block_until_ready(nnx.state(rollout.model(), nnx.Param))
      for shard_id in owned_shards:
        _evaluate_shard(
            args=args,
            dataset=dataset,
            rollout=rollout,
            rollout_config=rollout_config,
            processor=processor,
            checkpoint_step=step,
            shard_id=shard_id,
            local_root=local_root,
        )
      if args.merge_on_worker_zero and args.worker_index == 0:
        _wait_and_merge(args, step, local_root)
  finally:
    manager.close()


if __name__ == '__main__':
  main()
