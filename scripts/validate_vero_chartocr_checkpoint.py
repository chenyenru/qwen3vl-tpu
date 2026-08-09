#!/usr/bin/env python3
"""Fail-closed validation for the exact Vero Chart/OCR production result."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

from qwen3vl.token_shift import checkpoints as checkpoint_lib


FINAL_UPDATE = 2056
FINAL_ROLLOUT = 1028
PROCESS_COUNT = 16
CHECKPOINT_CADENCE = 80


def _read_object(path: Path) -> dict[str, Any]:
  try:
    value = json.loads(path.read_text(encoding='utf-8'))
  except (OSError, ValueError) as error:
    raise RuntimeError(f'Could not read JSON object {path}: {error}') from error
  if not isinstance(value, dict):
    raise RuntimeError(f'{path} must contain a JSON object.')
  return value


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(chunk)
  return digest.hexdigest()


def _require_equal(
    observed: Mapping[str, Any], expected: Mapping[str, Any], *, label: str
) -> None:
  differences = {
      key: {'expected': value, 'observed': observed.get(key)}
      for key, value in expected.items()
      if observed.get(key) != value
  }
  if differences:
    raise RuntimeError(
        f'{label} differs from the exact Vero recipe: '
        f'{json.dumps(differences, sort_keys=True)}'
    )


def _validate_checkpoint_step(checkpoint_step: int) -> None:
  if (
      not 1 <= checkpoint_step <= FINAL_UPDATE
      or (
          checkpoint_step != FINAL_UPDATE
          and checkpoint_step % CHECKPOINT_CADENCE != 0
      )
  ):
    raise ValueError(
        f'Checkpoint step must be a positive multiple of '
        f'{CHECKPOINT_CADENCE} or the forced final step {FINAL_UPDATE}; '
        f'got {checkpoint_step}.'
    )


def _validate_manifest(
    checkpoint_dir: Path,
    *,
    expected_git_commit: str,
    expected_source_manifest_hash: str,
    expected_prompt_audit_sha256: str,
    expected_prompt_audit_max_tokens: int,
    model_dir: Path,
    dataset_dir: Path,
    system_prompt_file: Path,
) -> dict[str, Any]:
  manifest_path = checkpoint_dir / 'grpo_run_config.json'
  manifest = _read_object(manifest_path)
  if (
      manifest.get('manifest_version') != 2
      or manifest.get('grpo_semantics') != 'tunix-v1'
      or not isinstance(manifest.get('immutable'), dict)
      or not isinstance(manifest.get('mutable'), dict)
  ):
    raise RuntimeError(f'Invalid v2 Tunix run manifest: {manifest_path}')
  immutable = manifest['immutable']
  mutable = manifest['mutable']
  system_prompt = system_prompt_file.read_text(encoding='utf-8').rstrip('\n')
  _require_equal(
      immutable,
      {
          'source_git_commit': expected_git_commit,
          'source_manifest_hash': expected_source_manifest_hash,
          'model_id': str(model_dir),
          'resolved_model_dir': str(model_dir),
          'model_size': '8b',
          'dataset_id': str(dataset_dir),
          'dataset_split': 'train',
          'dataset_task': 'vero_chart_ocr',
          'system_prompt': system_prompt,
          'rollout_engine': 'vanilla',
          'process_count': PROCESS_COUNT,
          'local_device_count': 4,
          'mesh_shape': [16, 4],
          'num_prompts_per_process': 16,
          'num_generations': 8,
          'num_iterations': 1,
          'global_prompt_batch': 256,
          'loss_agg_mode': 'sequence-mean-token-mean',
          'beta': 0.0,
          'epsilon': 0.0003,
          'epsilon_high': 0.0004,
          'clip_ratio_c': 10.0,
          'advantage_epsilon': 1e-6,
          'global_prompt_train_micro_batch': 128,
          'local_prompt_train_micro_batch': 8,
          'logical_train_splits': 2,
          'optimizer_updates_per_rollout': 2,
          'completion_micro_batch_size': 1,
          'data_shuffle_seed': 18,
          'rollout_batch_size': 1,
          'rollout_num_splits': 128,
          'rollout_fsdp': True,
          'replicate_prompts': False,
          'overfit': False,
          'prompt_dataset_selection': (
              'reward_type-in-numeric|string_match-before-process-'
              'scheduling-v1'
          ),
          'prompt_dataset_source_rows': 100_000,
          'prompt_dataset_selected_rows': 87_670,
          'prompt_dataset_reward_types': 'numeric|string_match',
          'prompt_dataset_scorer_semantics': (
              'vero-free-response-typed-answer-v1'
          ),
          'prompt_dataset_image_semantics': (
              'preserve-aspect-ratio-processor-max-area-v1'
          ),
          'prompt_dataset_max_image_pixels': 16_777_216,
          'prompt_dataset_prompt_audit_selected_rows': 87_670,
          'prompt_dataset_prompt_audit_sha256': (
              expected_prompt_audit_sha256
          ),
          'prompt_dataset_prompt_audit_max_tokens': (
              expected_prompt_audit_max_tokens
          ),
          'prompt_dataset_target_train_epochs': 3,
          'prompt_dataset_target_real_samples': 263_010,
          'prompt_dataset_target_global_batch': 256,
          'prompt_dataset_target_rollouts': FINAL_ROLLOUT,
          'prompt_dataset_target_padding_samples': 158,
          'prompt_dataset_padding': (
              'final-global-prompt-batch-zero-weight-v1'
          ),
          'prompt_dataset_sampling': (
              'rollout-major-global-epoch-shuffle-final-batch-padding-v1'
          ),
          'prompt_dataset_num_epochs': 3,
          'prompt_dataset_shuffle': True,
          'prompt_dataset_shuffle_seed': 18,
          'prompt_dataset_sharding': (
              'explicit-rollout-major-process-slice'
          ),
          'prompt_dataset_process_count': PROCESS_COUNT,
          'prompt_dataset_local_prompts_per_rollout': 16,
          'prompt_dataset_replicate_prompts': False,
          'prompt_dataset_overfit': False,
          'prompt_dataset_consumption': 'stream',
          'prompt_dataset_grain_version': '0.2.18',
          'max_new_tokens': 18_432,
          'max_seq_len': 36_864,
          'rollout_cache_size': 36_864,
          'rollout_prompt_len': 18_432,
          'train_seq_len_buckets': [
              18_560, 20_480, 24_576, 28_672, 32_768, 36_864
          ],
          'max_image_size': 4096,
          'max_image_pixels': 16_777_216,
          'forced_vision_length': 65_536,
          'forced_vision_windows': 2,
          'forced_vision_hw': 65_536,
          'vision_attention_semantics': (
              'tpu-splash-shard-map-segmented-full-v3'
          ),
          'decoder_attention_backend': 'splash-position-gqa-v1',
          'decoder_attention_semantics': (
              'tpu-splash-gqa-dynamic-position-mask-shard-map-v1'
          ),
          'actor_vision_padding_semantics': (
              'per-rollout-global-max-power-of-two-buckets-v1'
          ),
          'actor_vision_patch_buckets': [
              256, 512, 1024, 2048, 4096, 8192, 16_384, 32_768, 65_536
          ],
          'temperature': 1.0,
          'top_p': 1.0,
          'top_k': None,
          'stable_parity_math': False,
          'actor_remat': 'BLOCK',
          'learning_rate': 1e-6,
          'weight_decay': 0.01,
          'grad_clip': 1.0,
          'lr_warmup_steps': 40,
          'lr_schedule_updates_per_step': 2,
          'lr_warmup_unit': 'scheduler-steps',
          'reward_alpha': 0.2,
          'answer_reward_weight': 0.8,
          'format_reward_weight': 0.2,
          'dapo_overlong_buffer_length': 2048,
          'dapo_overlong_buffer_penalty': 1.0,
          'dapo_overlong_max_response_length': 16_384,
          'dapo_overlong_length_unit': 'generated_tokens',
          'step_interpretation': 'optimizer-updates',
      },
      label='immutable run manifest',
  )
  _require_equal(
      mutable,
      {
          'max_steps': FINAL_UPDATE,
          'checkpoint_every_n_steps': 80,
          'checkpoint_max_to_keep': 5,
          'checkpoints_disabled': False,
          'sample_dump_enabled': False,
          'gradient_diagnostics_enabled': False,
      },
      label='mutable run manifest',
  )
  return {
      'manifest_sha256': _sha256(manifest_path),
      'source_manifest_hash': expected_source_manifest_hash,
      'prompt_audit_sha256': expected_prompt_audit_sha256,
      'prompt_audit_max_tokens': expected_prompt_audit_max_tokens,
  }


def validate_checkpoint(
    checkpoint_dir: Path,
    *,
    checkpoint_step: int,
    expected_git_commit: str,
    expected_source_manifest_hash: str,
    expected_prompt_audit_sha256: str,
    expected_prompt_audit_max_tokens: int,
    model_dir: Path,
    dataset_dir: Path,
    system_prompt_file: Path,
) -> dict[str, Any]:
  if not re.fullmatch(r'[0-9a-f]{40}', expected_git_commit):
    raise ValueError('Expected git commit must be a full 40-hex SHA.')
  for value, label in (
      (expected_source_manifest_hash, 'source manifest'),
      (expected_prompt_audit_sha256, 'prompt audit'),
  ):
    if not re.fullmatch(r'[0-9a-f]{64}', value):
      raise ValueError(f'Expected {label} hash must be 64 lowercase hex.')
  if not 1 <= expected_prompt_audit_max_tokens <= 18_432:
    raise ValueError('Expected prompt-audit maximum must be in [1, 18432].')
  _validate_checkpoint_step(checkpoint_step)
  expected_rollout = (checkpoint_step + 1) // 2
  step_root = checkpoint_dir / str(checkpoint_step)
  manager_path = step_root / '_CHECKPOINT_METADATA'
  item_path = step_root / 'default'
  item_metadata_path = item_path / '_METADATA'
  manager = _read_object(manager_path)
  item_metadata = _read_object(item_metadata_path)
  initialized = manager.get('init_timestamp_nsecs')
  committed = manager.get('commit_timestamp_nsecs')
  if (
      isinstance(initialized, bool)
      or not isinstance(initialized, int)
      or initialized <= 0
      or isinstance(committed, bool)
      or not isinstance(committed, int)
      or committed < initialized
  ):
    raise RuntimeError(f'Checkpoint is not finalized: {manager_path}')
  handlers = manager.get('item_handlers')
  if (
      not isinstance(handlers, dict)
      or set(handlers) != {'default'}
      or 'PyTreeCheckpointHandler' not in str(handlers['default'])
  ):
    raise RuntimeError(f'Unexpected checkpoint handlers: {handlers!r}')
  if item_metadata.get('use_ocdbt') is not True:
    raise RuntimeError('Final checkpoint does not use merged OCDBT storage.')
  if not (item_path / 'manifest.ocdbt').is_file():
    raise RuntimeError('Final checkpoint has no merged OCDBT manifest.')
  expected_process_dirs = {
      f'ocdbt.process_{index}' for index in range(PROCESS_COUNT)
  }
  process_dirs = {
      path.name
      for path in item_path.glob('ocdbt.process_*')
      if path.is_dir() and not path.is_symlink()
  }
  if process_dirs != expected_process_dirs:
    raise RuntimeError(
        'Final checkpoint process payload is incomplete: '
        f'{sorted(process_dirs)}'
    )
  expected_array_metadata = {
      f'process_{index}' for index in range(PROCESS_COUNT)
  }
  array_metadata = {
      path.name
      for path in (item_path / 'array_metadatas').glob('process_*')
      if path.is_file() and not path.is_symlink()
  }
  if array_metadata != expected_array_metadata:
    raise RuntimeError(
        'Final checkpoint array metadata is incomplete: '
        f'{sorted(array_metadata)}'
    )
  expected_custom = {
      'qwen3vl_full_state_schema_version': 1,
      'total_updates': checkpoint_step,
      'optimizer_step': checkpoint_step,
      'rollout_step': expected_rollout,
  }
  if manager.get('custom_metadata') != expected_custom:
    raise RuntimeError(
        'Final checkpoint custom metadata is incorrect: '
        f'{manager.get("custom_metadata")!r}'
    )
  counters = checkpoint_lib.validate_checkpoint_counters(
      checkpoint_dir, checkpoint_step
  )
  _require_equal(
      counters,
      {
          'total_updates': checkpoint_step,
          'optimizer_step': checkpoint_step,
          'rollout_step': expected_rollout,
      },
      label='checkpoint payload counters',
  )
  manifest = _validate_manifest(
      checkpoint_dir,
      expected_git_commit=expected_git_commit,
      expected_source_manifest_hash=expected_source_manifest_hash,
      expected_prompt_audit_sha256=expected_prompt_audit_sha256,
      expected_prompt_audit_max_tokens=expected_prompt_audit_max_tokens,
      model_dir=model_dir,
      dataset_dir=dataset_dir,
      system_prompt_file=system_prompt_file,
  )
  return {
      'checkpoint_step': checkpoint_step,
      'rollout_step': expected_rollout,
      'manager_metadata_sha256': _sha256(manager_path),
      'item_metadata_sha256': _sha256(item_metadata_path),
      **manifest,
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--checkpoint-dir', type=Path, required=True)
  parser.add_argument(
      '--checkpoint-step', type=int, default=FINAL_UPDATE
  )
  parser.add_argument('--expected-git-commit', required=True)
  parser.add_argument('--expected-source-manifest-hash', required=True)
  parser.add_argument('--expected-prompt-audit-sha256', required=True)
  parser.add_argument(
      '--expected-prompt-audit-max-tokens', type=int, required=True
  )
  parser.add_argument('--model-dir', type=Path, required=True)
  parser.add_argument('--dataset-dir', type=Path, required=True)
  parser.add_argument('--system-prompt-file', type=Path, required=True)
  args = parser.parse_args()
  result = validate_checkpoint(
      args.checkpoint_dir,
      checkpoint_step=args.checkpoint_step,
      expected_git_commit=args.expected_git_commit,
      expected_source_manifest_hash=args.expected_source_manifest_hash,
      expected_prompt_audit_sha256=args.expected_prompt_audit_sha256,
      expected_prompt_audit_max_tokens=(
          args.expected_prompt_audit_max_tokens
      ),
      model_dir=args.model_dir,
      dataset_dir=args.dataset_dir,
      system_prompt_file=args.system_prompt_file,
  )
  print('VERO_FINAL_CHECKPOINT=' + json.dumps(result, sort_keys=True))


if __name__ == '__main__':
  main()
