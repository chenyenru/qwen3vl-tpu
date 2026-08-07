#!/usr/bin/env python3
"""Run one fail-closed ChartQAPro causal trajectory on a single TPU VM."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import jax
import numpy as np

import eval_token_shift_causal as causal_eval


def _jsonable(value: Any) -> Any:
  if isinstance(value, dict):
    return {str(key): _jsonable(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [_jsonable(item) for item in value]
  if isinstance(value, (np.integer, np.floating)):
    return value.item()
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, (str, int, float, bool)) or value is None:
    return value
  return str(value)


def _memory_stats() -> list[dict[str, Any]]:
  rows = []
  for device in jax.local_devices():
    stats = device.memory_stats()
    rows.append({
        'id': int(device.id),
        'kind': str(device.device_kind),
        'platform': str(device.platform),
        'memory_stats': _jsonable(stats) if stats is not None else None,
    })
  return rows


def _summarize(result: dict[str, np.ndarray]) -> dict[str, Any]:
  decision_valid = np.asarray(result['decision_valid'], dtype=bool)
  triggered = np.asarray(result['triggered'], dtype=bool) & decision_valid
  effective = np.asarray(result['effective'], dtype=bool) & decision_valid
  selected = np.asarray(result['selected_token'], dtype=np.int32)
  return {
      'decision_count': int(decision_valid.sum()),
      'triggered_count': int(triggered.sum()),
      'effective_count': int(effective.sum()),
      'selected_token_prefix': selected[:16].tolist(),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--trajectories', required=True)
  parser.add_argument('--heldout-dir', required=True)
  parser.add_argument('--model-dir', required=True)
  parser.add_argument('--checkpoint-dir', required=True)
  parser.add_argument('--checkpoint-step', type=int, default=40)
  parser.add_argument(
      '--finalization-barrier-key', default='v6e_token_shift_smoke'
  )
  parser.add_argument('--startup-barrier-timeout-seconds', type=int, default=1800)
  parser.add_argument('--doc-id', type=int, default=0)
  parser.add_argument('--prompt-length', type=int, default=768)
  parser.add_argument('--image-size', type=int, default=512)
  parser.add_argument('--max-new-tokens', type=int, default=32)
  parser.add_argument('--cache-size', type=int, default=8960)
  parser.add_argument('--top-p', type=float, default=0.7)
  parser.add_argument('--candidate-cap', type=int, default=4096)
  parser.add_argument('--forward-threshold', type=float, default=0.03)
  parser.add_argument('--reverse-threshold', type=float, default=0.05)
  parser.add_argument('--seed-namespace', required=True)
  parser.add_argument('--expected-local-devices', type=int, default=4)
  parser.add_argument('--output', required=True)
  args = parser.parse_args()

  if jax.process_count() != 1:
    raise RuntimeError(
        f'single-VM smoke requires one JAX process; got {jax.process_count()}.'
    )
  if jax.local_device_count() != args.expected_local_devices:
    raise RuntimeError(
        'unexpected local TPU device count: '
        f'{jax.local_device_count()} != {args.expected_local_devices}.'
    )
  if {device.platform for device in jax.local_devices()} != {'tpu'}:
    raise RuntimeError('single-VM smoke did not initialize a TPU backend.')
  if args.prompt_length + args.max_new_tokens > args.cache_size:
    raise ValueError('prompt plus completion length exceeds the KV cache.')

  _, trajectories, heldout = causal_eval._load_inputs(args)
  if not 0 <= args.doc_id < len(trajectories):
    raise ValueError(f'doc-id is outside [0, {len(trajectories)}).')
  (
      processor,
      config,
      mesh,
      base_model,
      grpo_model,
      checkpoint_counters,
      model_identity,
  ) = causal_eval._load_models(args)
  after_model_load = _memory_stats()

  inputs = causal_eval._prepare_inputs(
      trajectories[args.doc_id],
      heldout[args.doc_id],
      processor,
      config,
      prompt_length=args.prompt_length,
      image_size=args.image_size,
  )
  stop_token_ids, pad_token_id = causal_eval._tokenizer_contract(processor)
  base_seed, grpo_seed = causal_eval._seeds(
      args.doc_id, 0, args.seed_namespace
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
      budget=-1,
  )
  forward = causal_eval._run_crosssample(
      **common,
      primary_is_grpo=False,
      threshold=args.forward_threshold,
  )
  reverse = causal_eval._run_crosssample(
      **common,
      primary_is_grpo=True,
      threshold=args.reverse_threshold,
  )
  jax.effects_barrier()

  evidence = {
      'status': 'V6E_TOKEN_SHIFT_SMOKE_OK',
      'jax_version': jax.__version__,
      'jaxlib_version': importlib.metadata.version('jaxlib'),
      'libtpu_version': importlib.metadata.version('libtpu'),
      'process_count': int(jax.process_count()),
      'local_device_count': int(jax.local_device_count()),
      'devices': _memory_stats(),
      'after_model_load': after_model_load,
      'checkpoint_step': args.checkpoint_step,
      'checkpoint_counters': _jsonable(checkpoint_counters),
      'model_identity': model_identity,
      'doc_id': args.doc_id,
      'seed_namespace': args.seed_namespace,
      'cache_size': args.cache_size,
      'max_new_tokens': args.max_new_tokens,
      'forward_threshold': args.forward_threshold,
      'reverse_threshold': args.reverse_threshold,
      'forward': _summarize(forward),
      'reverse': _summarize(reverse),
  }
  output = Path(args.output)
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(
      json.dumps(evidence, indent=2, sort_keys=True) + '\n', encoding='utf-8'
  )
  print(json.dumps(evidence, sort_keys=True), flush=True)


if __name__ == '__main__':
  main()
