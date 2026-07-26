"""Best-effort runtime diagnostics for multi-host TPU rollout debugging."""

from __future__ import annotations

import json
import os
import re
import socket
import time
from pathlib import Path
from typing import Any


_LAST_STAGE: dict[str, Any] = {}


def _run_safe() -> str:
  raw = os.environ.get('QWEN3VL_RUN_SAFE') or os.environ.get(
      'QWEN3VL_RUN_ID'
  ) or os.environ.get('RUN_NAME') or 'qwen3vl'
  return re.sub(r'[^A-Za-z0-9_.-]', '_', raw)


def _json_default(value: Any) -> Any:
  shape = getattr(value, 'shape', None)
  dtype = getattr(value, 'dtype', None)
  if shape is not None:
    return {'shape': list(shape), 'dtype': str(dtype)}
  if isinstance(value, Path):
    return str(value)
  try:
    return int(value)
  except Exception:
    pass
  try:
    return float(value)
  except Exception:
    return repr(value)


def _jax_identity() -> dict[str, Any]:
  try:
    import jax

    return {
        'process_index': int(jax.process_index()),
        'process_count': int(jax.process_count()),
        'local_device_ids': [str(d.id) for d in jax.local_devices()],
        'device_count': int(jax.device_count()),
        'local_device_count': int(jax.local_device_count()),
    }
  except Exception as exc:
    return {'jax_identity_error': repr(exc)}


def base_identity() -> dict[str, Any]:
  return {
      'time_unix': time.time(),
      'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
      'hostname': socket.gethostname(),
      'pid': os.getpid(),
      'run_name': os.environ.get('RUN_NAME'),
      'run_id': os.environ.get('QWEN3VL_RUN_ID'),
      'run_safe': _run_safe(),
      'source_manifest_hash': os.environ.get('QWEN3VL_SOURCE_MANIFEST_HASH'),
      'jax_process_id_env': os.environ.get('JAX_PROCESS_ID'),
      'jax_process_count_env': os.environ.get('JAX_PROCESS_COUNT'),
      'jax_coordinator_address': os.environ.get('JAX_COORDINATOR_ADDRESS'),
      'megascale_coordinator_address': os.environ.get(
          'MEGASCALE_COORDINATOR_ADDRESS'
      ),
  }


def _include_jax_by_default() -> bool:
  return os.environ.get('QWEN3VL_DIAGNOSTICS_INCLUDE_JAX', '0') == '1'


def identity_payload(*, include_jax: bool | None = None) -> dict[str, Any]:
  payload = base_identity()
  if include_jax is None:
    include_jax = _include_jax_by_default()
  if include_jax:
    payload.update(_jax_identity())
  return payload


def write_identity_file(*, include_jax: bool | None = None) -> None:
  """Write this process identity to a run-specific /tmp JSON file."""
  path = os.environ.get('QWEN3VL_IDENTITY_PATH')
  if not path:
    path = f'/tmp/qwen3vl_grpo_{_run_safe()}_identity.json'
  try:
    with open(path, 'w', encoding='utf-8') as file:
      json.dump(identity_payload(include_jax=include_jax), file, sort_keys=True)
      file.write('\n')
  except Exception:
    return


def record_rollout_stage(stage: str, **fields: Any) -> None:
  """Append a rollout diagnostic event and remember it as the last stage."""
  payload = identity_payload()
  payload.update({'stage': stage, **fields})
  global _LAST_STAGE
  _LAST_STAGE = payload
  path = os.environ.get('QWEN3VL_ROLLOUT_SHAPES_PATH')
  if not path:
    path = f'/tmp/qwen3vl_grpo_{_run_safe()}_rollout_shapes.jsonl'
  try:
    with open(path, 'a', encoding='utf-8') as file:
      json.dump(payload, file, default=_json_default, sort_keys=True)
      file.write('\n')
  except Exception:
    return


def last_stage_payload() -> dict[str, Any]:
  if _LAST_STAGE:
    return dict(_LAST_STAGE)
  return identity_payload() | {'stage': 'unknown'}
