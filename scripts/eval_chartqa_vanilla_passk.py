#!/usr/bin/env python3
"""Resumable, provenance-safe ChartQA/DocVQA pass@k with vanilla rollout.

The evaluator restores the actor subtree from a complete GRPO checkpoint.
Every reusable artifact is tied to an immutable evaluation fingerprint.
"""

from __future__ import annotations

import argparse
from concurrent import futures
import dataclasses
import glob
import hashlib
import io
import itertools
import json
import logging
import os
from pathlib import Path
import re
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
from PIL import Image
import tensorstore as ts
from tunix.rl.rollout import base_rollout

from qwen3vl import chartqa_passk
from qwen3vl import chartqapro_passk
from qwen3vl import decoder_attention
from qwen3vl import docvqa_passk
from qwen3vl import mathvision_passk
from qwen3vl import visualprobe_passk
from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.train_example import resolve_model_dir
from qwen3vl.utils import load_processor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EVAL_MANIFEST_SCHEMA_VERSION = 1
CHECKPOINT_VALIDATION_SCHEMA_VERSION = 2
CHECKPOINT_VALIDATION_METHOD = 'dense-zarr-and-optimizer-counters-v2'
_FULL_STATE_ITEMS = frozenset({
    'model', 'optimizer', 'total_updates', 'rollout_step'
})
_GCS_NOT_FOUND_PATTERNS = (
    'matched no objects',
    'no urls matched',
    'status=404',
    'responseerror: status=404',
)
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
  if task in ('chartqa', 'chartqa_reasoning'):
    return chartqa_passk
  if task == 'chartqa_pro_reasoning':
    return chartqapro_passk
  if task == 'mathvision_test_reasoning':
    return mathvision_passk
  if task == 'visual_probe_hard_reasoning':
    return visualprobe_passk
  if task == 'docvqa':
    return docvqa_passk
  raise ValueError(f'unsupported evaluation task {task!r}.')


def _build_run_manifest(
    *, args, dataset, model_dir: str, steps: Sequence[int]
) -> dict[str, Any]:
  task_helpers = _task_module(args.task)
  scorer = (
      {
          'relaxed': chartqa_passk.RELAXED_SCORER,
          'training_strict': chartqa_passk.TRAIN_STRICT_SCORER,
      }
      if args.task in ('chartqa', 'chartqa_reasoning')
      else (
          {'relaxed': 'vero_chartqapro_relaxed_v1'}
          if args.task == 'chartqa_pro_reasoning'
          else (
              {'judge': 'deferred_vero_visualprobe_judge_v1'}
              if args.task == 'visual_probe_hard_reasoning'
              else {'anls': 'docvqa_thresholded_anls_v1'}
          )
      )
  )
  scoring_assets = {}
  if args.task == 'mathvision_test_reasoning':
    scorer = {'standard': mathvision_passk.SCORER}
    scoring_assets = {'scoring_assets': mathvision_passk.scoring_assets(
        Path(args.input_mount) / 'models/Qwen3-8B-eval-tokenizer'
    )}
  return _with_fingerprint({
      'manifest_schema_version': EVAL_MANIFEST_SCHEMA_VERSION,
      'manifest_kind': 'run',
      'task': args.task,
      'metric_semantics': task_helpers.METRIC_SEMANTICS,
      'scorers': scorer,
      **scoring_assets,
      'dataset_identity': _dataset_identity(dataset, args),
      'model_identity': {
          'model_dir': str(Path(model_dir).resolve()),
          'model_size': args.model_size,
          'model_fingerprint': _model_fingerprint(
              model_dir,
              gcs_uri=_mounted_gcs_uri(
                  path=model_dir,
                  input_mount=args.input_mount,
                  input_bucket_uri=args.input_bucket_uri,
              ),
          ),
      },
      'checkpoint_identity': {
          'checkpoint_dir': str(Path(args.checkpoint_dir).resolve()),
          'checkpoint_steps': list(steps),
          'kind': 'base' if args.base_model_only else 'full-state',
      },
      'sampling': {
          'backend': 'vanilla',
          'candidate_seed_step': args.candidate_seed_step,
          'num_candidates': args.num_candidates,
          'candidate_batch_size': args.candidate_batch_size,
          'scalar_rollout_lanes': args.scalar_rollout_lanes,
          'max_new_tokens': args.max_new_tokens,
          'prompt_length': args.prompt_length,
          'cache_size': args.cache_size,
          'image_size': args.image_size,
          'image_long_edge': args.image_long_edge,
          **({'processor_max_pixels': args.processor_max_pixels}
             if getattr(args, 'processor_max_pixels', 0) else {}),
          'decoder_attention_backend': args.decoder_attention_backend,
          'temperature': args.temperature,
          'top_p': args.top_p,
      },
      'sharding': {
          'total_shards': args.total_shards,
          'shard_stop': args.shard_stop or args.total_shards,
          'worker_count': args.worker_count,
      },
      'source': {
          'git_revision': args.source_revision,
          'runtime_fingerprint': _source_fingerprint(),
      },
      'storage': {
          'gcs_output': args.gcs_output.rstrip('/'),
          'input_bucket_uri': args.input_bucket_uri,
          'input_mount': str(Path(args.input_mount).resolve()),
          'jax_cache_uri': args.jax_cache_uri,
          'tpu_region': args.tpu_region,
      },
  })


def _build_step_manifest(
    *,
    run_manifest: Mapping[str, Any],
    checkpoint_step: int,
    checkpoint_fingerprint: str,
    checkpoint_counters: Mapping[str, Any] | None,
) -> dict[str, Any]:
  return _with_fingerprint({
      'manifest_schema_version': EVAL_MANIFEST_SCHEMA_VERSION,
      'manifest_kind': 'checkpoint',
      'run_fingerprint': run_manifest['evaluation_fingerprint'],
      'checkpoint_step': checkpoint_step,
      'checkpoint_fingerprint': checkpoint_fingerprint,
      'checkpoint_counters': (
          dict(checkpoint_counters) if checkpoint_counters is not None else None
      ),
  })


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
  """Returns false only for a confirmed missing object; other errors abort."""
  result = _run_gcloud(['ls', uri], capture=True)
  if result.returncode == 0:
    return True
  diagnostic = f'{result.stdout}\n{result.stderr}'.lower()
  if any(pattern in diagnostic for pattern in _GCS_NOT_FOUND_PATTERNS):
    return False
  raise RuntimeError(
      f'gcloud could not determine whether {uri} exists: '
      f'{result.stderr.strip() or result.stdout.strip()}'
  )


def _gcs_list(uri: str) -> list[str]:
  result = _run_gcloud(['ls', uri], capture=True)
  if result.returncode == 0:
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]
  diagnostic = f'{result.stdout}\n{result.stderr}'.lower()
  if any(pattern in diagnostic for pattern in _GCS_NOT_FOUND_PATTERNS):
    return []
  raise RuntimeError(
      f'gcloud could not list {uri}: '
      f'{result.stderr.strip() or result.stdout.strip()}'
  )


def _upload_file(
    local_path: Path, uri: str, *, create_only: bool = False
) -> None:
  command = ['cp', str(local_path), uri]
  if create_only:
    command.append('--if-generation-match=0')
  result = _run_gcloud(command, capture=True)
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


def _canonical_json(value: Any) -> str:
  return json.dumps(
      value, sort_keys=True, separators=(',', ':'), allow_nan=False
  )


def _with_fingerprint(manifest: Mapping[str, Any]) -> dict[str, Any]:
  value = dict(manifest)
  value.pop('evaluation_fingerprint', None)
  fingerprint = hashlib.sha256(
      _canonical_json(value).encode('utf-8')
  ).hexdigest()
  return {**value, 'evaluation_fingerprint': fingerprint}


def _require_same_manifest(
    actual: Mapping[str, Any], expected: Mapping[str, Any], *, location: str
) -> None:
  if dict(actual) != dict(expected):
    actual_fp = actual.get('evaluation_fingerprint')
    expected_fp = expected.get('evaluation_fingerprint')
    raise RuntimeError(
        f'refusing incompatible evaluation output at {location}: '
        f'found fingerprint={actual_fp!r}, expected={expected_fp!r}.'
    )


def _ensure_remote_manifest(
    *, manifest: Mapping[str, Any], uri: str, local_path: Path
) -> None:
  """Creates one immutable manifest or validates the concurrent writer."""
  # Always materialize the exact manifest requested by this process. The
  # final TPU-side validator compares these files to GCS, including when a
  # concurrent worker created the immutable remote object first.
  _json_dump(local_path, manifest)
  if _gcs_exists(uri):
    _require_same_manifest(
        json.loads(_download_text(uri)), manifest, location=uri
    )
    return
  try:
    _upload_file(local_path, uri, create_only=True)
  except RuntimeError:
    # A concurrent identical writer is safe; any other failure remains fatal.
    if not _gcs_exists(uri):
      raise
  _require_same_manifest(
      json.loads(_download_text(uri)), manifest, location=uri
  )


def _read_success(
    uri: str, evaluation_fingerprint: str
) -> Mapping[str, Any] | None:
  if not _gcs_exists(uri):
    return None
  try:
    marker = json.loads(_download_text(uri))
  except (TypeError, ValueError) as error:
    raise RuntimeError(
        f'legacy or malformed success marker at {uri}; use a new output root.'
    ) from error
  if (
      not isinstance(marker, Mapping)
      or marker.get('evaluation_fingerprint') != evaluation_fingerprint
      or marker.get('status') != 'complete'
      or not isinstance(marker.get('artifacts_sha256'), Mapping)
      or not marker['artifacts_sha256']
  ):
    raise RuntimeError(
        f'success marker at {uri} belongs to a different evaluation.'
    )
  for name, digest in marker['artifacts_sha256'].items():
    if (
        not isinstance(name, str)
        or not isinstance(digest, str)
        or not re.fullmatch(r'[0-9a-f]{64}', digest)
    ):
      raise RuntimeError(f'success marker at {uri} has invalid artifact hashes.')
  return marker


def _write_success(
    path: Path,
    uri: str,
    evaluation_fingerprint: str,
    artifacts_sha256: Mapping[str, str],
) -> None:
  marker = {
      'evaluation_fingerprint': evaluation_fingerprint,
      'status': 'complete',
      'artifacts_sha256': dict(artifacts_sha256),
  }
  _ensure_remote_manifest(manifest=marker, uri=uri, local_path=path)


def _sha256_bytes(value: bytes) -> str:
  return hashlib.sha256(value).hexdigest()


def _sha256_path(path: Path) -> str:
  return _sha256_file(path)[0]


def _verify_artifact_hash(
    marker: Mapping[str, Any], name: str, content: bytes, *, location: str
) -> None:
  expected = marker['artifacts_sha256'].get(name)
  actual = _sha256_bytes(content)
  if expected != actual:
    raise RuntimeError(
        f'artifact {name} at {location} has sha256={actual}, '
        f'expected={expected}.'
    )


def _hash_files(root: Path, paths: Sequence[Path]) -> str:
  digest = hashlib.sha256()
  for path in sorted(paths, key=lambda item: str(item.relative_to(root))):
    relative = str(path.relative_to(root))
    digest.update(relative.encode('utf-8'))
    digest.update(b'\0')
    digest.update(path.read_bytes())
    digest.update(b'\0')
  return digest.hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
  digest = hashlib.sha256()
  size = 0
  with path.open('rb') as stream:
    while chunk := stream.read(8 * 1024 * 1024):
      digest.update(chunk)
      size += len(chunk)
  return digest.hexdigest(), size


def _content_tree_fingerprint(root: Path, paths: Sequence[Path]) -> str:
  """Hashes every selected byte while keeping large files out of memory."""
  paths = sorted(set(paths), key=lambda item: str(item.relative_to(root)))
  if not paths:
    raise RuntimeError(f'no fingerprintable files found under {root}.')
  with futures.ThreadPoolExecutor(max_workers=min(8, len(paths))) as pool:
    file_hashes = list(pool.map(_sha256_file, paths))
  digest = hashlib.sha256()
  for path, (file_hash, size) in zip(paths, file_hashes):
    digest.update(str(path.relative_to(root)).encode('utf-8'))
    digest.update(b'\0')
    digest.update(str(size).encode('ascii'))
    digest.update(b'\0')
    digest.update(file_hash.encode('ascii'))
    digest.update(b'\0')
  return digest.hexdigest()


def _parse_gcs_long_listing(
    output: str, *, prefix_uri: str
) -> list[dict[str, Any]]:
  """Parses exact object identities from ``gcloud storage ls -L``."""
  objects = []
  current: dict[str, Any] | None = None

  def finish() -> None:
    nonlocal current
    if current is None:
      return
    uri = current.get('uri')
    if isinstance(uri, str) and not uri.endswith('/'):
      required = {'uri', 'size', 'crc32c', 'generation'}
      missing = sorted(required - set(current))
      if missing:
        raise RuntimeError(
            f'GCS object listing for {uri} is missing fields: {missing}.'
        )
      objects.append(current)
    current = None

  field_patterns = {
      'size': re.compile(r'^\s*Content-Length:\s*(\d+)\s*$'),
      'crc32c': re.compile(r'^\s*Hash \(CRC32C\):\s*(\S+)\s*$'),
      'md5': re.compile(r'^\s*Hash \(MD5\):\s*(\S+)\s*$'),
      'generation': re.compile(r'^\s*Generation:\s*(\d+)\s*$'),
  }
  for line in output.splitlines():
    stripped = line.strip()
    if stripped.startswith('gs://') and stripped.endswith(':'):
      finish()
      current = {'uri': stripped[:-1]}
      continue
    if current is None:
      continue
    for name, pattern in field_patterns.items():
      match = pattern.match(line)
      if match:
        current[name] = (
            int(match.group(1)) if name == 'size' else match.group(1)
        )
        break
  finish()
  if not objects:
    raise RuntimeError(f'GCS object listing for {prefix_uri} was empty.')
  return sorted(objects, key=lambda item: item['uri'])


def _gcs_content_tree_fingerprint(prefix_uri: str) -> str:
  """Hashes GCS object checksums/generations without downloading payloads."""
  prefix_uri = prefix_uri.rstrip('/')
  result = _run_gcloud(
      ['ls', '-L', '--recursive', f'{prefix_uri}/**'], capture=True
  )
  if result.returncode:
    raise RuntimeError(
        f'cannot inventory GCS content at {prefix_uri}: '
        f'{result.stderr.strip() or result.stdout.strip()}'
    )
  objects = _parse_gcs_long_listing(result.stdout, prefix_uri=prefix_uri)
  digest = hashlib.sha256()
  for item in objects:
    try:
      relative = item['uri'].removeprefix(prefix_uri + '/')
    except AttributeError as error:
      raise RuntimeError(f'invalid GCS object identity: {item!r}.') from error
    if not relative or relative == item['uri']:
      raise RuntimeError(
          f'GCS listing returned an object outside {prefix_uri}: '
          f'{item["uri"]}.'
      )
    for value in (
        relative,
        str(item['size']),
        item['crc32c'],
        item.get('md5', ''),
        item['generation'],
    ):
      digest.update(str(value).encode('utf-8'))
      digest.update(b'\0')
  return digest.hexdigest()


def _mounted_gcs_uri(
    *, path: str | Path, input_mount: str | Path, input_bucket_uri: str
) -> str:
  resolved = Path(path).resolve()
  mount = Path(input_mount).resolve()
  try:
    relative = resolved.relative_to(mount)
  except ValueError as error:
    raise RuntimeError(
        f'input {resolved} is outside declared mount {mount}.'
    ) from error
  return f'{input_bucket_uri.rstrip("/")}/{relative.as_posix()}'


def _source_fingerprint() -> str:
  root = Path(__file__).resolve().parents[1]
  paths = list((root / 'qwen3vl').rglob('*.py'))
  paths.extend(
      path
      for path in (
          Path(__file__).resolve(),
          root / 'scripts' / 'run_eval_chartqa_vanilla_passk.sh',
          root / 'scripts' / 'eval_resource_watchdog.sh',
          root / 'scripts' / 'run_eval_after_grpo.sh',
          root / 'scripts' / 'validate_passk_output.py',
      )
      if path.is_file()
  )
  vendor = root / 'vendor' / 'tunix' / 'tunix'
  if vendor.is_dir():
    paths.extend(vendor.rglob('*.py'))
  vero_prompts = (
      root
      / 'vendor'
      / 'tpu-vero-eval'
      / 'lmms_eval'
      / 'tasks'
      / 'chartqa_pro'
      / 'chartqa_pro_prompts_alt'
  )
  if vero_prompts.is_dir():
    paths.extend(path for path in vero_prompts.rglob('*') if path.is_file())
  paths.extend(
      mathvision_passk.TASK_ROOT / relative
      for relative in mathvision_passk.SOURCE_FILES
      if (mathvision_passk.TASK_ROOT / relative).is_file()
  )
  return _hash_files(root, paths)


def _model_fingerprint(model_dir: str, *, gcs_uri: str | None = None) -> str:
  """Hashes actual model content, using GCS checksums when available."""
  root = Path(model_dir).resolve()
  metadata_names = (
      'config.json',
      'generation_config.json',
      'processor_config.json',
      'preprocessor_config.json',
      'tokenizer.json',
      'tokenizer_config.json',
      'model.safetensors.index.json',
  )
  files = [root / name for name in metadata_names if (root / name).is_file()]
  shards = sorted(root.glob('*.safetensors'))
  if not files or not shards:
    raise RuntimeError(
        f'model {root} must contain metadata and safetensor shards.'
    )
  if gcs_uri is not None:
    return _gcs_content_tree_fingerprint(gcs_uri)
  return _content_tree_fingerprint(root, [*files, *shards])


def _checkpoint_content_fingerprint(
    manager: ocp.CheckpointManager, step: int
) -> str:
  """Validates and hashes every logical Orbax payload byte."""
  root = Path(str(manager.directory))
  step_root = root / str(step)
  metadata_files = [
      path for path in (
          step_root / '_CHECKPOINT_METADATA',
          step_root / 'default' / '_METADATA',
          step_root / 'default' / '_sharding',
          *(step_root / 'default' / 'array_metadatas').glob('process_*'),
      )
      if path.is_file()
  ]
  if not (step_root / '_CHECKPOINT_METADATA').is_file() or not (
      step_root / 'default' / '_METADATA'
  ).is_file():
    raise RuntimeError(
        f'checkpoint {step_root} is incomplete: finalized metadata is missing.'
    )
  metadata_fingerprint = _content_tree_fingerprint(root, metadata_files)

  try:
    kvstore = ts.KvStore.open({
        'driver': 'ocdbt',
        'base': {'driver': 'file', 'path': str(step_root / 'default')},
    }).result()
    keys = sorted(kvstore.list().result())
  except Exception as error:
    raise RuntimeError(
        f'checkpoint {step_root} OCDBT manifest is unreadable.'
    ) from error
  if not keys:
    raise RuntimeError(f'checkpoint {step_root} contains no payload keys.')
  required_prefixes = (
      b'model.',
      b'optimizer.',
      b'optimizer.step.value/',
      b'total_updates/',
      b'rollout_step/',
  )
  missing = [
      prefix.decode('ascii')
      for prefix in required_prefixes
      if not any(key.startswith(prefix) for key in keys)
  ]
  if missing:
    raise RuntimeError(
        f'checkpoint {step_root} payload is missing key prefixes: {missing}.'
    )
  key_set = set(keys)
  try:
    item_metadata = json.loads(
        (step_root / 'default' / '_METADATA').read_text()
    )
  except (OSError, TypeError, ValueError) as error:
    raise RuntimeError(
        f'checkpoint {step_root} has invalid Orbax item metadata.'
    ) from error
  tree_metadata = item_metadata.get('tree_metadata')
  if not isinstance(tree_metadata, Mapping) or not tree_metadata:
    raise RuntimeError(
        f'checkpoint {step_root} has no Orbax tree metadata.'
    )
  declared_arrays: set[bytes] = set()
  for row in tree_metadata.values():
    keys_metadata = (
        row.get('key_metadata') if isinstance(row, Mapping) else None
    )
    if not isinstance(keys_metadata, list) or not keys_metadata:
      raise RuntimeError(
          f'checkpoint {step_root} contains invalid Orbax leaf metadata.'
      )
    try:
      name = '.'.join(str(item['key']) for item in keys_metadata)
    except (KeyError, TypeError) as error:
      raise RuntimeError(
          f'checkpoint {step_root} contains invalid Orbax leaf keys.'
      ) from error
    declared_arrays.add(name.encode('utf-8') + b'/.zarray')
  zarray_keys = {key for key in keys if key.endswith(b'/.zarray')}
  if not zarray_keys:
    raise RuntimeError(f'checkpoint {step_root} contains no Zarr arrays.')
  missing_arrays = sorted(declared_arrays - zarray_keys)
  extra_arrays = sorted(zarray_keys - declared_arrays)
  if missing_arrays or extra_arrays:
    raise RuntimeError(
        f'checkpoint {step_root} Zarr arrays do not match Orbax metadata: '
        f'missing={[item.decode(errors="replace") for item in missing_arrays[:20]]} '
        f'extra={[item.decode(errors="replace") for item in extra_arrays[:20]]}.'
    )
  optimizer_arrays = 0
  missing_chunks: list[str] = []
  for metadata_key in sorted(zarray_keys):
    try:
      metadata = json.loads(kvstore.read(metadata_key).result().value)
      shape = metadata['shape']
      chunks = metadata['chunks']
      separator = metadata.get('dimension_separator', '.')
    except Exception as error:
      raise RuntimeError(
          f'checkpoint {step_root} has invalid Zarr metadata '
          f'{metadata_key!r}.'
      ) from error
    if (
        not isinstance(shape, list)
        or not isinstance(chunks, list)
        or len(shape) != len(chunks)
        or any(type(size) is not int or size < 0 for size in shape)
        or any(type(size) is not int or size < 1 for size in chunks)
        or separator not in ('.', '/')
        or metadata.get('fill_value') is not None
    ):
      raise RuntimeError(
          f'checkpoint {step_root} has unsupported Zarr layout '
          f'{metadata_key!r}.'
      )
    prefix = metadata_key[:-len(b'.zarray')]
    if prefix.startswith(b'optimizer.'):
      optimizer_arrays += 1
    coordinates = (
        [()]
        if not shape
        else itertools.product(
            *(range((size + chunk - 1) // chunk)
              for size, chunk in zip(shape, chunks))
        )
    )
    for coordinate in coordinates:
      chunk_name = (
          '0' if not coordinate else separator.join(map(str, coordinate))
      )
      chunk_key = prefix + chunk_name.encode('ascii')
      if chunk_key not in key_set:
        missing_chunks.append(chunk_key.decode('utf-8', errors='replace'))
        if len(missing_chunks) >= 20:
          break
    if len(missing_chunks) >= 20:
      break
  if not optimizer_arrays:
    raise RuntimeError(
        f'checkpoint {step_root} contains no optimizer Zarr arrays.'
    )
  if missing_chunks:
    raise RuntimeError(
        f'checkpoint {step_root} is missing declared Zarr chunks: '
        f'{missing_chunks}.'
    )

  def hash_value(key: bytes) -> tuple[bytes, str, int]:
    try:
      value = kvstore.read(key).result().value
    except Exception as error:
      raise RuntimeError(
          f'checkpoint {step_root} payload key {key!r} is unreadable.'
      ) from error
    return key, hashlib.sha256(value).hexdigest(), len(value)

  digest = hashlib.sha256()
  digest.update(metadata_fingerprint.encode('ascii'))
  batch_size = 1024
  with futures.ThreadPoolExecutor(max_workers=8) as pool:
    for batch_start in range(0, len(keys), batch_size):
      batch = keys[batch_start:batch_start + batch_size]
      for key, value_hash, size in pool.map(hash_value, batch):
        digest.update(key)
        digest.update(b'\0')
        digest.update(str(size).encode('ascii'))
        digest.update(b'\0')
        digest.update(value_hash.encode('ascii'))
        digest.update(b'\0')
      logger.info(
          '[step %d checkpoint-content] validated keys=%d/%d',
          step,
          min(batch_start + batch_size, len(keys)),
          len(keys),
      )
  return digest.hexdigest()


def _checkpoint_storage_identity(
    *, manager: ocp.CheckpointManager, step: int, args
) -> tuple[str, str]:
  step_root = Path(str(manager.directory)) / str(step)
  checkpoint_uri = _mounted_gcs_uri(
      path=step_root,
      input_mount=args.input_mount,
      input_bucket_uri=args.input_bucket_uri,
  )
  return checkpoint_uri, _gcs_content_tree_fingerprint(checkpoint_uri)


def _validated_checkpoint_marker(
    value: Mapping[str, Any],
    *,
    checkpoint_uri: str,
    step: int,
    storage_fingerprint: str,
) -> str:
  expected = {
      'schema_version': CHECKPOINT_VALIDATION_SCHEMA_VERSION,
      'validation_method': CHECKPOINT_VALIDATION_METHOD,
      'checkpoint_uri': checkpoint_uri,
      'checkpoint_step': step,
      'storage_fingerprint': storage_fingerprint,
  }
  mismatches = {
      key: (value.get(key), expected_value)
      for key, expected_value in expected.items()
      if value.get(key) != expected_value
  }
  payload_fingerprint = value.get('payload_fingerprint')
  checkpoint_fingerprint = value.get('checkpoint_fingerprint')
  if (
      mismatches
      or not isinstance(payload_fingerprint, str)
      or not re.fullmatch(r'[0-9a-f]{64}', payload_fingerprint)
      or not isinstance(checkpoint_fingerprint, str)
      or not re.fullmatch(r'[0-9a-f]{64}', checkpoint_fingerprint)
  ):
    raise RuntimeError(
        f'invalid checkpoint validation marker for {checkpoint_uri}: '
        f'{mismatches}.'
    )
  expected_fingerprint = hashlib.sha256(
      _canonical_json({
          'payload_fingerprint': payload_fingerprint,
          'storage_fingerprint': storage_fingerprint,
      }).encode('utf-8')
  ).hexdigest()
  if checkpoint_fingerprint != expected_fingerprint:
    raise RuntimeError(
        f'checkpoint validation marker for {checkpoint_uri} has an invalid '
        'content fingerprint.'
    )
  return checkpoint_fingerprint


def _resolve_checkpoint_fingerprint(
    *,
    manager: ocp.CheckpointManager,
    step: int,
    args,
    local_root: Path,
) -> str:
  """Deep-validates one checkpoint once, then shares its exact fingerprint."""
  checkpoint_uri, storage_fingerprint = _checkpoint_storage_identity(
      manager=manager, step=step, args=args
  )
  cache_key = hashlib.sha256(
      _canonical_json({
          'schema_version': CHECKPOINT_VALIDATION_SCHEMA_VERSION,
          'validation_method': CHECKPOINT_VALIDATION_METHOD,
          'checkpoint_uri': checkpoint_uri,
          'storage_fingerprint': storage_fingerprint,
      }).encode('utf-8')
  ).hexdigest()
  marker_uri = (
      f'{_gcs_bucket(args.gcs_output)}/qwen3vl_passk_input_validation/'
      f'v{CHECKPOINT_VALIDATION_SCHEMA_VERSION}/checkpoint_{cache_key}.json'
  )

  def read_marker() -> str | None:
    if not _gcs_exists(marker_uri):
      return None
    try:
      value = json.loads(_download_text(marker_uri))
    except (TypeError, ValueError) as error:
      raise RuntimeError(
          f'malformed checkpoint validation marker at {marker_uri}.'
      ) from error
    if not isinstance(value, Mapping):
      raise RuntimeError(
          f'checkpoint validation marker at {marker_uri} is not an object.'
      )
    return _validated_checkpoint_marker(
        value,
        checkpoint_uri=checkpoint_uri,
        step=step,
        storage_fingerprint=storage_fingerprint,
    )

  checkpoint_fingerprint = read_marker()
  if checkpoint_fingerprint is not None:
    return checkpoint_fingerprint

  if args.worker_index == args.input_validation_leader_index:
    logger.info(
        '[step %d] deep-validating all model/optimizer checkpoint payloads',
        step,
    )
    payload_fingerprint = _checkpoint_content_fingerprint(manager, step)
    _, storage_after = _checkpoint_storage_identity(
        manager=manager, step=step, args=args
    )
    if storage_after != storage_fingerprint:
      raise RuntimeError(
          f'checkpoint {checkpoint_uri} changed during content validation.'
      )
    checkpoint_fingerprint = hashlib.sha256(
        _canonical_json({
            'payload_fingerprint': payload_fingerprint,
            'storage_fingerprint': storage_fingerprint,
        }).encode('utf-8')
    ).hexdigest()
    marker = {
        'schema_version': CHECKPOINT_VALIDATION_SCHEMA_VERSION,
        'validation_method': CHECKPOINT_VALIDATION_METHOD,
        'checkpoint_uri': checkpoint_uri,
        'checkpoint_step': step,
        'storage_fingerprint': storage_fingerprint,
        'payload_fingerprint': payload_fingerprint,
        'checkpoint_fingerprint': checkpoint_fingerprint,
    }
    _ensure_remote_manifest(
        manifest=marker,
        uri=marker_uri,
        local_path=(
            local_root / 'input_validation' / f'checkpoint_{cache_key}.json'
        ),
    )
    return _validated_checkpoint_marker(
        marker,
        checkpoint_uri=checkpoint_uri,
        step=step,
        storage_fingerprint=storage_fingerprint,
    )

  deadline = time.monotonic() + args.input_validation_timeout_sec
  while time.monotonic() < deadline:
    time.sleep(args.input_validation_poll_sec)
    checkpoint_fingerprint = read_marker()
    if checkpoint_fingerprint is not None:
      return checkpoint_fingerprint
  raise TimeoutError(
      f'timed out waiting for worker {args.input_validation_leader_index} '
      f'to validate {checkpoint_uri}.'
  )


def _dataset_identity(dataset, args) -> dict[str, Any]:
  files = (
      [Path(path).resolve() for path in sorted(glob.glob(args.dataset_files))]
      if args.dataset_files
      else []
  )
  return {
      'dataset': args.dataset,
      'dataset_config': args.dataset_config or None,
      'dataset_split': args.dataset_split,
      'dataset_files': args.dataset_files or None,
      'dataset_fingerprint': getattr(dataset, '_fingerprint', None),
      'dataset_files_fingerprint': (
          _content_tree_fingerprint(Path(args.input_mount).resolve(), files)
          if files
          else None
      ),
      'num_documents': len(dataset),
      'features': str(getattr(dataset, 'features', None)),
  }


def _validate_dataset_schema(dataset, task: str) -> None:
  if not len(dataset):
    raise ValueError('evaluation dataset is empty.')
  if task == 'chartqa':
    required = {'image', 'query', 'label', 'human_or_machine'}
  elif task == 'chartqa_reasoning':
    required = {'image', 'question', 'answer', 'type'}
  elif task == 'chartqa_pro_reasoning':
    required = {'image', 'Question', 'Answer'}
  elif task == 'mathvision_test_reasoning':
    required = {'decoded_image', 'question', 'options', 'answer'}
  elif task == 'visual_probe_hard_reasoning':
    required = {'image', 'problem', 'solution', 'doc_id'}
  else:
    required = {'image', 'question', 'answers'}
  available = set(dataset.column_names)
  missing = sorted(required - available)
  if missing:
    raise ValueError(f'{task} dataset is missing columns: {missing}.')
  sample = dataset[0]
  if task == 'chartqa':
    references = sample['label']
  elif task == 'chartqa_reasoning':
    references = [sample['answer']]
  elif task == 'chartqa_pro_reasoning':
    references = sample['Answer']
  elif task == 'mathvision_test_reasoning':
    references = [sample['answer']]
  elif task == 'visual_probe_hard_reasoning':
    references = [sample['solution']]
  else:
    references = sample['answers']
  if not isinstance(references, (list, tuple)) or not references:
    raise ValueError(f'{task} references must be a non-empty sequence.')


def _gcs_bucket(uri: str) -> str:
  match = re.match(r'^(gs://[^/]+)', uri)
  if not match:
    raise ValueError(f'expected a gs:// URI, got {uri!r}.')
  return match.group(1)


def _validate_storage_regions(
    *, tpu_region: str, uris: Sequence[str]
) -> None:
  expected = tpu_region.lower()
  buckets = {_gcs_bucket(uri) for uri in uris}
  for bucket in sorted(buckets):
    result = _run_gcloud(
        ['buckets', 'describe', bucket, '--format=value(location)'],
        capture=True,
    )
    if result.returncode:
      raise RuntimeError(
          f'cannot determine location of {bucket}: {result.stderr.strip()}'
      )
    actual = result.stdout.strip().lower()
    if actual != expected:
      raise RuntimeError(
          f'bucket {bucket} is in {actual!r}, but TPU is in {expected!r}.'
      )


def _validate_input_mount(
    *, input_mount: str, input_bucket_uri: str
) -> Path:
  mount = Path(input_mount).resolve()
  result = subprocess.run(
      ['findmnt', '-T', str(mount), '-n', '-o', 'FSTYPE,SOURCE,TARGET'],
      check=False,
      text=True,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
  )
  if result.returncode:
    raise RuntimeError(
        f'cannot resolve input mount {mount}: {result.stderr.strip()}.'
    )
  fields = result.stdout.strip().split()
  expected_source = _gcs_bucket(input_bucket_uri).removeprefix('gs://')
  if len(fields) != 3 or fields[0] != 'fuse.gcsfuse':
    raise RuntimeError(f'{mount} is not a gcsfuse mount.')
  if fields[1] != expected_source or Path(fields[2]).resolve() != mount:
    raise RuntimeError(
        f'{mount} is mounted from {fields[1]!r}, expected {expected_source!r}.'
    )
  return mount


def _validate_mounted_inputs(
    *, mount: Path, paths: Sequence[str], require_files: bool = False
) -> None:
  for raw_path in paths:
    path = Path(raw_path).resolve()
    try:
      path.relative_to(mount)
    except ValueError as error:
      raise RuntimeError(
          f'ambiguous evaluation input outside {mount}: {path}.'
      ) from error
    if not path.exists():
      raise FileNotFoundError(f'evaluation input does not exist: {path}.')
    if require_files and not path.is_file():
      raise RuntimeError(f'evaluation input is not a file: {path}.')


def _configure_image_processor(processor, max_pixels: int = 0):
  if max_pixels:
    processor.image_processor.max_pixels = max_pixels
    processor.image_processor.size['longest_edge'] = max_pixels
  return processor


def _render_prompt(processor, question: str, task: str = 'chartqa') -> str:
  if task in (
      'chartqa_reasoning',
      'chartqa_pro_reasoning',
      'mathvision_test_reasoning',
      'visual_probe_hard_reasoning',
  ):
    return processor.apply_chat_template(
        [{
            'role': 'user',
            'content': [
                {'type': 'image'},
                {'type': 'text', 'text': question},
            ],
        }],
        tokenize=False,
        add_generation_prompt=True,
    )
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


def _checkpoint_top_level_items(
    manager: ocp.CheckpointManager, step: int
) -> set[str]:
  metadata = _metadata_tree(manager, step)
  if isinstance(metadata, Mapping):
    return set(metadata)
  metadata_path = manager.directory / str(step) / 'default' / '_METADATA'
  try:
    payload = json.loads(metadata_path.read_text())
  except (OSError, ValueError, AttributeError) as error:
    raise RuntimeError(
        f'cannot read checkpoint metadata for step {step}.'
    ) from error
  items = set()
  for flat_key in payload.get('tree_metadata', {}):
    match = re.match(r"\('([^']+)'(?:,|\))", str(flat_key))
    if match:
      items.add(match.group(1))
  return items


def _validate_full_checkpoint(
    manager: ocp.CheckpointManager, step: int
) -> None:
  items = _checkpoint_top_level_items(manager, step)
  missing = sorted(_FULL_STATE_ITEMS - items)
  if missing:
    raise RuntimeError(
        f'checkpoint {manager.directory}/{step} is not a full Tunix state; '
        f'missing items: {missing}.'
    )
  step_root = Path(str(manager.directory)) / str(step)
  if not (step_root / '_CHECKPOINT_METADATA').is_file():
    raise RuntimeError(f'checkpoint {step_root} is not finalized.')


def _restore_checkpoint_counters(
    manager: ocp.CheckpointManager, step: int
) -> dict[str, Any]:
  """Reads and validates saved update counters, including Optax state."""
  item_path = Path(str(manager.directory)) / str(step) / 'default'
  metadata_path = item_path / '_METADATA'
  try:
    metadata = json.loads(metadata_path.read_text())
  except (OSError, TypeError, ValueError) as error:
    raise RuntimeError(
        f'checkpoint {manager.directory}/{step} has invalid Orbax metadata.'
    ) from error
  tree_metadata = metadata.get('tree_metadata')
  if not isinstance(tree_metadata, Mapping):
    raise RuntimeError(
        f'checkpoint {manager.directory}/{step} has no Orbax tree metadata.'
    )
  leaves: set[tuple[str, ...]] = set()
  for row in tree_metadata.values():
    keys = row.get('key_metadata') if isinstance(row, Mapping) else None
    if not isinstance(keys, list) or not keys:
      raise RuntimeError('Orbax tree metadata contains an invalid leaf.')
    try:
      leaves.add(tuple(str(key['key']) for key in keys))
    except (KeyError, TypeError) as error:
      raise RuntimeError('Orbax tree metadata contains an invalid key.') from error
  optimizer_step_leaf = ('optimizer', 'step', 'value')
  optimizer_count_leaves = sorted(
      leaf
      for leaf in leaves
      if len(leaf) >= 4
      and leaf[0] == 'optimizer'
      and leaf[-2:] == ('count', 'value')
  )
  required = {
      ('total_updates',),
      ('rollout_step',),
      optimizer_step_leaf,
  }
  missing = sorted(required - leaves)
  if missing:
    raise RuntimeError(
        f'checkpoint {manager.directory}/{step} is missing counter leaves: '
        f'{missing}.'
    )
  if not optimizer_count_leaves:
    raise RuntimeError(
        f'checkpoint {manager.directory}/{step} has no optimizer count leaves.'
    )
  use_zarr3 = bool(metadata.get('use_zarr3', False))
  total_updates = _read_checkpoint_scalar(
      item_path, ('total_updates',), use_zarr3=use_zarr3
  )
  rollout_step = _read_checkpoint_scalar(
      item_path, ('rollout_step',), use_zarr3=use_zarr3
  )
  optimizer_step = _read_checkpoint_scalar(
      item_path, optimizer_step_leaf, use_zarr3=use_zarr3
  )
  optimizer_counts = {
      '.'.join(leaf): _read_checkpoint_scalar(
          item_path, leaf, use_zarr3=use_zarr3
      )
      for leaf in optimizer_count_leaves
  }
  return _validate_counter_values(
      step,
      total_updates,
      rollout_step,
      optimizer_step,
      optimizer_counts,
  )


def _read_checkpoint_scalar(
    item_path: Path, leaf: tuple[str, ...], *, use_zarr3: bool
) -> int:
  """Reads one integer scalar from a finalized Orbax OCDBT item."""
  name = '.'.join(leaf)
  spec = {
      'driver': 'zarr3' if use_zarr3 else 'zarr',
      'kvstore': {
          'driver': 'ocdbt',
          'base': {'driver': 'file', 'path': str(item_path) + os.sep},
          'path': name,
      },
  }
  try:
    value = np.asarray(ts.open(spec, open=True).result().read().result())
  except Exception as error:
    raise RuntimeError(
        f'checkpoint scalar {name!r} is unreadable in {item_path}.'
    ) from error
  if value.shape != () or value.dtype.kind not in 'iu':
    raise RuntimeError(
        f'checkpoint scalar {name!r} must be an integer scalar; '
        f'got shape={value.shape}, dtype={value.dtype}.'
    )
  return int(value)


def _restore_model_state(
    manager: ocp.CheckpointManager,
    step: int,
    abstract_model_state,
):
  """Restores an actor only after validating full checkpoint state/counters."""
  _validate_full_checkpoint(manager, step)
  # Counter and optimizer integrity is checked separately with direct OCDBT
  # reads before this potentially large restore.
  _restore_checkpoint_counters(manager, step)
  target = {'model': abstract_model_state}
  restore_args = ocp.checkpoint_utils.construct_restore_args(target=target)
  restored = manager.restore(
      step,
      args=ocp.args.PyTreeRestore(
          item=target,
          restore_args=restore_args,
          partial_restore=True,
      ),
  )
  logger.info('[step %d] full checkpoint and optimizer counters validated', step)
  return restored['model']


def _validate_counter_values(
    step: int,
    total_updates: int,
    rollout_step: int,
    optimizer_step: int,
    optimizer_counts: Mapping[str, int],
) -> dict[str, Any]:
  if total_updates != step:
    raise RuntimeError(
        f'checkpoint directory step {step} contains '
        f'total_updates={total_updates}.'
    )
  if rollout_step < 1 or rollout_step > total_updates:
    raise RuntimeError(
        f'checkpoint step {step} has invalid rollout_step={rollout_step}.'
    )
  if optimizer_step != total_updates:
    raise RuntimeError(
        f'checkpoint step {step} has optimizer_step={optimizer_step}, '
        f'but total_updates={total_updates}.'
    )
  mismatched_counts = {
      name: value
      for name, value in optimizer_counts.items()
      if value != total_updates
  }
  if not optimizer_counts or mismatched_counts:
    raise RuntimeError(
        f'checkpoint step {step} has invalid optimizer counts: '
        f'{mismatched_counts or optimizer_counts}.'
    )
  return {
      'total_updates': total_updates,
      'rollout_step': rollout_step,
      'optimizer_step': optimizer_step,
      'optimizer_counts': dict(sorted(optimizer_counts.items())),
  }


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
  if task == 'chartqa_reasoning':
    split = 'human' if item['type'] == 'human_test' else 'augmented'
    return str(item['question']), [str(item['answer'])], split, None
  if task == 'chartqa_pro_reasoning':
    return (
        chartqapro_passk.render_question(item),
        [str(value) for value in item['Answer']],
        'augmented',
        None,
    )
  if task == 'visual_probe_hard_reasoning':
    question = str(item['problem']).replace('<image>', '').strip()
    return question, [str(item['solution'])], 'augmented', item['doc_id']
  if task == 'mathvision_test_reasoning':
    return (
        mathvision_passk.render_question(item), [str(item['answer'])],
        'augmented', item.get('id'),
    )
  return (
      str(item['question']),
      list(item['answers']),
      'validation',
      item.get('questionId'),
  )


def _prepare_image(image, image_size: int, image_long_edge: int = 0):
  """Converts to RGB and optionally preserves aspect ratio at higher res."""
  if isinstance(image, Mapping):
    image_bytes = image.get('bytes')
    image_path = image.get('path')
    if image_bytes is not None:
      image = image_bytes
    elif image_path:
      image = image_path
    else:
      raise TypeError('image mapping must contain non-empty bytes or path.')
  if isinstance(image, (bytes, bytearray, memoryview)):
    with Image.open(io.BytesIO(bytes(image))) as decoded:
      image = decoded.convert('RGB')
  elif isinstance(image, (str, os.PathLike)):
    with Image.open(image) as decoded:
      image = decoded.convert('RGB')
  elif hasattr(image, 'convert'):
    image = image.convert('RGB')
  else:
    raise TypeError(f'unsupported image value: {type(image).__name__}.')
  if image_long_edge > 0:
    width, height = image.size
    scale = image_long_edge / max(width, height)
    # Qwen3-VL uses 16px patches with 2x spatial merging. Multiples of 32
    # avoid processor-side shape surprises while preserving document aspect.
    resized_width = max(32, int(round(width * scale / 32)) * 32)
    resized_height = max(32, int(round(height * scale / 32)) * 32)
    return image.resize((resized_width, resized_height))
  if image_size <= 0:
    return image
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
    candidate_seed_step: int = 0,
    candidate_batch_size: int = 1,
    task: str = 'chartqa',
    image_long_edge: int = 0,
    evaluation_fingerprint: str | None = None,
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
  image_key = 'decoded_image' if task == 'mathvision_test_reasoning' else 'image'
  image = _prepare_image(item[image_key], image_size, image_long_edge)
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
          candidate_seed_step,
          doc_id,
      ):
        _validate_rollout_output(
            output, 1, rollout_config.max_prompt_length
        )
        generated_rows.append((candidate_index, candidate_seed, output, 0))
    else:
      row_seeds = [
          chartqa_passk.candidate_seed(
              candidate_seed_step, doc_id, candidate_index
          )
          for candidate_index in candidate_indices
      ]
      batch_config = dataclasses.replace(rollout_config, seed=row_seeds[0])
      generate_kwargs = {}
      if len(candidate_indices) > 1:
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
          'vanilla',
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
          'seed': int(candidate_seed),
          'sampling_seed_applied': True,
          'text': text,
          'completion_token_ids': raw_tokens,
          'token_count': len(raw_tokens),
          'terminated': terminated,
          'truncated': (
              not terminated
              and len(raw_tokens) >= rollout_config.max_tokens_to_generate
          ),
      })

  if task in ('chartqa', 'chartqa_reasoning'):
    standard, strict = chartqa_passk.score_completions(decoded, labels)
    for candidate, standard_value, strict_value in zip(
        candidates, standard, strict
    ):
      candidate['standard_correct'] = standard_value
      candidate['train_strict_correct'] = strict_value
    metrics = chartqa_passk.document_metrics(standard, strict)
  elif task == 'chartqa_pro_reasoning':
    scores = []
    for candidate in candidates:
      parsed_answer, score = chartqapro_passk.score_completion(
          candidate['text'], item
      )
      candidate['parsed_answer'] = parsed_answer
      candidate['relaxed_score'] = score
      scores.append(score)
    metrics = chartqapro_passk.document_metrics(scores)
  elif task == 'mathvision_test_reasoning':
    scores = []
    for candidate in candidates:
      score = mathvision_passk.score_completion(candidate['text'], item)
      candidate['standard_correct'] = score
      scores.append(score)
    metrics = mathvision_passk.document_metrics(scores)
  elif task == 'visual_probe_hard_reasoning':
    for candidate in candidates:
      candidate['parsed_answer'] = visualprobe_passk.extract_answer(
          candidate['text']
      )
    metrics = visualprobe_passk.document_metrics()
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
      'candidate_seed_step': candidate_seed_step,
      'evaluation_fingerprint': evaluation_fingerprint,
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
  if task == 'chartqa_pro_reasoning':
    # Preserve only the scorer inputs (never the PIL image) so resumed shard
    # validation exactly reproduces Vero's type/year-aware relaxed score.
    result['scoring_document'] = {
        key: item[key]
        for key in ('Answer', 'Question', 'Question Type', 'Year')
        if key in item
    }
  if question_id is not None:
    result['question_id'] = question_id
  if task == 'mathvision_test_reasoning':
    result['scoring_document'] = {
        key: item[key] for key in ('answer', 'options', 'question')
    }
  return result


def _shard_prefix(gcs_output: str, step: int, shard_id: int) -> str:
  return f'{gcs_output.rstrip("/")}/step_{step:04d}/shard_{shard_id:05d}'


def _validate_shard_summary(
    summary: Mapping[str, Any],
    *,
    args,
    checkpoint_step: int,
    shard_id: int,
    expected_doc_ids: Sequence[int],
    evaluation_fingerprint: str,
    documents: Sequence[Mapping[str, Any]] | None = None,
    results_sha256: str | None = None,
) -> None:
  expected = {
      'task': args.task,
      'metric_semantics': _task_module(args.task).METRIC_SEMANTICS,
      'checkpoint_step': checkpoint_step,
      'shard_id': shard_id,
      'total_shards': args.total_shards,
      'num_candidates': args.num_candidates,
      'evaluation_fingerprint': evaluation_fingerprint,
  }
  mismatches = {
      key: (summary.get(key), value)
      for key, value in expected.items()
      if summary.get(key) != value
  }
  if mismatches:
    raise RuntimeError(
        f'incompatible shard summary for step={checkpoint_step} '
        f'shard={shard_id}: {mismatches}.'
    )
  if list(summary.get('doc_ids', ())) != list(expected_doc_ids):
    raise RuntimeError(
        f'shard {shard_id} document ids do not match deterministic ownership.'
    )
  expected_completions = len(expected_doc_ids) * args.num_candidates
  if summary.get('num_completions') != expected_completions:
    raise RuntimeError(
        f'shard {shard_id} has {summary.get("num_completions")} completions; '
        f'expected {expected_completions}.'
    )
  if results_sha256 is not None and summary.get(
      'results_sha256'
  ) != results_sha256:
    raise RuntimeError(f'shard {shard_id} is not bound to results.jsonl.')
  if documents is not None:
    recomputed = _task_module(args.task).aggregate_documents(documents)
    for key, value in recomputed.items():
      if summary.get(key) != value:
        raise RuntimeError(
            f'shard {shard_id} aggregate {key} does not match results.'
        )
  _require_finite_json(summary, location=f'shard {shard_id} summary')


def _require_finite_json(value: Any, *, location: str) -> None:
  if isinstance(value, float) and not np.isfinite(value):
    raise RuntimeError(f'{location} contains a non-finite value.')
  if isinstance(value, Mapping):
    for key, item in value.items():
      _require_finite_json(item, location=f'{location}.{key}')
  elif isinstance(value, (list, tuple)):
    for index, item in enumerate(value):
      _require_finite_json(item, location=f'{location}[{index}]')


def _validate_document_result(
    document: Mapping[str, Any],
    *,
    args,
    checkpoint_step: int,
    doc_id: int,
    evaluation_fingerprint: str,
) -> None:
  expected = {
      'task': args.task,
      'checkpoint_step': checkpoint_step,
      'candidate_seed_step': args.candidate_seed_step,
      'doc_id': doc_id,
      'evaluation_fingerprint': evaluation_fingerprint,
  }
  for key, value in expected.items():
    if document.get(key) != value:
      raise RuntimeError(
          f'document {doc_id} has invalid {key}: '
          f'{document.get(key)!r} != {value!r}.'
      )
  candidates = document.get('candidates')
  if not isinstance(candidates, list) or len(candidates) != args.num_candidates:
    raise RuntimeError(
        f'document {doc_id} does not contain {args.num_candidates} candidates.'
    )
  for index, candidate in enumerate(candidates):
    expected_seed = chartqa_passk.candidate_seed(
        args.candidate_seed_step, doc_id, index
    )
    if (
        candidate.get('candidate_index') != index
        or candidate.get('trajectory_id') != f'{doc_id}_{index}'
        or candidate.get('seed') != expected_seed
        or candidate.get('sampling_seed_applied') is not True
    ):
      raise RuntimeError(
          f'document {doc_id} candidate {index} has invalid vanilla RNG '
          'identity.'
      )
    required = {
        'text', 'completion_token_ids', 'token_count', 'terminated', 'truncated'
    }
    missing = sorted(required - set(candidate))
    if missing:
      raise RuntimeError(
          f'document {doc_id} candidate {index} is missing {missing}.'
      )
    tokens = candidate['completion_token_ids']
    if (
        not isinstance(candidate['text'], str)
        or not isinstance(tokens, list)
        or any(type(token) is not int or token < 0 for token in tokens)
        or type(candidate['token_count']) is not int
        or candidate['token_count'] != len(tokens)
        or len(tokens) > args.max_new_tokens
        or not isinstance(candidate['terminated'], bool)
        or not isinstance(candidate['truncated'], bool)
        or candidate['truncated']
        != (
            not candidate['terminated']
            and len(tokens) >= args.max_new_tokens
        )
    ):
      raise RuntimeError(
          f'document {doc_id} candidate {index} has inconsistent outcome data.'
      )
  metrics = document.get('metrics')
  if not isinstance(metrics, Mapping):
    raise RuntimeError(f'document {doc_id} is missing metrics.')
  labels = document.get('labels') or document.get('answers') or ()
  if not labels:
    raise RuntimeError(f'document {doc_id} has no reference answers.')
  if args.task in ('chartqa', 'chartqa_reasoning'):
    relaxed, strict = chartqa_passk.score_completions(
        [candidate['text'] for candidate in candidates], labels
    )
    for index, (candidate, relaxed_value, strict_value) in enumerate(
        zip(candidates, relaxed, strict)
    ):
      if (
          candidate.get('standard_correct') is not relaxed_value
          or candidate.get('train_strict_correct') is not strict_value
      ):
        raise RuntimeError(
            f'document {doc_id} candidate {index} scoring is stale.'
        )
    expected_metrics = chartqa_passk.document_metrics(relaxed, strict)
  elif args.task == 'chartqa_pro_reasoning':
    scoring_document = document.get('scoring_document')
    if not isinstance(scoring_document, Mapping):
      raise RuntimeError(
          f'document {doc_id} is missing ChartQAPro scorer inputs.'
      )
    scores = []
    for index, candidate in enumerate(candidates):
      parsed_answer, score = chartqapro_passk.score_completion(
          candidate['text'], dict(scoring_document)
      )
      if (
          candidate.get('parsed_answer') != parsed_answer
          or candidate.get('relaxed_score') != score
      ):
        raise RuntimeError(
            f'document {doc_id} candidate {index} scoring is stale.'
        )
      scores.append(score)
    expected_metrics = chartqapro_passk.document_metrics(scores)
  elif args.task == 'mathvision_test_reasoning':
    scoring_document = document.get('scoring_document')
    if not isinstance(scoring_document, Mapping):
      raise RuntimeError(f'document {doc_id} is missing MathVision scorer inputs.')
    scores = []
    for candidate in candidates:
      score = mathvision_passk.score_completion(
          candidate['text'], dict(scoring_document)
      )
      if candidate.get('standard_correct') is not score:
        raise RuntimeError(f'document {doc_id} MathVision scoring is stale.')
      scores.append(score)
    expected_metrics = mathvision_passk.document_metrics(scores)
  elif args.task == 'visual_probe_hard_reasoning':
    for index, candidate in enumerate(candidates):
      parsed_answer = visualprobe_passk.extract_answer(candidate['text'])
      if candidate.get('parsed_answer') != parsed_answer:
        raise RuntimeError(
            f'document {doc_id} candidate {index} extraction is stale.'
        )
    expected_metrics = visualprobe_passk.document_metrics()
  else:
    scores = [
        docvqa_passk.anls_score(candidate['text'], labels)
        for candidate in candidates
    ]
    for index, (candidate, score) in enumerate(zip(candidates, scores)):
      if (
          candidate.get('anls_score') != score
          or candidate.get('correct') is not (score > 0.0)
      ):
        raise RuntimeError(
            f'document {doc_id} candidate {index} scoring is stale.'
        )
    expected_metrics = docvqa_passk.document_metrics(scores)
  if dict(metrics) != expected_metrics:
    raise RuntimeError(f'document {doc_id} metrics do not match candidates.')
  _require_finite_json(document, location=f'document {doc_id}')


def _load_validated_shard(
    *,
    args,
    checkpoint_step: int,
    shard_id: int,
    expected_doc_ids: Sequence[int],
    evaluation_fingerprint: str,
) -> tuple[dict[str, Any], dict[str, str]]:
  prefix = _shard_prefix(args.gcs_output, checkpoint_step, shard_id)
  marker = _read_success(f'{prefix}/_SUCCESS', evaluation_fingerprint)
  if marker is None:
    raise RuntimeError(f'shard {shard_id} does not have a success marker.')
  summary_text = _download_text(f'{prefix}/summary.json')
  results_text = _download_text(f'{prefix}/results.jsonl')
  _verify_artifact_hash(
      marker, 'summary.json', summary_text.encode('utf-8'), location=prefix
  )
  _verify_artifact_hash(
      marker, 'results.jsonl', results_text.encode('utf-8'), location=prefix
  )
  summary = json.loads(summary_text)
  documents = [
      json.loads(line) for line in results_text.splitlines() if line.strip()
  ]
  if len(documents) != len(expected_doc_ids):
    raise RuntimeError(
        f'shard {shard_id} result row count does not match ownership.'
    )
  for doc_id, document in zip(expected_doc_ids, documents):
    _validate_document_result(
        document,
        args=args,
        checkpoint_step=checkpoint_step,
        doc_id=doc_id,
        evaluation_fingerprint=evaluation_fingerprint,
    )
  results_sha256 = _sha256_bytes(results_text.encode('utf-8'))
  _validate_shard_summary(
      summary,
      args=args,
      checkpoint_step=checkpoint_step,
      shard_id=shard_id,
      expected_doc_ids=expected_doc_ids,
      evaluation_fingerprint=evaluation_fingerprint,
      documents=documents,
      results_sha256=results_sha256,
  )
  return summary, {
      'results.jsonl': results_sha256,
      'summary.json': _sha256_bytes(summary_text.encode('utf-8')),
  }


def _load_validated_merged(
    *,
    args,
    checkpoint_step: int,
    step_manifest: Mapping[str, Any],
    validate_shards: bool,
) -> dict[str, Any] | None:
  step_prefix = f'{args.gcs_output.rstrip("/")}/step_{checkpoint_step:04d}'
  fingerprint = step_manifest['evaluation_fingerprint']
  marker = _read_success(f'{step_prefix}/_SUCCESS', fingerprint)
  if marker is None:
    return None
  merged_text = _download_text(f'{step_prefix}/merged_results.json')
  _verify_artifact_hash(
      marker,
      'merged_results.json',
      merged_text.encode('utf-8'),
      location=step_prefix,
  )
  merged = json.loads(merged_text)
  expected_fields = {
      'task': args.task,
      'metric_semantics': _task_module(args.task).METRIC_SEMANTICS,
      'evaluation_fingerprint': fingerprint,
      'evaluation_manifest': dict(step_manifest),
      'checkpoint_step': checkpoint_step,
      'total_shards': args.total_shards,
      'num_candidates': args.num_candidates,
  }
  for key, value in expected_fields.items():
    if merged.get(key) != value:
      raise RuntimeError(f'merged output has incompatible {key}.')
  expected_ids = list(range(args.expected_num_documents))
  if merged.get('doc_ids') != expected_ids:
    raise RuntimeError('merged output does not cover the dataset exactly.')
  if merged.get('num_completions') != (
      args.expected_num_documents * args.num_candidates
  ):
    raise RuntimeError('merged output has the wrong completion count.')
  _require_finite_json(merged, location='merged results')
  if validate_shards:
    summaries = []
    artifacts = []
    task_helpers = _task_module(args.task)
    for shard_id in range(args.total_shards):
      doc_ids = task_helpers.shard_doc_ids(
          args.expected_num_documents, args.total_shards, shard_id
      )
      summary, shard_hashes = _load_validated_shard(
          args=args,
          checkpoint_step=checkpoint_step,
          shard_id=shard_id,
          expected_doc_ids=doc_ids,
          evaluation_fingerprint=fingerprint,
      )
      summaries.append(summary)
      artifacts.append({'shard_id': shard_id, **shard_hashes})
    recomputed = task_helpers.merge_aggregate_summaries(summaries)
    for key, value in recomputed.items():
      if merged.get(key) != value:
        raise RuntimeError(f'merged aggregate {key} does not match shards.')
    if merged.get('shard_artifacts') != artifacts:
      raise RuntimeError('merged output is not bound to its shard contents.')
  return merged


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
    step_manifest: Mapping[str, Any],
) -> None:
  task = getattr(args, 'task', 'chartqa')
  task_helpers = _task_module(task)
  prefix = _shard_prefix(args.gcs_output, checkpoint_step, shard_id)
  evaluation_fingerprint = step_manifest['evaluation_fingerprint']
  doc_ids = task_helpers.shard_doc_ids(
      len(dataset), args.total_shards, shard_id
  )
  shard_dir = local_root / f'step_{checkpoint_step:04d}' / f'shard_{shard_id:05d}'
  shard_dir.mkdir(parents=True, exist_ok=True)
  _ensure_remote_manifest(
      manifest=step_manifest,
      uri=f'{prefix}/eval_manifest.json',
      local_path=shard_dir / 'eval_manifest.json',
  )
  marker = _read_success(f'{prefix}/_SUCCESS', evaluation_fingerprint)
  if marker is not None:
    _load_validated_shard(
        args=args,
        checkpoint_step=checkpoint_step,
        shard_id=shard_id,
        expected_doc_ids=doc_ids,
        evaluation_fingerprint=evaluation_fingerprint,
    )
    logger.info(
        '[step %d shard %d] already complete', checkpoint_step, shard_id
    )
    return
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
          candidate_seed_step=args.candidate_seed_step,
          num_candidates=args.num_candidates,
          image_size=args.image_size,
          candidate_batch_size=args.candidate_batch_size,
          task=task,
          image_long_edge=args.image_long_edge,
          evaluation_fingerprint=evaluation_fingerprint,
      )
      _validate_document_result(
          document,
          args=args,
          checkpoint_step=checkpoint_step,
          doc_id=doc_id,
          evaluation_fingerprint=evaluation_fingerprint,
      )
      documents.append(document)
      f.write(json.dumps(document, ensure_ascii=False) + '\n')
      f.flush()
  results_sha256 = _sha256_path(results_path)
  summary = task_helpers.aggregate_documents(documents)
  summary.update({
      'task': task,
      'metric_semantics': task_helpers.METRIC_SEMANTICS,
      'evaluation_fingerprint': evaluation_fingerprint,
      'evaluation_manifest': dict(step_manifest),
      'checkpoint_step': checkpoint_step,
      'shard_id': shard_id,
      'total_shards': args.total_shards,
      'num_candidates': args.num_candidates,
      'doc_ids': doc_ids,
      'results_sha256': results_sha256,
      'rollout_config': {
          'rollout_engine': 'vanilla',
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
          'sampling_seeds_supported': True,
          'candidate_seed_step': args.candidate_seed_step,
      },
  })
  summary_path = shard_dir / 'summary.json'
  _json_dump(summary_path, summary)
  _validate_shard_summary(
      summary,
      args=args,
      checkpoint_step=checkpoint_step,
      shard_id=shard_id,
      expected_doc_ids=doc_ids,
      evaluation_fingerprint=evaluation_fingerprint,
      documents=documents,
      results_sha256=results_sha256,
  )
  _upload_file(results_path, f'{prefix}/results.jsonl')
  _upload_file(summary_path, f'{prefix}/summary.json')
  success_path = shard_dir / '_SUCCESS'
  _write_success(
      success_path,
      f'{prefix}/_SUCCESS',
      evaluation_fingerprint,
      {
          'results.jsonl': results_sha256,
          'summary.json': _sha256_path(summary_path),
      },
  )
  logger.info(
      '[step %d shard %d] complete documents=%d completions=%d',
      checkpoint_step,
      shard_id,
      len(documents),
      len(documents) * args.num_candidates,
  )


def _wait_and_merge(
    args,
    checkpoint_step: int,
    local_root: Path,
    step_manifest: Mapping[str, Any],
) -> None:
  task_helpers = _task_module(args.task)
  evaluation_fingerprint = step_manifest['evaluation_fingerprint']
  deadline = time.monotonic() + args.merge_timeout_sec
  step_prefix = f'{args.gcs_output.rstrip("/")}/step_{checkpoint_step:04d}'
  marker_pattern = re.compile(
      rf'^{re.escape(step_prefix)}/shard_(\d{{5}})/_SUCCESS$'
  )
  expected_shards = set(range(args.total_shards))
  while True:
    listed = _gcs_list(f'{step_prefix}/shard_*/_SUCCESS')
    present_shards: set[int] = set()
    malformed = []
    for uri in listed:
      match = marker_pattern.fullmatch(uri)
      if match is None:
        malformed.append(uri)
      else:
        present_shards.add(int(match.group(1)))
    extra = sorted(present_shards - expected_shards)
    if malformed or extra or len(present_shards) != len(listed):
      raise RuntimeError(
          f'unexpected shard success markers for checkpoint '
          f'{checkpoint_step}: malformed={malformed[:20]} extra={extra[:20]}.'
      )
    missing = expected_shards - present_shards
    complete = len(present_shards)
    summaries = []
    shard_artifacts = []
    if not missing:
      for shard_id in range(args.total_shards):
        expected_ids = task_helpers.shard_doc_ids(
            args.expected_num_documents, args.total_shards, shard_id
        )
        summary, artifacts = _load_validated_shard(
            args=args,
            checkpoint_step=checkpoint_step,
            shard_id=shard_id,
            expected_doc_ids=expected_ids,
            evaluation_fingerprint=evaluation_fingerprint,
        )
        summaries.append(summary)
        shard_artifacts.append({
            'shard_id': shard_id,
            **artifacts,
        })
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
      'evaluation_fingerprint': evaluation_fingerprint,
      'evaluation_manifest': dict(step_manifest),
      'checkpoint_step': checkpoint_step,
      'total_shards': args.total_shards,
      'num_candidates': args.num_candidates,
      'shard_artifacts': shard_artifacts,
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
  _require_finite_json(merged, location='merged results')
  merged_path = local_root / f'step_{checkpoint_step:04d}' / 'merged_results.json'
  _json_dump(merged_path, merged)
  _upload_file(merged_path, f'{step_prefix}/merged_results.json')
  success_path = merged_path.with_name('_SUCCESS')
  _write_success(
      success_path,
      f'{step_prefix}/_SUCCESS',
      evaluation_fingerprint,
      {'merged_results.json': _sha256_path(merged_path)},
  )
  logger.info(
      '[step %d merge] complete documents=%d completions=%d',
      checkpoint_step,
      merged['num_documents'],
      merged['num_completions'],
  )


def _parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--task',
      choices=(
          'chartqa',
          'chartqa_reasoning',
          'chartqa_pro_reasoning',
          'mathvision_test_reasoning',
          'visual_probe_hard_reasoning',
          'docvqa',
      ),
      default='chartqa',
  )
  parser.add_argument('--checkpoint-dir', required=True)
  parser.add_argument('--checkpoint-steps', default='224,448,672,896,1120')
  parser.add_argument(
      '--candidate-seed-step',
      type=int,
      default=0,
      help='Fixed seed namespace shared by paired checkpoint evaluations.',
  )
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
  parser.add_argument('--processor-max-pixels', type=int, default=0)
  parser.add_argument('--cache-size', type=int, default=1536)
  parser.add_argument('--image-size', type=int, default=512)
  parser.add_argument(
      '--image-long-edge', type=int, default=0,
      help='If positive, resize the longest edge and preserve aspect ratio.',
  )
  parser.add_argument('--temperature', type=float, default=1.0)
  parser.add_argument('--top-p', type=float, default=0.95)
  parser.add_argument(
      '--decoder-attention-backend',
      choices=('xla', 'splash'),
      default='xla',
  )
  parser.add_argument('--merge-on-worker-zero', action='store_true')
  parser.add_argument('--merge-timeout-sec', type=int, default=7 * 24 * 3600)
  parser.add_argument('--merge-poll-sec', type=int, default=60)
  parser.add_argument('--input-validation-timeout-sec', type=int, default=3600)
  parser.add_argument('--input-validation-poll-sec', type=int, default=10)
  parser.add_argument('--input-validation-leader-index', type=int, default=0)
  parser.add_argument(
      '--source-revision',
      default=os.environ.get('QWEN3VL_SOURCE_REVISION', 'unknown'),
  )
  parser.add_argument(
      '--tpu-region',
      default=os.environ.get('QWEN3VL_TPU_REGION'),
      required='QWEN3VL_TPU_REGION' not in os.environ,
  )
  parser.add_argument(
      '--input-bucket-uri',
      default=os.environ.get('QWEN3VL_INPUT_BUCKET_URI'),
      required='QWEN3VL_INPUT_BUCKET_URI' not in os.environ,
  )
  parser.add_argument(
      '--input-mount',
      default=os.environ.get('QWEN3VL_INPUT_MOUNT'),
      required='QWEN3VL_INPUT_MOUNT' not in os.environ,
  )
  parser.add_argument(
      '--jax-cache-uri',
      default=os.environ.get('JAX_COMPILATION_CACHE_DIR'),
      required='JAX_COMPILATION_CACHE_DIR' not in os.environ,
  )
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
  if args.rollout_engine != 'vanilla':
    raise ValueError('vLLM pass@k is unsupported; use --rollout-engine=vanilla.')
  if args.candidate_seed_step < 0:
    raise ValueError('--candidate-seed-step must be non-negative.')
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
  if args.worker_count < 1:
    raise ValueError('--worker-count must be positive.')
  if not 0 <= args.worker_index < args.worker_count:
    raise ValueError('--worker-index must be in [0, worker-count).')
  if args.total_shards < 1:
    raise ValueError('--total-shards must be positive.')
  if args.prompt_length + args.max_new_tokens > args.cache_size:
    raise ValueError('prompt length + max new tokens exceeds cache size.')
  if args.image_long_edge < 0:
    raise ValueError('--image-long-edge must be non-negative.')
  if args.image_size < 0:
    raise ValueError('--image-size must be non-negative.')
  if args.input_validation_timeout_sec < 1:
    raise ValueError('--input-validation-timeout-sec must be positive.')
  if args.input_validation_poll_sec < 1:
    raise ValueError('--input-validation-poll-sec must be positive.')
  if not 0 <= args.input_validation_leader_index < args.worker_count:
    raise ValueError(
        '--input-validation-leader-index must be in [0, worker-count).'
    )
  shard_stop = args.shard_stop or args.total_shards
  if not 0 < shard_stop <= args.total_shards:
    raise ValueError('--shard-stop must be in (0, total-shards].')
  if args.merge_on_worker_zero and shard_stop != args.total_shards:
    raise ValueError(
        '--merge-on-worker-zero requires --shard-stop=--total-shards.'
    )
  _validate_storage_regions(
      tpu_region=args.tpu_region,
      uris=(
          args.gcs_output,
          args.input_bucket_uri,
          args.jax_cache_uri,
          *(
              value
              for value in (
                  args.checkpoint_dir,
                  args.model_dir,
                  args.dataset_files or '',
              )
              if value.startswith('gs://')
          ),
      ),
  )
  input_mount = _validate_input_mount(
      input_mount=args.input_mount,
      input_bucket_uri=args.input_bucket_uri,
  )
  mounted_inputs = [args.model_dir]
  if not args.base_model_only:
    mounted_inputs.append(args.checkpoint_dir)
  _validate_mounted_inputs(mount=input_mount, paths=mounted_inputs)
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
  if args.task == 'mathvision_test_reasoning':
    tokenizer_dir = input_mount / 'models/Qwen3-8B-eval-tokenizer'
    _validate_mounted_inputs(mount=input_mount, paths=[tokenizer_dir])
    mathvision_passk.configure_scorer(tokenizer_dir)
  processor = _configure_image_processor(
      load_processor(model_dir), args.processor_max_pixels
  )
  if args.dataset_files:
    dataset_files = sorted(glob.glob(args.dataset_files))
    if not dataset_files:
      raise FileNotFoundError(
          f'--dataset-files matched no files: {args.dataset_files}'
      )
    _validate_mounted_inputs(
        mount=input_mount, paths=dataset_files, require_files=True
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
  if args.task == 'visual_probe_hard_reasoning' and not isinstance(
      dataset.features.get('image'), datasets.Image
  ):
    dataset = dataset.cast_column('image', datasets.Image())
  _validate_dataset_schema(dataset, args.task)
  if args.total_shards > len(dataset):
    raise ValueError(
        f'--total-shards={args.total_shards} exceeds dataset size '
        f'{len(dataset)}.'
    )
  args.expected_num_documents = len(dataset)
  run_manifest = _build_run_manifest(
      args=args, dataset=dataset, model_dir=model_dir, steps=steps
  )
  _ensure_remote_manifest(
      manifest=run_manifest,
      uri=f'{args.gcs_output.rstrip("/")}/eval_manifest.json',
      local_path=local_root / 'eval_manifest.json',
  )
  config = getattr(model_lib.ModelConfig, f'qwen3vl_{args.model_size}')()
  config.remat_config = model_lib.RematConfig.NONE
  config.decoder_attention_backend = (
      decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
      if args.decoder_attention_backend == 'splash'
      else decoder_attention.DECODER_ATTENTION_BACKEND_XLA
  )
  mesh = _local_rollout_mesh(0)
  with mesh:
    model = params_lib.create_model_from_safe_tensors(
        model_dir, config, mesh=mesh, dtype=jnp.bfloat16
    )
  base_model_state = nnx.state(model, nnx.Param)
  _block_until_ready(base_model_state)
  lane_processors = [processor] + [
      _configure_image_processor(load_processor(model_dir), args.processor_max_pixels)
      for _ in range(args.scalar_rollout_lanes - 1)
  ]
  rollouts, lane_devices = _create_scalar_rollout_lanes(
      model,
      processor,
      args.cache_size,
      args.scalar_rollout_lanes,
      lane_processors=lane_processors,
  )
  if args.base_model_only:
    # The base weights were already copied into every scalar lane above.
    # Retaining the loader model/state and then synchronizing the identical
    # state again can transiently hold a second 8B copy on lane 0.
    del base_model_state
    del model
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
      if args.base_model_only:
        checkpoint_fingerprint = run_manifest['model_identity'][
            'model_fingerprint'
        ]
        checkpoint_counters = None
      else:
        assert manager is not None
        _validate_full_checkpoint(manager, step)
        checkpoint_counters = _restore_checkpoint_counters(manager, step)
        checkpoint_fingerprint = _resolve_checkpoint_fingerprint(
            manager=manager,
            step=step,
            args=args,
            local_root=local_root,
        )
      step_manifest = _build_step_manifest(
          run_manifest=run_manifest,
          checkpoint_step=step,
          checkpoint_fingerprint=checkpoint_fingerprint,
          checkpoint_counters=checkpoint_counters,
      )
      step_prefix = f'{args.gcs_output.rstrip("/")}/step_{step:04d}'
      _ensure_remote_manifest(
          manifest=step_manifest,
          uri=f'{step_prefix}/eval_manifest.json',
          local_path=local_root / f'step_{step:04d}' / 'eval_manifest.json',
      )
      merged = _load_validated_merged(
          args=args,
          checkpoint_step=step,
          step_manifest=step_manifest,
          validate_shards=args.worker_index == 0,
      )
      if merged is not None:
        logger.info('[step %d] merged output already complete', step)
        continue
      if args.base_model_only:
        logger.info('[step 0] evaluating untouched base-model safetensors')
      else:
        logger.info('[step %d] restoring vanilla actor params', step)
        assert manager is not None
        restored_state = _restore_model_state(
            manager, step, nnx.state(model, nnx.Param)
        )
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
            step_manifest=step_manifest,
        )
      if args.merge_on_worker_zero and args.worker_index == 0:
        _wait_and_merge(args, step, local_root, step_manifest)
  finally:
    if manager is not None:
      manager.close()


if __name__ == '__main__':
  main()
