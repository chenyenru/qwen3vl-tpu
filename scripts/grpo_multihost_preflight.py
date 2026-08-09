#!/usr/bin/env python3
"""Fail-closed source, environment, storage, and TPU collective preflight."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import importlib.metadata
import json
import netrc
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
from typing import Any
from urllib.parse import urlsplit

import numpy as np


REPORT_PREFIX = 'QWEN3VL_PREFLIGHT_JSON='
COLLECTIVE_PREFIX = 'QWEN3VL_PREFLIGHT_COLLECTIVE='
FINGERPRINT_PREFIX = 'QWEN3VL_PREFLIGHT_FINGERPRINT='
# TPU-VM SSH can truncate or interleave very long output lines. Keep each
# worker's single-line report comfortably below that transport boundary.
MAX_TRANSPORT_REPORT_BYTES = 24 * 1024
REQUIRED_DISTRIBUTION_VERSIONS = {
    # Resume/rewind behavior and Run.step semantics are verified against this
    # SDK version. Drift here can silently fork or overlap training history.
    'wandb': '0.28.0',
    # VERO numeric rewards import this package directly; scorer drift changes
    # the optimization target even when every source file is identical.
    'math-verify': '0.9.0',
}
RUNTIME_SUBMODULES = {
    # Vanilla training imports Tunix. The retained vLLM and tpu-inference
    # submodules are provenance-only and must not block this acceptance gate.
    'vendor/tunix': ('tunix/',),
    # ChartQAPro training imports the official prompt templates, answer
    # extraction, and relaxed scoring implementation from this pinned tree.
    'vendor/tpu-vero-eval': ('lmms_eval/',),
}

VERO_CHART_OCR_TRAIN_SHARDS = {
    'CoSyn_400k_chart': 6,
    'CoSyn_400k_diagram': 4,
    'CoSyn_400k_table': 5,
    'arxivqa_formatted': 21,
    'chartqa_difficulty': 2,
    'ecd_vqa': 2,
    'evochart': 3,
    'infographic_vqa': 28,
    'reachqa': 11,
}
VERO_FREE_RESPONSE_TYPES = frozenset({'numeric', 'string_match'})
VERO_CHART_OCR_TRAIN_ROWS = 100_000
VERO_CHART_OCR_FREE_RESPONSE_ROWS = 87_670
VERO_CHART_OCR_REWARD_TYPE_COUNTS = {
    'multiple_choice': 12_330,
    'numeric': 65_444,
    'string_match': 22_226,
}


def _run(repo: Path, *command: str) -> str:
  result = subprocess.run(
      command,
      cwd=repo,
      check=False,
      capture_output=True,
      text=True,
  )
  if result.returncode:
    raise RuntimeError(
        f'Command {command!r} failed ({result.returncode}): '
        f'{result.stderr.strip()}'
    )
  return result.stdout.strip()


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as file:
    while chunk := file.read(8 * 1024 * 1024):
      digest.update(chunk)
  return digest.hexdigest()


def _file_set_identity(root: Path, files: list[Path]) -> dict[str, Any]:
  """Hash names, sizes, and contents of a deterministic runtime file set."""
  digest = hashlib.sha256()
  rows = []
  for path in sorted(files):
    resolved = path.resolve()
    try:
      name = str(resolved.relative_to(root.resolve()))
    except ValueError:
      name = str(resolved)
    file_hash = _sha256(resolved)
    size = resolved.stat().st_size
    rows.append({'name': name, 'size': size, 'sha256': file_hash})
    for value in (name, str(size), file_hash):
      digest.update(value.encode())
      digest.update(b'\0')
  return {
      'file_count': len(rows),
      'sha256': digest.hexdigest(),
      'files': rows,
  }


def _compact_transport_value(value: Any) -> Any:
  """Drop verbose file inventories after their aggregate hash is computed."""
  if isinstance(value, dict):
    is_file_identity = (
        isinstance(value.get('files'), list)
        and isinstance(value.get('file_count'), int)
        and isinstance(value.get('sha256'), str)
    )
    return {
        key: _compact_transport_value(item)
        for key, item in value.items()
        if not (is_file_identity and key == 'files')
    }
  if isinstance(value, list):
    return [_compact_transport_value(item) for item in value]
  return value


def encode_transport_report(report: dict[str, Any]) -> str:
  """Encode one bounded report without weakening its full fingerprints."""
  compact = _compact_transport_value(report)
  payload = json.dumps(
      compact, sort_keys=True, separators=(',', ':'), allow_nan=False
  )
  encoded = REPORT_PREFIX + payload
  if len(encoded.encode()) > MAX_TRANSPORT_REPORT_BYTES:
    raise RuntimeError(
        'Compacted preflight report exceeds the safe SSH transport limit.'
    )
  return encoded


def _submodule_runtime_identity(
    path: Path, runtime_prefixes: tuple[str, ...]
) -> dict[str, Any]:
  """Require a clean submodule and hash its imported runtime closure."""
  status = _run(
      path, 'git', 'status', '--porcelain=v1', '--untracked-files=all'
  )
  if status:
    raise RuntimeError(
        f'Runtime submodule {path} is not clean:\n{status[:4000]}'
    )
  tracked = _run(path, 'git', 'ls-files').splitlines()
  runtime_files = [
      path / name
      for name in tracked
      if any(name.startswith(prefix) for prefix in runtime_prefixes)
      and (path / name).is_file()
  ]
  if not runtime_files:
    raise RuntimeError(
        f'Runtime submodule {path} has no files under {runtime_prefixes}.'
    )
  return {
      'head': _run(path, 'git', 'rev-parse', 'HEAD'),
      'runtime': _file_set_identity(path, runtime_files),
  }


def _source_identity(repo: Path) -> dict[str, Any]:
  status = _run(
      repo,
      'git',
      'status',
      '--porcelain=v1',
      '--untracked-files=all',
      '--ignore-submodules=all',
  )
  if status:
    raise RuntimeError(
        'Repository is not clean; production source must be committed:\n'
        f'{status[:4000]}'
    )
  submodule_status = []
  runtime_submodules = {}
  for relative_path, runtime_prefixes in RUNTIME_SUBMODULES.items():
    line = _run(
        repo, 'git', 'submodule', 'status', '--', relative_path
    )
    if not line or line[:1] in ('-', '+', 'U'):
      raise RuntimeError(
          'Required vanilla runtime submodule is missing or does not match '
          f'the gitlink: {line or relative_path}'
      )
    submodule_status.append(line)
    path = repo / relative_path
    if not path.is_dir():
      raise RuntimeError(
          f'Required vanilla runtime submodule is missing: {path}'
      )
    runtime_submodules[relative_path] = _submodule_runtime_identity(
        path, runtime_prefixes
    )
  tracked = _run(repo, 'git', 'ls-files').splitlines()
  closure = [
      name for name in tracked
      if (
          name.startswith('qwen3vl/')
          or name in (
              '.gitmodules',
              'pyproject.toml',
              'scripts/grpo_launch.sh',
              'scripts/prepare_vero_chartocr_free_v5p128_worker.sh',
              'scripts/run_rl_vanilla.sh',
              'scripts/run_vero_chartocr_free_v5p128.sh',
              'scripts/grpo_multihost_preflight.py',
              'scripts/audit_vero_chartocr_prompt_lengths.py',
              'scripts/validate_vero_chartocr_checkpoint.py',
              'scripts/setup_env.sh',
          )
      )
      and (repo / name).is_file()
  ]
  digest = hashlib.sha256()
  for name in sorted(closure):
    digest.update(name.encode())
    digest.update(b'\0')
    digest.update(_sha256(repo / name).encode())
    digest.update(b'\0')
  return {
      'git_head': _run(repo, 'git', 'rev-parse', 'HEAD'),
      'source_closure_sha256': digest.hexdigest(),
      'source_file_count': len(closure),
      'submodules': submodule_status,
      'tunix': runtime_submodules['vendor/tunix'],
      'tpu_vero_eval': runtime_submodules['vendor/tpu-vero-eval'],
  }


def _import_identity(repo: Path, dataset_task: str) -> dict[str, Any]:
  result = {
      'python_executable': os.path.realpath(sys.executable),
      'python_version': '.'.join(map(str, sys.version_info[:3])),
  }
  task_modules = {
      'chartqa': ('qwen3vl.reward_fn.chartqa',),
      'chartqapro': ('lmms_eval.tasks.chartqa_pro.utils',),
      'vero_chart_ocr': ('qwen3vl.reward_fn.vero',),
  }
  if dataset_task not in task_modules:
    raise RuntimeError(f'Unsupported dataset task {dataset_task!r}.')
  module_names = (
      'datasets', 'flax', 'jax', 'libtpu', 'math_verify', 'numpy', 'optax',
      'orbax.checkpoint', 'safetensors', 'tensorstore', 'transformers',
      'tunix', 'wandb', 'qwen3vl', 'qwen3vl.grpo.__main__',
  ) + task_modules[dataset_task]
  for name in module_names:
    module = importlib.import_module(name)
    result[name] = {
        'path': os.path.realpath(module.__file__ or ''),
        'version': getattr(module, '__version__', None),
    }
  result['distributions'] = {
      name: importlib.metadata.version(name)
      for name in (
          'datasets', 'flax', 'jax', 'jaxlib', 'libtpu', 'math-verify', 'optax',
          'orbax-checkpoint', 'safetensors', 'tensorstore', 'transformers',
          'wandb',
      )
  }
  for distribution, expected in REQUIRED_DISTRIBUTION_VERSIONS.items():
    actual = result['distributions'].get(distribution)
    if actual != expected:
      raise RuntimeError(
          f'Unsupported {distribution} version {actual!r}; expected '
          f'{expected!r}.'
      )
  libtpu_library = Path(result['libtpu']['path']).parent / 'libtpu.so'
  if not libtpu_library.is_file():
    raise RuntimeError(f'libtpu shared library is missing: {libtpu_library}')
  result['libtpu']['library_size'] = libtpu_library.stat().st_size
  result['libtpu']['library_sha256'] = _sha256(libtpu_library)
  expected_roots = {
      'qwen3vl': (repo / 'qwen3vl').resolve(),
      'qwen3vl.grpo.__main__': (repo / 'qwen3vl').resolve(),
      'tunix': (repo / 'vendor' / 'tunix' / 'tunix').resolve(),
  }
  if dataset_task == 'chartqapro':
    expected_roots['lmms_eval.tasks.chartqa_pro.utils'] = (
        repo / 'vendor' / 'tpu-vero-eval' / 'lmms_eval'
    ).resolve()
  else:
    expected_roots[task_modules[dataset_task][0]] = (repo / 'qwen3vl').resolve()
  for name, expected_root in expected_roots.items():
    imported = Path(result[name]['path'])
    if not imported.is_relative_to(expected_root):
      raise RuntimeError(
          f'{name} imports from {imported}, expected checkout {expected_root}.'
      )
  return result


def _wandb_auth_identity(required: bool) -> dict[str, bool]:
  """Verify secret-safe W&B authentication on every possible primary host."""
  if not required:
    return {'required': False, 'configured': False}
  netrc_path = Path(
      os.environ.get('NETRC', str(Path.home() / '.netrc'))
  ).expanduser()
  try:
    netrc_stat = netrc_path.stat()
  except OSError:
    raise RuntimeError(
        'W&B online mode requires a readable credential file on every '
        'worker.'
    ) from None
  mode = stat.S_IMODE(netrc_stat.st_mode)
  if (
      not netrc_path.is_file()
      or netrc_path.is_symlink()
      or netrc_stat.st_uid != os.getuid()
      or not mode & stat.S_IRUSR
      or mode & 0o077
  ):
    raise RuntimeError(
        'W&B credential files must be regular, owned by the worker user, '
        'owner-readable, and inaccessible to group and other users.'
    )
  try:
    from wandb.sdk.lib import wbauth
    base_url = os.environ.get('WANDB_BASE_URL', 'https://api.wandb.ai')
    machine = urlsplit(base_url).netloc
    credentials = netrc.netrc(str(netrc_path)).authenticators(machine)
    password = credentials[2] if credentials else None
    if password:
      # Validate the format without logging or returning the credential.
      wbauth.AuthApiKey(host=base_url, api_key=password)
    configured = bool(password)
  except Exception:
    raise RuntimeError(
        'Could not resolve valid W&B authentication from this worker.'
    ) from None
  if not configured:
    raise RuntimeError(
        'W&B online mode requires authentication on every worker because '
        'JAX process 0 is not tied to TPU VM worker 0. Configure a non-env '
        'credential such as ~/.netrc on every worker.'
    )
  return {'required': True, 'configured': True}


def _dataset_identity(
    dataset_id: str, split: str, cache_path: Path
) -> dict[str, Any]:
  """Load the exact local dataset and hash every backing Arrow artifact."""
  import datasets

  saved_path = Path(dataset_id)
  vero_files = (
      sorted(saved_path.glob(f'chart_ocr-*/{split}-*.parquet'))
      if saved_path.is_dir()
      else []
  )
  if vero_files:
    if split != 'train':
      raise RuntimeError(
          'The production Vero Chart/OCR mixture supports only train.'
      )
    import pyarrow.parquet as pq

    source_counts = Counter(
        path.parent.name.removeprefix('chart_ocr-') for path in vero_files
    )
    if dict(source_counts) != VERO_CHART_OCR_TRAIN_SHARDS:
      raise RuntimeError(
          'Unexpected Vero Chart/OCR shard closure: '
          f'expected={VERO_CHART_OCR_TRAIN_SHARDS} '
          f'actual={dict(source_counts)}'
      )
    for source, expected_count in VERO_CHART_OCR_TRAIN_SHARDS.items():
      expected_names = {
          f'train-{index:05d}-of-{expected_count:05d}.parquet'
          for index in range(expected_count)
      }
      actual_names = {
          path.name
          for path in vero_files
          if path.parent.name == f'chart_ocr-{source}'
      }
      if actual_names != expected_names:
        raise RuntimeError(
            f'Unexpected Vero shard names for {source}: '
            f'expected={sorted(expected_names)} actual={sorted(actual_names)}'
        )
    total_rows = 0
    reward_types: Counter[str] = Counter()
    abilities: Counter[str] = Counter()
    schemas = set()
    for path in vero_files:
      parquet = pq.ParquetFile(path)
      total_rows += parquet.metadata.num_rows
      schemas.add(str(parquet.schema_arrow))
      metadata = pq.read_table(
          path, columns=['ability', 'extra_info.reward_type']
      )
      abilities.update(map(str, metadata.column('ability').to_pylist()))
      reward_types.update(
          map(str, metadata.column('reward_type').to_pylist())
      )
    if total_rows != VERO_CHART_OCR_TRAIN_ROWS:
      raise RuntimeError(
          f'Expected {VERO_CHART_OCR_TRAIN_ROWS} Vero rows, got {total_rows}.'
      )
    if abilities != {'chart_ocr': VERO_CHART_OCR_TRAIN_ROWS}:
      raise RuntimeError(f'Unexpected Vero abilities: {dict(abilities)}')
    if reward_types != Counter(VERO_CHART_OCR_REWARD_TYPE_COUNTS):
      raise RuntimeError(
          'Unexpected Vero reward-type counts: '
          f'{dict(sorted(reward_types.items()))}'
      )
    if len(schemas) != 1:
      raise RuntimeError(
          f'Expected one Vero Parquet schema, observed {len(schemas)}.'
      )
    selected_rows = sum(
        reward_types[reward_type]
        for reward_type in VERO_FREE_RESPONSE_TYPES
    )
    if selected_rows != VERO_CHART_OCR_FREE_RESPONSE_ROWS:
      raise RuntimeError(
          'Unexpected Vero free-response selection size: '
          f'{selected_rows}.'
      )
    return {
        'id': dataset_id,
        'split': split,
        'dataset_fingerprint': 'vero-chart-ocr-free-response-v1',
        'row_count': selected_rows,
        'source_row_count': total_rows,
        'selection': sorted(VERO_FREE_RESPONSE_TYPES),
        'reward_type_counts': dict(sorted(reward_types.items())),
        'source_shard_counts': dict(sorted(source_counts.items())),
        'schema_count': len(schemas),
        'artifacts': _file_set_identity(saved_path, vero_files),
    }
  if saved_path.is_dir() and (
      (saved_path / 'dataset_dict.json').is_file()
      or (saved_path / 'state.json').is_file()
  ):
    loaded = datasets.load_from_disk(str(saved_path))
    if isinstance(loaded, datasets.DatasetDict):
      if split not in loaded:
        raise RuntimeError(
            f'Saved dataset {saved_path} has no split {split!r}.'
        )
      loaded = loaded[split]
  else:
    loaded = datasets.load_dataset(
        dataset_id, split=split, cache_dir=str(cache_path)
    )
  cache_files = [
      Path(row['filename'])
      for row in getattr(loaded, 'cache_files', ())
      if row.get('filename')
  ]
  if not cache_files:
    raise RuntimeError(
        f'Dataset {dataset_id}/{split} exposed no cache files to fingerprint.'
    )
  missing = [str(path) for path in cache_files if not path.is_file()]
  if missing:
    raise RuntimeError(f'Dataset cache files are missing: {missing[:10]}')
  metadata_files = set()
  for artifact in cache_files:
    for candidate in artifact.parent.glob('*.json'):
      if candidate.is_file():
        metadata_files.add(candidate)
  artifact_files = sorted(set(cache_files) | metadata_files)
  features = getattr(loaded, 'features', None)
  if hasattr(features, 'to_dict'):
    features = features.to_dict()
  return {
      'id': dataset_id,
      'split': split,
      'dataset_fingerprint': getattr(loaded, '_fingerprint', None),
      'row_count': len(loaded),
      'features': features,
      'artifacts': _file_set_identity(cache_path, artifact_files),
  }


def _model_identity(model_dir: Path) -> dict[str, Any]:
  required = model_dir / 'config.json'
  if not required.is_file():
    raise RuntimeError(f'Model config is missing: {required}')
  weights = sorted(model_dir.glob('*.safetensors'))
  if not weights:
    raise RuntimeError(f'No safetensors weights found under {model_dir}')
  metadata_files = [
      path
      for path in model_dir.iterdir()
      if path.is_file()
      and path.suffix.lower() in (
          '.json', '.jinja', '.model', '.py', '.tiktoken', '.txt'
      )
  ]
  return {
      'path': str(model_dir),
      'config_sha256': _sha256(required),
      'index_sha256': (
          _sha256(model_dir / 'model.safetensors.index.json')
          if (model_dir / 'model.safetensors.index.json').is_file()
          else None
      ),
      'weights': [
          {
              'name': path.name,
              'size': path.stat().st_size,
              'sha256': _sha256(path),
          }
          for path in weights
      ],
      'metadata': _file_set_identity(model_dir, metadata_files),
  }


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
  try:
    with path.open(encoding='utf-8') as file:
      value = json.load(file)
  except (OSError, json.JSONDecodeError) as error:
    raise RuntimeError(f'Could not read {label} {path}: {error}') from error
  if not isinstance(value, dict):
    raise RuntimeError(f'{label} {path} must contain a JSON object.')
  return value


def _checkpoint_payload_identity(step_path: Path) -> dict[str, Any]:
  """Hash every regular file in one finalized Orbax step directory."""
  files: list[Path] = []
  for directory, dir_names, file_names in os.walk(step_path):
    parent = Path(directory)
    for name in dir_names:
      path = parent / name
      if path.is_symlink():
        raise RuntimeError(f'Checkpoint payload contains symlink: {path}')
    for name in file_names:
      path = parent / name
      if path.is_symlink():
        raise RuntimeError(f'Checkpoint payload contains symlink: {path}')
      mode = path.stat().st_mode
      if not stat.S_ISREG(mode):
        raise RuntimeError(
            f'Checkpoint payload contains a non-regular file: {path}'
        )
      files.append(path)
  if not files:
    raise RuntimeError(f'Checkpoint payload is empty: {step_path}')

  # Detect a checkpoint that changes while it is being fingerprinted.
  before = {
      path: (path.stat().st_size, path.stat().st_mtime_ns) for path in files
  }
  identity = _file_set_identity(step_path, files)
  after = {
      path: (path.stat().st_size, path.stat().st_mtime_ns) for path in files
  }
  final_files = {
      path
      for directory, _, file_names in os.walk(step_path)
      for path in (Path(directory) / name for name in file_names)
  }
  if before != after or set(files) != final_files:
    raise RuntimeError(
        f'Checkpoint payload changed while hashing: {step_path}'
    )
  return identity


def _orbax_leaf_names(metadata: dict[str, Any]) -> set[tuple[str, ...]]:
  tree = metadata.get('tree_metadata')
  if not isinstance(tree, dict):
    raise RuntimeError('Orbax _METADATA has no tree_metadata object.')
  leaves: set[tuple[str, ...]] = set()
  for row in tree.values():
    if not isinstance(row, dict):
      raise RuntimeError('Orbax tree metadata contains a non-object leaf.')
    keys = row.get('key_metadata')
    if not isinstance(keys, list) or not keys:
      raise RuntimeError('Orbax tree metadata leaf has no key_metadata.')
    try:
      leaves.add(tuple(str(key['key']) for key in keys))
    except (KeyError, TypeError) as error:
      raise RuntimeError('Invalid Orbax key_metadata entry.') from error
  return leaves


def _read_ocdbt_scalar(
    item_path: Path, leaf: tuple[str, ...], *, use_zarr3: bool
) -> int:
  """Read one scalar from Orbax's merged OCDBT store without model restore."""
  import tensorstore as ts

  name = '.'.join(leaf)
  spec = {
      'driver': 'zarr3' if use_zarr3 else 'zarr',
      'kvstore': {
          'driver': 'ocdbt',
          'base': {
              'driver': 'file',
              'path': str(item_path) + os.sep,
          },
          'path': name,
      },
  }
  try:
    value = np.asarray(
        ts.open(spec, open=True).result().read().result()
    )
  except Exception as error:  # TensorStore raises backend-specific errors.
    raise RuntimeError(
        f'Could not read Orbax checkpoint scalar {name!r}: {error}'
    ) from error
  if value.shape != () or value.dtype.kind not in 'iu':
    raise RuntimeError(
        f'Orbax checkpoint value {name!r} must be an integer scalar; '
        f'got shape={value.shape}, dtype={value.dtype}.'
    )
  return int(value)


def _checkpoint_identity(
    checkpoint_dir: Path | None, checkpoint_step: int | None
) -> dict[str, Any] | None:
  if checkpoint_dir is None:
    return None
  manifest = checkpoint_dir / 'grpo_run_config.json'
  if not manifest.is_file():
    raise RuntimeError(f'Resume manifest is missing: {manifest}')
  if checkpoint_step is None:
    raise RuntimeError('Resume checkpoint path requires --checkpoint-step.')
  step_path = checkpoint_dir / str(checkpoint_step)
  if not step_path.is_dir() or step_path.is_symlink():
    raise RuntimeError(f'Resume checkpoint step is missing: {step_path}')
  if '.orbax-checkpoint-tmp' in step_path.name:
    raise RuntimeError(f'Resume checkpoint is not finalized: {step_path}')

  run_manifest = _read_json_object(manifest, label='run manifest')
  immutable = run_manifest.get('immutable')
  if (
      run_manifest.get('manifest_version') != 2
      or not isinstance(immutable, dict)
  ):
    raise RuntimeError(
        f'Resume manifest is not a complete v2 manifest: {manifest}'
    )
  updates_per_rollout = immutable.get('optimizer_updates_per_rollout')
  if (
      isinstance(updates_per_rollout, bool)
      or not isinstance(updates_per_rollout, int)
      or updates_per_rollout < 1
  ):
    raise RuntimeError(
        'Resume manifest has no valid immutable '
        'optimizer_updates_per_rollout.'
    )

  manager_metadata_path = step_path / '_CHECKPOINT_METADATA'
  manager_metadata = _read_json_object(
      manager_metadata_path, label='Orbax step metadata'
  )
  committed = manager_metadata.get('commit_timestamp_nsecs')
  initialized = manager_metadata.get('init_timestamp_nsecs')
  if (
      isinstance(committed, bool)
      or not isinstance(committed, int)
      or committed <= 0
      or isinstance(initialized, bool)
      or not isinstance(initialized, int)
      or initialized <= 0
      or committed < initialized
  ):
    raise RuntimeError(
        f'Orbax checkpoint is not finalized: {manager_metadata_path}'
    )
  handlers = manager_metadata.get('item_handlers')
  if (
      not isinstance(handlers, dict)
      or set(handlers) != {'default'}
      or 'PyTreeCheckpointHandler' not in str(handlers['default'])
  ):
    raise RuntimeError(
        f'Orbax checkpoint has unexpected item handlers: {handlers!r}'
    )

  item_path = step_path / 'default'
  item_metadata_path = item_path / '_METADATA'
  item_metadata = _read_json_object(
      item_metadata_path, label='Orbax PyTree metadata'
  )
  if item_metadata.get('use_ocdbt') is not True:
    raise RuntimeError('Resume checkpoint must use finalized OCDBT storage.')
  if not (item_path / 'manifest.ocdbt').is_file():
    raise RuntimeError(f'Orbax merged OCDBT manifest is missing: {item_path}')

  leaves = _orbax_leaf_names(item_metadata)
  required_roots = {'model', 'optimizer', 'total_updates', 'rollout_step'}
  roots = {leaf[0] for leaf in leaves}
  missing_roots = sorted(required_roots - roots)
  if missing_roots:
    raise RuntimeError(
        f'Orbax checkpoint is missing full-state roots: {missing_roots}'
    )
  optimizer_step_leaf = ('optimizer', 'step', 'value')
  for leaf in (
      ('total_updates',), ('rollout_step',), optimizer_step_leaf
  ):
    if leaf not in leaves:
      raise RuntimeError(f'Orbax checkpoint is missing counter leaf {leaf}.')

  expected_processes = immutable.get('process_count')
  if (
      isinstance(expected_processes, bool)
      or not isinstance(expected_processes, int)
      or expected_processes < 1
  ):
    raise RuntimeError('Resume manifest has invalid process_count.')
  process_dirs = {
      path.name
      for path in item_path.glob('ocdbt.process_*')
      if path.is_dir()
  }
  expected_dirs = {
      f'ocdbt.process_{index}' for index in range(expected_processes)
  }
  if process_dirs != expected_dirs:
    raise RuntimeError(
        'Orbax checkpoint process payload is incomplete: '
        f'found={sorted(process_dirs)}, expected={sorted(expected_dirs)}.'
    )
  array_metadata = item_path / 'array_metadatas'
  process_metadata = {
      path.name for path in array_metadata.glob('process_*') if path.is_file()
  }
  expected_metadata = {
      f'process_{index}' for index in range(expected_processes)
  }
  if process_metadata != expected_metadata:
    raise RuntimeError(
        'Orbax checkpoint array metadata is incomplete: '
        f'found={sorted(process_metadata)}, '
        f'expected={sorted(expected_metadata)}.'
    )

  use_zarr3 = bool(item_metadata.get('use_zarr3', False))
  counters = {
      'total_updates': _read_ocdbt_scalar(
          item_path, ('total_updates',), use_zarr3=use_zarr3
      ),
      'rollout_step': _read_ocdbt_scalar(
          item_path, ('rollout_step',), use_zarr3=use_zarr3
      ),
      'optimizer_step': _read_ocdbt_scalar(
          item_path, optimizer_step_leaf, use_zarr3=use_zarr3
      ),
      'optimizer_updates_per_rollout': updates_per_rollout,
  }
  expected_rollout = (
      counters['total_updates'] + updates_per_rollout - 1
  ) // updates_per_rollout
  if counters['total_updates'] != checkpoint_step:
    raise RuntimeError(
        f'Checkpoint directory step {checkpoint_step} contains '
        f'total_updates={counters["total_updates"]}.'
    )
  if counters['optimizer_step'] != counters['total_updates']:
    raise RuntimeError(
        'Checkpoint optimizer step does not equal total_updates: '
        f'{counters}.'
    )
  if counters['rollout_step'] != expected_rollout:
    raise RuntimeError(
        'Checkpoint rollout counter is inconsistent: '
        f'{counters}, expected_rollout_step={expected_rollout}.'
    )
  custom_metadata = manager_metadata.get('custom_metadata') or {}
  if custom_metadata.get('qwen3vl_full_state_schema_version') is not None:
    expected_custom = {
        'qwen3vl_full_state_schema_version': 1,
        'total_updates': counters['total_updates'],
        'optimizer_step': counters['optimizer_step'],
        'rollout_step': counters['rollout_step'],
    }
    if custom_metadata != expected_custom:
      raise RuntimeError(
          'Orbax checkpoint custom counter metadata does not match its '
          f'payload: {custom_metadata!r} versus {expected_custom!r}.'
      )

  return {
      'path': str(checkpoint_dir),
      'step': checkpoint_step,
      'manifest_sha256': _sha256(manifest),
      'counters': counters,
      'payload': _checkpoint_payload_identity(step_path),
  }


def _decode_mount_field(value: str) -> str:
  for escaped, decoded in (
      ('\\040', ' '),
      ('\\011', '\t'),
      ('\\012', '\n'),
      ('\\134', '\\'),
  ):
    value = value.replace(escaped, decoded)
  return value


def _mount_entries(mountinfo_text: str | None = None) -> list[dict[str, Any]]:
  if mountinfo_text is None:
    mountinfo_text = Path('/proc/self/mountinfo').read_text(encoding='utf-8')
  entries = []
  for line in mountinfo_text.splitlines():
    fields = line.split()
    try:
      separator = fields.index('-')
      mount_id = int(fields[0])
      fs_type, source, super_options = fields[
          separator + 1:separator + 4
      ]
    except (ValueError, IndexError) as error:
      raise RuntimeError(
          f'Invalid /proc/self/mountinfo line: {line!r}'
      ) from error
    entries.append({
        'mount_id': mount_id,
        'root': _decode_mount_field(fields[3]),
        'mount_point': _decode_mount_field(fields[4]),
        'mount_options': sorted(fields[5].split(',')),
        'fs_type': fs_type,
        'source': _decode_mount_field(source),
        'super_options': sorted(super_options.split(',')),
    })
  return entries


def _contains_path(root: Path, path: Path) -> bool:
  return path == root or path.is_relative_to(root)


def _mount_for_path(
    path: Path, *, mountinfo_text: str | None = None
) -> dict[str, Any]:
  resolved = path.resolve()
  candidates = []
  for entry in _mount_entries(mountinfo_text):
    mount_point = Path(entry['mount_point']).resolve()
    if _contains_path(mount_point, resolved):
      candidates.append((len(mount_point.parts), entry['mount_id'], entry))
  if not candidates:
    raise RuntimeError(f'No filesystem mount contains {resolved}.')
  return max(candidates, key=lambda row: (row[0], row[1]))[2]


def _bucket_name(value: str) -> str:
  text = value.strip()
  if text.startswith('gs://'):
    text = text[5:]
  bucket, separator, suffix = text.partition('/')
  if not bucket or (separator and suffix):
    raise RuntimeError(
        f'GCS bucket must identify one bucket, not a path: {value!r}'
    )
  return bucket


def _safe_write_probe(destination: Path, mount_point: Path) -> str:
  if destination.exists() and not destination.is_dir():
    raise RuntimeError(
        f'Checkpoint destination exists but is not a directory: {destination}'
    )
  probe_directory = destination
  while not probe_directory.exists():
    if probe_directory == mount_point:
      break
    probe_directory = probe_directory.parent
  if (
      not probe_directory.is_dir()
      or not _contains_path(mount_point, probe_directory)
  ):
    raise RuntimeError(
        f'No writable destination ancestor under {mount_point}: {destination}'
    )
  path: str | None = None
  payload = os.urandom(32)
  try:
    with tempfile.NamedTemporaryFile(
        mode='w+b',
        prefix='.qwen3vl_preflight_',
        dir=probe_directory,
        delete=False,
    ) as file:
      path = file.name
      file.write(payload)
      file.flush()
      os.fsync(file.fileno())
    with open(path, 'rb') as file:
      if file.read() != payload:
        raise RuntimeError(f'Writability probe readback failed: {path}')
  except OSError as error:
    raise RuntimeError(
        f'Checkpoint destination writability probe failed under '
        f'{probe_directory}: {error}'
    ) from error
  finally:
    if path is not None:
      try:
        os.unlink(path)
      except FileNotFoundError:
        pass
  return str(probe_directory)


def _storage_identity(
    *,
    bucket_mount: Path,
    gcs_bucket: str,
    zone: str,
    bucket_location: str,
    checkpoint_source: Path | None,
    checkpoint_destination: Path,
    mountinfo_text: str | None = None,
    probe_writable: bool = True,
) -> dict[str, Any]:
  mount = bucket_mount.resolve()
  if not mount.is_dir():
    raise RuntimeError(f'Bucket mount is not a directory: {mount}')
  entry = _mount_for_path(mount, mountinfo_text=mountinfo_text)
  mount_point = Path(entry['mount_point']).resolve()
  if entry['fs_type'] not in ('fuse.gcsfuse', 'gcsfuse'):
    raise RuntimeError(
        f'Bucket path uses {entry["fs_type"]!r}, not gcsfuse: {mount}'
    )
  if 'rw' not in entry['mount_options']:
    raise RuntimeError(f'GCS mount is not writable: {entry}')
  declared_bucket = _bucket_name(gcs_bucket)
  mounted_bucket = _bucket_name(entry['source'])
  if mounted_bucket != declared_bucket:
    raise RuntimeError(
        f'GCS mount source {mounted_bucket!r} does not match declared bucket '
        f'{declared_bucket!r}.'
    )
  tpu_region = zone.rsplit('-', 1)[0].lower()
  storage_region = bucket_location.lower()
  if tpu_region != storage_region:
    raise RuntimeError(
        f'TPU region {tpu_region!r} does not match bucket location '
        f'{storage_region!r}.'
    )

  destination = checkpoint_destination.resolve()
  if not _contains_path(mount_point, destination):
    raise RuntimeError(
        f'Checkpoint destination {destination} is outside verified GCS mount '
        f'{mount_point}.'
    )
  source = checkpoint_source.resolve() if checkpoint_source else None
  if source is not None:
    if not source.is_dir():
      raise RuntimeError(f'Checkpoint source is not a directory: {source}')
    if not _contains_path(mount_point, source):
      raise RuntimeError(
          f'Checkpoint source {source} is outside verified same-region GCS '
          f'mount {mount_point}.'
      )
  probe_directory = (
      _safe_write_probe(destination, mount_point)
      if probe_writable else None
  )
  return {
      'bucket_mount': str(mount),
      'mount_point': str(mount_point),
      'mount_root': entry['root'],
      'filesystem': entry['fs_type'],
      'mount_source': mounted_bucket,
      'mount_options': entry['mount_options'],
      'gcs_bucket': declared_bucket,
      'zone': zone,
      'tpu_region': tpu_region,
      'bucket_location': storage_region,
      'checkpoint_source': str(source) if source else None,
      'checkpoint_destination': str(destination),
      'writability_probe_directory': probe_directory,
  }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
  repo = args.repo.resolve()
  dataset_cache = args.dataset_cache.resolve()
  errors = []
  if not dataset_cache.is_dir():
    errors.append(f'dataset cache is missing: {dataset_cache}')
  checks = {
      # Operational readiness must not alter the immutable training/source
      # fingerprint. A continuation may intentionally disable W&B.
      'wandb_auth': _wandb_auth_identity(args.require_wandb_auth),
  }
  comparable: dict[str, Any] = {
      'source': _source_identity(repo),
      'imports': _import_identity(repo, args.dataset_task),
      'model': _model_identity(args.model_dir.resolve()),
      'checkpoint': _checkpoint_identity(
          args.checkpoint_dir.resolve() if args.checkpoint_dir else None,
          args.checkpoint_step,
      ),
      'dataset': _dataset_identity(
          args.dataset_id, args.dataset_split, dataset_cache
      ),
      'storage': _storage_identity(
          bucket_mount=args.bucket_mount,
          gcs_bucket=args.gcs_bucket,
          zone=args.zone,
          bucket_location=args.bucket_location,
          checkpoint_source=args.checkpoint_dir,
          checkpoint_destination=args.checkpoint_destination,
      ),
      'topology': {
          'process_count': args.process_count,
          'chips_per_host': args.chips_per_host,
          'mesh_shape': args.mesh_shape,
      },
  }
  canonical = json.dumps(
      comparable, sort_keys=True, separators=(',', ':'), allow_nan=False
  )
  runtime_storage = {
      key: value
      for key, value in comparable['storage'].items()
      if key not in (
          'checkpoint_source',
          'checkpoint_destination',
          'writability_probe_directory',
      )
  }
  runtime_comparable = {
      key: value for key, value in comparable.items()
      if key != 'checkpoint'
  }
  runtime_comparable['storage'] = runtime_storage
  runtime_canonical = json.dumps(
      runtime_comparable,
      sort_keys=True,
      separators=(',', ':'),
      allow_nan=False,
  )
  return {
      'schema_version': 2,
      'host': socket.gethostname(),
      'fingerprint': hashlib.sha256(canonical.encode()).hexdigest(),
      'runtime_fingerprint': hashlib.sha256(
          runtime_canonical.encode()
      ).hexdigest(),
      'checks': checks,
      'comparable': comparable,
      'errors': errors,
  }


def compare_reports(path: Path, expected_workers: int) -> None:
  reports = []
  for line in path.read_text(encoding='utf-8').splitlines():
    marker = line.find(REPORT_PREFIX)
    if marker >= 0:
      try:
        reports.append(json.loads(line[marker + len(REPORT_PREFIX):]))
      except json.JSONDecodeError:
        raise RuntimeError(
            'Worker preflight report is truncated or invalid JSON.'
        ) from None
  if len(reports) != expected_workers:
    raise RuntimeError(
        f'Expected {expected_workers} worker reports, found {len(reports)}.'
    )
  hosts = [report['host'] for report in reports]
  if len(set(hosts)) != expected_workers:
    raise RuntimeError(f'Worker reports contain duplicate hosts: {hosts}')
  failures = {
      report['host']: report['errors']
      for report in reports if report.get('errors')
  }
  if failures:
    raise RuntimeError(f'Worker preflight failures: {failures}')
  fingerprints = {
      report['fingerprint'] for report in reports
  }
  if len(fingerprints) != 1:
    summary = {
        report['host']: report['fingerprint'] for report in reports
    }
    raise RuntimeError(
        f'Worker source/environment identities differ: {summary}'
    )
  print(
      f'[preflight] workers={expected_workers} fingerprint='
      f'{reports[0]["fingerprint"]} source='
      f'{reports[0]["comparable"]["source"]["git_head"]}'
  )
  runtime_fingerprints = {
      report['runtime_fingerprint'] for report in reports
  }
  if len(runtime_fingerprints) != 1:
    raise RuntimeError('Worker runtime fingerprints differ.')
  print(FINGERPRINT_PREFIX + reports[0]['runtime_fingerprint'])


def collective_probe(expected_processes: int, expected_local_devices: int) -> None:
  os.environ.setdefault('TUNIX_JAX_DISTRIBUTED_AUTO_INIT', '1')
  os.environ.setdefault(
      'TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS', '180'
  )
  from qwen3vl.train_example import _maybe_initialize_jax_distributed
  _maybe_initialize_jax_distributed()
  import jax
  import jax.numpy as jnp
  from jax.experimental import multihost_utils

  if jax.process_count() != expected_processes:
    raise RuntimeError(
        f'Collective probe expected {expected_processes} processes, '
        f'JAX initialized {jax.process_count()}.'
    )
  if jax.local_device_count() != expected_local_devices:
    raise RuntimeError(
        f'Collective probe expected {expected_local_devices} local devices, '
        f'JAX found {jax.local_device_count()}.'
    )
  gathered = multihost_utils.process_allgather(
      jnp.asarray(jax.process_index(), dtype=jnp.int32), tiled=False
  )
  observed = sorted(int(value) for value in jax.device_get(gathered).reshape(-1))
  expected = list(range(expected_processes))
  if observed != expected:
    raise RuntimeError(
        f'Collective probe observed process IDs {observed}, expected {expected}.'
    )
  print(COLLECTIVE_PREFIX + json.dumps({
      'host': socket.gethostname(),
      'process_index': jax.process_index(),
      'process_count': jax.process_count(),
      'local_device_count': jax.local_device_count(),
      'global_device_count': jax.device_count(),
  }, sort_keys=True))


def parser() -> argparse.ArgumentParser:
  result = argparse.ArgumentParser()
  modes = result.add_mutually_exclusive_group(required=True)
  modes.add_argument('--emit', action='store_true')
  modes.add_argument('--compare', type=Path)
  modes.add_argument('--collective', action='store_true')
  result.add_argument('--expected-workers', type=int)
  result.add_argument('--expected-local-devices', type=int)
  result.add_argument('--repo', type=Path)
  result.add_argument('--model-dir', type=Path)
  result.add_argument('--bucket-mount', type=Path)
  result.add_argument('--gcs-bucket')
  result.add_argument('--zone')
  result.add_argument('--bucket-location')
  result.add_argument('--dataset-id')
  result.add_argument('--dataset-split')
  result.add_argument(
      '--dataset-task', choices=('chartqa', 'chartqapro', 'vero_chart_ocr')
  )
  result.add_argument('--dataset-cache', type=Path)
  result.add_argument('--process-count', type=int)
  result.add_argument('--chips-per-host', type=int)
  result.add_argument('--mesh-shape')
  result.add_argument('--checkpoint-dir', type=Path)
  result.add_argument('--checkpoint-step', type=int)
  result.add_argument('--checkpoint-destination', type=Path)
  result.add_argument('--require-wandb-auth', action='store_true')
  return result


def main() -> None:
  args = parser().parse_args()
  if args.compare:
    if not args.expected_workers:
      raise SystemExit('--compare requires --expected-workers.')
    compare_reports(args.compare, args.expected_workers)
    return
  if args.collective:
    if not args.expected_workers or not args.expected_local_devices:
      raise SystemExit(
          '--collective requires --expected-workers and '
          '--expected-local-devices.'
      )
    collective_probe(args.expected_workers, args.expected_local_devices)
    return
  required = (
      'repo', 'model_dir', 'bucket_mount', 'gcs_bucket', 'zone',
      'bucket_location', 'checkpoint_destination',
      'dataset_id', 'dataset_split', 'dataset_task', 'dataset_cache',
      'process_count',
      'chips_per_host', 'mesh_shape',
  )
  missing = [name for name in required if getattr(args, name) is None]
  if missing:
    raise SystemExit(f'--emit is missing required arguments: {missing}')
  print(encode_transport_report(build_report(args)))


if __name__ == '__main__':
  main()
