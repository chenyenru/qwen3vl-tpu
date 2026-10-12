#!/usr/bin/env python3
"""Check the prerequisites for multi-host GRPO."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from typing import Any


REPORT_PREFIX = 'QWEN3VL_PREFLIGHT_JSON='
COLLECTIVE_PREFIX = 'QWEN3VL_PREFLIGHT_COLLECTIVE='
RUNTIME_SUBMODULES = ('vendor/tunix', 'vendor/tpu-vero-eval')


def _run(repo: Path, *command: str) -> str:
  result = subprocess.run(
      command, cwd=repo, check=False, capture_output=True, text=True
  )
  if result.returncode:
    raise RuntimeError(
        f'Command {command!r} failed ({result.returncode}): '
        f'{result.stderr.strip()}'
    )
  return result.stdout.strip()


def _source_identity(repo: Path) -> dict[str, Any]:
  if not (repo / '.git').exists():
    raise RuntimeError(f'Not a git checkout: {repo}')
  submodules = {}
  for relative in RUNTIME_SUBMODULES:
    path = repo / relative
    if not path.is_dir():
      raise RuntimeError(f'Required submodule is missing: {path}')
    status = _run(repo, 'git', 'submodule', 'status', '--', relative)
    if not status or status[0] in '-+U':
      raise RuntimeError(f'Submodule does not match the gitlink: {status}')
    submodules[relative] = status[1:].split()[0]
  return {
      'git_head': _run(repo, 'git', 'rev-parse', 'HEAD'),
      'submodules': submodules,
  }


def _import_identity(repo: Path, dataset_task: str) -> dict[str, Any]:
  task_modules = {
      'chartqa': 'qwen3vl.reward_fn.chartqa',
      'geo3k': 'qwen3vl.reward_fn.geo3k',
      'chartqapro': 'lmms_eval.tasks.chartqa_pro.utils',
      'vero_chart_ocr': 'qwen3vl.reward_fn.vero',
  }
  module_names = (
      'datasets',
      'flax',
      'jax',
      'libtpu',
      'numpy',
      'optax',
      'orbax.checkpoint',
      'safetensors',
      'tensorstore',
      'transformers',
      'tunix',
      'wandb',
      'qwen3vl',
      'qwen3vl.grpo.__main__',
      task_modules[dataset_task],
  )
  result = {
      'python': '.'.join(map(str, sys.version_info[:3])),
      'modules': {},
  }
  for name in module_names:
    module = importlib.import_module(name)
    result['modules'][name] = {
        'path': os.path.realpath(module.__file__ or ''),
        'version': getattr(module, '__version__', None),
    }

  expected_roots = {
      'qwen3vl': repo / 'qwen3vl',
      'qwen3vl.grpo.__main__': repo / 'qwen3vl',
      'tunix': repo / 'vendor' / 'tunix' / 'tunix',
  }
  task_module = task_modules[dataset_task]
  expected_roots[task_module] = (
      repo / 'vendor' / 'tpu-vero-eval' / 'lmms_eval'
      if dataset_task == 'chartqapro'
      else repo / 'qwen3vl'
  )
  for name, root in expected_roots.items():
    imported = Path(result['modules'][name]['path']).resolve()
    if not imported.is_relative_to(root.resolve()):
      raise RuntimeError(f'{name} imports from {imported}, expected {root}.')
  return result


def _path_identity(args: argparse.Namespace) -> dict[str, Any]:
  model_dir = args.model_dir.resolve()
  if not (model_dir / 'config.json').is_file():
    raise RuntimeError(f'Model config is missing: {model_dir / "config.json"}')
  if not (
      (model_dir / 'model.safetensors').is_file()
      or (model_dir / 'model.safetensors.index.json').is_file()
  ):
    raise RuntimeError(f'Model weights are missing: {model_dir}')

  dataset_cache = args.dataset_cache.resolve()
  if not dataset_cache.is_dir():
    raise RuntimeError(f'Dataset cache is missing: {dataset_cache}')
  dataset_path = Path(args.dataset_id)
  if dataset_path.is_absolute() and not dataset_path.is_dir():
    raise RuntimeError(f'Local dataset is missing: {dataset_path}')

  checkpoint = None
  if args.checkpoint_dir is not None:
    if args.checkpoint_step is None:
      raise RuntimeError('--checkpoint-dir requires --checkpoint-step.')
    checkpoint = args.checkpoint_dir.resolve() / str(args.checkpoint_step)
    if not checkpoint.is_dir():
      raise RuntimeError(f'Checkpoint is missing: {checkpoint}')
  return {
      'model_dir': str(model_dir),
      'dataset': args.dataset_id,
      'dataset_cache': str(dataset_cache),
      'checkpoint': str(checkpoint) if checkpoint else None,
      'checkpoint_destination': str(args.checkpoint_destination.resolve()),
  }


def _decode_mount_field(value: str) -> str:
  for escaped, plain in (
      ('\\040', ' '), ('\\011', '\t'), ('\\012', '\n'), ('\\134', '\\')
  ):
    value = value.replace(escaped, plain)
  return value


def _mount_entries(mountinfo_text: str | None = None) -> list[dict[str, Any]]:
  if mountinfo_text is None:
    mountinfo_text = Path('/proc/self/mountinfo').read_text(encoding='utf-8')
  entries = []
  for line in mountinfo_text.splitlines():
    left, separator, right = line.partition(' - ')
    if not separator:
      continue
    fields = left.split()
    filesystem = right.split()
    if len(fields) < 6 or len(filesystem) < 2:
      continue
    entries.append({
        'root': _decode_mount_field(fields[3]),
        'mount_point': Path(_decode_mount_field(fields[4])).resolve(),
        'options': fields[5].split(','),
        'filesystem': filesystem[0],
        'source': _decode_mount_field(filesystem[1]),
    })
  return entries


def _contains(root: Path, path: Path) -> bool:
  return path.resolve() == root.resolve() or path.resolve().is_relative_to(
      root.resolve()
  )


def _mount_for(path: Path, mountinfo_text: str | None) -> dict[str, Any]:
  matches = [
      entry for entry in _mount_entries(mountinfo_text)
      if _contains(entry['mount_point'], path)
  ]
  if not matches:
    raise RuntimeError(f'No mount contains {path}.')
  return max(matches, key=lambda entry: len(entry['mount_point'].parts))


def _bucket_name(value: str) -> str:
  value = value.removeprefix('gs://').strip('/')
  return value.split('/', 1)[0].removesuffix(':')


def _write_probe(destination: Path, mount_point: Path) -> None:
  parent = destination.resolve()
  while not parent.exists() and parent != parent.parent:
    parent = parent.parent
  if not parent.is_dir() or not _contains(mount_point, parent):
    raise RuntimeError(f'No writable mounted parent for {destination}.')
  probe = Path(tempfile.mkdtemp(prefix='.qwen3vl_preflight_', dir=parent))
  try:
    marker = probe / 'write-test'
    marker.write_text('ok\n', encoding='utf-8')
    marker.unlink()
  finally:
    probe.rmdir()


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
  entry = _mount_for(mount, mountinfo_text)
  mount_point = entry['mount_point']
  if 'gcsfuse' not in entry['filesystem']:
    raise RuntimeError(f'{mount} is not on a gcsfuse mount.')
  if 'ro' in entry['options']:
    raise RuntimeError(f'GCS mount is read-only: {mount_point}')

  declared_bucket = _bucket_name(gcs_bucket)
  mounted_bucket = _bucket_name(entry['source'])
  if declared_bucket != mounted_bucket:
    raise RuntimeError(
        f'Mounted bucket {mounted_bucket!r} does not match '
        f'{declared_bucket!r}.'
    )
  tpu_region = zone.rsplit('-', 1)[0].lower()
  storage_region = bucket_location.lower()
  if tpu_region != storage_region:
    raise RuntimeError(
        f'TPU region {tpu_region!r} and bucket region '
        f'{storage_region!r} differ.'
    )

  destination = checkpoint_destination.resolve()
  if not _contains(mount_point, destination):
    raise RuntimeError(f'Checkpoint destination is outside {mount_point}.')
  source = checkpoint_source.resolve() if checkpoint_source else None
  if source is not None and not _contains(mount_point, source):
    raise RuntimeError(f'Checkpoint source is outside {mount_point}.')
  if probe_writable:
    _write_probe(destination, mount_point)
  return {
      'bucket': declared_bucket,
      'region': storage_region,
      'mount_point': str(mount_point),
      'filesystem': entry['filesystem'],
  }


def _topology(args: argparse.Namespace) -> dict[str, Any]:
  if args.process_count < 1 or args.chips_per_host < 1:
    raise RuntimeError('Process and local-device counts must be positive.')
  try:
    mesh = tuple(int(value) for value in args.mesh_shape.split(','))
  except ValueError as error:
    raise RuntimeError(f'Invalid mesh shape: {args.mesh_shape!r}') from error
  expected = (args.process_count, args.chips_per_host)
  if mesh != expected:
    raise RuntimeError(f'Mesh must be {expected}, got {mesh}.')
  return {
      'process_count': args.process_count,
      'chips_per_host': args.chips_per_host,
      'mesh_shape': list(mesh),
  }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
  repo = args.repo.resolve()
  return {
      'schema_version': 1,
      'host': socket.gethostname(),
      'comparable': {
          'source': _source_identity(repo),
          'imports': _import_identity(repo, args.dataset_task),
          'paths': _path_identity(args),
          'storage': _storage_identity(
              bucket_mount=args.bucket_mount,
              gcs_bucket=args.gcs_bucket,
              zone=args.zone,
              bucket_location=args.bucket_location,
              checkpoint_source=args.checkpoint_dir,
              checkpoint_destination=args.checkpoint_destination,
          ),
          'topology': _topology(args),
      },
  }


def encode_transport_report(report: dict[str, Any]) -> str:
  return REPORT_PREFIX + json.dumps(report, sort_keys=True, separators=(',', ':'))


def compare_reports(path: Path, expected_workers: int) -> None:
  reports = []
  for line in path.read_text(encoding='utf-8').splitlines():
    marker = line.find(REPORT_PREFIX)
    if marker >= 0:
      try:
        reports.append(json.loads(line[marker + len(REPORT_PREFIX):]))
      except json.JSONDecodeError as error:
        raise RuntimeError('Worker preflight report is invalid JSON.') from error
  if len(reports) != expected_workers:
    raise RuntimeError(
        f'Expected {expected_workers} worker reports, found {len(reports)}.'
    )
  hosts = [report['host'] for report in reports]
  if len(set(hosts)) != expected_workers:
    raise RuntimeError(f'Worker reports contain duplicate hosts: {hosts}')
  baseline = reports[0]['comparable']
  mismatched = [
      report['host'] for report in reports[1:]
      if report['comparable'] != baseline
  ]
  if mismatched:
    raise RuntimeError(f'Worker prerequisites differ: {mismatched}')
  print(f'[preflight] workers={expected_workers} source={baseline["source"]["git_head"]}')


def collective_probe(expected_processes: int, expected_local_devices: int) -> None:
  os.environ.setdefault('TUNIX_JAX_DISTRIBUTED_AUTO_INIT', '1')
  os.environ.setdefault('TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS', '180')
  from qwen3vl.runtime import initialize_jax_distributed
  initialize_jax_distributed()
  import jax
  import jax.numpy as jnp
  from jax.experimental import multihost_utils

  if jax.process_count() != expected_processes:
    raise RuntimeError(
        f'Expected {expected_processes} processes, got {jax.process_count()}.'
    )
  if jax.local_device_count() != expected_local_devices:
    raise RuntimeError(
        f'Expected {expected_local_devices} local devices, '
        f'got {jax.local_device_count()}.'
    )
  gathered = multihost_utils.process_allgather(
      jnp.asarray(jax.process_index(), dtype=jnp.int32), tiled=False
  )
  observed = sorted(int(value) for value in jax.device_get(gathered).reshape(-1))
  if observed != list(range(expected_processes)):
    raise RuntimeError(f'Collective observed process IDs {observed}.')
  print(COLLECTIVE_PREFIX + json.dumps({
      'host': socket.gethostname(),
      'process_index': jax.process_index(),
      'process_count': jax.process_count(),
      'local_device_count': jax.local_device_count(),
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
      '--dataset-task', choices=('chartqa', 'chartqapro', 'vero_chart_ocr', 'geo3k')
  )
  result.add_argument('--dataset-cache', type=Path)
  result.add_argument('--process-count', type=int)
  result.add_argument('--chips-per-host', type=int)
  result.add_argument('--mesh-shape')
  result.add_argument('--checkpoint-dir', type=Path)
  result.add_argument('--checkpoint-step', type=int)
  result.add_argument('--checkpoint-destination', type=Path)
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
      'bucket_location', 'checkpoint_destination', 'dataset_id',
      'dataset_split', 'dataset_task', 'dataset_cache', 'process_count',
      'chips_per_host', 'mesh_shape',
  )
  missing = [name for name in required if getattr(args, name) is None]
  if missing:
    raise SystemExit(f'--emit is missing required arguments: {missing}')
  print(encode_transport_report(build_report(args)))


if __name__ == '__main__':
  main()
