#!/usr/bin/env python3
"""Validate immutable pass@k manifests and content-bound success markers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from qwen3vl import chartqa_passk  # pylint: disable=wrong-import-position
from qwen3vl import chartqapro_passk  # pylint: disable=wrong-import-position
from qwen3vl import docvqa_passk  # pylint: disable=wrong-import-position
from qwen3vl import mathvision_passk  # pylint: disable=wrong-import-position
from qwen3vl import visualprobe_passk  # pylint: disable=wrong-import-position


_NOT_FOUND = ('matched no objects', 'no urls matched', 'status=404')
_MANIFEST_SCHEMA_VERSION = 1
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


class IncompleteOutput(RuntimeError):
  pass


def _gcloud(args: list[str]) -> subprocess.CompletedProcess:
  return subprocess.run(
      ['gcloud', 'storage', *args],
      check=False,
      text=True,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
  )


def _exists(uri: str) -> bool:
  result = _gcloud(['ls', uri])
  if result.returncode == 0:
    return True
  diagnostic = f'{result.stdout}\n{result.stderr}'.lower()
  if any(pattern in diagnostic for pattern in _NOT_FOUND):
    return False
  raise RuntimeError(
      f'cannot check {uri}: {result.stderr.strip() or result.stdout.strip()}'
  )


def _list(uri: str) -> list[str]:
  result = _gcloud(['ls', uri])
  if result.returncode == 0:
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]
  diagnostic = f'{result.stdout}\n{result.stderr}'.lower()
  if any(pattern in diagnostic for pattern in _NOT_FOUND):
    return []
  raise RuntimeError(
      f'cannot list {uri}: {result.stderr.strip() or result.stdout.strip()}'
  )


def _read(uri: str) -> bytes:
  result = subprocess.run(
      ['gcloud', 'storage', 'cat', uri],
      check=False,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
  )
  if result.returncode:
    raise RuntimeError(
        f'cannot read {uri}: {result.stderr.decode(errors="replace").strip()}'
    )
  return result.stdout


def _json(uri: str) -> tuple[dict[str, Any], bytes]:
  content = _read(uri)
  try:
    value = json.loads(content)
  except (TypeError, ValueError) as error:
    raise RuntimeError(f'{uri} is not valid JSON.') from error
  if not isinstance(value, dict):
    raise RuntimeError(f'{uri} must contain a JSON object.')
  return value, content


def _checked_manifest(
    value: dict[str, Any], *, location: str
) -> dict[str, Any]:
  fingerprint = value.get('evaluation_fingerprint')
  unsigned = dict(value)
  unsigned.pop('evaluation_fingerprint', None)
  actual = hashlib.sha256(
      json.dumps(
          unsigned, sort_keys=True, separators=(',', ':'), allow_nan=False
      ).encode()
  ).hexdigest()
  if fingerprint != actual:
    raise RuntimeError(f'{location} has an invalid evaluation fingerprint.')
  return value


def _manifest(uri: str) -> dict[str, Any]:
  value, _ = _json(uri)
  return _checked_manifest(value, location=uri)


def _local_manifest(path: str) -> dict[str, Any]:
  location = Path(path)
  try:
    value = json.loads(location.read_bytes())
  except (OSError, TypeError, ValueError) as error:
    raise RuntimeError(f'{location} is not a readable JSON manifest.') from error
  if not isinstance(value, dict):
    raise RuntimeError(f'{location} must contain a JSON object.')
  return _checked_manifest(value, location=str(location))


def _mapping(value: Any, *, location: str) -> Mapping[str, Any]:
  if not isinstance(value, Mapping):
    raise RuntimeError(f'{location} must be an object.')
  return value


def _integer(value: Any, *, location: str, minimum: int = 0) -> int:
  if type(value) is not int or value < minimum:
    raise RuntimeError(
        f'{location} must be an integer greater than or equal to {minimum}.'
    )
  return value


def _string(value: Any, *, location: str) -> str:
  if not isinstance(value, str) or not value:
    raise RuntimeError(f'{location} must be a non-empty string.')
  return value


def _sha256(value: Any, *, location: str) -> str:
  if not isinstance(value, str) or not _SHA256.fullmatch(value):
    raise RuntimeError(f'{location} must be a lowercase SHA-256 digest.')
  return value


def _arg(args, name: str) -> Any:
  return getattr(args, name, None)


def _expect(actual: Any, expected: Any, *, location: str) -> None:
  if expected is not None and actual != expected:
    raise RuntimeError(
        f'{location}={actual!r} does not match requested {expected!r}.'
    )


def _validate_run_manifest(
    run: Mapping[str, Any], *, args, root: str
) -> None:
  if (
      run.get('manifest_schema_version') != _MANIFEST_SCHEMA_VERSION
      or run.get('manifest_kind') != 'run'
  ):
    raise RuntimeError('run manifest has an unsupported schema or kind.')
  task = run.get('task')
  if task != args.task:
    raise RuntimeError('run manifest task does not match the request.')
  helpers = _task_helpers(task)
  if task in ('chartqa', 'chartqa_reasoning'):
    expected_scorers = {
          'relaxed': chartqa_passk.RELAXED_SCORER,
          'training_strict': chartqa_passk.TRAIN_STRICT_SCORER,
    }
  elif task == 'chartqa_pro_reasoning':
    expected_scorers = {'relaxed': 'vero_chartqapro_relaxed_v1'}
  elif task == 'mathvision_test_reasoning':
    expected_scorers = {'standard': mathvision_passk.SCORER}
  elif task == 'visual_probe_hard_reasoning':
    expected_scorers = {'judge': 'deferred_vero_visualprobe_judge_v1'}
  else:
    expected_scorers = {'anls': 'docvqa_thresholded_anls_v1'}
  if (
      run.get('metric_semantics') != helpers.METRIC_SEMANTICS
      or run.get('scorers') != expected_scorers
  ):
    raise RuntimeError('run manifest scorer semantics are unsupported.')

  dataset = _mapping(
      run.get('dataset_identity'), location='dataset_identity'
  )
  for key in ('dataset', 'dataset_split', 'dataset_fingerprint', 'features'):
    _string(dataset.get(key), location=f'dataset_identity.{key}')
  dataset_config = dataset.get('dataset_config')
  dataset_files = dataset.get('dataset_files')
  if dataset_config is not None and not isinstance(dataset_config, str):
    raise RuntimeError('dataset_identity.dataset_config is invalid.')
  if dataset_files is not None and not isinstance(dataset_files, str):
    raise RuntimeError('dataset_identity.dataset_files is invalid.')
  files_fingerprint = dataset.get('dataset_files_fingerprint')
  if dataset_files is None:
    if files_fingerprint is not None:
      raise RuntimeError('dataset files fingerprint exists without files.')
  else:
    _sha256(
        files_fingerprint,
        location='dataset_identity.dataset_files_fingerprint',
    )
  _integer(
      dataset.get('num_documents'),
      location='dataset_identity.num_documents',
      minimum=1,
  )
  _expect(
      dataset.get('dataset'), _arg(args, 'dataset'), location='dataset'
  )
  expected_config = _arg(args, 'dataset_config')
  if expected_config == '':
    expected_config = None
  _expect(
      dataset_config, expected_config, location='dataset_config'
  )
  _expect(
      dataset.get('dataset_split'),
      _arg(args, 'dataset_split'),
      location='dataset_split',
  )
  expected_files = _arg(args, 'dataset_files')
  if expected_files == '':
    expected_files = None
  _expect(dataset_files, expected_files, location='dataset_files')

  model = _mapping(run.get('model_identity'), location='model_identity')
  model_dir = Path(
      _string(model.get('model_dir'), location='model_identity.model_dir')
  )
  if not model_dir.is_absolute():
    raise RuntimeError('model_identity.model_dir must be absolute.')
  _string(model.get('model_size'), location='model_identity.model_size')
  _sha256(
      model.get('model_fingerprint'),
      location='model_identity.model_fingerprint',
  )
  expected_model_dir = _arg(args, 'model_dir')
  if expected_model_dir is not None:
    _expect(
        model_dir,
        Path(expected_model_dir).resolve(),
        location='model_identity.model_dir',
    )
  _expect(
      model.get('model_fingerprint'),
      _arg(args, 'model_fingerprint'),
      location='model_identity.model_fingerprint',
  )

  checkpoint = _mapping(
      run.get('checkpoint_identity'), location='checkpoint_identity'
  )
  checkpoint_dir = Path(
      _string(
          checkpoint.get('checkpoint_dir'),
          location='checkpoint_identity.checkpoint_dir',
      )
  )
  if not checkpoint_dir.is_absolute():
    raise RuntimeError('checkpoint_identity.checkpoint_dir must be absolute.')
  steps = checkpoint.get('checkpoint_steps')
  if (
      not isinstance(steps, list)
      or not steps
      or any(type(item) is not int for item in steps)
      or len(steps) != len(set(steps))
      or args.step not in steps
  ):
    raise RuntimeError('checkpoint_identity.checkpoint_steps is invalid.')
  kind = checkpoint.get('kind')
  if kind == 'base':
    if steps != [0]:
      raise RuntimeError('base evaluation must contain only checkpoint step 0.')
  elif kind == 'full-state':
    if any(item < 1 for item in steps):
      raise RuntimeError('full-state checkpoint steps must be positive.')
  else:
    raise RuntimeError('checkpoint_identity.kind is unsupported.')
  expected_checkpoint_dir = _arg(args, 'checkpoint_dir')
  if expected_checkpoint_dir is not None:
    _expect(
        checkpoint_dir,
        Path(expected_checkpoint_dir).resolve(),
        location='checkpoint_identity.checkpoint_dir',
    )

  sampling = _mapping(run.get('sampling'), location='sampling')
  if sampling.get('backend') != 'vanilla':
    raise RuntimeError('only the vanilla sampling backend is supported.')
  integer_sampling = {
      'candidate_seed_step': 0,
      'num_candidates': 1,
      'candidate_batch_size': 1,
      'scalar_rollout_lanes': 1,
      'max_new_tokens': 1,
      'prompt_length': 1,
      'cache_size': 1,
      'image_size': 0,
      'image_long_edge': 0,
  }
  for key, minimum in integer_sampling.items():
    _integer(
        sampling.get(key), location=f'sampling.{key}', minimum=minimum
    )
  for key in ('temperature', 'top_p'):
    value = sampling.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
      raise RuntimeError(f'sampling.{key} must be finite.')
  if sampling['temperature'] <= 0 or not 0 < sampling['top_p'] <= 1:
    raise RuntimeError('sampling temperature/top_p is invalid.')
  attention_backend = sampling.get('decoder_attention_backend', 'xla')
  if attention_backend not in ('xla', 'splash'):
    raise RuntimeError('sampling decoder attention backend is invalid.')
  if sampling['candidate_batch_size'] > sampling['num_candidates']:
    raise RuntimeError('candidate_batch_size exceeds num_candidates.')
  expected_sampling = {
      'candidate_seed_step': _arg(args, 'candidate_seed_step'),
      'num_candidates': _arg(args, 'num_candidates'),
      'candidate_batch_size': _arg(args, 'candidate_batch_size'),
      'scalar_rollout_lanes': _arg(args, 'scalar_rollout_lanes'),
      'max_new_tokens': _arg(args, 'max_new_tokens'),
      'prompt_length': _arg(args, 'prompt_length'),
      'cache_size': _arg(args, 'cache_size'),
      'image_size': _arg(args, 'image_size'),
      'image_long_edge': _arg(args, 'image_long_edge'),
      'decoder_attention_backend': _arg(
          args, 'decoder_attention_backend'
      ),
  }
  for key, expected in expected_sampling.items():
    _expect(sampling.get(key), expected, location=f'sampling.{key}')

  sharding = _mapping(run.get('sharding'), location='sharding')
  total_shards = _integer(
      sharding.get('total_shards'),
      location='sharding.total_shards',
      minimum=1,
  )
  shard_stop = _integer(
      sharding.get('shard_stop'), location='sharding.shard_stop', minimum=1
  )
  worker_count = _integer(
      sharding.get('worker_count'),
      location='sharding.worker_count',
      minimum=1,
  )
  if shard_stop > total_shards:
    raise RuntimeError('sharding.shard_stop exceeds total_shards.')
  _expect(
      total_shards, _arg(args, 'total_shards'), location='total_shards'
  )
  _expect(shard_stop, _arg(args, 'shard_stop'), location='shard_stop')
  _expect(
      worker_count, _arg(args, 'worker_count'), location='worker_count'
  )

  source = _mapping(run.get('source'), location='source')
  _string(source.get('git_revision'), location='source.git_revision')
  _sha256(
      source.get('runtime_fingerprint'),
      location='source.runtime_fingerprint',
  )
  _expect(
      source.get('git_revision'),
      args.source_revision,
      location='source.git_revision',
  )
  _expect(
      source.get('runtime_fingerprint'),
      _arg(args, 'runtime_fingerprint'),
      location='source.runtime_fingerprint',
  )
  storage = _mapping(run.get('storage'), location='storage')
  _expect(
      storage.get('tpu_region'),
      _arg(args, 'tpu_region'),
      location='storage.tpu_region',
  )
  _validate_regions(run, root)
  requested_pixels = _arg(args, 'processor_max_pixels')
  if requested_pixels is not None:
    _expect(
        run['sampling'].get('processor_max_pixels', 0), requested_pixels,
        location='sampling.processor_max_pixels',
    )
  if task == 'mathvision_test_reasoning':
    tokenizer_dir = (
        Path(storage['input_mount']).resolve() / 'models/Qwen3-8B-eval-tokenizer'
    )
    tokenizer_dir.resolve().relative_to(Path(storage['input_mount']).resolve())
    assets = mathvision_passk.scoring_assets(tokenizer_dir)
    if run.get('scoring_assets') != assets:
      raise RuntimeError('MathVision scorer tokenizer fingerprint mismatch.')
    mathvision_passk.configure_scorer(tokenizer_dir)


def _validate_step_manifest(
    step: Mapping[str, Any], *, run: Mapping[str, Any], requested_step: int
) -> None:
  if (
      step.get('manifest_schema_version') != _MANIFEST_SCHEMA_VERSION
      or step.get('manifest_kind') != 'checkpoint'
      or step.get('run_fingerprint') != run.get('evaluation_fingerprint')
      or step.get('checkpoint_step') != requested_step
  ):
    raise RuntimeError('run and checkpoint manifests are incompatible.')
  checkpoint = run['checkpoint_identity']
  fingerprint = step.get('checkpoint_fingerprint')
  counters = step.get('checkpoint_counters')
  if checkpoint['kind'] == 'base':
    if (
        requested_step != 0
        or counters is not None
        or fingerprint != run['model_identity']['model_fingerprint']
    ):
      raise RuntimeError('base-model checkpoint manifest is invalid.')
    return
  _sha256(fingerprint, location='checkpoint_fingerprint')
  counters = _mapping(counters, location='checkpoint_counters')
  total_updates = _integer(
      counters.get('total_updates'),
      location='checkpoint_counters.total_updates',
      minimum=1,
  )
  rollout_step = _integer(
      counters.get('rollout_step'),
      location='checkpoint_counters.rollout_step',
      minimum=1,
  )
  optimizer_step = _integer(
      counters.get('optimizer_step'),
      location='checkpoint_counters.optimizer_step',
      minimum=1,
  )
  optimizer_counts = _mapping(
      counters.get('optimizer_counts'),
      location='checkpoint_counters.optimizer_counts',
  )
  if (
      total_updates != requested_step
      or optimizer_step != requested_step
      or rollout_step > total_updates
      or not optimizer_counts
      or any(
          not isinstance(name, str)
          or not name.startswith('optimizer.')
          or type(value) is not int
          or value != requested_step
          for name, value in optimizer_counts.items()
      )
  ):
    raise RuntimeError('checkpoint counters do not match the requested step.')


def _bucket(uri: str) -> str:
  match = re.match(r'^(gs://[^/]+)', uri)
  if not match:
    raise RuntimeError(f'expected a gs:// URI, got {uri!r}.')
  return match.group(1)


def _validate_regions(run: Mapping[str, Any], root: str) -> None:
  storage = run.get('storage')
  if not isinstance(storage, Mapping) or storage.get('gcs_output') != root:
    raise RuntimeError('run manifest storage identity is invalid.')
  expected = str(storage.get('tpu_region', '')).lower()
  uris = (
      root,
      str(storage.get('input_bucket_uri', '')),
      str(storage.get('jax_cache_uri', '')),
  )
  for bucket in sorted({_bucket(uri) for uri in uris}):
    result = _gcloud(
        ['buckets', 'describe', bucket, '--format=value(location)']
    )
    if result.returncode:
      raise RuntimeError(
          f'cannot determine location of {bucket}: {result.stderr.strip()}'
      )
    if result.stdout.strip().lower() != expected:
      raise RuntimeError(f'{bucket} is not in TPU region {expected}.')
  mount = str(storage.get('input_mount', ''))
  mounted = subprocess.run(
      ['findmnt', '-T', mount, '-n', '-o', 'FSTYPE,SOURCE,TARGET'],
      check=False,
      text=True,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
  )
  fields = mounted.stdout.strip().split()
  expected_source = _bucket(uris[1]).removeprefix('gs://')
  if (
      mounted.returncode
      or len(fields) != 3
      or fields[0] != 'fuse.gcsfuse'
      or fields[1] != expected_source
      or Path(fields[2]).resolve() != Path(mount).resolve()
  ):
    raise RuntimeError('declared evaluation input mount is not active.')


def _marker(uri: str, fingerprint: str) -> dict[str, Any]:
  if not _exists(uri):
    raise IncompleteOutput(f'missing success marker: {uri}')
  value, _ = _json(uri)
  if (
      value.get('status') != 'complete'
      or value.get('evaluation_fingerprint') != fingerprint
      or not isinstance(value.get('artifacts_sha256'), dict)
  ):
    raise RuntimeError(f'{uri} is incompatible or malformed.')
  return value


def _artifact(
    prefix: str, name: str, marker: Mapping[str, Any]
) -> tuple[Any, bytes]:
  expected = marker['artifacts_sha256'].get(name)
  if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
    raise RuntimeError(f'{prefix}/_SUCCESS does not bind {name}.')
  value, content = _json(f'{prefix}/{name}')
  actual = hashlib.sha256(content).hexdigest()
  if actual != expected:
    raise RuntimeError(
        f'{prefix}/{name} has sha256={actual}, expected={expected}.'
    )
  return value, content


def _require_finite(value: Any, *, location: str) -> None:
  if isinstance(value, float) and not math.isfinite(value):
    raise RuntimeError(f'{location} contains a non-finite value.')
  if isinstance(value, Mapping):
    for key, item in value.items():
      _require_finite(item, location=f'{location}.{key}')
  elif isinstance(value, list):
    for index, item in enumerate(value):
      _require_finite(item, location=f'{location}[{index}]')


def _task_helpers(task: str):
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
  raise RuntimeError(f'unsupported task {task!r}.')


def _validate_document(
    document: Mapping[str, Any],
    *,
    run: Mapping[str, Any],
    step: int,
    fingerprint: str,
    doc_id: int,
) -> None:
  sampling = run['sampling']
  task = run['task']
  num_candidates = int(sampling['num_candidates'])
  max_new_tokens = int(sampling['max_new_tokens'])
  candidate_seed_step = int(sampling['candidate_seed_step'])
  expected = {
      'task': task,
      'checkpoint_step': step,
      'candidate_seed_step': candidate_seed_step,
      'evaluation_fingerprint': fingerprint,
      'doc_id': doc_id,
  }
  for key, value in expected.items():
    if document.get(key) != value:
      raise RuntimeError(f'document {doc_id} has invalid {key}.')
  labels = document.get('labels') or document.get('answers') or ()
  if not isinstance(labels, list) or not labels:
    raise RuntimeError(f'document {doc_id} has invalid references.')
  candidates = document.get('candidates')
  if not isinstance(candidates, list) or len(candidates) != num_candidates:
    raise RuntimeError(f'document {doc_id} has an invalid candidate count.')
  for index, candidate in enumerate(candidates):
    if not isinstance(candidate, Mapping):
      raise RuntimeError(f'document {doc_id} candidate {index} is invalid.')
    tokens = candidate.get('completion_token_ids')
    terminated = candidate.get('terminated')
    truncated = candidate.get('truncated')
    if (
        candidate.get('candidate_index') != index
        or candidate.get('trajectory_id') != f'{doc_id}_{index}'
        or candidate.get('seed')
        != chartqa_passk.candidate_seed(
            candidate_seed_step, doc_id, index
        )
        or candidate.get('sampling_seed_applied') is not True
        or not isinstance(candidate.get('text'), str)
        or not isinstance(tokens, list)
        or any(type(token) is not int or token < 0 for token in tokens)
        or type(candidate.get('token_count')) is not int
        or candidate['token_count'] != len(tokens)
        or len(tokens) > max_new_tokens
        or not isinstance(terminated, bool)
        or not isinstance(truncated, bool)
        or truncated
        != (not terminated and len(tokens) >= max_new_tokens)
    ):
      raise RuntimeError(
          f'document {doc_id} candidate {index} is internally inconsistent.'
      )
  if task in ('chartqa', 'chartqa_reasoning'):
    relaxed, strict = chartqa_passk.score_completions(
        [candidate['text'] for candidate in candidates], labels
    )
    for candidate, relaxed_value, strict_value in zip(
        candidates, relaxed, strict
    ):
      if (
          candidate.get('standard_correct') is not relaxed_value
          or candidate.get('train_strict_correct') is not strict_value
      ):
        raise RuntimeError(f'document {doc_id} has stale ChartQA scores.')
    metrics = chartqa_passk.document_metrics(relaxed, strict)
  elif task == 'chartqa_pro_reasoning':
    scoring_document = document.get('scoring_document')
    if not isinstance(scoring_document, Mapping):
      raise RuntimeError(
          f'document {doc_id} is missing ChartQAPro scorer inputs.'
      )
    scores = []
    for candidate in candidates:
      parsed_answer, score = chartqapro_passk.score_completion(
          candidate['text'], dict(scoring_document)
      )
      if (
          candidate.get('parsed_answer') != parsed_answer
          or candidate.get('relaxed_score') != score
      ):
        raise RuntimeError(f'document {doc_id} has stale ChartQAPro scores.')
      scores.append(score)
    metrics = chartqapro_passk.document_metrics(scores)
  elif task == 'mathvision_test_reasoning':
    scoring_document = document.get('scoring_document')
    if not isinstance(scoring_document, Mapping):
      raise RuntimeError(f'document {doc_id} is missing MathVision scorer inputs.')
    scores = []
    for candidate in candidates:
      score = mathvision_passk.score_completion(
          candidate['text'], dict(scoring_document)
      )
      if candidate.get('standard_correct') is not score:
        raise RuntimeError(f'document {doc_id} has stale MathVision scores.')
      scores.append(score)
    metrics = mathvision_passk.document_metrics(scores)
  elif task == 'visual_probe_hard_reasoning':
    for candidate in candidates:
      if candidate.get('parsed_answer') != visualprobe_passk.extract_answer(
          candidate['text']
      ):
        raise RuntimeError(
            f'document {doc_id} has stale VisualProbe extraction.'
        )
    metrics = visualprobe_passk.document_metrics()
  else:
    scores = [
        docvqa_passk.anls_score(candidate['text'], labels)
        for candidate in candidates
    ]
    for candidate, score in zip(candidates, scores):
      if (
          candidate.get('anls_score') != score
          or candidate.get('correct') is not (score > 0.0)
      ):
        raise RuntimeError(f'document {doc_id} has stale DocVQA scores.')
    metrics = docvqa_passk.document_metrics(scores)
  if document.get('metrics') != metrics:
    raise RuntimeError(f'document {doc_id} metrics do not match candidates.')
  _require_finite(document, location=f'document {doc_id}')


def _validate_shard(
    root: str,
    step: int,
    shard_id: int,
    fingerprint: str,
    run: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
  prefix = f'{root}/step_{step:04d}/shard_{shard_id:05d}'
  marker = _marker(f'{prefix}/_SUCCESS', fingerprint)
  summary, summary_content = _artifact(prefix, 'summary.json', marker)
  results_expected = marker['artifacts_sha256'].get('results.jsonl')
  if not isinstance(results_expected, str):
    raise RuntimeError(f'{prefix}/_SUCCESS does not bind results.jsonl.')
  results_content = _read(f'{prefix}/results.jsonl')
  results_actual = hashlib.sha256(results_content).hexdigest()
  if results_actual != results_expected:
    raise RuntimeError(f'{prefix}/results.jsonl failed its content hash.')
  try:
    documents = [
        json.loads(line) for line in results_content.splitlines() if line.strip()
    ]
  except (TypeError, ValueError) as error:
    raise RuntimeError(f'{prefix}/results.jsonl is malformed.') from error
  num_documents = int(run['dataset_identity']['num_documents'])
  total_shards = int(run['sharding']['total_shards'])
  expected_doc_ids = list(range(shard_id, num_documents, total_shards))
  if len(documents) != len(expected_doc_ids):
    raise RuntimeError(f'{prefix}/results.jsonl has the wrong row count.')
  for doc_id, document in zip(expected_doc_ids, documents):
    if not isinstance(document, Mapping):
      raise RuntimeError(f'{prefix}/results.jsonl contains a non-object row.')
    _validate_document(
        document,
        run=run,
        step=step,
        fingerprint=fingerprint,
        doc_id=doc_id,
    )
  recomputed = _task_helpers(run['task']).aggregate_documents(documents)
  if (
      summary.get('task') != run['task']
      or summary.get('metric_semantics') != run.get('metric_semantics')
      or summary.get('evaluation_fingerprint') != fingerprint
      or summary.get('checkpoint_step') != step
      or summary.get('shard_id') != shard_id
      or summary.get('total_shards') != total_shards
      or summary.get('num_candidates') != run['sampling']['num_candidates']
      or summary.get('results_sha256') != results_actual
      or summary.get('doc_ids') != expected_doc_ids
  ):
    raise RuntimeError(f'{prefix}/summary.json is incompatible.')
  for key, value in recomputed.items():
    if summary.get(key) != value:
      raise RuntimeError(f'{prefix}/summary.json does not match its rows.')
  _require_finite(summary, location=f'shard {shard_id} summary')
  return summary, {
      'results.jsonl': results_actual,
      'summary.json': hashlib.sha256(summary_content).hexdigest(),
  }


def _validate_shard_marker_set(
    root: str, step: int, expected_count: int
) -> None:
  prefix = f'{root}/step_{step:04d}'
  pattern = re.compile(
      rf'^{re.escape(prefix)}/shard_(\d{{5}})/_SUCCESS$'
  )
  listed = _list(f'{prefix}/shard_*/_SUCCESS')
  shard_ids: list[int] = []
  malformed = []
  for uri in listed:
    match = pattern.fullmatch(uri)
    if match is None:
      malformed.append(uri)
    else:
      shard_ids.append(int(match.group(1)))
  expected = set(range(expected_count))
  actual = set(shard_ids)
  extra = sorted(actual - expected)
  if malformed or extra or len(shard_ids) != len(actual):
    raise RuntimeError(
        'unexpected shard success markers: '
        f'malformed={malformed[:20]} extra={extra[:20]}.'
    )


def validate(args) -> None:
  root = args.gcs_output.rstrip('/')
  if not _exists(f'{root}/eval_manifest.json'):
    raise IncompleteOutput(f'missing run manifest: {root}/eval_manifest.json')
  run = _manifest(f'{root}/eval_manifest.json')
  expected_run_path = _arg(args, 'expected_run_manifest')
  expected_step_path = _arg(args, 'expected_step_manifest')
  if bool(expected_run_path) != bool(expected_step_path):
    raise RuntimeError(
        '--expected-run-manifest and --expected-step-manifest are required '
        'together.'
    )
  if expected_run_path:
    expected_run = _local_manifest(expected_run_path)
    if run != expected_run:
      raise RuntimeError(
          'stored run manifest does not match the current evaluator request.'
      )
  _validate_run_manifest(run, args=args, root=root)
  step_prefix = f'{root}/step_{args.step:04d}'
  if not _exists(f'{step_prefix}/eval_manifest.json'):
    raise IncompleteOutput(
        f'missing checkpoint manifest: {step_prefix}/eval_manifest.json'
    )
  step = _manifest(f'{step_prefix}/eval_manifest.json')
  if expected_step_path:
    expected_step = _local_manifest(expected_step_path)
    if step != expected_step:
      raise RuntimeError(
          'stored checkpoint manifest does not match the current evaluator '
          'request.'
      )
  _validate_step_manifest(step, run=run, requested_step=args.step)
  _expect(
      step.get('checkpoint_fingerprint'),
      _arg(args, 'checkpoint_fingerprint'),
      location='checkpoint_fingerprint',
  )
  try:
    num_documents = int(run['dataset_identity']['num_documents'])
    num_candidates = int(run['sampling']['num_candidates'])
    total_shards = int(run['sharding']['total_shards'])
    shard_stop = int(run['sharding']['shard_stop'])
  except (KeyError, TypeError, ValueError) as error:
    raise RuntimeError('run manifest has invalid evaluation dimensions.') from error
  if (
      num_documents < 1
      or num_candidates < 1
      or not 1 <= shard_stop <= total_shards <= num_documents
  ):
    raise RuntimeError('run manifest has impossible evaluation dimensions.')
  fingerprint = step['evaluation_fingerprint']
  _validate_shard_marker_set(root, args.step, shard_stop)

  if args.expected_shards is not None:
    if args.expected_shards != shard_stop:
      raise RuntimeError(
          '--expected-shards does not match the run manifest shard_stop.'
      )
    for shard_id in range(args.expected_shards):
      _validate_shard(root, args.step, shard_id, fingerprint, run)
    return

  marker = _marker(f'{step_prefix}/_SUCCESS', fingerprint)
  merged, _ = _artifact(step_prefix, 'merged_results.json', marker)
  if (
      merged.get('evaluation_fingerprint') != fingerprint
      or merged.get('evaluation_manifest') != step
      or merged.get('checkpoint_step') != args.step
      or merged.get('task') != args.task
      or merged.get('metric_semantics') != run.get('metric_semantics')
  ):
    raise RuntimeError('merged output is incompatible.')
  artifacts = merged.get('shard_artifacts')
  if not isinstance(artifacts, list) or len(artifacts) != merged.get(
      'total_shards'
  ):
    raise RuntimeError('merged output has invalid shard bindings.')
  if (
      merged.get('total_shards') != total_shards
      or merged.get('num_candidates') != num_candidates
      or merged.get('doc_ids') != list(range(num_documents))
      or merged.get('num_completions') != num_documents * num_candidates
  ):
    raise RuntimeError('merged output has invalid document dimensions.')
  summaries = []
  for shard_id, expected in enumerate(artifacts):
    if expected.get('shard_id') != shard_id:
      raise RuntimeError('merged shard bindings are not ordered.')
    summary, actual = _validate_shard(
        root, args.step, shard_id, fingerprint, run
    )
    summaries.append(summary)
    if {key: expected.get(key) for key in actual} != actual:
      raise RuntimeError(f'merged output has stale shard {shard_id} hashes.')
  recomputed = _task_helpers(run['task']).merge_aggregate_summaries(summaries)
  for key, value in recomputed.items():
    if merged.get(key) != value:
      raise RuntimeError(f'merged output has stale aggregate {key}.')
  _require_finite(merged, location='merged output')


def _parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--gcs-output', required=True)
  parser.add_argument('--step', type=int, required=True)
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
      required=True,
  )
  parser.add_argument('--source-revision')
  parser.add_argument('--processor-max-pixels', type=int)
  parser.add_argument('--expected-shards', type=int)
  parser.add_argument('--expected-run-manifest')
  parser.add_argument('--expected-step-manifest')
  parser.add_argument('--dataset')
  parser.add_argument('--dataset-config')
  parser.add_argument('--dataset-split')
  parser.add_argument('--dataset-files')
  parser.add_argument('--model-dir')
  parser.add_argument('--model-fingerprint')
  parser.add_argument('--checkpoint-dir')
  parser.add_argument('--checkpoint-fingerprint')
  parser.add_argument('--candidate-seed-step', type=int)
  parser.add_argument('--num-candidates', type=int)
  parser.add_argument('--candidate-batch-size', type=int)
  parser.add_argument('--scalar-rollout-lanes', type=int)
  parser.add_argument('--max-new-tokens', type=int)
  parser.add_argument('--prompt-length', type=int)
  parser.add_argument('--cache-size', type=int)
  parser.add_argument('--image-size', type=int)
  parser.add_argument('--image-long-edge', type=int)
  parser.add_argument(
      '--decoder-attention-backend', choices=('xla', 'splash')
  )
  parser.add_argument('--total-shards', type=int)
  parser.add_argument('--shard-stop', type=int)
  parser.add_argument('--worker-count', type=int)
  parser.add_argument('--runtime-fingerprint')
  parser.add_argument('--tpu-region')
  return parser.parse_args()


def main() -> None:
  try:
    validate(_parse_args())
  except IncompleteOutput as error:
    print(f'[passk-validate] incomplete: {error}', file=sys.stderr)
    raise SystemExit(3) from error
  except Exception as error:
    print(f'[passk-validate] invalid: {error}', file=sys.stderr)
    raise SystemExit(1) from error


if __name__ == '__main__':
  main()
