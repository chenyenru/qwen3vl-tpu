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
from qwen3vl import docvqa_passk  # pylint: disable=wrong-import-position


_NOT_FOUND = ('matched no objects', 'no urls matched', 'status=404')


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


def _manifest(uri: str) -> dict[str, Any]:
  value, _ = _json(uri)
  fingerprint = value.get('evaluation_fingerprint')
  unsigned = dict(value)
  unsigned.pop('evaluation_fingerprint', None)
  actual = hashlib.sha256(
      json.dumps(
          unsigned, sort_keys=True, separators=(',', ':'), allow_nan=False
      ).encode()
  ).hexdigest()
  if fingerprint != actual:
    raise RuntimeError(f'{uri} has an invalid evaluation fingerprint.')
  return value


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
  return chartqa_passk if task == 'chartqa' else docvqa_passk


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
  if task == 'chartqa':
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


def validate(args) -> None:
  root = args.gcs_output.rstrip('/')
  if not _exists(f'{root}/eval_manifest.json'):
    raise IncompleteOutput(f'missing run manifest: {root}/eval_manifest.json')
  run = _manifest(f'{root}/eval_manifest.json')
  _validate_regions(run, root)
  step_prefix = f'{root}/step_{args.step:04d}'
  if not _exists(f'{step_prefix}/eval_manifest.json'):
    raise IncompleteOutput(
        f'missing checkpoint manifest: {step_prefix}/eval_manifest.json'
    )
  step = _manifest(f'{step_prefix}/eval_manifest.json')
  if (
      step.get('run_fingerprint') != run.get('evaluation_fingerprint')
      or step.get('checkpoint_step') != args.step
      or run.get('task') != args.task
  ):
    raise RuntimeError('run and checkpoint manifests are incompatible.')
  if args.source_revision and (
      run.get('source', {}).get('git_revision') != args.source_revision
  ):
    raise RuntimeError('output source revision does not match this launcher.')
  for section in ('dataset_identity', 'sampling', 'sharding'):
    if not isinstance(run.get(section), Mapping):
      raise RuntimeError(f'run manifest is missing {section}.')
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
  parser.add_argument('--task', choices=('chartqa', 'docvqa'), required=True)
  parser.add_argument('--source-revision')
  parser.add_argument('--expected-shards', type=int)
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
