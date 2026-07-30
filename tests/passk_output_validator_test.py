"""Tests for manifest-aware final pass@k validation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import types
import unittest
from unittest import mock


_SCRIPT = (
    Path(__file__).resolve().parents[1] / 'scripts/validate_passk_output.py'
)
_SPEC = importlib.util.spec_from_file_location('passk_output_validator', _SCRIPT)
validator = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(validator)


def _manifest(value):
  value = dict(value)
  value['evaluation_fingerprint'] = hashlib.sha256(
      json.dumps(
          value, sort_keys=True, separators=(',', ':'), allow_nan=False
      ).encode()
  ).hexdigest()
  return value


def _encoded(value):
  return (json.dumps(value, sort_keys=True) + '\n').encode()


class PassKOutputValidatorTest(unittest.TestCase):

  def _artifacts(self):
    root = 'gs://output/run'
    run = _manifest({
        'task': 'chartqa',
        'metric_semantics': validator.chartqa_passk.METRIC_SEMANTICS,
        'source': {'git_revision': 'abc'},
        'dataset_identity': {'num_documents': 1},
        'sampling': {
            'candidate_seed_step': 0,
            'num_candidates': 1,
            'max_new_tokens': 8,
        },
        'sharding': {
            'total_shards': 1,
            'shard_stop': 1,
        },
        'storage': {
            'gcs_output': root,
            'input_bucket_uri': 'gs://input',
            'input_mount': '/mnt/input',
            'jax_cache_uri': 'gs://output/cache',
            'tpu_region': 'us-central1',
        },
    })
    step = _manifest({
        'run_fingerprint': run['evaluation_fingerprint'],
        'checkpoint_step': 7,
    })
    seed = validator.chartqa_passk.candidate_seed(0, 0, 0)
    document = {
        'task': 'chartqa',
        'checkpoint_step': 7,
        'candidate_seed_step': 0,
        'evaluation_fingerprint': step['evaluation_fingerprint'],
        'doc_id': 0,
        'split': 'human',
        'labels': ['42'],
        'answers': ['42'],
        'metrics': validator.chartqa_passk.document_metrics([True], [True]),
        'candidates': [{
            'candidate_index': 0,
            'trajectory_id': '0_0',
            'seed': seed,
            'sampling_seed_applied': True,
            'text': '<answer>42</answer>',
            'completion_token_ids': [42],
            'token_count': 1,
            'terminated': True,
            'truncated': False,
            'standard_correct': True,
            'train_strict_correct': True,
        }],
    }
    summary = validator.chartqa_passk.aggregate_documents([document])
    summary.update({
        'task': 'chartqa',
        'metric_semantics': validator.chartqa_passk.METRIC_SEMANTICS,
        'evaluation_fingerprint': step['evaluation_fingerprint'],
        'checkpoint_step': 7,
        'shard_id': 0,
        'total_shards': 1,
        'num_candidates': 1,
        'doc_ids': [0],
    })
    results = _encoded(document)
    summary['results_sha256'] = hashlib.sha256(results).hexdigest()
    summary_bytes = _encoded(summary)
    shard_marker = {
        'status': 'complete',
        'evaluation_fingerprint': step['evaluation_fingerprint'],
        'artifacts_sha256': {
            'summary.json': hashlib.sha256(summary_bytes).hexdigest(),
            'results.jsonl': hashlib.sha256(results).hexdigest(),
        },
    }
    merged = validator.chartqa_passk.merge_aggregate_summaries([summary])
    merged.update({
        'task': 'chartqa',
        'metric_semantics': validator.chartqa_passk.METRIC_SEMANTICS,
        'evaluation_fingerprint': step['evaluation_fingerprint'],
        'evaluation_manifest': step,
        'checkpoint_step': 7,
        'total_shards': 1,
        'num_candidates': 1,
        'shard_artifacts': [{
            'shard_id': 0,
            'summary.json': hashlib.sha256(summary_bytes).hexdigest(),
            'results.jsonl': hashlib.sha256(results).hexdigest(),
        }],
    })
    merged_bytes = _encoded(merged)
    step_marker = {
        'status': 'complete',
        'evaluation_fingerprint': step['evaluation_fingerprint'],
        'artifacts_sha256': {
            'merged_results.json': hashlib.sha256(merged_bytes).hexdigest()
        },
    }
    return {
        f'{root}/eval_manifest.json': _encoded(run),
        f'{root}/step_0007/eval_manifest.json': _encoded(step),
        f'{root}/step_0007/shard_00000/summary.json': summary_bytes,
        f'{root}/step_0007/shard_00000/results.jsonl': results,
        f'{root}/step_0007/shard_00000/_SUCCESS': _encoded(shard_marker),
        f'{root}/step_0007/merged_results.json': merged_bytes,
        f'{root}/step_0007/_SUCCESS': _encoded(step_marker),
    }

  def test_complete_output_validates_content_hashes(self):
    artifacts = self._artifacts()
    args = types.SimpleNamespace(
        gcs_output='gs://output/run',
        step=7,
        task='chartqa',
        source_revision='abc',
        expected_shards=None,
    )
    bucket = types.SimpleNamespace(
        returncode=0, stdout='us-central1\n', stderr=''
    )
    mount = types.SimpleNamespace(
        returncode=0,
        stdout='fuse.gcsfuse input /mnt/input\n',
        stderr='',
    )
    with (
        mock.patch.object(
            validator, '_exists', side_effect=lambda uri: uri in artifacts
        ),
        mock.patch.object(
            validator, '_read', side_effect=lambda uri: artifacts[uri]
        ),
        mock.patch.object(validator, '_gcloud', return_value=bucket),
        mock.patch.object(validator.subprocess, 'run', return_value=mount),
    ):
      validator.validate(args)
      corrupted = dict(artifacts)
      key = 'gs://output/run/step_0007/shard_00000/results.jsonl'
      corrupted[key] = b'corrupt\n'
      with mock.patch.object(
          validator, '_read', side_effect=lambda uri: corrupted[uri]
      ):
        with self.assertRaisesRegex(RuntimeError, 'content hash'):
          validator.validate(args)

  def test_gcs_missing_and_auth_errors_are_distinct(self):
    missing = types.SimpleNamespace(
        returncode=1, stdout='', stderr='No URLs matched no objects'
    )
    denied = types.SimpleNamespace(
        returncode=1, stdout='', stderr='permission denied'
    )
    with mock.patch.object(validator, '_gcloud', return_value=missing):
      self.assertFalse(validator._exists('gs://bucket/missing'))
    with mock.patch.object(validator, '_gcloud', return_value=denied):
      with self.assertRaisesRegex(RuntimeError, 'permission denied'):
        validator._exists('gs://bucket/private')

  def test_document_validation_recomputes_candidate_scoring(self):
    artifacts = self._artifacts()
    run = json.loads(artifacts['gs://output/run/eval_manifest.json'])
    step = json.loads(
        artifacts['gs://output/run/step_0007/eval_manifest.json']
    )
    document = json.loads(
        artifacts[
            'gs://output/run/step_0007/shard_00000/results.jsonl'
        ]
    )
    document['candidates'][0]['standard_correct'] = False
    with self.assertRaisesRegex(RuntimeError, 'stale ChartQA scores'):
      validator._validate_document(
          document,
          run=run,
          step=7,
          fingerprint=step['evaluation_fingerprint'],
          doc_id=0,
      )


if __name__ == '__main__':
  unittest.main()
