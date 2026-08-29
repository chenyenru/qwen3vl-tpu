"""Tests for manifest-aware final pass@k validation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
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
        'manifest_schema_version': 1,
        'manifest_kind': 'run',
        'task': 'chartqa',
        'metric_semantics': validator.chartqa_passk.METRIC_SEMANTICS,
        'scorers': {
            'relaxed': validator.chartqa_passk.RELAXED_SCORER,
            'training_strict': validator.chartqa_passk.TRAIN_STRICT_SCORER,
        },
        'source': {
            'git_revision': 'abc',
            'runtime_fingerprint': 'a' * 64,
        },
        'dataset_identity': {
            'dataset': 'HuggingFaceM4/ChartQA',
            'dataset_config': None,
            'dataset_split': 'test',
            'dataset_files': '/mnt/input/test-*.parquet',
            'dataset_fingerprint': 'dataset-fingerprint',
            'dataset_files_fingerprint': 'b' * 64,
            'num_documents': 1,
            'features': "{'image': Image(), 'query': Value('string')}",
        },
        'model_identity': {
            'model_dir': '/mnt/input/model',
            'model_size': '8b',
            'model_fingerprint': 'c' * 64,
        },
        'checkpoint_identity': {
            'checkpoint_dir': '/mnt/input/checkpoints',
            'checkpoint_steps': [7],
            'kind': 'full-state',
        },
        'sampling': {
            'backend': 'vanilla',
            'candidate_seed_step': 0,
            'num_candidates': 1,
            'candidate_batch_size': 1,
            'scalar_rollout_lanes': 1,
            'max_new_tokens': 8,
            'prompt_length': 16,
            'cache_size': 32,
            'image_size': 64,
            'image_long_edge': 0,
            'temperature': 1.0,
            'top_p': 0.95,
        },
        'sharding': {
            'total_shards': 1,
            'shard_stop': 1,
            'worker_count': 1,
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
        'manifest_schema_version': 1,
        'manifest_kind': 'checkpoint',
        'run_fingerprint': run['evaluation_fingerprint'],
        'checkpoint_step': 7,
        'checkpoint_fingerprint': 'd' * 64,
        'checkpoint_counters': {
            'total_updates': 7,
            'rollout_step': 4,
            'optimizer_step': 7,
            'optimizer_counts': {
                'optimizer.opt_state.0.count.value': 7,
                'optimizer.opt_state.2.count.value': 7,
            },
        },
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
        mock.patch.object(
            validator,
            '_gcloud',
            side_effect=lambda command: types.SimpleNamespace(
                returncode=0,
                stdout=(
                    'gs://output/run/step_0007/shard_00000/_SUCCESS\n'
                    if command[0] == 'ls'
                    else 'us-central1\n'
                ),
                stderr='',
            ),
        ),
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

  def test_schema_backend_and_checkpoint_counters_fail_closed(self):
    artifacts = self._artifacts()
    run = json.loads(artifacts['gs://output/run/eval_manifest.json'])
    step = json.loads(
        artifacts['gs://output/run/step_0007/eval_manifest.json']
    )
    args = types.SimpleNamespace(
        gcs_output='gs://output/run',
        step=7,
        task='chartqa',
        source_revision='abc',
        expected_shards=None,
    )
    with mock.patch.object(validator, '_validate_regions'):
      changed = dict(run)
      changed['manifest_schema_version'] = 0
      with self.assertRaisesRegex(RuntimeError, 'schema'):
        validator._validate_run_manifest(
            changed, args=args, root='gs://output/run'
        )
      changed = json.loads(json.dumps(run))
      changed['sampling']['backend'] = 'unsupported'
      with self.assertRaisesRegex(RuntimeError, 'vanilla'):
        validator._validate_run_manifest(
            changed, args=args, root='gs://output/run'
        )
    changed_step = json.loads(json.dumps(step))
    changed_step['checkpoint_counters']['optimizer_step'] = 6
    with self.assertRaisesRegex(RuntimeError, 'counters'):
      validator._validate_step_manifest(
          changed_step, run=run, requested_step=7
      )

  def test_base_checkpoint_manifest_preserves_step_zero_semantics(self):
    artifacts = self._artifacts()
    run = json.loads(artifacts['gs://output/run/eval_manifest.json'])
    run['checkpoint_identity'] = {
        'checkpoint_dir': '/mnt/input/model',
        'checkpoint_steps': [0],
        'kind': 'base',
    }
    run = _manifest({
        key: value
        for key, value in run.items()
        if key != 'evaluation_fingerprint'
    })
    step = _manifest({
        'manifest_schema_version': 1,
        'manifest_kind': 'checkpoint',
        'run_fingerprint': run['evaluation_fingerprint'],
        'checkpoint_step': 0,
        'checkpoint_fingerprint': run['model_identity']['model_fingerprint'],
        'checkpoint_counters': None,
    })
    validator._validate_step_manifest(step, run=run, requested_step=0)
    step['checkpoint_counters'] = {'total_updates': 0}
    with self.assertRaisesRegex(RuntimeError, 'base-model'):
      validator._validate_step_manifest(step, run=run, requested_step=0)

  def test_local_expected_manifest_is_fingerprint_checked(self):
    artifacts = self._artifacts()
    run = json.loads(artifacts['gs://output/run/eval_manifest.json'])
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'manifest.json'
      path.write_text(json.dumps(run))
      self.assertEqual(validator._local_manifest(str(path)), run)
      run['sampling']['num_candidates'] = 2
      path.write_text(json.dumps(run))
      with self.assertRaisesRegex(RuntimeError, 'fingerprint'):
        validator._local_manifest(str(path))

  def test_unexpected_shard_marker_is_rejected(self):
    output = types.SimpleNamespace(
        returncode=0,
        stdout=(
            'gs://output/run/step_0007/shard_00000/_SUCCESS\n'
            'gs://output/run/step_0007/shard_00001/_SUCCESS\n'
        ),
        stderr='',
    )
    with mock.patch.object(validator, '_gcloud', return_value=output):
      with self.assertRaisesRegex(RuntimeError, 'unexpected shard'):
        validator._validate_shard_marker_set(
            'gs://output/run', step=7, expected_count=1
        )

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
