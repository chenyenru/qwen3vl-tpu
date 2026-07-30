"""Regression tests for content and storage validation in vanilla pass@k."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import tempfile
import types
import unittest
from unittest import mock

import tensorstore as ts


_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    'passk_hardening_evaluator',
    _ROOT / 'scripts' / 'eval_chartqa_vanilla_passk.py',
)
evaluator = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(evaluator)


class PassKHardeningTest(unittest.TestCase):

  def test_content_fingerprint_detects_same_size_rewrite(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      path = root / 'payload'
      path.write_bytes(b'abcd')
      first = evaluator._content_tree_fingerprint(root, [path])
      path.write_bytes(b'wxyz')
      second = evaluator._content_tree_fingerprint(root, [path])
      self.assertNotEqual(first, second)

  def test_gcs_inventory_fingerprint_binds_checksums_and_generations(self):
    listing = """\
gs://bucket/root/:
  Content-Length:              0
  Hash (CRC32C):               AAAAAA==
  Hash (MD5):                  empty==
  Generation:                  1
gs://bucket/root/payload:
  Content-Length:              4
  Hash (CRC32C):               abcd==
  Hash (MD5):                  efgh==
  Generation:                  2
TOTAL: 2 objects, 4 bytes
"""
    changed = listing.replace('Generation:                  2', (
        'Generation:                  3'
    ))
    results = [
        types.SimpleNamespace(returncode=0, stdout=listing, stderr=''),
        types.SimpleNamespace(returncode=0, stdout=changed, stderr=''),
    ]
    with mock.patch.object(
        evaluator, '_run_gcloud', side_effect=results
    ):
      first = evaluator._gcs_content_tree_fingerprint('gs://bucket/root')
      second = evaluator._gcs_content_tree_fingerprint('gs://bucket/root')
    self.assertRegex(first, re.compile(r'^[0-9a-f]{64}$'))
    self.assertNotEqual(first, second)

  def test_checkpoint_hash_reads_model_optimizer_and_counters(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      default = root / '7' / 'default'
      default.mkdir(parents=True)
      (root / '7' / '_CHECKPOINT_METADATA').write_text('{}')
      (default / '_METADATA').write_text('{}')
      store = ts.KvStore.open({
          'driver': 'ocdbt',
          'base': {'driver': 'file', 'path': str(default)},
      }).result()
      for key, value in (
          (b'model.weight', b'model'),
          (b'optimizer.state', b'optimizer'),
          (b'total_updates', b'7'),
          (b'rollout_step', b'4'),
      ):
        store.write(key, value).result()
      manager = types.SimpleNamespace(directory=root)
      first = evaluator._checkpoint_content_fingerprint(manager, 7)
      store.write(b'optimizer.state', b'OPTIMIZER').result()
      second = evaluator._checkpoint_content_fingerprint(manager, 7)
      self.assertNotEqual(first, second)

  def test_checkpoint_hash_rejects_missing_optimizer_payload(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      default = root / '7' / 'default'
      default.mkdir(parents=True)
      (root / '7' / '_CHECKPOINT_METADATA').write_text('{}')
      (default / '_METADATA').write_text('{}')
      store = ts.KvStore.open({
          'driver': 'ocdbt',
          'base': {'driver': 'file', 'path': str(default)},
      }).result()
      for key in (b'model.weight', b'total_updates', b'rollout_step'):
        store.write(key, b'value').result()
      manager = types.SimpleNamespace(directory=root)
      with self.assertRaisesRegex(RuntimeError, 'optimizer'):
        evaluator._checkpoint_content_fingerprint(manager, 7)

  def test_checkpoint_hash_rejects_corrupt_ocdbt_payload(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      default = root / '7' / 'default'
      default.mkdir(parents=True)
      (root / '7' / '_CHECKPOINT_METADATA').write_text('{}')
      (default / '_METADATA').write_text('{}')
      store = ts.KvStore.open({
          'driver': 'ocdbt',
          'base': {'driver': 'file', 'path': str(default)},
      }).result()
      for key, value in (
          (b'model.weight', b'model' * 1000),
          (b'optimizer.state', b'optimizer' * 1000),
          (b'total_updates', b'7'),
          (b'rollout_step', b'4'),
      ):
        store.write(key, value).result()
      del store
      payloads = sorted(
          (
              path for path in default.rglob('*')
              if path.is_file() and path.name not in {'_METADATA'}
          ),
          key=lambda path: path.stat().st_size,
          reverse=True,
      )
      self.assertTrue(payloads)
      payloads[0].write_bytes(payloads[0].read_bytes()[:3])
      manager = types.SimpleNamespace(directory=root)
      with self.assertRaisesRegex(RuntimeError, 'unreadable'):
        evaluator._checkpoint_content_fingerprint(manager, 7)

  def test_result_validation_recomputes_scoring_and_token_counts(self):
    args = types.SimpleNamespace(
        task='chartqa',
        candidate_seed_step=0,
        num_candidates=1,
        max_new_tokens=8,
    )
    seed = evaluator.chartqa_passk.candidate_seed(0, 2, 0)
    document = {
        'task': 'chartqa',
        'checkpoint_step': 7,
        'candidate_seed_step': 0,
        'evaluation_fingerprint': 'fp',
        'doc_id': 2,
        'labels': ['100'],
        'answers': ['100'],
        'metrics': evaluator.chartqa_passk.document_metrics([True], [True]),
        'candidates': [{
            'candidate_index': 0,
            'trajectory_id': '2_0',
            'seed': seed,
            'sampling_seed_applied': True,
            'text': '<answer>100</answer>',
            'completion_token_ids': [10, 11],
            'token_count': 2,
            'terminated': True,
            'truncated': False,
            'standard_correct': True,
            'train_strict_correct': True,
        }],
    }
    evaluator._validate_document_result(
        document,
        args=args,
        checkpoint_step=7,
        doc_id=2,
        evaluation_fingerprint='fp',
    )
    stale = json.loads(json.dumps(document))
    stale['candidates'][0]['token_count'] = 1
    with self.assertRaisesRegex(RuntimeError, 'inconsistent outcome'):
      evaluator._validate_document_result(
          stale,
          args=args,
          checkpoint_step=7,
          doc_id=2,
          evaluation_fingerprint='fp',
      )
    stale = json.loads(json.dumps(document))
    stale['candidates'][0]['standard_correct'] = False
    with self.assertRaisesRegex(RuntimeError, 'scoring is stale'):
      evaluator._validate_document_result(
          stale,
          args=args,
          checkpoint_step=7,
          doc_id=2,
          evaluation_fingerprint='fp',
      )

  def test_mount_binding_rejects_wrong_source_and_outside_input(self):
    mounted = types.SimpleNamespace(
        returncode=0,
        stdout='fuse.gcsfuse correct_bucket /mnt/input\n',
        stderr='',
    )
    with mock.patch.object(evaluator.subprocess, 'run', return_value=mounted):
      with mock.patch.object(Path, 'resolve', return_value=Path('/mnt/input')):
        mount = evaluator._validate_input_mount(
            input_mount='/mnt/input',
            input_bucket_uri='gs://correct_bucket',
        )
    self.assertEqual(mount, Path('/mnt/input'))
    wrong = types.SimpleNamespace(
        returncode=0,
        stdout='fuse.gcsfuse wrong_bucket /mnt/input\n',
        stderr='',
    )
    with mock.patch.object(evaluator.subprocess, 'run', return_value=wrong):
      with mock.patch.object(Path, 'resolve', return_value=Path('/mnt/input')):
        with self.assertRaisesRegex(RuntimeError, 'wrong_bucket'):
          evaluator._validate_input_mount(
              input_mount='/mnt/input',
              input_bucket_uri='gs://correct_bucket',
          )
    with tempfile.TemporaryDirectory() as directory:
      mount = Path(directory) / 'mount'
      outside = Path(directory) / 'outside'
      mount.mkdir()
      outside.write_text('x')
      with self.assertRaisesRegex(RuntimeError, 'outside'):
        evaluator._validate_mounted_inputs(mount=mount, paths=[str(outside)])

  def test_launchers_have_manifest_checks_and_mandatory_coordination(self):
    launcher = (_ROOT / 'scripts/run_eval_chartqa_vanilla_passk.sh').read_text()
    post = (_ROOT / 'scripts/run_eval_after_grpo.sh').read_text()
    for script in (launcher, post):
      self.assertIn('validate_passk_output.py', script)
      self.assertNotIn('gcloud storage ls', script)
    self.assertIn('QWEN3VL_EVAL_PREFLIGHT_ONLY', launcher)
    self.assertIn('stale peer heartbeat', launcher)
    self.assertIn('conflicting evaluator lock', launcher)


if __name__ == '__main__':
  unittest.main()
