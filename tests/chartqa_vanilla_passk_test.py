"""Tests for the resumable vanilla ChartQA pass@k evaluator."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from qwen3vl import chartqa_passk
from qwen3vl.grpo.config import DEFAULT_SYSTEM_PROMPT
from qwen3vl import sampler as sampler_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / 'scripts' / 'eval_chartqa_vanilla_passk.py'
_SPEC = importlib.util.spec_from_file_location('vanilla_passk_script', _SCRIPT_PATH)
evaluator = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(evaluator)


class _FakeImage:
  copy_count = 0

  def convert(self, mode):
    self.convert_mode = mode
    return self

  def resize(self, size):
    self.resize_size = size
    return self

  def copy(self):
    type(self).copy_count += 1
    return self


class _FakeProcessor:
  def apply_chat_template(self, messages, tokenize, add_generation_prompt):
    assert not tokenize
    assert add_generation_prompt
    return f'{messages[0]["content"]}|{messages[1]["content"][1]["text"]}'


class _FakeRollout:
  def __init__(self):
    self.seeds = []
    self.batch_sizes = []
    self.row_seed_arguments = []

  def pad_id(self):
    return 0

  def eos_id(self):
    return 2

  def generate(self, prompts, rollout_config, images, row_seeds=None):
    self.row_seed_arguments.append(row_seeds)
    row_seeds = list(row_seeds or [int(rollout_config.seed)])
    if len(row_seeds) == 1 and len(prompts) > 1:
      row_seeds *= len(prompts)
    assert len(prompts) == len(images) == len(row_seeds)
    start = len(self.seeds)
    self.seeds.extend(int(seed) for seed in row_seeds)
    self.batch_sizes.append(len(prompts))
    texts = [
        '<answer>100</answer>' if start + row == 0
        else '<answer>104</answer>'
        for row in range(len(prompts))
    ]
    return qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput(
        text=texts,
        logits=None,
        tokens=[
            np.asarray([10 + start + row, 11 + start + row], dtype=np.int32)
            for row in range(len(prompts))
        ],
        left_padded_prompt_tokens=np.ones(
            (len(prompts), rollout_config.max_prompt_length), dtype=np.int32
        ),
        logprobs=None,
        prompt_seq_len=rollout_config.max_prompt_length,
        terminated=[start + row == 0 for row in range(len(prompts))],
    )


class _FakeScalarLane:
  def __init__(self, lane_index):
    self.lane_index = lane_index
    self.calls = []
    self._lock = threading.Lock()

  def pad_id(self):
    return 0

  def eos_id(self):
    return 2

  def generate(self, prompts, rollout_config, images, **kwargs):
    assert len(prompts) == len(images) == 1
    assert not kwargs
    seed = int(rollout_config.seed)
    with self._lock:
      self.calls.append((seed, len(prompts)))
    # Deliberately finish higher-numbered lanes first. The evaluator must
    # still serialize candidates in candidate-index order.
    time.sleep(0.004 * (3 - self.lane_index))
    token = seed % 10000
    return qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput(
        text=[f'<answer>{token}</answer>'],
        logits=None,
        tokens=[np.asarray([token], dtype=np.int32)],
        left_padded_prompt_tokens=np.ones(
            (1, rollout_config.max_prompt_length), dtype=np.int32
        ),
        logprobs=None,
        prompt_seq_len=rollout_config.max_prompt_length,
        terminated=[False],
    )


class ChartQAPassKHelpersTest(unittest.TestCase):

  def test_base_model_requires_unambiguous_synthetic_step_zero(self):
    evaluator._validate_evaluation_steps([0], base_model_only=True)
    with self.assertRaisesRegex(ValueError, 'requires --checkpoint-steps=0'):
      evaluator._validate_evaluation_steps([224], base_model_only=True)
    with self.assertRaisesRegex(ValueError, 'must be positive'):
      evaluator._validate_evaluation_steps([0], base_model_only=False)

  def test_all_documents_are_partitioned_once(self):
    all_ids = []
    for shard_id in range(256):
      all_ids.extend(chartqa_passk.shard_doc_ids(2500, 256, shard_id))
    self.assertEqual(sorted(all_ids), list(range(2500)))
    self.assertEqual(len(all_ids), len(set(all_ids)))

  def test_worker_shard_ownership_is_disjoint(self):
    owned = [
        chartqa_passk.worker_shard_ids(256, worker, 8)
        for worker in range(8)
    ]
    self.assertEqual(sorted(sum(owned, [])), list(range(256)))

  def test_candidate_seed_is_stable_and_candidate_specific(self):
    seeds = [chartqa_passk.candidate_seed(224, 7, i) for i in range(64)]
    self.assertEqual(seeds, [chartqa_passk.candidate_seed(224, 7, i) for i in range(64)])
    self.assertEqual(len(seeds), len(set(seeds)))
    self.assertTrue(all(0 <= seed < 2**32 for seed in seeds))

  def test_token_trim_and_right_padding_match_tunix_convention(self):
    trimmed, terminated = chartqa_passk.trim_completion_tokens(
        [7, 8, 2, 0, 0], pad_id=0, eos_id=2
    )
    self.assertEqual(trimmed, [7, 8])
    self.assertTrue(terminated)
    self.assertEqual(
        chartqa_passk.right_pad_completion_tokens(trimmed, 5, 0),
        [7, 8, 0, 0, 0],
    )

  def test_standard_and_training_strict_tolerances(self):
    standard, strict = chartqa_passk.score_completions(
        [
            '<answer>100</answer>',
            '<answer>104</answer>',
            '<answer>106</answer>',
        ],
        ['100'],
    )
    self.assertEqual(standard, [True, True, False])
    self.assertEqual(strict, [True, False, False])

  def test_lmms_relaxed_scoring_matches_pinned_reference_edges(self):
    self.assertFalse(chartqa_passk.lmms_relaxed_correctness('105.1', '100'))
    self.assertTrue(chartqa_passk.lmms_relaxed_correctness('105', '100'))
    self.assertTrue(chartqa_passk.lmms_relaxed_correctness('0.5', '50%'))
    self.assertFalse(chartqa_passk.lmms_relaxed_correctness('1:2', '0.5'))
    self.assertEqual(
        chartqa_passk.RELAXED_SCORER, 'chartqa_relaxed_lmms_v1'
    )
    self.assertEqual(
        chartqa_passk.TRAIN_STRICT_SCORER, 'chartqa_strict_reward_v1'
    )

  def test_pass_at_k_uses_codex_unbiased_estimator(self):
    correct = [False, False, True, False]
    self.assertEqual(chartqa_passk.calculate_pass_at_k(correct, 1), 0.25)
    self.assertEqual(chartqa_passk.calculate_pass_at_k(correct, 2), 0.5)
    self.assertEqual(chartqa_passk.calculate_pass_at_k(correct, 3), 0.75)
    self.assertEqual(chartqa_passk.calculate_pass_at_k(correct, 4), 1.0)
    self.assertEqual(
        chartqa_passk.calculate_pass_at_k(list(reversed(correct)), 2), 0.5
    )

  def test_document_pass1_matches_empirical_success_rate(self):
    metrics = chartqa_passk.document_metrics(
        [False, True, True], [True, False, False]
    )
    self.assertAlmostEqual(metrics['pass@1'], 2 / 3)
    self.assertEqual(metrics['relaxed_overall'], metrics['pass@1'])
    self.assertAlmostEqual(metrics['train_strict_pass@1'], 1 / 3)
    self.assertEqual(
        metrics['train_strict_overall'], metrics['train_strict_pass@1']
    )

  def test_stored_document_can_be_rescored_without_generation(self):
    document = {
        'metrics': {'pass@1': 0.5},
        'labels': ['100'],
        'candidates': [
            {'text': '<answer>106</answer>'},
            {'text': '<answer>104</answer>'},
            {'text': '<answer>100</answer>'},
        ],
    }
    rescored = chartqa_passk.rescore_document(document)
    self.assertAlmostEqual(rescored['metrics']['pass@1'], 2 / 3)
    self.assertEqual(rescored['metrics']['pass@3'], 1.0)
    self.assertEqual(rescored['metrics']['train_strict_pass@3'], 1.0)

  def test_split_microbatch_aggregation_equals_unsplit(self):
    docs = []
    for doc_id, split, correct in [
        (0, 'human', [True, False]),
        (1, 'augmented', [False, False]),
        (2, 'human', [True, True]),
    ]:
      docs.append({
          'doc_id': doc_id,
          'split': split,
          'metrics': chartqa_passk.document_metrics(correct, correct),
          'candidates': [
              {
                  'token_count': doc_id + i + 1,
                  'terminated': i == 0,
                  'truncated': i == 1,
              }
              for i in range(2)
          ],
      })
    unsplit = chartqa_passk.aggregate_documents(docs)
    shard_a = chartqa_passk.aggregate_documents(docs[:1])
    shard_a['doc_ids'] = [0]
    shard_b = chartqa_passk.aggregate_documents(docs[1:])
    shard_b['doc_ids'] = [1, 2]
    merged = chartqa_passk.merge_aggregate_summaries([shard_a, shard_b])
    self.assertEqual(merged['metrics'], unsplit['metrics'])
    self.assertEqual(merged['split_metrics'], unsplit['split_metrics'])
    self.assertEqual(merged['completion_tokens'], unsplit['completion_tokens'])


class VanillaEvaluatorContractTest(unittest.TestCase):

  def test_gcs_exists_distinguishes_absence_from_operational_error(self):
    missing = types.SimpleNamespace(
        returncode=1, stdout='', stderr='One or more URLs matched no objects.'
    )
    denied = types.SimpleNamespace(
        returncode=1, stdout='', stderr='AccessDeniedException: forbidden'
    )
    with mock.patch.object(evaluator, '_run_gcloud', return_value=missing):
      self.assertFalse(evaluator._gcs_exists('gs://bucket/missing'))
    with mock.patch.object(evaluator, '_run_gcloud', return_value=denied):
      with self.assertRaisesRegex(RuntimeError, 'could not determine'):
        evaluator._gcs_exists('gs://bucket/private')

  def test_evaluation_fingerprint_is_canonical_and_immutable(self):
    first = evaluator._with_fingerprint({
        'manifest_schema_version': 1,
        'sampling': {'temperature': 1.0, 'num_candidates': 4},
    })
    reordered = evaluator._with_fingerprint({
        'sampling': {'num_candidates': 4, 'temperature': 1.0},
        'manifest_schema_version': 1,
    })
    changed = evaluator._with_fingerprint({
        'manifest_schema_version': 1,
        'sampling': {'temperature': 0.9, 'num_candidates': 4},
    })
    self.assertEqual(
        first['evaluation_fingerprint'], reordered['evaluation_fingerprint']
    )
    self.assertNotEqual(
        first['evaluation_fingerprint'], changed['evaluation_fingerprint']
    )
    with self.assertRaisesRegex(RuntimeError, 'incompatible evaluation'):
      evaluator._require_same_manifest(changed, first, location='test')

  def test_runtime_source_fingerprint_is_exact_and_stable(self):
    first = evaluator._source_fingerprint()
    second = evaluator._source_fingerprint()
    self.assertEqual(first, second)
    self.assertRegex(first, r'^[0-9a-f]{64}$')

  def test_success_marker_requires_exact_fingerprint(self):
    with (
        mock.patch.object(evaluator, '_gcs_exists', return_value=True),
        mock.patch.object(
            evaluator,
            '_download_text',
            return_value=json.dumps({
                'evaluation_fingerprint': 'other',
                'status': 'complete',
            }),
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, 'different evaluation'):
        evaluator._read_success('gs://bucket/_SUCCESS', 'expected')

  def test_full_state_checkpoint_metadata_detection(self):
    self.assertTrue(evaluator._is_full_state_metadata({'model': {}, 'optimizer': {}}))
    self.assertFalse(evaluator._is_full_state_metadata({'decoder': {}}))

  def test_default_item_checkpoint_metadata_is_unwrapped(self):
    class _FakeManager:
      def item_metadata(self, step):
        self.metadata_step = step
        return {
            'default': types.SimpleNamespace(
                tree={'model': {}, 'optimizer': {}, 'total_updates': {}}
            )
        }

    manager = _FakeManager()
    metadata_tree = evaluator._metadata_tree(manager, 1760)
    self.assertEqual(manager.metadata_step, 1760)
    self.assertTrue(evaluator._is_full_state_metadata(metadata_tree))

  def test_full_state_is_detected_from_default_item_disk_metadata(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      metadata_path = root / '1760' / 'default' / '_METADATA'
      metadata_path.parent.mkdir(parents=True)
      metadata_path.write_text(json.dumps({
          'tree_metadata': {
              "('model', 'embedder', 'input_embedding', 'value')": {},
              "('optimizer', 'step', 'value')": {},
          }
      }))

      manager = types.SimpleNamespace(
          directory=root,
          item_metadata=lambda step: {},
      )
      self.assertTrue(evaluator._is_full_state_checkpoint(manager, 1760))

  def test_legacy_model_only_disk_metadata_is_not_full_state(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      metadata_path = root / '150' / 'default' / '_METADATA'
      metadata_path.parent.mkdir(parents=True)
      metadata_path.write_text(json.dumps({
          'tree_metadata': {
              "('embedder', 'input_embedding', 'value')": {},
          }
      }))

      manager = types.SimpleNamespace(
          directory=root,
          item_metadata=lambda step: {},
      )
      self.assertFalse(evaluator._is_full_state_checkpoint(manager, 150))

  def test_full_state_checkpoint_restores_only_model_subtree(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      step_root = root / '7'
      (step_root / 'default').mkdir(parents=True)
      (step_root / '_CHECKPOINT_METADATA').write_text('{}')
      (step_root / 'default' / '_METADATA').write_text('{}')

      class _FakeManager:
        directory = root

        def item_metadata(self, step):
          self.metadata_step = step
          return types.SimpleNamespace(tree={
              'model': {},
              'optimizer': {},
              'total_updates': {},
              'rollout_step': {},
          })

        def restore(self, step, args):
          self.restore_step = step
          self.restore_args = args
          return {
              'model': {'weight': np.asarray([3.0, 4.0])},
          }

      manager = _FakeManager()
      with mock.patch.object(
          evaluator,
          '_restore_checkpoint_counters',
          return_value={
              'total_updates': 7,
              'rollout_step': 4,
              'optimizer_step': 7,
              'optimizer_counts': {'optimizer.opt_state.0.count.value': 7},
          },
      ) as validate_counters:
        restored = evaluator._restore_model_state(
            manager,
            7,
            {'weight': np.zeros(2, dtype=np.float32)},
        )
      validate_counters.assert_called_once_with(manager, 7)
      self.assertEqual(manager.metadata_step, 7)
      self.assertEqual(manager.restore_step, 7)
      self.assertEqual(
          set(manager.restore_args.item),
          {'model'},
      )
      self.assertTrue(manager.restore_args.partial_restore)
      self.assertEqual(set(restored), {'weight'})
      np.testing.assert_array_equal(restored['weight'], [3.0, 4.0])

  def test_checkpoint_rejects_missing_state_and_counter_mismatch(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      step_root = root / '7'
      (step_root / 'default').mkdir(parents=True)
      (step_root / '_CHECKPOINT_METADATA').write_text('{}')
      (step_root / 'default' / '_METADATA').write_text('{}')
      manager = types.SimpleNamespace(
          directory=root,
          item_metadata=lambda step: types.SimpleNamespace(
              tree={'model': {}, 'total_updates': {}, 'rollout_step': {}}
          ),
      )
      with self.assertRaisesRegex(RuntimeError, 'missing items.*optimizer'):
        evaluator._validate_full_checkpoint(manager, 7)
      with self.assertRaisesRegex(RuntimeError, 'total_updates=6'):
        evaluator._validate_counter_values(
            7, 6, 4, 6, {'optimizer.opt_state.0.count.value': 6}
        )
      with self.assertRaisesRegex(RuntimeError, 'invalid rollout_step=8'):
        evaluator._validate_counter_values(
            7, 7, 8, 7, {'optimizer.opt_state.0.count.value': 7}
        )
      with self.assertRaisesRegex(RuntimeError, 'optimizer_step=6'):
        evaluator._validate_counter_values(
            7, 7, 4, 6, {'optimizer.opt_state.0.count.value': 7}
        )

  def test_document_schema_rejects_wrong_seed_identity(self):
    args = types.SimpleNamespace(
        task='chartqa', candidate_seed_step=0, num_candidates=1
    )
    document = {
        'task': 'chartqa',
        'checkpoint_step': 7,
        'candidate_seed_step': 0,
        'doc_id': 3,
        'evaluation_fingerprint': 'fp',
        'metrics': {},
        'candidates': [{
            'candidate_index': 0,
            'seed': 123,
            'sampling_seed_applied': True,
            'text': '',
            'completion_token_ids': [],
            'token_count': 0,
            'terminated': False,
            'truncated': False,
        }],
    }
    with self.assertRaisesRegex(RuntimeError, 'invalid vanilla RNG identity'):
      evaluator._validate_document_result(
          document,
          args=args,
          checkpoint_step=7,
          doc_id=3,
          evaluation_fingerprint='fp',
      )

  def test_storage_region_validation_checks_all_unique_buckets(self):
    responses = [
        types.SimpleNamespace(returncode=0, stdout='us-central1\n', stderr=''),
        types.SimpleNamespace(returncode=0, stdout='us-central1\n', stderr=''),
    ]
    with mock.patch.object(evaluator, '_run_gcloud', side_effect=responses) as run:
      evaluator._validate_storage_regions(
          tpu_region='us-central1',
          uris=(
              'gs://inputs/model',
              'gs://outputs/results',
              'gs://outputs/cache',
          ),
      )
    self.assertEqual(run.call_count, 2)
    denied = types.SimpleNamespace(
        returncode=1, stdout='', stderr='permission denied'
    )
    with mock.patch.object(evaluator, '_run_gcloud', return_value=denied):
      with self.assertRaisesRegex(RuntimeError, 'cannot determine location'):
        evaluator._validate_storage_regions(
            tpu_region='us-central1', uris=('gs://private/object',)
        )

  def test_completed_shard_is_retry_safe(self):
    args = types.SimpleNamespace(
        task='chartqa',
          gcs_output='gs://test',
          total_shards=4,
          num_candidates=2,
          candidate_seed_step=0,
      )
    step_manifest = {'evaluation_fingerprint': 'abc'}
    expected_doc_ids = chartqa_passk.shard_doc_ids(8, 4, 3)
    summary = {
        'task': 'chartqa',
        'metric_semantics': chartqa_passk.METRIC_SEMANTICS,
        'evaluation_fingerprint': 'abc',
        'checkpoint_step': 224,
        'shard_id': 3,
        'total_shards': 4,
        'num_candidates': 2,
        'num_completions': len(expected_doc_ids) * 2,
        'doc_ids': expected_doc_ids,
    }
    rows = []
    for doc_id in expected_doc_ids:
      rows.append(json.dumps({
          'task': 'chartqa',
          'checkpoint_step': 224,
          'candidate_seed_step': 0,
          'doc_id': doc_id,
          'evaluation_fingerprint': 'abc',
          'metrics': {},
          'candidates': [
              {
                  'candidate_index': index,
                  'seed': chartqa_passk.candidate_seed(0, doc_id, index),
                  'sampling_seed_applied': True,
                  'text': '',
                  'completion_token_ids': [],
                  'token_count': 0,
                  'terminated': False,
                  'truncated': False,
              }
              for index in range(2)
          ],
      }))
    with tempfile.TemporaryDirectory() as directory:
      with (
          mock.patch.object(evaluator, '_ensure_remote_manifest'),
          mock.patch.object(
              evaluator,
              '_read_success',
              return_value={
                  'evaluation_fingerprint': 'abc',
                  'status': 'complete',
                  'artifacts_sha256': {'summary.json': '0' * 64},
              },
          ),
          mock.patch.object(evaluator, '_load_validated_shard'),
      ):
        evaluator._evaluate_shard(
            args=args,
            dataset=range(8),
            rollouts=None,
            rollout_config=None,
            processor=None,
            checkpoint_step=224,
            shard_id=3,
            local_root=Path(directory),
            step_manifest=step_manifest,
        )

  def test_default_rollout_config_matches_active_training(self):
    args = types.SimpleNamespace(
        max_new_tokens=128,
        prompt_length=768,
        temperature=1.0,
        top_p=0.95,
    )
    config = evaluator._make_rollout_config(args)
    self.assertEqual(config.max_tokens_to_generate, 128)
    self.assertEqual(config.max_prompt_length, 768)
    self.assertEqual(config.temperature, 1.0)
    self.assertEqual(config.top_p, 0.95)
    self.assertIsNone(config.top_k)

  def test_document_generation_preserves_group_order_and_cardinality(self):
    rollout = _FakeRollout()
    config = evaluator._make_rollout_config(types.SimpleNamespace(
        max_new_tokens=128,
        prompt_length=768,
        temperature=1.0,
        top_p=0.95,
    ))
    image = _FakeImage()
    document = evaluator._evaluate_document(
        rollout=rollout,
        rollout_config=config,
        processor=_FakeProcessor(),
        item={
            'query': 'value?',
            'label': ['100'],
            'human_or_machine': 0,
            'image': image,
        },
        doc_id=3,
        checkpoint_step=224,
        num_candidates=2,
        image_size=512,
    )
    self.assertEqual([c['candidate_index'] for c in document['candidates']], [0, 1])
    self.assertEqual([c['trajectory_id'] for c in document['candidates']], ['3_0', '3_1'])
    self.assertEqual(len(rollout.seeds), 2)
    self.assertEqual(image.convert_mode, 'RGB')
    self.assertEqual(image.resize_size, (512, 512))
    self.assertEqual(len(document['left_padded_prompt_token_ids']), 768)
    self.assertTrue(document['candidates'][0]['terminated'])
    self.assertFalse(document['candidates'][1]['terminated'])

  def test_candidate_batching_preserves_order_seeds_and_tail_batch(self):
    rollout = _FakeRollout()
    config = evaluator._make_rollout_config(types.SimpleNamespace(
        max_new_tokens=128,
        prompt_length=768,
        temperature=1.0,
        top_p=0.95,
    ))
    document = evaluator._evaluate_document(
        rollout=rollout,
        rollout_config=config,
        processor=_FakeProcessor(),
        item={
            'query': 'value?',
            'label': ['100'],
            'human_or_machine': 0,
            'image': _FakeImage(),
        },
        doc_id=3,
        checkpoint_step=224,
        num_candidates=5,
        image_size=512,
        candidate_batch_size=2,
    )
    expected_seeds = [
        chartqa_passk.candidate_seed(0, 3, index) for index in range(5)
    ]
    self.assertEqual(rollout.batch_sizes, [2, 2, 1])
    self.assertEqual(rollout.seeds, expected_seeds)
    self.assertEqual(
        [candidate['candidate_index'] for candidate in document['candidates']],
        list(range(5)),
    )
    self.assertEqual(
        [candidate['seed'] for candidate in document['candidates']],
        expected_seeds,
    )
    self.assertTrue(all(
        candidate['sampling_seed_applied']
        for candidate in document['candidates']
    ))

  def test_fixed_candidate_seed_namespace_pairs_checkpoints(self):
    rollout = _FakeRollout()
    config = evaluator._make_rollout_config(types.SimpleNamespace(
        max_new_tokens=128,
        prompt_length=768,
        temperature=1.0,
        top_p=0.95,
    ))
    document = evaluator._evaluate_document(
        rollout=rollout,
        rollout_config=config,
        processor=_FakeProcessor(),
        item={
            'query': 'value?',
            'label': ['100'],
            'human_or_machine': 0,
            'image': _FakeImage(),
        },
        doc_id=3,
        checkpoint_step=1760,
        candidate_seed_step=19,
        num_candidates=4,
        image_size=512,
        candidate_batch_size=4,
    )
    expected = [
        chartqa_passk.candidate_seed(19, 3, index) for index in range(4)
    ]
    self.assertEqual(rollout.seeds, expected)
    self.assertEqual(document['candidate_seed_step'], 19)
    self.assertEqual(
        [candidate['seed'] for candidate in document['candidates']], expected
    )

  def test_scalar_lanes_keep_batch_one_seed_order_and_tail_group(self):
    _FakeImage.copy_count = 0
    lanes = [_FakeScalarLane(index) for index in range(4)]
    config = evaluator._make_rollout_config(types.SimpleNamespace(
        max_new_tokens=128,
        prompt_length=768,
        temperature=1.0,
        top_p=0.95,
    ))
    document = evaluator._evaluate_document(
        rollouts=lanes,
        rollout_config=config,
        processor=_FakeProcessor(),
        item={
            'query': 'value?',
            'label': ['100'],
            'human_or_machine': 0,
            'image': _FakeImage(),
        },
        doc_id=9,
        checkpoint_step=1760,
        num_candidates=6,
        image_size=512,
    )
    expected_seeds = [
        chartqa_passk.candidate_seed(0, 9, index) for index in range(6)
    ]
    self.assertEqual(
        [candidate['candidate_index'] for candidate in document['candidates']],
        list(range(6)),
    )
    self.assertEqual(
        [candidate['seed'] for candidate in document['candidates']],
        expected_seeds,
    )
    self.assertEqual(
        [candidate['completion_token_ids'][0] for candidate in document['candidates']],
        [seed % 10000 for seed in expected_seeds],
    )
    self.assertEqual(
        [call for lane in lanes for call in lane.calls],
        [
            (expected_seeds[0], 1),
            (expected_seeds[4], 1),
            (expected_seeds[1], 1),
            (expected_seeds[5], 1),
            (expected_seeds[2], 1),
            (expected_seeds[3], 1),
        ],
    )
    self.assertEqual(_FakeImage.copy_count, 6)

  def test_scalar_lane_models_receive_independent_processors(self):
    model = object()
    processors = [object(), object()]
    fake_devices = [object(), object()]
    fake_state = {'weight': np.asarray([1.0])}
    merged_models = [object(), object()]
    with (
        mock.patch.object(evaluator.jax, 'local_devices', return_value=fake_devices),
        mock.patch.object(evaluator.nnx, 'graphdef', return_value='graph'),
        mock.patch.object(evaluator.nnx, 'state', return_value=fake_state),
        mock.patch.object(evaluator.jax, 'device_put', side_effect=lambda state, _: state),
        mock.patch.object(evaluator.nnx, 'merge', side_effect=merged_models),
        mock.patch.object(evaluator, '_block_until_ready'),
        mock.patch.object(
            evaluator.qwen3vl_vanilla_rollout,
            'Qwen3VLVanillaRollout',
            side_effect=lambda model, processor, cache_config_or_size: (
                types.SimpleNamespace(
                    model=lambda: model,
                    processor=processor,
                    cache_size=cache_config_or_size,
                )
            ),
        ),
        mock.patch.object(evaluator.jax.sharding, 'SingleDeviceSharding'),
    ):
      rollouts, devices = evaluator._create_scalar_rollout_lanes(
          model,
          processors[0],
          cache_size=1536,
          lane_count=2,
          lane_processors=processors,
      )
    self.assertEqual(devices, fake_devices)
    self.assertIs(rollouts[0].processor, processors[0])
    self.assertIs(rollouts[1].processor, processors[1])

  def test_scalar_lanes_reject_tensor_candidate_batching(self):
    with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
      evaluator._evaluate_document(
          rollouts=[_FakeScalarLane(0), _FakeScalarLane(1)],
          rollout_config=evaluator._make_rollout_config(types.SimpleNamespace(
              max_new_tokens=128,
              prompt_length=768,
              temperature=1.0,
              top_p=0.95,
          )),
          processor=_FakeProcessor(),
          item={
              'query': 'value?',
              'label': ['100'],
              'human_or_machine': 0,
              'image': _FakeImage(),
          },
          doc_id=0,
          checkpoint_step=1760,
          num_candidates=2,
          image_size=512,
          candidate_batch_size=2,
      )

  def test_row_seed_sampling_matches_individual_candidate_sampling(self):
    sampler = object.__new__(sampler_lib.Qwen3VLSampler)
    logits = jnp.asarray([
        [[0.1, 0.7, -0.2, 0.4]],
        [[0.5, -0.1, 0.2, 0.9]],
        [[-0.3, 0.8, 0.6, 0.0]],
    ])
    seeds = [17, 23, 29]
    row_keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds))
    batched, _ = sampler._sample_token(
        logits, 'top_p', 1.0, 0.95, None, None, row_keys, 4
    )
    individual = []
    for row, seed in enumerate(seeds):
      token, _ = sampler._sample_token(
          logits[row:row + 1],
          'top_p',
          1.0,
          0.95,
          None,
          None,
          jax.random.PRNGKey(seed),
          4,
      )
      individual.append(int(token[0]))
    self.assertEqual(np.asarray(batched).tolist(), individual)

  def test_system_prompt_matches_grpo_default(self):
    self.assertEqual(evaluator.SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT)

  def test_launcher_wires_batching_and_enables_cpu_autokill(self):
    launcher = (
        _REPO_ROOT / 'scripts' / 'run_eval_chartqa_vanilla_passk.sh'
    ).read_text()
    watchdog = (
        _REPO_ROOT / 'scripts' / 'eval_resource_watchdog.sh'
    ).read_text()
    self.assertIn('CANDIDATE_BATCH_SIZE="${CANDIDATE_BATCH_SIZE:-1}"', launcher)
    self.assertIn("--candidate-batch-size '${CANDIDATE_BATCH_SIZE}'", launcher)
    self.assertIn('SCALAR_ROLLOUT_LANES="${SCALAR_ROLLOUT_LANES:-4}"', launcher)
    self.assertIn("--scalar-rollout-lanes '${SCALAR_ROLLOUT_LANES}'", launcher)
    self.assertIn('ROLLOUT_ENGINE="${ROLLOUT_ENGINE:-vanilla}"', launcher)
    self.assertIn('vLLM is unsupported', launcher)
    self.assertNotIn('qwen3vl8b_vero_gpu256', launcher)
    self.assertNotIn('gs://rebecca_central1', launcher)
    self.assertIn(
        'trained evaluation requires explicit CHECKPOINT_DIR and CHECKPOINT_STEPS',
        launcher,
    )
    self.assertIn(
        'GCS_OUTPUT="${GCS_OUTPUT:-${GCS_BUCKET%/}/lmms_eval/$RUN_NAME}"',
        launcher,
    )
    self.assertIn('CANDIDATE_SEED_STEP="${CANDIDATE_SEED_STEP:-0}"', launcher)
    self.assertIn("--candidate-seed-step '${CANDIDATE_SEED_STEP}'", launcher)
    self.assertIn('coordination_loop', launcher)
    self.assertIn("FAILURE-'\"\\$WID\"", launcher)
    self.assertIn('EVAL_MONITOR_ENABLED="${EVAL_MONITOR_ENABLED:-0}"', launcher)
    self.assertNotIn('TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS', launcher)
    self.assertIn("--rollout-engine '${ROLLOUT_ENGINE}'", launcher)
    self.assertIn('EVALUATE_BASE_MODEL="${EVALUATE_BASE_MODEL:-0}"', launcher)
    self.assertIn(
        'base-model evaluation requires CHECKPOINT_STEPS=0', launcher
    )
    self.assertIn("BASE_MODEL_ARG='--base-model-only'", launcher)
    self.assertIn(r'\$BASE_MODEL_ARG', launcher)
    self.assertIn('! sudo fuser /tmp/libtpu_lockfile', launcher)
    self.assertIn('sudo rm -f /tmp/libtpu_lockfile', launcher)
    self.assertIn('EVAL_WORKER_TARGET="${EVAL_WORKER_TARGET:-all}"', launcher)
    self.assertIn('default_eval_worker_count="$NUM_WORKERS"', launcher)
    self.assertIn(
        'EVAL_WORKER_COUNT="${EVAL_WORKER_COUNT:-$default_eval_worker_count}"',
        launcher,
    )
    self.assertIn(
        'EVAL_WORKER_INDEX_OFFSET="${EVAL_WORKER_INDEX_OFFSET:-$default_eval_worker_offset}"',
        launcher,
    )
    self.assertIn('LOGICAL_WID=', launcher)
    self.assertIn(r'--worker-index "\$LOGICAL_WID"', launcher)
    self.assertIn("--worker-count '${EVAL_WORKER_COUNT}'", launcher)
    self.assertIn('--worker="$EVAL_WORKER_TARGET"', launcher)
    self.assertIn('EVAL_CPU_KILL_PCT="${EVAL_CPU_KILL_PCT:-95}"', launcher)
    self.assertIn('CPU_KILL_PCT="${EVAL_CPU_KILL_PCT:-95}"', watchdog)


if __name__ == '__main__':
  unittest.main()
