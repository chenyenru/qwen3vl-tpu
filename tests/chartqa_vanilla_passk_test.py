"""Tests for the resumable vanilla ChartQA pass@k evaluator."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from qwen3vl import chartqa_passk
from qwen3vl.rollout import qwen3vl_vanilla_rollout


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / 'scripts' / 'eval_chartqa_vanilla_passk.py'
_SPEC = importlib.util.spec_from_file_location('vanilla_passk_script', _SCRIPT_PATH)
evaluator = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(evaluator)


class _FakeImage:
  def convert(self, mode):
    self.convert_mode = mode
    return self

  def resize(self, size):
    self.resize_size = size
    return self


class _FakeProcessor:
  def apply_chat_template(self, messages, tokenize, add_generation_prompt):
    assert not tokenize
    assert add_generation_prompt
    return f'{messages[0]["content"]}|{messages[1]["content"][1]["text"]}'


class _FakeRollout:
  def __init__(self):
    self.seeds = []

  def pad_id(self):
    return 0

  def eos_id(self):
    return 2

  def generate(self, prompts, rollout_config, images):
    self.seeds.append(int(rollout_config.seed))
    index = len(self.seeds) - 1
    text = '<answer>100</answer>' if index == 0 else '<answer>104</answer>'
    return qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput(
        text=[text],
        logits=None,
        tokens=[np.asarray([10 + index, 11 + index], dtype=np.int32)],
        left_padded_prompt_tokens=np.ones(
            (1, rollout_config.max_prompt_length), dtype=np.int32
        ),
        logprobs=None,
        prompt_seq_len=rollout_config.max_prompt_length,
        terminated=[index == 0],
    )


class ChartQAPassKHelpersTest(unittest.TestCase):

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

  def test_pass_at_k_matches_known_values(self):
    self.assertEqual(chartqa_passk.calculate_pass_at_k(64, 0, 64), 0.0)
    self.assertEqual(chartqa_passk.calculate_pass_at_k(64, 1, 64), 1.0)
    self.assertAlmostEqual(
        chartqa_passk.calculate_pass_at_k(64, 1, 1), 1 / 64
    )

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
    class _FakeManager:
      def item_metadata(self, step):
        self.metadata_step = step
        return types.SimpleNamespace(
            tree={'model': {}, 'optimizer': {}, 'total_updates': {}}
        )

      def restore(self, step, args):
        self.restore_step = step
        self.restore_args = args
        return {'model': {'weight': np.asarray([3.0, 4.0])}}

    manager = _FakeManager()
    restored = evaluator._restore_model_state(
        manager,
        7,
        {'weight': np.zeros(2, dtype=np.float32)},
    )
    self.assertEqual(manager.metadata_step, 7)
    self.assertEqual(manager.restore_step, 7)
    self.assertEqual(set(manager.restore_args.item), {'model'})
    self.assertTrue(manager.restore_args.partial_restore)
    self.assertEqual(set(restored), {'weight'})
    np.testing.assert_array_equal(restored['weight'], [3.0, 4.0])

  def test_completed_shard_is_retry_safe(self):
    with mock.patch.object(evaluator, '_gcs_exists', return_value=True):
      evaluator._evaluate_shard(
          args=types.SimpleNamespace(gcs_output='gs://test', total_shards=256),
          dataset=None,
          rollout=None,
          rollout_config=None,
          processor=None,
          checkpoint_step=224,
          shard_id=3,
          local_root=Path('/unused'),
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

  def test_system_prompt_matches_grpo_example_default(self):
    tree = ast.parse((_REPO_ROOT / 'qwen3vl' / 'grpo_example.py').read_text())
    expected = None
    for node in tree.body:
      if isinstance(node, ast.Assign) and any(
          isinstance(target, ast.Name) and target.id == 'SYSTEM_PROMPT'
          for target in node.targets
      ):
        expected = ast.literal_eval(node.value.args[1])
        break
    self.assertIsNotNone(expected)
    self.assertEqual(evaluator.SYSTEM_PROMPT, expected)


if __name__ == '__main__':
  unittest.main()
