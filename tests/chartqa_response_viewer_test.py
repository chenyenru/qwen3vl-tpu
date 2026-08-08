"""Tests for the ChartQA checkpoint response viewer."""

from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


_SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'view_chartqa_responses.py'
_SPEC = importlib.util.spec_from_file_location('chartqa_response_viewer', _SCRIPT)
viewer = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = viewer
_SPEC.loader.exec_module(viewer)


def _row(doc_id: int, split: str, candidates: list[dict]) -> dict:
  return {
      'checkpoint_step': 224,
      'doc_id': doc_id,
      'split': split,
      'question': f'Question {doc_id}?',
      'labels': [str(doc_id + 10)],
      'prompt': f'prompt {doc_id}',
      'metrics': {},
      'candidates': candidates,
  }


class ResultStoreTest(unittest.TestCase):

  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory()
    self.root = Path(self.temporary.name) / 'run'
    shard = self.root / 'step_0224' / 'shard_00000'
    shard.mkdir(parents=True)
    rows = [
        _row(4, 'human', [{
            'candidate_index': 0,
            'text': '<answer>14</answer>',
            'standard_correct': True,
            'train_strict_correct': True,
            'terminated': True,
            'truncated': False,
            'token_count': 8,
        }]),
        _row(9, 'augmented', [{
            'candidate_index': 0,
            'text': '<answer>wrong</answer>',
            'standard_correct': False,
            'train_strict_correct': False,
            'terminated': False,
            'truncated': True,
            'token_count': 128,
        }]),
    ]
    with (shard / 'results.jsonl').open('w') as stream:
      for row in rows:
        stream.write(json.dumps(row) + '\n')
    (shard / 'summary.json').write_text(json.dumps({
        'rollout_config': {
            'rollout_engine': 'vanilla',
            'max_tokens_to_generate': 128,
            'temperature': 1.0,
            'top_p': 0.95,
            'top_k': None,
        },
    }))
    (shard / '_SUCCESS').write_text('')
    self.store = viewer.ResultStore([self.root])

  def tearDown(self):
    self.temporary.cleanup()

  def test_discovers_checkpoint_and_indexes_document_summaries(self):
    checkpoint = self.store.checkpoints()[0]
    self.assertEqual(checkpoint['step'], 224)
    result = self.store.list_documents(checkpoint['key'])
    self.assertEqual(result['total'], 2)
    self.assertEqual([row['doc_id'] for row in result['documents']], [4, 9])
    self.assertEqual(result['documents'][0]['relaxed_correct'], 1)
    self.assertEqual(result['documents'][1]['truncated'], 1)

  def test_search_split_and_outcome_filters(self):
    key = self.store.checkpoints()[0]['key']
    self.assertEqual(self.store.list_documents(key, query='9')['total'], 1)
    self.assertEqual(
        self.store.list_documents(key, split='human')['documents'][0]['doc_id'],
        4,
    )
    self.assertEqual(
        self.store.list_documents(key, outcome='no_correct')['documents'][0]['doc_id'],
        9,
    )
    self.assertEqual(self.store.list_documents(key, outcome='truncated')['total'], 1)

  def test_seeks_full_selected_row_without_retaining_every_row(self):
    key = self.store.checkpoints()[0]['key']
    document = self.store.get_document(key, 9)
    self.assertEqual(document['labels'], ['19'])
    self.assertEqual(document['candidates'][0]['text'], '<answer>wrong</answer>')
    with self.assertRaisesRegex(KeyError, 'document 100'):
      self.store.get_document(key, 100)

  def test_incomplete_shards_are_not_exposed(self):
    shard = self.root / 'step_0224' / 'shard_00001'
    shard.mkdir()
    (shard / 'results.jsonl').write_text(
        json.dumps(_row(99, 'human', [])) + '\n'
    )
    fresh = viewer.ResultStore([self.root])
    key = fresh.checkpoints()[0]['key']
    self.assertEqual(fresh.list_documents(key)['total'], 2)

  def test_refresh_exposes_newly_completed_shards(self):
    key = self.store.checkpoints()[0]['key']
    self.assertEqual(self.store.list_documents(key)['total'], 2)
    shard = self.root / 'step_0224' / 'shard_00001'
    shard.mkdir()
    (shard / 'results.jsonl').write_text(
        json.dumps(_row(99, 'human', [])) + '\n'
    )
    (shard / '_SUCCESS').write_text('')
    self.assertEqual(self.store.list_documents(key)['total'], 2)
    self.store.clear_index(key)
    self.assertEqual(self.store.list_documents(key)['total'], 3)

  def test_evaluation_inference_config_comes_from_completed_summary(self):
    key = self.store.checkpoints()[0]['key']
    result = self.store.inference_config(key)
    self.assertEqual(
        result['provenance'], 'completed evaluation shard summaries'
    )
    self.assertEqual(result['configuration']['rollout_engine'], 'vanilla')
    self.assertEqual(result['configuration']['max_tokens_to_generate'], 128)


class TrainingRolloutStoreTest(unittest.TestCase):

  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory()
    self.samples = Path(self.temporary.name) / 'run' / 'samples'
    self.samples.mkdir(parents=True)
    image_bytes = b'\x89PNG\r\n\x1a\nviewer-test-image'
    image_digest = hashlib.sha256(image_bytes).hexdigest()
    image_path = Path(self.temporary.name) / 'images' / 'chart.png'
    image_path.parent.mkdir()
    image_path.write_bytes(image_bytes)
    self.image_manifest = Path(self.temporary.name) / 'manifest.json'
    self.image_manifest.write_text(json.dumps({
        'schema_version': 1,
        'entries': {
            '17': {
                'path': 'images/chart.png',
                'content_type': 'image/png',
                'sha256': image_digest,
                'bytes': len(image_bytes),
            },
        },
    }))
    rows = []
    for step in (1, 2):
      rows.append({
          'run_id': 'training-run',
          'step': step,
          'process_index': 0,
          'process_count': 2,
          'prompt_index': 3,
          'dataset_index': 17,
          'num_generations': 2,
          'question': f'Training question {step}?',
          'label': [f'answer {step}'],
          'prompt': f'prompt {step}',
          'responses': [
              {
                  'generation_index': 0,
                  'text': '<answer>correct</answer>',
                  'answer_reward': 1,
                  'format_reward': 0.1,
                  'reward': 1.1,
              },
              {
                  'generation_index': 1,
                  'text': 'unfinished',
                  'answer_reward': 0,
                  'format_reward': 0,
                  'reward': 0,
              },
          ],
      })
    with (self.samples / 'process_00000.jsonl').open('w') as stream:
      for row in rows:
        stream.write(json.dumps(row) + '\n')
    self.store = viewer.ResultStore(
        training_samples=[self.samples],
        training_image_manifest=self.image_manifest,
        inference_config={
            'rollout_engine': 'vanilla',
            'max_new_tokens': 1024,
            'temperature': 1.0,
            'top_p': 0.95,
            'top_k': None,
        },
    )

  def tearDown(self):
    self.temporary.cleanup()

  def test_discovers_each_training_rollout(self):
    checkpoints = self.store.checkpoints()
    self.assertEqual([item['step'] for item in checkpoints], [1, 2])
    self.assertTrue(all(item['kind'] == 'training' for item in checkpoints))
    self.assertIn('rollout 1', checkpoints[0]['label'])

  def test_training_rows_are_indexed_and_normalized(self):
    key = self.store.checkpoints()[0]['key']
    summary = self.store.list_documents(key)
    self.assertEqual(summary['total'], 1)
    self.assertEqual(summary['documents'][0]['relaxed_correct'], 1)
    self.assertEqual(summary['documents'][0]['source_kind'], 'training')
    document = self.store.get_document(
        key, summary['documents'][0]['doc_id']
    )
    self.assertEqual(document['rollout_step'], 1)
    self.assertEqual(document['process_index'], 0)
    self.assertEqual(document['prompt_index'], 3)
    self.assertEqual(document['dataset_index'], 17)
    self.assertEqual(
        document['image_url'],
        '/api/training-image?dataset_index=17',
    )
    self.assertEqual(document['labels'], ['answer 1'])
    self.assertEqual(document['candidates'][0]['answer_reward'], 1.0)
    self.assertTrue(document['candidates'][0]['standard_correct'])
    self.assertNotIn('token_count', document['candidates'][0])

  def test_training_image_asset_is_resolved_from_verified_manifest(self):
    asset = self.store.get_training_image(17)
    self.assertEqual(asset.content_type, 'image/png')
    self.assertEqual(
        asset.read_verified(), b'\x89PNG\r\n\x1a\nviewer-test-image'
    )
    with self.assertRaisesRegex(KeyError, 'dataset index 99'):
      self.store.get_training_image(99)

  def test_training_image_asset_rejects_post_manifest_tampering(self):
    asset = self.store.get_training_image(17)
    asset.path.write_bytes(b'tampered')
    with self.assertRaisesRegex(ValueError, 'size mismatch'):
      asset.read_verified()

  def test_training_outcome_filter_uses_answer_reward(self):
    key = self.store.checkpoints()[0]['key']
    self.assertEqual(
        self.store.list_documents(key, outcome='relaxed_correct')['total'], 1
    )
    self.assertEqual(
        self.store.list_documents(key, outcome='no_correct')['total'], 0
    )

  def test_reward_histogram_compares_selected_and_full_trajectory(self):
    key = self.store.checkpoints()[0]['key']
    histogram = self.store.reward_histogram(key)
    self.assertEqual(histogram['selected']['num_generations'], 2)
    self.assertEqual(histogram['selected']['counts'], [0, 1, 0])
    self.assertEqual(histogram['selected']['prompts'], 1)
    self.assertEqual(histogram['selected']['endpoint_fraction'], 0)
    self.assertEqual(histogram['trajectory']['counts'], [0, 2, 0])
    self.assertEqual(histogram['trajectory']['prompts'], 2)
    self.assertEqual(histogram['trajectory']['rollout_count'], 2)
    self.assertEqual(histogram['selected']['effective_group_count'], 1)
    self.assertEqual(histogram['selected']['effective_group_fraction'], 1)
    answer = histogram['rewards']['answer']
    self.assertEqual(answer['selected']['counts'], [0, 1, 0])
    formatting = histogram['rewards']['format']
    self.assertEqual(formatting['selected']['counts'], [0, 1, 0])
    self.assertEqual(
        formatting['selected']['effective_group_count'], 1
    )
    self.assertEqual(
        formatting['trajectory']['effective_group_count'], 2
    )

  def test_reward_histogram_does_not_mix_training_runs(self):
    other_samples = Path(self.temporary.name) / 'other-run' / 'samples'
    other_samples.mkdir(parents=True)
    original = json.loads(
        (self.samples / 'process_00000.jsonl').read_text().splitlines()[0]
    )
    original['run_id'] = 'other-training-run'
    with (other_samples / 'process_00000.jsonl').open('w') as stream:
      stream.write(json.dumps(original) + '\n')
    store = viewer.ResultStore(
        training_samples=[self.samples, other_samples]
    )
    key = next(
        item['key']
        for item in store.checkpoints()
        if item['label'].startswith('run ·')
    )
    histogram = store.reward_histogram(key)
    self.assertEqual(histogram['trajectory']['prompts'], 2)
    self.assertEqual(histogram['trajectory']['rollout_count'], 2)

  def test_training_inference_configuration_is_exposed(self):
    key = self.store.checkpoints()[0]['key']
    result = self.store.inference_config(key)
    self.assertEqual(result['kind'], 'training')
    self.assertEqual(result['provenance'], 'explicit run configuration')
    self.assertEqual(result['configuration']['rollout_engine'], 'vanilla')
    self.assertEqual(result['configuration']['max_new_tokens'], 1024)
    self.assertEqual(result['configuration']['num_generations'], 2)


if __name__ == '__main__':
  unittest.main()
