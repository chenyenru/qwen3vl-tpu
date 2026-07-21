"""Tests for the ChartQA checkpoint response viewer."""

from __future__ import annotations

import importlib.util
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


class TrainingRolloutStoreTest(unittest.TestCase):

  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory()
    self.samples = Path(self.temporary.name) / 'run' / 'samples'
    self.samples.mkdir(parents=True)
    rows = []
    for step in (1, 2):
      rows.append({
          'run_id': 'training-run',
          'step': step,
          'process_index': 0,
          'process_count': 2,
          'prompt_index': 3,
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
    self.store = viewer.ResultStore(training_samples=[self.samples])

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
    self.assertEqual(document['labels'], ['answer 1'])
    self.assertEqual(document['candidates'][0]['answer_reward'], 1.0)
    self.assertTrue(document['candidates'][0]['standard_correct'])
    self.assertNotIn('token_count', document['candidates'][0])

  def test_training_outcome_filter_uses_answer_reward(self):
    key = self.store.checkpoints()[0]['key']
    self.assertEqual(
        self.store.list_documents(key, outcome='relaxed_correct')['total'], 1
    )
    self.assertEqual(
        self.store.list_documents(key, outcome='no_correct')['total'], 0
    )


if __name__ == '__main__':
  unittest.main()
