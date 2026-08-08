from __future__ import annotations

import numpy as np
from PIL import Image

from qwen3vl import chartqa_passk
from qwen3vl.token_shift import trajectories


class _Tokenizer:
  padding_side = 'right'


class _Processor:
  def __init__(self):
    self.tokenizer = _Tokenizer()
    self.padding_side_during_call = None

  def __call__(self, **kwargs):
    self.padding_side_during_call = self.tokenizer.padding_side
    assert kwargs == {
        'text': ['prompt'],
        'images': ['image'],
        'max_length': 4,
        'padding': 'max_length',
        'truncation': False,
        'return_tensors': None,
    }
    return {'input_ids': [[0, 1, 2, 3]]}


def test_import_prompt_tokenization_is_cpu_only_and_restores_padding() -> None:
  processor = _Processor()
  observed = trajectories._encode_prompt_token_ids(
      processor, 'prompt', 'image', prompt_length=4
  )
  np.testing.assert_array_equal(observed, [0, 1, 2, 3])
  assert observed.dtype == np.int32
  assert processor.padding_side_during_call == 'left'
  assert processor.tokenizer.padding_side == 'right'


class _ChartQATokenizer:
  padding_side = 'right'

  def decode(self, token_ids, **kwargs):
    del token_ids, kwargs
    return '<answer>14</answer>'


class _ChartQAProcessor:
  def __init__(self):
    self.tokenizer = _ChartQATokenizer()

  def apply_chat_template(self, conversation, **kwargs):
    assert kwargs == {'tokenize': False, 'add_generation_prompt': True}
    return f"prompt:{conversation[1]['content'][1]['text']}"

  def __call__(self, **kwargs):
    assert kwargs['max_length'] == 4
    assert kwargs['padding'] == 'max_length'
    assert kwargs['truncation'] is False
    return {'input_ids': [[0, 1, 2, 3]]}


def test_import_chartqa_reproduces_complete_document_candidate_grid() -> None:
  processor = _ChartQAProcessor()
  image = Image.new('RGB', (8, 8), color='white')
  dataset = [
      {
          'image': image,
          'query': f'question-{doc_id}',
          'label': ['14'],
          'human_or_machine': doc_id,
      }
      for doc_id in range(2)
  ]
  documents = []
  for doc_id, row in enumerate(dataset):
    correct = [True] * 4
    documents.append({
        'task': 'chartqa',
        'checkpoint_step': 222,
        'evaluation_fingerprint': 'shared',
        'doc_id': doc_id,
        'split': 'human' if doc_id == 0 else 'augmented',
        'question': row['query'],
        'labels': ['14'],
        'answers': ['14'],
        'prompt': f'prompt:{row["query"]}',
        'left_padded_prompt_token_ids': [0, 1, 2, 3],
        'metrics': chartqa_passk.document_metrics(correct, correct),
        'candidates': [
            {
                'candidate_index': candidate_index,
                'trajectory_id': f'{doc_id}_{candidate_index}',
                'seed': candidate_index + 100,
                'text': '<answer>14</answer>',
                'completion_token_ids': [candidate_index + 1],
                'token_count': 1,
                'terminated': True,
                'truncated': False,
                'standard_correct': True,
                'train_strict_correct': True,
            }
            for candidate_index in range(4)
        ],
    })

  normalized, manifest = trajectories.import_chartqa_trajectories(
      documents,
      dataset,
      processor,
      object(),
      prompt_length=4,
      image_size=8,
      expected_rows=2,
      expected_source_id_hash=trajectories.source_ids_hash([0, 1]),
  )

  assert len(normalized) == 8
  assert [row['doc_id'] for row in normalized] == list(range(8))
  assert {(row['source_doc_id'], row['candidate_index']) for row in normalized} == {
      (doc_id, candidate_index)
      for doc_id in range(2)
      for candidate_index in range(4)
  }
  assert manifest['num_documents'] == 2
  assert manifest['num_trajectories'] == 8
  assert manifest['num_tokens'] == 8
  assert manifest['relaxed_score_mean'] == 1.0
  assert manifest['strict_score_mean'] == 1.0


def test_chartqa_reference_scorer_preserves_pre_lmms_percent_semantics() -> None:
  relaxed, strict = trajectories.score_chartqa_reference_completions(
      ['<answer>3</answer>'], ['0.03']
  )

  assert relaxed == [False]
  assert strict == [False]
