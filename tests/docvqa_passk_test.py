"""CPU contracts for DocVQA pass@64 scoring and evaluator adaptation."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import types
import unittest

import numpy as np
from PIL import Image

from qwen3vl import docvqa_passk
from qwen3vl.rollout import qwen3vl_vanilla_rollout


_SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/eval_chartqa_vanilla_passk.py'
_SPEC = importlib.util.spec_from_file_location('docvqa_evaluator', _SCRIPT)
evaluator = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(evaluator)


class _Image:
  def convert(self, _mode):
    return self

  def resize(self, size):
    self.size = size
    return self


class _Processor:
  def apply_chat_template(self, messages, tokenize, add_generation_prompt):
    assert not tokenize and add_generation_prompt
    return f'{messages[0]["content"]}|{messages[1]["content"][1]["text"]}'


class _Rollout:
  def pad_id(self):
    return 0

  def eos_id(self):
    return 2

  def generate(self, prompts, rollout_config, images, row_seeds=None):
    del images, row_seeds
    answers = ['<think>x</think><answer>hello world</answer>', '<answer>no</answer>']
    return qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput(
        text=answers[:len(prompts)], logits=None,
        tokens=[np.asarray([10, 11], dtype=np.int32) for _ in prompts],
        left_padded_prompt_tokens=np.ones(
            (len(prompts), rollout_config.max_prompt_length), dtype=np.int32
        ),
        logprobs=None, prompt_seq_len=rollout_config.max_prompt_length,
        terminated=[True] * len(prompts),
    )


class DocVQAPassKTest(unittest.TestCase):

  def test_high_resolution_resize_preserves_document_aspect_ratio(self):
    image = _Image()
    image.size = (2257, 1764)
    prepared = evaluator._prepare_image(image, 512, image_long_edge=1280)
    self.assertIs(prepared, image)
    self.assertEqual(image.size, (1280, 992))

  def test_prepare_image_decodes_bytes_and_huggingface_image_records(self):
    encoded = io.BytesIO()
    Image.new('RGBA', (13, 7), (10, 20, 30, 40)).save(encoded, format='PNG')
    payload = encoded.getvalue()
    for value in (payload, memoryview(payload), {'bytes': payload, 'path': None}):
      prepared = evaluator._prepare_image(value, 0)
      self.assertEqual(prepared.mode, 'RGB')
      self.assertEqual(prepared.size, (13, 7))

  def test_prepare_image_rejects_empty_huggingface_image_record(self):
    with self.assertRaisesRegex(TypeError, 'bytes or path'):
      evaluator._prepare_image({'bytes': None, 'path': None}, 0)

  def test_official_anls_normalization_threshold_and_tags(self):
    self.assertEqual(
        docvqa_passk.anls_score('<answer>  HELLO   world </answer>', ['hello world']),
        1.0,
    )
    self.assertAlmostEqual(docvqa_passk.anls_score('helo', ['hello']), 0.8)
    self.assertEqual(docvqa_passk.anls_score('x', ['hello']), 0.0)

  def test_metrics_average_candidate_subsets_without_order_bias(self):
    metrics = docvqa_passk.document_metrics([0.0, 0.8, 1.0])
    self.assertAlmostEqual(metrics['anls'], 0.6)
    self.assertAlmostEqual(metrics['anls@1'], 0.6)
    self.assertAlmostEqual(
        docvqa_passk.expected_best_at_k([0.0, 0.8, 1.0], 2), 14 / 15
    )
    self.assertEqual(metrics['anls@3'], 1.0)
    self.assertAlmostEqual(metrics['pass@1'], 2 / 3)
    self.assertEqual(metrics['pass@3'], 1.0)
    reversed_metrics = docvqa_passk.document_metrics([1.0, 0.8, 0.0])
    self.assertEqual(metrics, reversed_metrics)

  def test_shard_merge_equals_unsplit_document_aggregation(self):
    documents = []
    for doc_id, score in enumerate((0.0, 0.8, 1.0)):
      documents.append({
          'doc_id': doc_id,
          'metrics': docvqa_passk.document_metrics([score]),
          'candidates': [{
              'token_count': doc_id + 1,
              'terminated': doc_id != 0,
              'truncated': doc_id == 0,
          }],
      })
    unsplit = docvqa_passk.aggregate_documents(documents)
    summaries = []
    for chunk in (documents[:1], documents[1:]):
      summary = docvqa_passk.aggregate_documents(chunk)
      summary['doc_ids'] = [document['doc_id'] for document in chunk]
      summaries.append(summary)
    merged = docvqa_passk.merge_aggregate_summaries(summaries)
    self.assertEqual(merged['metrics'], unsplit['metrics'])
    self.assertEqual(merged['completion_tokens'], unsplit['completion_tokens'])

  def test_evaluator_reads_docvqa_schema_and_records_anls(self):
    config = evaluator._make_rollout_config(types.SimpleNamespace(
        max_new_tokens=128, prompt_length=768, temperature=1.0, top_p=0.95
    ))
    document = evaluator._evaluate_document(
        rollout=_Rollout(), rollout_config=config, processor=_Processor(),
        item={
            'question': 'What greeting is shown?',
            'answers': ['hello world'],
            'questionId': 17,
            'image': _Image(),
        },
        doc_id=3, checkpoint_step=224, num_candidates=2, image_size=512,
        candidate_batch_size=2, task='docvqa',
    )
    self.assertEqual(document['question_id'], 17)
    self.assertEqual(document['metrics']['anls@1'], 0.5)
    self.assertEqual(document['metrics']['pass@1'], 0.5)
    self.assertEqual(document['candidates'][0]['parsed_answer'], 'hello world')
    self.assertIn('document image', document['prompt'])


if __name__ == '__main__':
  unittest.main()
