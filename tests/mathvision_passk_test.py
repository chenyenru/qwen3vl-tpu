"""CPU-only MathVision adapter and runner contract tests."""
import importlib.util
from pathlib import Path
import unittest
import types
from unittest import mock

from qwen3vl import mathvision_passk as task


class FakeTokenizer:
  def encode(self, text, **kwargs):
    return list(text)

  def decode(self, tokens, **kwargs):
    return ''.join(tokens)


class MathVisionTest(unittest.TestCase):
  def setUp(self):
    self.tokenizer = mock.patch.object(task, '_tokenizer', FakeTokenizer())
    self.tokenizer.start()
    self.addCleanup(self.tokenizer.stop)

  def test_prompt(self):
    self.assertEqual(task.render_question({
        'question': 'Choose. <image1>', 'options': ['three', 'four']
    }), 'Choose. \nChoices: A. three\nB. four')
    self.assertEqual(task.render_question({
        'question': '<image> Compute 2+2.', 'options': []
    }), 'Compute 2+2.')

  def test_scoring(self):
    cases = [
        ('<think>wrong</think><answer>60</answer>', '60', [], True),
        ('The answer is 61.', '60', [], False),
        (r'\boxed{\frac{1}{2}}', '0.5', [], True),
        ('<answer>B</answer>', 'B', ['3', '4'], True),
        ('<answer>4</answer>', 'B', ['3', '4'], True),
        ('<answer>A</answer>', 'B', ['3', '4'], False),
        ('', 'B', ['3', '4'], False),
    ]
    for prediction, answer, options, expected in cases:
      with self.subTest(prediction=prediction):
        self.assertIs(task.score_completion(prediction, {
            'answer': answer, 'options': options,
        }), expected)

  def test_truncation_matches_vero_helper(self):
    # The active helper uses HF, not its legacy optional tiktoken import.
    with mock.patch.dict('sys.modules', {'tiktoken': types.ModuleType('tiktoken')}):
      module = task._load_module('_task_utils/response_truncation.py')
    with mock.patch.object(module, '_get_hf_tokenizer', return_value=FakeTokenizer()):
      for text in ['short', 'a' * 9000 + 'answer']:
        self.assertEqual(task._truncate_response(text), module.truncate_response_tail_tiktoken(text))

  def test_metrics(self):
    metrics = task.document_metrics([True, False, False, True, False])
    self.assertEqual(metrics['mathvision_standard_eval'], 0.4)
    self.assertAlmostEqual(metrics['pass@1'], 0.4)
    self.assertEqual(metrics['pass@5'], 1.0)
    aggregate = task.aggregate_documents([
        {'doc_id': 0, 'split': 'augmented', 'metrics': metrics, 'candidates': []},
        {'doc_id': 1, 'split': 'augmented', 'metrics': task.document_metrics([False]*5), 'candidates': []},
    ])
    self.assertEqual(aggregate['metrics']['mathvision_standard_eval'], 0.2)

  def test_runner_and_validator_roundtrip(self):
    from chartqa_vanilla_passk_test import evaluator, _FakeRollout, _FakeImage
    from passk_output_validator_test import validator

    class Processor:
      def apply_chat_template(self, messages, **kwargs):
        assert len(messages) == 1 and messages[0]['role'] == 'user'
        return 'user-only prompt'

    config = evaluator.base_rollout.RolloutConfig(
        max_tokens_to_generate=3, max_prompt_length=4, temperature=0.6,
        top_p=1.0, top_k=None,
    )
    document = evaluator._evaluate_document(
        rollout=_FakeRollout(), rollout_config=config, processor=Processor(),
        item={'decoded_image': _FakeImage(), 'question':'Compute.',
              'options':[], 'answer':'100', 'id':'question-0'},
        doc_id=0, checkpoint_step=0, num_candidates=5, image_size=0,
        task='mathvision_test_reasoning', evaluation_fingerprint='test',
    )
    self.assertEqual(document['metrics']['mathvision_standard_eval'], 0.2)
    run = {'task':'mathvision_test_reasoning', 'sampling':{
        'num_candidates':5, 'max_new_tokens':3, 'candidate_seed_step':0,
    }}
    validator._validate_document(document, run=run, step=0, fingerprint='test', doc_id=0)
    args = types.SimpleNamespace(task='mathvision_test_reasoning',
        candidate_seed_step=0, num_candidates=5, max_new_tokens=3)
    evaluator._validate_document_result(document, args=args, checkpoint_step=0,
        doc_id=0, evaluation_fingerprint='test')
    document['candidates'][0]['standard_correct'] = False
    with self.assertRaisesRegex(RuntimeError, 'stale'):
      validator._validate_document(document, run=run, step=0, fingerprint='test', doc_id=0)

  def test_processor_pixel_override(self):
    from chartqa_vanilla_passk_test import evaluator
    processor = types.SimpleNamespace(image_processor=types.SimpleNamespace(
        max_pixels=16777216, size={'longest_edge':16777216,'shortest_edge':65536}))
    evaluator._configure_image_processor(processor, 22000000)
    self.assertEqual(processor.image_processor.max_pixels, 22000000)
    self.assertEqual(processor.image_processor.size['longest_edge'], 22000000)
    self.assertEqual(processor.image_processor.size['shortest_edge'], 65536)


if __name__ == '__main__':
  unittest.main()
