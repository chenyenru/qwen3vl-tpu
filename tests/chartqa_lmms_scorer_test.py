"""Golden tests for the bundled lmms-eval ChartQA scoring contract."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

from qwen3vl import chartqa_passk


_VENDOR_EXTRACTOR_PATH = (
    Path(__file__).resolve().parents[1]
    / 'vendor'
    / 'tpu-vero-eval'
    / 'lmms_eval'
    / 'tasks'
    / '_task_utils'
    / 'answer_extraction.py'
)


def _load_vendor_extractor():
  spec = importlib.util.spec_from_file_location(
      '_pinned_lmms_answer_extraction', _VENDOR_EXTRACTOR_PATH
  )
  if spec is None or spec.loader is None:
    raise RuntimeError(f'cannot load bundled extractor: {_VENDOR_EXTRACTOR_PATH}')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module.extract_final_answer


class ChartQaLmmsScorerTest(unittest.TestCase):

  def test_final_answer_extraction_matches_bundled_lmms_goldens(self):
    vendor_extract = _load_vendor_extractor()
    cases = (
        (
            r'<think>Try 10.</think>The final value is \boxed{\text{42}}.',
            '42',
        ),
        (r'\text{North America}', 'North America'),
        (
            '<think>The chart shows 19.</think>'
            '<answer>  19.5%  </answer> ignored trailing text',
            '19.5%',
        ),
        (
            r'First guess: \boxed{10}. Revised answer: \boxed{12}.',
            '12',
        ),
    )
    for response, expected in cases:
      with self.subTest(response=response):
        self.assertEqual(vendor_extract(response), expected)
        self.assertEqual(
            chartqa_passk.extract_lmms_final_answer(response), expected
        )

  def test_relaxed_uses_lmms_extraction_but_strict_uses_training_extraction(self):
    relaxed, strict = chartqa_passk.score_completions(
        [
            r'Reasoning only. Final: \boxed{\text{North America}}.',
            '<think>Reasoning.</think><answer>North America</answer>',
        ],
        ['North America'],
    )
    self.assertEqual(relaxed, [True, True])
    self.assertEqual(strict, [False, True])

  def test_metric_semantics_records_extractor_change(self):
    self.assertEqual(
        chartqa_passk.METRIC_SEMANTICS,
        'chartqa_codex_unbiased_lmms_relaxed_v3',
    )


if __name__ == '__main__':
  unittest.main()
