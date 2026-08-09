# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the VERO free-response reward contract."""

from __future__ import annotations

import pytest

from qwen3vl.reward_fn import vero


def _completion(answer: str, think: str = 'reasoning') -> str:
  return f'<think>{think}</think><answer>{answer}</answer>'


def test_single_nonempty_box_gets_full_format_and_accuracy():
  accuracy, formatting = vero.score(
      [_completion(r'\boxed{December}')],
      ['december'],
      ['string_match'],
  )
  assert accuracy == [1.0]
  assert formatting == [1.0]


@pytest.mark.parametrize(
    ('answer', 'expected_accuracy'),
    [
        ('December', 1.0),
        (r'\boxed{wrong} and \boxed{December}', 1.0),
        (r'\boxed{}', 0.0),
    ],
)
def test_missing_multiple_or_empty_boxes_get_half_format(
    answer: str, expected_accuracy: float
):
  accuracy, formatting = vero.score(
      [_completion(answer)], ['December'], ['string_match']
  )
  assert accuracy == [expected_accuracy]
  assert formatting == [0.5]


def test_accuracy_uses_last_boxed_payload():
  accuracy, formatting = vero.score(
      [
          _completion(r'first \boxed{December}; final \boxed{January}'),
          _completion(r'first \boxed{December}; final \boxed{January}'),
      ],
      ['January', 'December'],
      ['string_match', 'string_match'],
  )
  assert accuracy == [1.0, 0.0]
  assert formatting == [0.5, 0.5]


@pytest.mark.parametrize(
    'completion',
    [
        r'\boxed{42}',
        '<think></think><answer>\\boxed{42}</answer>',
        '<think>reasoning</think><answer></answer>',
        '<think>one</think><think>two</think><answer>\\boxed{42}</answer>',
        ' <think>reasoning</think><answer>\\boxed{42}</answer>',
        '<think>reasoning</think><answer>\\boxed{42}</answer> trailing',
    ],
)
def test_invalid_markup_gates_correct_accuracy_to_zero(completion: str):
  accuracy, formatting = vero.score(
      [completion], ['42'], ['numeric'], tolerances=[None]
  )
  assert accuracy == [0.0]
  assert formatting == [0.0]


def test_string_match_uses_vero_normalization():
  accuracy, formatting = vero.score(
      [_completion(r'\boxed{The Café’s Revenue: 1,000.0}')],
      ["cafe's revenue 1000"],
      ['string_match'],
  )
  assert accuracy == [1.0]
  assert formatting == [1.0]


def test_boxed_text_wrapper_is_removed():
  accuracy, formatting = vero.score(
      [_completion(r'\boxed{\text{The December}}')],
      ['December'],
      ['string_match'],
  )
  assert accuracy == [1.0]
  assert formatting == [1.0]


def test_singleton_list_and_tuple_labels_match_runner_shape():
  accuracy, formatting = vero.score(
      [
          _completion(r'\boxed{December}'),
          _completion(r'\boxed{42}'),
      ],
      [['December'], ('42',)],
      ['string_match', 'numeric'],
  )
  assert accuracy == [1.0, 1.0]
  assert formatting == [1.0, 1.0]


def test_any_acceptable_label_can_match_and_empty_labels_fail_closed():
  accuracy, formatting = vero.score(
      [
          _completion(r'\boxed{December}'),
          _completion(r'\boxed{42}'),
          _completion(r'\boxed{December}'),
      ],
      [
          ['January', 'December'],
          ('41', '42'),
          [],
      ],
      ['string_match', 'numeric', 'string_match'],
  )
  assert accuracy == [1.0, 1.0, 0.0]
  assert formatting == [1.0, 1.0, 1.0]


def test_numeric_without_tolerance_uses_math_verify_equivalence():
  accuracy, formatting = vero.score(
      [_completion(r'\boxed{\frac{1}{2}}')],
      ['0.5'],
      ['numeric'],
  )
  assert accuracy == [1.0]
  assert formatting == [1.0]


def test_numeric_relative_tolerance_uses_gold_as_denominator():
  accuracy, _ = vero.score(
      [
          _completion(r'\boxed{105}'),
          _completion(r'\boxed{105.1}'),
      ],
      ['100', '100'],
      ['numeric', 'numeric'],
      tolerances=[0.05, 0.05],
  )
  assert accuracy == [1.0, 0.0]


def test_numeric_tolerance_is_absolute_for_near_zero_gold():
  accuracy, _ = vero.score(
      [
          _completion(r'\boxed{0.04}'),
          _completion(r'\boxed{0.06}'),
      ],
      ['0', '0'],
      ['numeric', 'numeric'],
      tolerances=[0.05, 0.05],
  )
  assert accuracy == [1.0, 0.0]


def test_invalid_numeric_tolerance_falls_back_to_strict_verification():
  accuracy, _ = vero.score(
      [_completion(r'\boxed{1}'), _completion(r'\boxed{2}')],
      ['1', '1'],
      ['numeric', 'numeric'],
      tolerances=['invalid', -0.1],
  )
  assert accuracy == [1.0, 0.0]


def test_malformed_bracket_box_matches_vero_accuracy_fallback():
  accuracy, formatting = vero.score(
      [_completion(r'\boxed[42]')],
      ['42'],
      ['numeric'],
  )
  assert accuracy == [1.0]
  assert formatting == [0.5]


def test_rejects_misaligned_batches_and_non_free_response_types():
  with pytest.raises(ValueError, match='equal lengths'):
    vero.score([], ['answer'], [])
  with pytest.raises(ValueError, match='free-response reward_type'):
    vero.score([_completion(r'\boxed{A}')], ['A'], ['multiple_choice'])
