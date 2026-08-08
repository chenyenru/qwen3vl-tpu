from __future__ import annotations

import numpy as np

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
