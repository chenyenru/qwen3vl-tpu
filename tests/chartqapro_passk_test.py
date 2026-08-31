from __future__ import annotations

import pytest

pytest.importorskip('torch')

from qwen3vl import chartqapro_passk


class _Processor:
  def apply_chat_template(self, messages, **kwargs):
    assert kwargs == {'tokenize': False, 'add_generation_prompt': True}
    assert len(messages) == 1 and messages[0]['role'] == 'user'
    return 'rendered'


def test_chartqapro_prompt_is_user_only() -> None:
  assert chartqapro_passk.render_prompt(_Processor(), 'question') == 'rendered'


def test_chartqapro_document_metrics_separate_fractional_and_full_correct() -> None:
  observed = chartqapro_passk.document_metrics([1.0, 0.5, 0.0, 1.0])
  assert observed['relaxed_overall'] == 0.625
  assert observed['pass@1'] == 0.5
  assert observed['pass@3'] == 1.0
