"""Tests for Qwen rollout stop-token construction."""

from types import SimpleNamespace

from qwen3vl.grpo import runtime


def test_qwen_stop_tokens_include_endoftext_and_im_end() -> None:
  processor = SimpleNamespace(
      tokenizer=SimpleNamespace(eos_token_id=151643)
  )

  assert runtime.qwen_stop_token_ids(processor) == [151643, 151645]


def test_qwen_stop_tokens_preserve_tokenizer_eos_without_duplicates() -> None:
  processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=99))

  assert runtime.qwen_stop_token_ids(processor) == [99, 151643, 151645]
