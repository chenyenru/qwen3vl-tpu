"""Tests for Qwen rollout stop-token construction."""

from types import SimpleNamespace

import pytest

from qwen3vl.grpo import runtime


def test_qwen_stop_tokens_include_endoftext_and_im_end() -> None:
  processor = SimpleNamespace(
      tokenizer=SimpleNamespace(eos_token_id=151643)
  )

  assert runtime.qwen_stop_token_ids(processor) == [151643, 151645]


def test_qwen_stop_tokens_preserve_tokenizer_eos_without_duplicates() -> None:
  processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=99))

  assert runtime.qwen_stop_token_ids(processor) == [99, 151643, 151645]


def test_multi_host_vanilla_rejects_persistent_compilation_cache() -> None:
  with pytest.raises(RuntimeError, match='JAX_ENABLE_COMPILATION_CACHE=false'):
    runtime.validate_compilation_cache_safety(
        rollout_engine='vanilla',
        process_count=16,
        compilation_cache_enabled=True,
    )


@pytest.mark.parametrize(
    ('rollout_engine', 'process_count'),
    [
        ('unknown', 16),
        ('vanilla', 0),
    ],
)
def test_invalid_compilation_cache_guard_inputs_are_rejected(
    rollout_engine: str,
    process_count: int,
) -> None:
  with pytest.raises(ValueError):
    runtime.validate_compilation_cache_safety(
        rollout_engine=rollout_engine,
        process_count=process_count,
        compilation_cache_enabled=False,
    )


@pytest.mark.parametrize(
    ('rollout_engine', 'process_count', 'compilation_cache_enabled'),
    [
        ('vanilla', 16, False),
        ('vanilla', 1, True),
        ('vllm', 16, True),
    ],
)
def test_safe_compilation_cache_combinations_are_accepted(
    rollout_engine: str,
    process_count: int,
    compilation_cache_enabled: bool,
) -> None:
  runtime.validate_compilation_cache_safety(
      rollout_engine=rollout_engine,
      process_count=process_count,
      compilation_cache_enabled=compilation_cache_enabled,
  )
