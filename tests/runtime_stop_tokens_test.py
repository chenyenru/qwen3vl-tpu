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


def test_multi_host_vanilla_rejects_shared_persistent_compilation_cache() -> None:
  with pytest.raises(RuntimeError, match='process-isolated'):
    runtime.validate_compilation_cache_safety(
        rollout_engine='vanilla',
        process_count=16,
        compilation_cache_enabled=True,
    )


def test_multi_host_vanilla_accepts_matching_process_isolated_cache() -> None:
  runtime.validate_compilation_cache_safety(
      rollout_engine='vanilla',
      process_count=16,
      process_index=7,
      compilation_cache_enabled=True,
      process_isolated=True,
      cache_dir='/mnt/disks/localssd/cache/fingerprint/process-07',
  )


@pytest.mark.parametrize(
    'cache_dir',
    [
        '/mnt/disks/localssd/cache/fingerprint/process-00',
        '/mnt/disks/localssd/cache/fingerprint/process-7',
        '/mnt/disks/localssd/cache/fingerprint/shared',
        '/mnt/disks/localssd/process-07/fingerprint/shared',
    ],
)
def test_multi_host_vanilla_rejects_wrong_isolated_cache_path(
    cache_dir: str,
) -> None:
  with pytest.raises(RuntimeError, match='process-07'):
    runtime.validate_compilation_cache_safety(
        rollout_engine='vanilla',
        process_count=16,
        process_index=7,
        compilation_cache_enabled=True,
        process_isolated=True,
        cache_dir=cache_dir,
    )


@pytest.mark.parametrize(
    ('rollout_engine', 'process_count', 'process_index'),
    [
        ('unknown', 16, 0),
        ('vanilla', 0, 0),
        ('vanilla', 16, 16),
    ],
)
def test_invalid_compilation_cache_guard_inputs_are_rejected(
    rollout_engine: str,
    process_count: int,
    process_index: int,
) -> None:
  with pytest.raises(ValueError):
    runtime.validate_compilation_cache_safety(
        rollout_engine=rollout_engine,
        process_count=process_count,
        process_index=process_index,
        compilation_cache_enabled=False,
    )


@pytest.mark.parametrize(
    ('rollout_engine', 'process_count', 'compilation_cache_enabled'),
    [
        ('vanilla', 16, False),
        ('vanilla', 1, True),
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
