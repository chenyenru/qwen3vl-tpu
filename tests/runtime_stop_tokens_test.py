"""Tests for Qwen rollout stop-token construction."""

import json
from types import SimpleNamespace

from PIL import Image
import pytest
from tunix.rl.rollout import base_rollout

from qwen3vl.grpo import runtime
from qwen3vl import replay_rollout_chunk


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
        pytest.param(
            'vllm',
            16,
            True,
            marks=pytest.mark.unsupported_vllm,
        ),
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


def test_rollout_dump_round_trips_text_and_multi_image_rows(
    tmp_path, monkeypatch
) -> None:
  monkeypatch.setenv('QWEN3VL_DUMP_ROLLOUT_INPUTS', str(tmp_path))
  monkeypatch.setattr(runtime.jax, 'process_index', lambda: 3)
  rollout = SimpleNamespace(effective_seed=lambda seed: seed + 100)
  rollout_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=8,
      max_prompt_length=16,
      temperature=0.9,
      top_p=0.95,
      seed=7,
  )
  images = [
      [],
      [
          Image.new('RGB', (2, 2), color='red'),
          Image.new('RGB', (2, 2), color='blue'),
      ],
  ]

  dump_path = runtime._dump_rollout_inputs(
      rollout=rollout,
      prompts=['text only', 'two images'],
      images=images,
      rollout_config=rollout_config,
      step=4,
      chunk_index=1,
      num_splits=3,
  )

  assert dump_path is not None
  payload = json.loads(dump_path.read_text())
  assert payload['schema_version'] == 1
  assert payload['seed_scope'] == 'effective_process_chunk'
  assert payload['seed'] == 107
  assert payload['outer_chunk'] == '2/3'
  assert payload['image_files'][0] == []
  assert len(payload['image_files'][1]) == 2
  loaded_payload, loaded_images = replay_rollout_chunk._load_dump(dump_path)
  assert loaded_payload == payload
  assert [len(row) for row in loaded_images] == [0, 2]
