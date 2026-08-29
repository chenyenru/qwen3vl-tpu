"""Dataset/config invariants for the VERO chart/OCR free-response run."""

from __future__ import annotations

from collections import Counter

import datasets
import numpy as np
from PIL import Image
import pytest

from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib


def _image() -> Image.Image:
  return Image.new('RGB', (12, 8), color='white')


def _vero_row(
    index: int = 0,
    *,
    reward_type: str = 'string_match',
    source: str = 'chartqa_difficulty',
    image=None,
) -> dict:
  return {
      'id': f'row-{index}',
      'data_source': source,
      'prompt': {
          'role': ['user'],
          'content': ['<image>\nWhat is the value?'],
      },
      'ability': 'chart_ocr',
      'reward_model': {'style': 'rule', 'ground_truth': '42'},
      'extra_info': {
          'split': 'train',
          'index': index,
          'domain': 'chart_ocr',
          'answer': '42',
          'question': '<image>\nWhat is the value?',
          'reward_type': reward_type,
          'tolerance': 0.05 if reward_type == 'numeric' else None,
      },
      'image': _image() if image is None else image,
  }


def test_vero_config_parses_epoch_and_pixel_area_cap() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_DATASET_TASK': 'vero_chart_ocr',
      'QWEN3VL_TRAIN_EPOCHS': '3',
      'QWEN3VL_MAX_IMAGE_SIZE': '4096',
      'QWEN3VL_MAX_IMAGE_PIXELS': '16777216',
  })
  assert config.dataset_task == 'vero_chart_ocr'
  assert config.train_epochs == 3
  assert config.max_image_size == 4096
  assert config.max_image_pixels == 16_777_216

  default = config_lib.TrainerConfig.from_env({
      'QWEN3VL_MAX_IMAGE_SIZE': '640',
  })
  assert default.train_epochs == 1
  assert default.max_image_pixels == 640**2

  for env, message in (
      ({'QWEN3VL_TRAIN_EPOCHS': '0'}, 'TRAIN_EPOCHS'),
      ({'QWEN3VL_MAX_IMAGE_PIXELS': '0'}, 'positive'),
  ):
    with pytest.raises(ValueError, match=message):
      config_lib.TrainerConfig.from_env(env)


@pytest.mark.parametrize('reward_type', ['numeric', 'string_match'])
def test_prepare_vero_free_response_preserves_aspect_ratio(
    reward_type: str,
) -> None:
  row = _vero_row(reward_type=reward_type)
  row.update({'sample_weight': 1.0, 'source_index': 7, 'epoch': 2})
  prepared = data_lib.PrepareVeroChartOCR().map(row)
  assert prepared['image'].size == (12, 8)
  assert prepared['question'] == 'What is the value?'
  assert prepared['label'] == ['42']
  assert prepared['reward_type'] == reward_type
  assert prepared['source'] == 'chartqa_difficulty'
  assert prepared['id'] == 'row-0'
  assert prepared['sample_weight'] == 1.0
  assert prepared['source_index'] == 7
  assert prepared['epoch'] == 2


def test_prepare_vero_rejects_multiple_choice() -> None:
  with pytest.raises(ValueError, match='free-response'):
    data_lib.PrepareVeroChartOCR().map(
        _vero_row(reward_type='multiple_choice')
    )


def test_discover_vero_requires_exact_canonical_shard_closure(
    tmp_path,
) -> None:
  for source, count in data_lib.VERO_CHART_OCR_SHARDS_BY_SOURCE.items():
    directory = tmp_path / f'chart_ocr-{source}'
    directory.mkdir()
    for index in range(count):
      (directory / f'train-{index:05d}-of-{count:05d}.parquet').touch()
  files = data_lib.discover_vero_chart_ocr_files(str(tmp_path), 'train')
  assert len(files) == 82

  bad = tmp_path / 'chart_ocr-reachqa' / 'train-00000-of-00011.parquet'
  bad.unlink()
  with pytest.raises(ValueError, match='shard closure'):
    data_lib.discover_vero_chart_ocr_files(str(tmp_path), 'train')


def test_vero_audit_and_selection_happen_before_scheduling(
    monkeypatch,
) -> None:
  rows = [
      _vero_row(0, reward_type='numeric', source='only', image={'bytes': b'x'}),
      _vero_row(
          1, reward_type='string_match', source='only', image={'bytes': b'x'}
      ),
      _vero_row(
          2, reward_type='multiple_choice', source='only', image={'bytes': b'x'}
      ),
  ]
  hf_ds = datasets.Dataset.from_list(rows)
  monkeypatch.setattr(data_lib, 'VERO_CHART_OCR_TRAIN_ROWS', 3)
  monkeypatch.setattr(data_lib, 'VERO_CHART_OCR_SOURCES', frozenset({'only'}))
  monkeypatch.setattr(data_lib, 'VERO_CHART_OCR_REWARD_TYPE_COUNTS', {
      'numeric': 1,
      'string_match': 1,
      'multiple_choice': 1,
  })
  monkeypatch.setattr(data_lib, 'VERO_CHART_OCR_FREE_RESPONSE_ROWS', 2)

  data_lib._validate_vero_chart_ocr_dataset(hf_ds)
  selected = data_lib._select_vero_free_response(hf_ds)
  assert len(selected) == 2
  assert Counter(
      data_lib._nested_struct_field_values(
          selected, 'extra_info', 'reward_type'
      )
  ) == {'numeric': 1, 'string_match': 1}


def test_load_vero_probe_example_by_unique_id(monkeypatch) -> None:
  rows = [_vero_row(0), _vero_row(1, reward_type='numeric')]
  selected = datasets.Dataset.from_list(rows)
  monkeypatch.setattr(
      data_lib, '_load_vero_chart_ocr_dataset', lambda *_: selected
  )

  example = data_lib.load_vero_chart_ocr_example_by_id(
      '/canonical/Vero-600k', 'train', 'row-1'
  )
  assert example['id'] == 'row-1'
  assert example['reward_type'] == 'numeric'

  with pytest.raises(ValueError, match='matches=0'):
    data_lib.load_vero_chart_ocr_example_by_id(
        '/canonical/Vero-600k', 'train', 'missing'
    )


def test_exact_epoch_schedule_covers_every_row_and_only_pads_final_batch(
) -> None:
  rows = [{'value': index} for index in range(5)]
  sources = [
      data_lib.VeroEpochDataSource(
          rows,
          train_epochs=3,
          local_num_prompts=2,
          process_count=2,
          process_index=process_index,
          shuffle_seed=42,
      )
      for process_index in range(2)
  ]
  assert [len(source) for source in sources] == [8, 8]

  rollout_major = [
      sources[process_index][rollout * 2 + local_offset]
      for rollout in range(4)
      for process_index in range(2)
      for local_offset in range(2)
  ]
  real = [row for row in rollout_major if row['sample_weight'] == 1.0]
  padding = [row for row in rollout_major if row['sample_weight'] == 0.0]
  assert len(real) == 15
  assert len(padding) == 1
  assert padding[0]['epoch'] == -1
  for epoch in range(3):
    assert {
        row['source_index'] for row in real if row['epoch'] == epoch
    } == set(range(5))

  replay = data_lib.VeroEpochDataSource(
      rows,
      train_epochs=3,
      local_num_prompts=2,
      process_count=2,
      process_index=0,
      shuffle_seed=42,
  )
  assert [replay[index] for index in range(len(replay))] == [
      sources[0][index] for index in range(len(sources[0]))
  ]


def test_v5p128_vero_manifest_records_exact_three_epoch_padding() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_DATASET': '/local/Vero-600k',
      'QWEN3VL_DATASET_TASK': 'vero_chart_ocr',
      'QWEN3VL_TRAIN_EPOCHS': '3',
      'QWEN3VL_NUM_PROMPTS': '16',
      'QWEN3VL_DATA_SHUFFLE_SEED': '42',
      'QWEN3VL_MAX_IMAGE_SIZE': '4096',
      'QWEN3VL_MAX_IMAGE_PIXELS': '16777216',
  })
  manifest = data_lib.dataset_sampling_manifest(config, process_count=16)
  assert set(manifest) == set(data_lib.DATASET_RESUME_FIELDS)
  assert manifest['prompt_dataset_source_rows'] == 100_000
  assert manifest['prompt_dataset_selected_rows'] == 87_670
  assert manifest['prompt_dataset_target_train_epochs'] == 3
  assert manifest['prompt_dataset_target_real_samples'] == 263_010
  assert manifest['prompt_dataset_target_global_batch'] == 256
  assert manifest['prompt_dataset_target_rollouts'] == 1_028
  assert manifest['prompt_dataset_target_padding_samples'] == 158
  assert manifest['prompt_dataset_num_epochs'] == 3
  assert manifest['prompt_dataset_max_image_pixels'] == 16_777_216
  assert manifest['prompt_dataset_sampling'] == (
      data_lib.VERO_SAMPLING_SEMANTICS
  )


def test_padding_weights_zero_pads_and_preserve_real_prompt_mean() -> None:
  # Two processes, two local prompts per logical update. The final global
  # update has three real prompts and one padding prompt.
  local_prompt_weights = np.asarray([1.0, 0.0], dtype=np.float32)
  global_prompt_weights = np.asarray(
      [[1.0, 1.0], [1.0, 0.0]], dtype=np.float32
  )
  advantages = np.asarray([1.0, 2.0, 9.0, 10.0], dtype=np.float32)
  weighted, real_counts, scales = data_lib.apply_prompt_sample_weights(
      advantages,
      local_prompt_weights,
      global_prompt_weights,
      num_generations=2,
      local_prompts_per_logical_batch=2,
  )
  np.testing.assert_allclose(weighted, [4 / 3, 8 / 3, 0, 0])
  assert real_counts == (3,)
  assert scales == (4 / 3,)


def test_padding_weights_reject_padding_only_optimizer_update() -> None:
  with pytest.raises(ValueError, match='padding-only'):
    data_lib.apply_prompt_sample_weights(
        [1.0, 2.0],
        [0.0],
        np.zeros((2, 1), dtype=np.float32),
        num_generations=2,
        local_prompts_per_logical_batch=1,
    )


def test_shared_scorer_dispatches_to_vero_weighted_reward() -> None:
  raw_answer, answer, raw_format, formatting, total = (
      data_lib.score_completions(
          ['question', 'question'],
          [
              r'<think>reason</think><answer>\boxed{42}</answer>',
              r'<think>reason</think><answer>42</answer>',
          ],
          [['42'], ['42']],
          0.2,
          dataset_task='vero_chart_ocr',
          reward_types=['numeric', 'numeric'],
          tolerances=[None, None],
      )
  )
  np.testing.assert_allclose(raw_answer, [1.0, 1.0])
  np.testing.assert_allclose(answer, [0.8, 0.8])
  np.testing.assert_allclose(raw_format, [1.0, 0.5])
  np.testing.assert_allclose(formatting, [0.2, 0.1])
  np.testing.assert_allclose(total, [1.0, 0.9])
