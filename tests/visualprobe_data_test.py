"""VisualProbe loading, prompt, reward and config (CPU, no model download)."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib
from qwen3vl.reward_fn import visualprobe

ROOT = Path(__file__).resolve().parents[1]


def _write_dataset(root: Path, sizes, split='train', repo='VisualProbe_train'):
  (root / 'data').mkdir(parents=True)
  records = []
  for index, size in enumerate(sizes):
    name = f'visual_probe_{split}_{index}.jpg'
    Image.new('RGB', size, (index * 40, 90, 200)).save(root / 'data' / name)
    records.append({
        'images': [f'{repo}/data/{name}'],
        'doc_id': f'visual_probe_{split}_{index}',
        'problem': f'<image>\nWhat color is object {index}?',
        'solution': 'Blue.',
        'data_source': f'visual_probe_{split}',
    })
  (root / f'{split}.json').write_text(json.dumps(records))
  return records


def _config(dataset_dir, **vision):
  return config_lib.TrainerConfig.from_dict({
      'data': {'id': str(dataset_dir), 'task': 'visualprobe', 'shuffle_seed': 0},
      'rollout': {'prompts_per_process': 1, 'generations_per_prompt': 8},
      'vision': {'max_image_size': 3168, 'max_image_pixels': 3168 * 3168, **vision},
  })


def test_rows_resolve_images_under_any_download_directory(tmp_path):
  root = tmp_path / 'renamed-download'
  _write_dataset(root, [(32, 32), (64, 32)])
  rows, selection = data_lib.load_visualprobe_rows(str(root), 'train')
  assert [row['image_path'] for row in rows] == [
      str(root / 'data' / 'visual_probe_train_0.jpg'),
      str(root / 'data' / 'visual_probe_train_1.jpg'),
  ]
  digest = hashlib.sha256((root / 'train.json').read_bytes()).hexdigest()
  assert selection == f'json-sha256:{digest}'


def test_prepare_keeps_native_resolution_and_appends_instruction_once(tmp_path):
  _write_dataset(tmp_path, [(4000, 2500)])
  rows, _ = data_lib.load_visualprobe_rows(str(tmp_path), 'train')
  prepared = data_lib.PrepareVisualProbe().map({**rows[0], 'sample_weight': 0.0})
  assert prepared['image'].size == (4000, 2500)
  assert prepared['image'].mode == 'RGB'
  assert prepared['question'] == (
      'What color is object 0? ' + visualprobe.INSTRUCTION
  )
  assert prepared['label'] == ['Blue.']
  assert prepared['id'] == 'visual_probe_train_0'
  assert prepared['sample_weight'] == 0.0


def test_loader_rejects_multi_image_rows_and_hub_ids(tmp_path):
  records = _write_dataset(tmp_path, [(32, 32)])
  records[0]['images'] *= 2
  (tmp_path / 'train.json').write_text(json.dumps(records))
  with pytest.raises(ValueError, match='one image per problem'):
    data_lib.load_visualprobe_rows(str(tmp_path), 'train')
  with pytest.raises(ValueError, match='local directory'):
    data_lib.load_visualprobe_rows('Mini-o3/VisualProbe_train', 'train')


def test_epoch_stream_and_manifest(tmp_path):
  _write_dataset(tmp_path, [(32, 32)] * 5)
  config = _config(tmp_path)
  manifest = data_lib.dataset_sampling_manifest(config, process_count=8)
  assert manifest['prompt_dataset_scorer_semantics'] == visualprobe.SCORER_SEMANTICS
  assert manifest['prompt_dataset_image_semantics'] == 'processor-aspect-ratio-area-cap-v1'
  assert manifest['prompt_dataset_selection'].startswith('json-sha256:')
  assert manifest['prompt_dataset_source_rows'] == 5
  assert manifest['prompt_dataset_target_global_batch'] == 8
  assert manifest['prompt_dataset_max_image_pixels'] == 3168 * 3168
  loader = data_lib.create_dataset(config)
  first = next(iter(loader))
  assert first['label'] == ['Blue.'] and first['image'].size == (32, 32)


def test_reward_normalizes_short_answers():
  boxed = lambda answer: f'<think>look</think> The answer is \\boxed{{{answer}}}.'
  assert visualprobe.answer_reward(boxed('white'), 'White.') == 1.0
  assert visualprobe.answer_reward(boxed("2 O’clock"), "2 o'clock") == 1.0
  assert visualprobe.answer_reward(boxed('\\text{The red car}'), 'red car') == 1.0
  assert visualprobe.answer_reward(boxed('YE OLDE'), 'YE OLDE.') == 1.0
  assert visualprobe.answer_reward(boxed('blue'), 'light blue') == 0.0
  assert visualprobe.answer_reward(boxed('.'), '.') == 0.0
  # Read-off words and symbols that normalize to nothing match literally
  # (19 VisualProbe_train labels, one Hard label).
  assert visualprobe.answer_reward(boxed('the'), 'THE') == 1.0
  assert visualprobe.answer_reward(boxed('A.'), 'A') == 1.0
  assert visualprobe.answer_reward(boxed('\\&'), '&') == 1.0
  assert visualprobe.answer_reward(boxed('!"'), '!"') == 1.0
  assert visualprobe.answer_reward(boxed('the cat'), 'The') == 0.0
  assert visualprobe.answer_reward(boxed('a'), 'the') == 0.0
  assert visualprobe.answer_reward(boxed(' '), 'The') == 0.0
  # Labels with words never fall back to the literal comparison.
  assert visualprobe.answer_reward(boxed('61/2'), '6 1/2') == 0.0
  assert visualprobe.answer_reward(boxed('6 1/2'), '6 1/2') == 1.0
  assert visualprobe.answer_reward('blue', 'blue') == 0.0
  # The last balanced box wins, including nested braces.
  text = '\\boxed{red} then \\boxed{{blue}}'
  assert visualprobe.last_boxed(text) == '{blue}'
  assert visualprobe.answer_reward(text, 'blue') == 1.0
  assert visualprobe.last_boxed('\\boxed{unclosed') is None
  assert visualprobe.format_reward(boxed('x')) == 1.0
  assert visualprobe.format_reward('\\boxed{x}') == 0.0


def test_score_completions_mixes_answer_and_format():
  completions = ['<think>a</think>\\boxed{Blue}', '\\boxed{blue}', 'blue']
  labels = [['blue.']] * 3
  raw_answer, answer, raw_format, fmt, total = data_lib.score_completions(
      [''] * 3, completions, labels, 0.1, dataset_task='visualprobe'
  )
  np.testing.assert_array_equal(raw_answer, [1, 1, 0])
  np.testing.assert_array_equal(raw_format, [1, 0, 0])
  np.testing.assert_allclose(total, [1.0, 0.9, 0.0])


def test_config_patch_cap_and_window_validation(tmp_path):
  _write_dataset(tmp_path, [(32, 32)])
  assert _config(tmp_path).max_image_patches == 39204  # 99 x 99 merged tokens
  assert _config(tmp_path, max_image_pixels=10_000_000).max_image_patches == 39060
  assert _config(tmp_path, max_image_pixels=1024**2).max_image_patches == 4096
  with pytest.raises(ValueError, match='smaller than'):
    config_lib.TrainerConfig.from_dict({
        'data': {'id': str(tmp_path), 'task': 'visualprobe'},
        'vision': {'max_image_pixels': 3168 * 3168},
        'performance': {'vision_window_max': 1024},
    })
  with pytest.raises(ValueError, match='multiple of 128'):
    config_lib.TrainerConfig.from_dict({
        'data': {'id': str(tmp_path), 'task': 'visualprobe'},
        'performance': {'vision_window_max': 39204},
    })


def test_vision_splash_blocks_are_validated(tmp_path):
  config = config_lib.TrainerConfig.from_dict({
      'performance': {'vision_splash_blocks': '1024,1024,512'}})
  assert config.to_legacy_env()['QWEN3VL_VISION_SPLASH_BLOCKS'] == '1024,1024,512'
  for bad in ('1024,1024', '1000,1024,512', '512,512,1024', 'big'):
    with pytest.raises(ValueError, match='vision_splash_blocks'):
      config_lib.TrainerConfig.from_dict(
          {'performance': {'vision_splash_blocks': bad}})


def test_eval_dataset_round_trips_through_the_launcher_environment(tmp_path):
  config = config_lib.TrainerConfig.from_dict({
      'data': {'id': str(tmp_path), 'task': 'visualprobe'},
      'evaluation': {'dataset_id': '/data/VisualProbe_Hard', 'split': 'val'},
  })
  env = config.to_legacy_env()
  assert env['QWEN3VL_EVAL_DATASET'] == '/data/VisualProbe_Hard'
  restored = config_lib.TrainerConfig.from_env(env)
  assert restored.evaluation.dataset_id == '/data/VisualProbe_Hard'


def test_geo3k_recipe_actor_vision_buckets_are_unchanged(monkeypatch):
  """Geo3K rows still pad to its single 1,024-patch actor bucket."""
  from qwen3vl.grpo import runtime
  monkeypatch.setenv('MODEL_DIR', '/models/m')
  monkeypatch.setenv('BUCKET_MOUNT', '/bucket')
  monkeypatch.setenv('REMOTE_HOME', '/home/user')
  recipe = config_lib.TrainerConfig.from_yaml(ROOT / 'config/grpo/geo3k-8b.yaml')
  assert recipe.max_image_patches == 1024
  monkeypatch.setattr(runtime, 'ACTOR_VISION_MIN_PATCHES', 1024)
  gathered = np.asarray([[[1024, 2, 1024], [612, 2, 612]]], dtype=np.int32)
  new = runtime.resolve_actor_vision_padding_targets(
      gathered, max_patches=recipe.forced_vision_length,
      max_windows=recipe.forced_vision_windows, max_hw=recipe.forced_vision_hw,
      patch_buckets=(*runtime.ACTOR_VISION_PATCH_BUCKETS,
                     recipe.max_image_patches))
  old = runtime.resolve_actor_vision_padding_targets(
      gathered, max_patches=recipe.forced_vision_length,
      max_windows=recipe.forced_vision_windows, max_hw=recipe.forced_vision_hw)
  assert new == old == ((1024, 2, 1024), (1024, 2, 1024))
