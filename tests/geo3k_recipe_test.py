"""config/grpo/geo3k-8b.yaml reproduces the Geo3K v3 run's settings."""

from pathlib import Path
import re

import datasets
import pytest

from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'config/grpo/geo3k-8b.yaml'
EXCLUDED = ROOT / 'config/geo3k/always-right-excluded.json'
V3 = ROOT / 'experiments/geo3k-v3'

# Settings that legitimately differ from the private v3 run: paths and run
# names, W&B, the data order (v3 used a fixed order file and 16 epochs), and
# held-out evaluation, which v3 ran from its own entry point.
_EXPECTED_DIFFERENCES = {
    'QWEN3VL_CKPT_DIR', 'QWEN3VL_DATASET', 'QWEN3VL_MODEL_DIR',
    'QWEN3VL_RUN_ID', 'QWEN3VL_SAMPLE_DUMP_DIR', 'RUN_NAME', 'WANDB_ENTITY',
    'WANDB_RUN_ID', 'QWEN3VL_WANDB', 'QWEN3VL_TRAIN_EPOCHS',
    'QWEN3VL_DATA_SHUFFLE_SEED', 'QWEN3VL_DATA_EXCLUDE_INDICES_FILE',
    'QWEN3VL_EVAL_EVERY_N_UPDATES', 'QWEN3VL_EVAL_MAX_NEW_TOKENS',
    'QWEN3VL_EVAL_PROMPT_LEN',
}


@pytest.fixture
def recipe(monkeypatch):
  monkeypatch.setenv('MODEL_DIR', '/models/Qwen3-VL-8B-Instruct')
  monkeypatch.setenv('BUCKET_MOUNT', '/home/user/bucket')
  monkeypatch.setenv('REMOTE_HOME', '/home/user')
  return config_lib.TrainerConfig.from_yaml(RECIPE)


def test_recipe_matches_v3_training_settings(recipe):
  v3 = config_lib.TrainerConfig.from_yaml(V3 / 'config-train.yaml')
  ours, theirs = recipe.to_legacy_env(), v3.to_legacy_env()
  differing = {
      name for name in set(ours) | set(theirs)
      if ours.get(name) != theirs.get(name)
  }
  # Performance switches were env vars in v3's launcher; compared below.
  differing -= set(config_lib._PERFORMANCE_ENV_NAMES.values())
  assert differing <= _EXPECTED_DIFFERENCES, sorted(
      differing - _EXPECTED_DIFFERENCES
  )
  assert recipe.learning_rate == 2e-6 and recipe.master_weights_dtype == 'float32'
  assert recipe.num_prompts * recipe.mesh_shape[0] == recipe.train_micro_batch_size


def test_recipe_performance_switches_match_v3_launcher(recipe):
  launcher = (V3 / 'launch_worker_train.sh').read_text()
  v3_flags = dict(re.findall(r'(QWEN3VL_[A-Z0-9_]+)=([^\s"]+)', launcher))
  exported = recipe.to_legacy_env()
  for name in config_lib._PERFORMANCE_ENV_NAMES.values():
    if name in v3_flags:
      assert exported.get(name) == v3_flags[name], name
  assert exported['QWEN3VL_EVAL_PROMPT_LEN'] == v3_flags['QWEN3VL_EVAL_PROMPT_LEN']


def test_recipe_schedule_covers_max_steps_without_reaching_padding(recipe):
  counts = data_lib.epoch_schedule_counts(
      num_records=1532,
      train_epochs=recipe.train_epochs,
      local_num_prompts=recipe.num_prompts,
      process_count=recipe.mesh_shape[0],
  )
  assert counts['rollouts'] - 1 >= recipe.max_steps


def test_excluded_question_list_keeps_1532_of_2101(monkeypatch):
  excluded = data_lib.load_excluded_indices(str(EXCLUDED))
  assert len(excluded) == 569 and min(excluded) >= 0 and max(excluded) < 2101
  rows = datasets.Dataset.from_dict({'index': list(range(2101))})
  monkeypatch.setattr(data_lib, '_load_hf_dataset', lambda *_: rows)
  config = config_lib.TrainerConfig.from_dict({
      'data': {'task': 'geo3k', 'exclude_indices_file': str(EXCLUDED)},
  })
  kept, source_rows, selection = data_lib.load_geo3k_train_rows(config)
  assert (len(kept), source_rows) == (1532, 2101)
  assert set(kept['index']).isdisjoint(excluded)
  assert selection.startswith('exclude-indices-sha256:')
  manifest = data_lib.dataset_sampling_manifest(config, process_count=8)
  assert manifest['prompt_dataset_source_rows'] == 2101
  assert manifest['prompt_dataset_selected_rows'] == 1532


def test_exclusion_rejects_out_of_range_indices(monkeypatch, tmp_path):
  path = tmp_path / 'excluded.json'
  path.write_text('[0, 7]')
  monkeypatch.setattr(data_lib, '_load_hf_dataset', lambda *_: list(range(5)))
  config = config_lib.TrainerConfig.from_dict({
      'data': {'task': 'geo3k', 'exclude_indices_file': str(path)},
  })
  with pytest.raises(ValueError, match='outside'):
    data_lib.load_geo3k_train_rows(config)


def test_unset_performance_switches_are_not_exported():
  exported = config_lib.TrainerConfig.from_dict({}).to_legacy_env()
  assert not set(config_lib._PERFORMANCE_ENV_NAMES.values()) & set(exported)


def test_performance_and_evaluation_round_trip_through_env(recipe):
  restored = config_lib.TrainerConfig.from_env(recipe.to_legacy_env())
  assert restored.performance == recipe.performance
  assert restored.evaluation == recipe.evaluation
  assert restored.data_exclude_indices_file == recipe.data_exclude_indices_file


@pytest.mark.parametrize('group,values,match', [
    ('performance', {'kv_write': 'fast'}, 'performance.kv_write'),
    ('performance', {'decode_cb_slots': -1}, 'decode_cb_slots'),
    ('evaluation', {'every_n_updates': 4}, 'implemented for geo3k and visualprobe'),
])
def test_invalid_settings_are_rejected(group, values, match):
  with pytest.raises(ValueError, match=match):
    config_lib.TrainerConfig.from_dict({group: values})


def test_performance_environment_must_match_the_config(recipe):
  exported = recipe.to_legacy_env()
  config_lib.check_performance_environment(recipe, exported)
  with pytest.raises(ValueError, match='QWEN3VL_LOGITS_F32'):
    config_lib.check_performance_environment(
        recipe, {**exported, 'QWEN3VL_LOGITS_F32': '0'}
    )
  # Values the modules treat the same are accepted.
  config_lib.check_performance_environment(
      recipe, {**exported, 'QWEN3VL_DECODE_GROUP': '02'}
  )
  # 'true' does not enable a switch: the modules require the text '1'.
  with pytest.raises(ValueError, match='QWEN3VL_SORT_MICRO_BY_LENGTH'):
    config_lib.check_performance_environment(
        recipe, {**exported, 'QWEN3VL_SORT_MICRO_BY_LENGTH': 'true'}
    )
  # A config without performance settings accepts any environment.
  config_lib.check_performance_environment(
      config_lib.TrainerConfig.from_dict({}), {'QWEN3VL_GC': 'update'}
  )


def test_controller_resolver_matches_config_module(recipe, capsys):
  import subprocess
  import sys
  resolved = subprocess.run(
      [sys.executable, str(ROOT / 'scripts/lib/resolve_config.py'),
       '--config', str(RECIPE)],
      check=True, capture_output=True, text=True,
  ).stdout
  config_lib._emit_shell_main(['--config', str(RECIPE)])
  assert resolved == capsys.readouterr().out
