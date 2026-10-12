from pathlib import Path

from qwen3vl.grpo.config import TrainerConfig


def test_geo3k_vanilla_config():
    import yaml
    path = Path(__file__).parents[1] / 'config/grpo/geo3k-2b.yaml'
    config = TrainerConfig.from_dict(yaml.safe_load(path.read_text()))
    assert config.dataset_task == 'geo3k'
    assert config.model_size == '2b'
    assert config.rollout_engine == 'vanilla'
    assert config.reward_alpha == .1
    assert config.num_generations == 5
    assert config.max_new_tokens == 2048
    assert config.dataset_split == 'train'


def test_geo3k_training_config_is_fifteen_epochs_not_smoke():
    import yaml
    path = Path(__file__).parents[1] / 'config/grpo/geo3k-2b-train.yaml'
    config = TrainerConfig.from_dict(yaml.safe_load(path.read_text()))
    assert config.train_epochs == 15
    assert config.num_prompts == 512
    assert config.num_generations == 5
    assert config.train_micro_batch_size == 128
    assert config.max_steps == 248
    assert config.rollout_batch_size == 8
    assert config.rollout_fsdp is True
    assert config.forced_vision_length == 8192
    assert config.forced_vision_windows == 9
    assert config.forced_vision_hw == 8192
