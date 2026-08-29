import pytest

from qwen3vl.grpo import config as config_lib


def test_defaults_are_fixed_tunix_v1() -> None:
  config = config_lib.TrainerConfig.from_env({})
  assert config.semantics == 'tunix-v1'
  assert config.dataset_task == 'chartqa'
  assert config.chartqapro_partition == 'all'
  assert config.clip_eps_low == 0.2
  assert config.clip_eps_high == 0.2
  assert config.kl_coeff == 0.04
  assert config.loss_agg_mode == 'sequence-mean-token-mean'
  assert config.reward_alpha == 0.2
  assert not config.dapo_overlong_enabled
  assert config.dapo_overlong_buffer_length == 0
  assert config.dapo_overlong_buffer_penalty == 1.0
  assert config.dapo_overlong_max_response_length == config.max_new_tokens
  assert config.lr_schedule_updates_per_step == 1
  assert not config.gradient_diagnostics_enabled
  assert not config.replicate_prompts
  assert config.train_seq_len_buckets == (1536,)
  assert not config.completion_grad_memory_probe
  assert config.wandb_project == 'qwen3vl-grpo-verify'
  assert config.wandb_entity is None
  assert config.wandb_mode == 'online'


def test_chartqapro_split_configuration() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_DATASET_TASK': 'chartqapro',
      'QWEN3VL_CHARTQAPRO_PARTITION': 'train',
      'QWEN3VL_CHARTQAPRO_TRAIN_FRACTION': '0.8',
      'QWEN3VL_CHARTQAPRO_SPLIT_SEED': '42',
  })
  assert config.dataset_task == 'chartqapro'
  assert config.chartqapro_partition == 'train'
  assert config.chartqapro_train_fraction == 0.8
  assert config.chartqapro_split_seed == 42


def test_reward_alpha_parses_and_is_bounded() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_REWARD_ALPHA': '0.2',
  })
  assert config.reward_alpha == 0.2
  for value in ('-0.01', '1.01'):
    with pytest.raises(ValueError, match='between 0 and 1'):
      config_lib.TrainerConfig.from_env({
          'QWEN3VL_REWARD_ALPHA': value,
      })


def test_dapo_overlong_config_is_explicit_and_bounded() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH': '32',
      'QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY': '0.5',
      'QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH': '96',
  })
  assert config.dapo_overlong_enabled
  assert config.dapo_overlong_buffer_length == 32
  assert config.dapo_overlong_buffer_penalty == 0.5
  assert config.dapo_overlong_max_response_length == 96

  for env, message in (
      ({'QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH': '-1'}, 'non-negative'),
      ({'QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH': '129'}, 'must not exceed'),
      ({'QWEN3VL_DAPO_OVERLONG_BUFFER_PENALTY': '-0.1'}, 'non-negative'),
      (
          {'QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH': '129'},
          'must not exceed',
      ),
      (
          {
              'QWEN3VL_DAPO_OVERLONG_BUFFER_LENGTH': '33',
              'QWEN3VL_DAPO_OVERLONG_MAX_RESPONSE_LENGTH': '32',
          },
          'must not exceed',
      ),
  ):
    with pytest.raises(ValueError, match=message):
      config_lib.TrainerConfig.from_env(env)


def test_sequence_length_buckets_parse_auto_and_explicit() -> None:
  common = {
      'QWEN3VL_MAX_NEW_TOKENS': '16384',
      'QWEN3VL_MAX_SEQ_LEN': '17152',
      'QWEN3VL_ROLLOUT_CACHE_SIZE': '17152',
  }
  auto = config_lib.TrainerConfig.from_env({
      **common,
      'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS': 'auto',
  })
  assert auto.train_seq_len_buckets == (
      1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 17152
  )
  explicit = config_lib.TrainerConfig.from_env({
      **common,
      'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS': '1024,4096,17152',
  })
  assert explicit.train_seq_len_buckets == (1024, 4096, 17152)




def test_completion_grad_memory_probe_parses_configured_buckets() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_MAX_NEW_TOKENS': '16384',
      'QWEN3VL_MAX_SEQ_LEN': '17152',
      'QWEN3VL_ROLLOUT_CACHE_SIZE': '17152',
      'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS': 'auto',
      'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE': '6144,17152',
      'QWEN3VL_KL_COEFF': '0',
  })
  assert config.completion_grad_memory_probe == (6144, 17152)
