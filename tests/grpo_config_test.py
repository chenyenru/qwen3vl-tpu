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
  assert not config.replicate_prompts
  assert config.train_seq_len_buckets == (1536,)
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


def test_yaml_is_nested_typed_and_supports_flat_compatibility(tmp_path) -> None:
  config_path = tmp_path / 'trainer.yaml'
  config_path.write_text(
      '''
model:
  path: ${TEST_MODEL_ROOT}/model
rollout:
  max_new_tokens: 256
  cache_size: 2048
training:
  max_sequence_length: 2048
  sequence_buckets: auto
checkpoint:
  directory: /tmp/example/checkpoints
'''
  )
  config = config_lib.TrainerConfig.from_yaml(
      config_path,
      overrides=('training.max_steps=9', 'rollout.top_p=null'),
  )
  assert config.model.path.endswith('/model')
  assert config.training.max_steps == 9
  assert config.max_steps == 9
  assert config.rollout.top_p is None
  assert config.train_seq_len_buckets == (1024, 1536, 2048)
  assert config.sample_dump_dir == '/tmp/example/samples'


@pytest.mark.parametrize(
    'text, message',
    (
        ('unknown: {}', 'Unknown trainer configuration groups'),
        ('training:\n  typo: 1', 'Unknown training configuration keys'),
        ('training:\n  max_steps: "8"', 'training.max_steps must be an integer'),
    ),
)
def test_yaml_rejects_unknown_or_mistyped_values(
    tmp_path, text: str, message: str
) -> None:
  config_path = tmp_path / 'invalid.yaml'
  config_path.write_text(text)
  with pytest.raises(ValueError, match=message):
    config_lib.TrainerConfig.from_yaml(config_path)


def test_resolved_yaml_round_trip(tmp_path) -> None:
  config = config_lib.TrainerConfig.from_env({})
  resolved_path = config.write_yaml(tmp_path / 'resolved.yaml')
  assert config_lib.TrainerConfig.from_yaml(resolved_path) == config


def test_legacy_launcher_transport_round_trip() -> None:
  config = config_lib.TrainerConfig.from_dict({
      'runtime': {'mesh_shape': [2, 4], 'overfit': True},
      'rollout': {'top_p': None, 'top_k': None},
  })
  assert config_lib.TrainerConfig.from_env(config.to_legacy_env()) == config


def test_load_config_uses_yaml_and_dotted_overrides(tmp_path) -> None:
  config_path = tmp_path / 'trainer.yaml'
  config_path.write_text('training:\n  max_steps: 7\n')
  config = config_lib.load_config([
      '--config',
      str(config_path),
      '--set',
      'runtime.mesh_shape=[2, 4]',
  ])
  assert config.max_steps == 7
  assert config.mesh_shape == (2, 4)


def test_decoder_attention_backend_uses_model_config() -> None:
  config = config_lib.TrainerConfig.from_dict({
      'model': {'decoder_attention': 'splash-position-gqa-v1'},
  })
  assert config.decoder_attention_backend == 'splash-position-gqa-v1'
  with pytest.raises(ValueError, match='model.decoder_attention'):
    config_lib.TrainerConfig.from_dict({
        'model': {'decoder_attention': 'unknown'},
    })
