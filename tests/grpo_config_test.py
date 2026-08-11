"""Configuration, entrypoint, factory, and ordering tests for GRPO."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

from qwen3vl import model as model_lib
from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import runtime
from qwen3vl.grpo import tracking


_REPO_ROOT = Path(__file__).resolve().parents[1]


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
  assert not config.vllm_global_mesh
  assert config.train_seq_len_buckets == (1536,)
  assert not config.completion_grad_memory_probe
  assert config.wandb_project == 'qwen3vl-grpo-verify'
  assert not config.wandb_project_explicit
  assert config.wandb_entity is None
  assert not config.wandb_entity_explicit
  assert config.wandb_mode == 'online'
  assert not config.wandb_mode_explicit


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


def test_wandb_identity_overrides_track_explicit_values() -> None:
  config = config_lib.TrainerConfig.from_env({
      'WANDB_PROJECT': 'project',
      'WANDB_ENTITY': 'entity',
      'WANDB_MODE': 'offline',
  })
  assert config.wandb_project_explicit
  assert config.wandb_entity_explicit
  assert config.wandb_mode_explicit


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


def test_completion_grad_memory_probe_rejects_unconfigured_bucket() -> None:
  with pytest.raises(ValueError, match='must be in .*TRAIN_SEQ_LEN_BUCKETS'):
    config_lib.TrainerConfig.from_env({
        'QWEN3VL_MAX_NEW_TOKENS': '16384',
        'QWEN3VL_MAX_SEQ_LEN': '17152',
        'QWEN3VL_ROLLOUT_CACHE_SIZE': '17152',
        'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS': '1024,4096,17152',
        'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE': '6144,17152',
    })


@pytest.mark.parametrize(
    ('probe', 'extra_env', 'message'),
    [
        ('17152,6144', {}, 'strictly increasing'),
        (
            '768,17152',
            {'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS': '768,17152'},
            'must exceed .*ROLLOUT_PROMPT_LEN',
        ),
        ('6144,17152', {'QWEN3VL_KL_COEFF': '0.04'}, 'requires vanilla'),
        (
            '6144,17152',
            {
                'QWEN3VL_KL_COEFF': '0',
                'QWEN3VL_ROLLOUT_ENGINE': 'vllm',
            },
            'requires vanilla',
        ),
    ],
)
def test_completion_grad_memory_probe_rejects_unsafe_configuration(
    probe: str, extra_env: dict[str, str], message: str
) -> None:
  with pytest.raises(ValueError, match=message):
    config_lib.TrainerConfig.from_env({
        'QWEN3VL_MAX_NEW_TOKENS': '16384',
        'QWEN3VL_MAX_SEQ_LEN': '17152',
        'QWEN3VL_ROLLOUT_CACHE_SIZE': '17152',
        'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS': 'auto',
        'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE': probe,
        'QWEN3VL_KL_COEFF': '0',
        **extra_env,
    })


@pytest.mark.parametrize(
    ('buckets', 'message'),
    [
        ('1536,1024,17152', 'strictly increasing'),
        ('1024,4096', 'final .* must equal'),
        ('900,17152', 'multiple of 128'),
        ('512,17152', 'at least .*ROLLOUT_PROMPT_LEN'),
    ],
)
def test_invalid_sequence_length_buckets_are_rejected(
    buckets: str, message: str
) -> None:
  with pytest.raises(ValueError, match=message):
    config_lib.TrainerConfig.from_env({
        'QWEN3VL_MAX_NEW_TOKENS': '16384',
        'QWEN3VL_MAX_SEQ_LEN': '17152',
        'QWEN3VL_ROLLOUT_CACHE_SIZE': '17152',
        'QWEN3VL_TRAIN_SEQ_LEN_BUCKETS': buckets,
    })


def test_sequence_length_bucket_selection_is_globally_coordinated(
    monkeypatch,
) -> None:
  monkeypatch.setattr(runtime.jax, 'process_count', lambda: 2)
  monkeypatch.setattr(
      runtime.multihost_utils,
      'process_allgather',
      lambda value, tiled: (
          runtime.np.asarray([
              [800, 1600, 9000],
              [1000, 1400, 13000],
          ])
      ),
  )
  required, selected = runtime.resolve_global_sequence_length_buckets(
      (800, 1600, 9000),
      (1024, 2048, 12288, 17152),
  )
  assert required == (1000, 1600, 13000)
  assert selected == (1024, 2048, 17152)


@pytest.mark.unsupported_vllm
def test_global_vllm_mesh_control_is_parsed() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_VLLM_GLOBAL_MESH': '1',
  })
  assert config.vllm_global_mesh


def test_gradient_diagnostic_controls_are_parsed() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_GRADIENT_DIAGNOSTICS_DIR': '/tmp/grad-diag',
      'QWEN3VL_REPLICATE_PROMPTS': '1',
  })
  assert config.gradient_diagnostics_enabled
  assert config.gradient_diagnostics_dir == '/tmp/grad-diag'
  assert config.replicate_prompts


def test_logprob_parity_control_is_parsed() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_LOGPROB_PARITY_DIR': '/tmp/logprob-parity',
  })
  assert config.logprob_parity_enabled
  assert config.logprob_parity_dir == '/tmp/logprob-parity'


def test_zero_learning_rate_is_allowed_only_for_logprob_parity() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_LR': '0',
      'QWEN3VL_LOGPROB_PARITY_DIR': '/tmp/logprob-parity',
  })
  assert config.learning_rate == 0
  with pytest.raises(ValueError, match='positive for training'):
    config_lib.TrainerConfig.from_env({'QWEN3VL_LR': '0'})


@pytest.mark.parametrize(
    'mode',
    ['sequence-mean-token-scale', 'sequence-mean-token-sum-norm'],
)
def test_unsupported_loss_aggregation_modes_fail_during_config(
    mode: str,
) -> None:
  with pytest.raises(ValueError, match='Unsupported loss aggregation mode'):
    config_lib.TrainerConfig.from_env({
        'QWEN3VL_LOSS_AGG_MODE': mode,
    })


def test_forced_vision_padding_caps_are_atomic() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_FORCED_VISION_LENGTH': '4096',
      'QWEN3VL_FORCED_VISION_WINDOWS': '5',
      'QWEN3VL_FORCED_VISION_HW': '4096',
  })
  assert config.forced_vision_length == 4096
  assert config.forced_vision_windows == 5
  assert config.forced_vision_hw == 4096
  with pytest.raises(ValueError, match='must be set together'):
    config_lib.TrainerConfig.from_env({
        'QWEN3VL_FORCED_VISION_LENGTH': '4096',
    })


def test_gradient_diagnostic_jsonl_is_process_scoped(tmp_path) -> None:
  path = tracking.append_gradient_diagnostics(
      tmp_path, 3, [{'optimizer_step': 1, 'question': 'How many?'}]
  )
  assert path == str(tmp_path / 'process_00003.jsonl')
  assert (tmp_path / 'process_00003.jsonl').read_text() == (
      '{"optimizer_step": 1, "question": "How many?"}\n'
  )


@pytest.mark.parametrize('name', sorted(config_lib.REMOVED_ENV_VARS))
def test_removed_legacy_controls_are_rejected(name: str) -> None:
  with pytest.raises(ValueError, match='Removed legacy'):
    config_lib.TrainerConfig.from_env({name: '1'})


def test_full_state_resume_arguments_are_atomic() -> None:
  with pytest.raises(ValueError, match='RESUME_FROM_STEP is required'):
    config_lib.TrainerConfig.from_env({'QWEN3VL_RESUME_FROM': '/tmp/run'})
  with pytest.raises(ValueError, match='RESUME_FROM is required'):
    config_lib.TrainerConfig.from_env({'QWEN3VL_RESUME_FROM_STEP': '4'})


def test_same_directory_wandb_resume_requires_persisted_id(tmp_path) -> None:
  config = dataclasses.replace(
      config_lib.TrainerConfig.from_env({}),
      wandb_enabled=True,
      ckpt_dir=str(tmp_path),
      resume_from=str(tmp_path),
      resume_from_step=4,
  )
  with pytest.raises(RuntimeError, match='wandb_run_id.txt'):
    tracking.resolve_wandb_run_spec(config, restored_step=4)
  tracking.write_text_file(
      tmp_path, tracking.WANDB_RUN_ID_FILENAME, 'stable-run-id'
  )
  spec = tracking.resolve_wandb_run_spec(config, restored_step=4)
  assert spec is not None
  assert spec.run_id == 'stable-run-id'
  assert spec.resume == 'must'
  assert spec.name is None


def test_prompt_count_batching_counts_logical_updates() -> None:
  plan = config_lib.resolve_batching(
      local_num_prompts=4,
      num_generations=2,
      process_count=8,
      train_micro_batch_global=16,
      completion_micro_batch_size=1,
      num_iterations=2,
  )
  assert plan.global_prompt_batch == 32
  assert plan.train_micro_batch_local == 2
  assert plan.local_completions_per_logical_batch == 4
  assert plan.logical_splits == 2
  assert plan.optimizer_updates_per_rollout == 4


def test_entrypoint_delegates_only_to_runner_main() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / '__main__.py').read_text()
  assert source.strip() == (
      '"""Module entry point for ``python -m qwen3vl.grpo``."""\n\n'
      'from qwen3vl.grpo.runner import main\n\n\n'
      "if __name__ == '__main__':\n  main()"
  )
  assert not (_REPO_ROOT / 'qwen3vl' / 'grpo_example.py').exists()
  assert not (_REPO_ROOT / 'qwen3vl' / 'grpo_core.py').exists()
  assert not (_REPO_ROOT / 'qwen3vl' / 'grpo_metrics.py').exists()


def test_launchers_and_watchdogs_match_only_new_entrypoint() -> None:
  launcher = (_REPO_ROOT / 'scripts' / 'grpo_launch.sh').read_text()
  chartqa_launcher = (
      _REPO_ROOT
      / 'scripts'
      / 'run_chartqa_accuracy_vanilla_v5p128_east5.sh'
  ).read_text()
  watchdog = (_REPO_ROOT / 'scripts' / 'grpo_worker_watchdog.sh').read_text()
  post_eval = (_REPO_ROOT / 'scripts' / 'run_eval_after_grpo.sh').read_text()
  assert "-m qwen3vl.grpo >" in launcher
  assert 'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE' in launcher
  assert (
      'unset QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE;'
      in launcher
  )
  assert launcher.index(
      'unset QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE;'
  ) < launcher.rindex('${TUNIX_BATCH_EXPORTS}')
  assert '--completion-grad-memory-probe' in chartqa_launcher
  assert (
      'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE=6144,17152'
      in chartqa_launcher
  )
  assert (
      'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE \\\n'
      in chartqa_launcher
  )
  assert "python -m qwen3vl\\.grpo$" in watchdog
  assert '/proc/[0-9]*/cmdline' in post_eval
  assert '\\${argv[0]:-}' in post_eval
  assert "'$VENV_PYTHON'" in post_eval
  assert '\\${argv[2]:-}' in post_eval
  assert "'qwen3vl.grpo'" in post_eval
  assert 'qwen3vl-grpo-vllm' not in post_eval
  for name in config_lib.REMOVED_ENV_VARS:
    assert name not in launcher
  assert 'grpo_example' not in launcher + watchdog + post_eval
  assert (
      'unset WANDB_PROJECT WANDB_ENTITY WANDB_MODE WANDB_RUN_ID WANDB_RESUME;'
      in launcher
  )
  assert 'WANDB_OPTIONAL_EXPORTS' in launcher
  for name in (
      'WANDB_PROJECT',
      'WANDB_ENTITY',
      'WANDB_MODE',
      'WANDB_RUN_ID',
      'WANDB_RESUME',
  ):
    assert f"export {name}='${{{name}:-}}';" not in launcher
  assert "export QWEN3VL_WANDB_REWIND=" in launcher
  assert 'WANDB_KEY_EXPORT' not in launcher
  assert 'WANDB_RUN_ID="${WANDB_RUN_ID:-$RUN_NAME}"' not in chartqa_launcher
  assert 'WANDB_RESUME="${WANDB_RESUME:-allow}"' not in chartqa_launcher
  assert (
      'JAX_ENABLE_COMPILATION_CACHE="${JAX_ENABLE_COMPILATION_CACHE:-false}"'
      in launcher
  )
  assert 'grpo_multihost_preflight.py --emit' in launcher
  assert 'grpo_multihost_preflight.py --collective' in launcher
  assert launcher.index('grpo_multihost_preflight.py --emit') < launcher.index(
      "'${VENV_PYTHON}' -m qwen3vl.grpo"
  )
  assert 'BUCKET_LOCATION' in launcher and 'TPU_REGION' in launcher
  assert "--worker=all --batch-size=\"$NUM_WORKERS\"" in watchdog
  assert 'for ((worker = 0; worker < NUM_WORKERS; worker++))' not in watchdog
  assert launcher.index("if [ -e '${REMOTE_LOG}' ]") < launcher.index(
      "nohup env LOG='${REMOTE_LOG}'"
  )


def test_chartqa_memory_probe_requires_one_shot_flag(tmp_path) -> None:
  source = (
      _REPO_ROOT
      / 'scripts'
      / 'run_chartqa_accuracy_vanilla_v5p128_east5.sh'
  )
  wrapper = tmp_path / source.name
  wrapper.write_text(source.read_text())
  fake_launcher = tmp_path / 'run_rl_vanilla.sh'
  fake_launcher.write_text(
      '#!/usr/bin/env bash\n'
      "printf 'PROBE=%s CHECKPOINTS=%s WANDB=%s\\n' "
      '"${QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE-<unset>}" '
      '"${QWEN3VL_DISABLE_CHECKPOINTS-<unset>}" '
      '"${QWEN3VL_WANDB-<unset>}"\n'
  )
  fake_launcher.chmod(0o755)
  env = {
      **os.environ,
      'TPU_NAME': 'stub',
      'QWEN3VL_COMPLETION_GRAD_MEMORY_PROBE': '999',
  }

  normal = subprocess.run(
      ['bash', str(wrapper)],
      check=True,
      capture_output=True,
      env=env,
      text=True,
  )
  assert 'PROBE=<unset> CHECKPOINTS=0 WANDB=1' in normal.stdout

  probe = subprocess.run(
      ['bash', str(wrapper), '--completion-grad-memory-probe'],
      check=True,
      capture_output=True,
      env=env,
      text=True,
  )
  assert 'PROBE=6144,17152 CHECKPOINTS=1 WANDB=0' in probe.stdout

  for arguments in (('--unknown',), ('--completion-grad-memory-probe', 'x')):
    invalid = subprocess.run(
        ['bash', str(wrapper), *arguments],
        check=False,
        capture_output=True,
        env=env,
        text=True,
    )
    assert invalid.returncode != 0
    assert 'PROBE=' not in invalid.stdout


def test_launcher_never_embeds_wandb_api_key_in_remote_payload(
    tmp_path,
) -> None:
  scripts_dir = tmp_path / 'scripts'
  scripts_dir.mkdir()
  launcher = scripts_dir / 'grpo_launch.sh'
  launcher.write_text(
      (_REPO_ROOT / 'scripts' / 'grpo_launch.sh').read_text()
  )
  launcher.chmod(0o755)
  (tmp_path / 'config.sh').write_text(
      'TPU_NAME=stub\n'
      'ZONE=us-central1-a\n'
      'NUM_WORKERS=1\n'
      'CHIPS_PER_HOST=4\n'
      'MODEL_SIZE=8b\n'
      'MODEL_DIR=/tmp/model\n'
      'BUCKET_MOUNT=/tmp\n'
      'GCS_BUCKET=gs://stub-central1\n'
      'VENV_PYTHON=/usr/bin/python3\n'
      'HF_DATASETS_CACHE=/tmp/hf\n'
      f'REPO_ROOT={_REPO_ROOT.parent}\n'
  )
  fake_bin = tmp_path / 'bin'
  fake_bin.mkdir()
  fake_gcloud = fake_bin / 'gcloud'
  fake_gcloud.write_text(
      '#!/bin/bash\n'
      'printf "%s\\n" "$*" >>"$GCLOUD_CAPTURE"\n'
      'printf "WANDB_API_KEY=%s\\n" "${WANDB_API_KEY-<unset>}" '
      '>>"$GCLOUD_CAPTURE"\n'
      'if [[ "$*" == "storage buckets describe "* ]]; then\n'
      '  printf "us-central1\\n"\n'
      '  exit 0\n'
      'fi\n'
      'if [[ "$*" == *"--emit"* ]]; then\n'
      "  printf '%s\\n' 'QWEN3VL_PREFLIGHT_JSON="
      "{\"schema_version\":1,\"host\":\"stub-worker-0\","
      "\"fingerprint\":\"stub-full\",\"runtime_fingerprint\":\"stub-runtime\","
      "\"comparable\":{\"source\":{\"git_head\":\"stub-head\"}},"
      "\"errors\":[]}'\n"
      '  exit 0\n'
      'fi\n'
      'for arg in "$@"; do\n'
      '  if [ -f "$arg" ]; then cp "$arg" "$GCLOUD_PAYLOAD"; break; fi\n'
      'done\n'
  )
  fake_gcloud.chmod(0o755)
  capture = tmp_path / 'gcloud.txt'
  payload = tmp_path / 'payload.sh'
  secret = 'sentinel-wandb-secret-never-log'
  identity_secret = '/tmp/sentinel-wandb-identity-token-never-log'
  result = subprocess.run(
      ['bash', str(launcher)],
      check=True,
      capture_output=True,
      text=True,
      cwd=_REPO_ROOT,
      env={
          **os.environ,
          'PATH': f'{fake_bin}:{os.environ["PATH"]}',
          'GCLOUD_CAPTURE': str(capture),
          'GCLOUD_PAYLOAD': str(payload),
          'WANDB_API_KEY': secret,
          'WANDB_IDENTITY_TOKEN_FILE': identity_secret,
          'WANDB_PROJECT': 'project with space',
          'WANDB_ENTITY': 'entity',
          'WANDB_MODE': 'online',
          'WANDB_RUN_ID': 'fixed-run-id',
          'WANDB_RESUME': 'must',
          'QWEN3VL_ROLLOUT_ENGINE': 'vanilla',
          'QWEN3VL_WANDB': '1',
          'QWEN3VL_START_GRPOMON': '0',
          'QWEN3VL_CKPT_DIR': str(tmp_path / 'checkpoints'),
          'JAX_COMPILATION_CACHE_DIR': str(tmp_path / 'jax-cache'),
          'LOCAL_LOG_DIR': str(tmp_path / 'logs'),
          'REPO_DIR': str(_REPO_ROOT),
      },
  )
  generated = (
      result.stdout + result.stderr + capture.read_text() + payload.read_text()
  )
  assert secret not in generated
  assert identity_secret not in generated
  assert 'WANDB_API_KEY=<unset>' in capture.read_text()
  assert '--require-wandb-auth' in capture.read_text()
  payload_text = payload.read_text()
  assert 'unset WANDB_API_KEY WANDB_IDENTITY_TOKEN_FILE' in payload_text
  assert (
      'unset WANDB_PROJECT WANDB_ENTITY WANDB_MODE WANDB_RUN_ID WANDB_RESUME'
      in payload_text
  )
  for name in (
      'WANDB_PROJECT',
      'WANDB_ENTITY',
      'WANDB_MODE',
      'WANDB_RUN_ID',
      'WANDB_RESUME',
  ):
    assert f"export {name}=''" not in payload_text
  assert r'export WANDB_PROJECT=project\ with\ space;' in payload_text
  assert 'export WANDB_ENTITY=entity;' in payload_text
  assert 'export WANDB_MODE=online;' in payload_text
  assert 'export WANDB_RUN_ID=fixed-run-id;' in payload_text
  assert 'export WANDB_RESUME=must;' in payload_text


def test_post_rollout_barrier_precedes_first_global_collective() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  rollout_drain = source.index("runtime_lib.block_until_ready({")
  barrier = source.index('runtime_lib.post_rollout_barrier(CONFIG, step)')
  first_collective = source.index(
      'multihost_utils.process_allgather(local_len)', barrier
  )
  assert rollout_drain < barrier < first_collective


def test_memory_probe_prebuild_barrier_precedes_actor_collectives() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  probe = source.index('def _run_completion_grad_memory_probe(')
  prebuild = source.index('prebuilt_trajectories = {', probe)
  drain = source.index(
      'runtime_lib.block_until_ready(tuple(prebuilt_trajectories.values()))',
      prebuild,
  )
  barrier = source.index(
      "'grad_memory_probe_trajectories_ready_before_actor_collectives'",
      drain,
  )
  prepare_definition = source.index('  def prepare_old_logps(', barrier)
  prepare_end = source.index('  def run_gradients(', prepare_definition)
  prepare_body = source[prepare_definition:prepare_end]
  first_prepare_call = source.index(
      'prepare_old_logps(warm_buckets)', prepare_end
  )

  assert prebuild < drain < barrier < first_prepare_call
  assert 'encoded = prebuilt_trajectories[bucket]' in prepare_body
  assert 'encoded = build_trajectory(bucket)' not in prepare_body


def test_global_bucket_selection_precedes_actor_training() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  barrier = source.index('runtime_lib.post_rollout_barrier(CONFIG, step)')
  bucket_selection = source.index(
      'runtime_lib.resolve_global_sequence_length_buckets(', barrier
  )
  first_actor_execution = source.index(
      'training.logps_step(model', bucket_selection
  )
  assert barrier < bucket_selection < first_actor_execution


def test_input_ownership_local_to_global_barrier_precedes_allgather() -> None:
  source = (
      _REPO_ROOT / 'qwen3vl' / 'grpo' / 'text_logprob_diagnostic.py'
  ).read_text()
  execute_teacher = source.index('def _execute_teacher_path(')
  selected_phase = source.index(
      "f'{barrier_prefix}_selected_logits'", execute_teacher
  )
  vision_phase = source.index(
      "f'{barrier_prefix}_vision_trace'", selected_phase
  )
  assert execute_teacher < selected_phase < vision_phase

  local_teacher = source.index(
      '_, local_reference, local_metadata = _execute_teacher_path('
  )
  barrier = source.index(
      "f'input_ownership_post_local_{vision_mode}_{case_name}'",
      local_teacher,
  )
  rollout_timeout = source.index(
      "'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS'", barrier
  )
  first_collective = source.index(
      'global_reference = _gather_process_rows(local_reference)', barrier
  )
  assert local_teacher < barrier < rollout_timeout < first_collective


def test_multi_update_rollout_caches_behavior_policy_logps() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  cache_condition = source.index(
      "ROLLOUT_ENGINE == 'vanilla'\n"
      '        or optimizer_updates_per_outer_step > 1'
  )
  first_update = source.index('training.apply_completion_grads(', cache_condition)
  sampled = source.index(
      "logps_chunk['old_logps'] = sampled_old_logps", cache_condition
  )
  assert sampled < first_update


def test_vanilla_sync_does_not_retain_a_stale_rollout_model() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  diagnostic_end = source.index("  # --- Optimizer and full-state resume.")
  normal_setup = source[:diagnostic_end]
  assert 'rollout_model = None' in normal_setup
  assert 'runtime_lib.block_until_ready(rollout.parameter_state())' in source
  assert 'nnx.state(rollout_model, nnx.Param)' not in source


def test_vanilla_rollout_buffers_are_released_before_actor_collectives() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  post_rollout = source.index(
      'local_barrier_sec = runtime_lib.post_rollout_barrier(CONFIG, step)'
  )
  release = source.index(
      'rollout.release_parameter_buffers()', post_rollout
  )
  first_actor_collective = source.index(
      'multihost_utils.process_allgather(local_len)', release
  )
  assert post_rollout < release < first_actor_collective

  probe_sync = source.index(
      "'[grad-memory-probe] actor-to-rollout synchronization warmed '"
  )
  probe_release = source.index(
      'rollout.release_parameter_buffers()', probe_sync
  )
  strict_phase = source.index(
      'step_two_prepared = prepare_old_logps(step_two_buckets)', probe_release
  )
  assert probe_sync < probe_release < strict_phase


def test_vanilla_behavior_logps_are_requested_and_never_recomputed() -> None:
  runtime_source = (
      _REPO_ROOT / 'qwen3vl' / 'grpo' / 'runtime.py'
  ).read_text()
  runner_source = (
      _REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py'
  ).read_text()
  assert "config.rollout_engine == 'vanilla'" in runtime_source
  vanilla_branch = runner_source.index("if ROLLOUT_ENGINE == 'vanilla':")
  assignment = runner_source.index(
      "logps_chunk['old_logps'] = sampled_old_logps", vanilla_branch
  )
  fallback = runner_source.index(
      'training.logps_step(model, **logps_kwargs)', assignment
  )
  assert assignment < fallback


def test_manifest_captures_all_behavior_changing_vanilla_settings() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  manifest_start = source.index(
      'run_manifest = tracking.build_run_manifest('
  )
  manifest_end = source.index('\n  if RESUME_FROM:', manifest_start)
  manifest = source[manifest_start:manifest_end]
  for field in (
      "'source_git_commit': os.environ.get(",
      "'rollout_batch_size': ROLLOUT_BATCH_SIZE",
      "'rollout_fsdp': CONFIG.rollout_fsdp",
      "'replicate_prompts': CONFIG.replicate_prompts",
      "'overfit': OVERFIT",
      "'stable_parity_math': config.stable_parity_math",
      "'decoder_attention_remat_policy': (",
      "'optimizer_updates_per_rollout':",
      "'rollout_num_splits': rollout_num_splits",
      "'logical_train_splits': num_splits",
      "'weight_decay': CONFIG.weight_decay",
  ):
    assert field in manifest


def test_weight_decay_is_configurable_and_non_negative() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_WEIGHT_DECAY': '0.01',
  })
  assert config.weight_decay == pytest.approx(0.01)
  with pytest.raises(ValueError, match='weight decay'):
    config_lib.TrainerConfig.from_env({'QWEN3VL_WEIGHT_DECAY': '-0.01'})
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_LR_WARMUP_STEPS': '40',
      'QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP': '2',
  })
  assert config.lr_warmup_steps == 40
  assert config.lr_schedule_updates_per_step == 2
  with pytest.raises(ValueError, match='schedule updates per step'):
    config_lib.TrainerConfig.from_env({
        'QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP': '0',
    })


def test_vero_grpo_scalars_are_configurable_and_validated() -> None:
  config = config_lib.TrainerConfig.from_env({
      'QWEN3VL_CLIP_RATIO_C': '10',
      'QWEN3VL_ADVANTAGE_EPSILON': '1e-6',
  })
  assert config.clip_ratio_c == pytest.approx(10.0)
  assert config.advantage_epsilon == pytest.approx(1e-6)
  with pytest.raises(ValueError, match='CLIP_RATIO_C'):
    config_lib.TrainerConfig.from_env({'QWEN3VL_CLIP_RATIO_C': '0.5'})
  with pytest.raises(ValueError, match='ADVANTAGE_EPSILON'):
      config_lib.TrainerConfig.from_env({
        'QWEN3VL_ADVANTAGE_EPSILON': '0'
    })


def test_launcher_forwards_optimizer_and_vero_grpo_scalars() -> None:
  launcher = (_REPO_ROOT / 'scripts' / 'grpo_launch.sh').read_text()
  for name in (
      'QWEN3VL_WEIGHT_DECAY',
      'QWEN3VL_CLIP_RATIO_C',
      'QWEN3VL_ADVANTAGE_EPSILON',
  ):
    assert f"export {name}='${{{name}}}';" in launcher
  assert (
      "export QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP="
      "'${QWEN3VL_LR_SCHEDULE_UPDATES_PER_STEP:-1}';"
      in launcher
  )


def test_first_executed_resume_rollout_checks_prompt_length() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  assert 'if step == restored_rollout_step + 1:' in source


def test_finite_gate_precedes_optimizer_mutation() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  gate = source.index('runtime_lib.require_finite_update(')
  apply = source.index('training.apply_completion_grads(', gate)
  assert gate < apply


def test_wandb_metric_gather_stays_off_tpu_collective_stream() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  payload = source.index("local_payload = {")
  actor_state = source.index('actor_params = nnx.state', payload)
  gather_region = source[payload:actor_state]
  assert 'runtime_lib.gather_wandb_metrics(' in gather_region
  assert 'process_allgather' not in gather_region


def test_actor_training_keeps_block_rematerialization_enabled() -> None:
  source = (_REPO_ROOT / 'qwen3vl' / 'grpo' / 'runner.py').read_text()
  assert (
      'config.remat_config = model_lib.RematConfig.BLOCK'
      in source
  )


def test_vanilla_rollout_factory(monkeypatch) -> None:
  config = config_lib.TrainerConfig.from_env({})
  actor_model_config = model_lib.ModelConfig.qwen3vl_2b()
  actor_model_config.remat_config = model_lib.RematConfig.BLOCK
  rollout_model = object()
  calls = []
  constructed_configs = []
  fake_device = types.SimpleNamespace()
  monkeypatch.setattr(runtime.jax, 'local_devices', lambda: [fake_device])
  monkeypatch.setattr(runtime.jax, 'process_index', lambda: 0)
  monkeypatch.setattr(runtime, 'make_local_rollout_mesh', lambda use_fsdp: 'mesh')
  monkeypatch.setattr(runtime.nnx, 'state', lambda *args: object())
  monkeypatch.setattr(
      runtime.params_lib,
      'create_model_from_safe_tensors',
      lambda _, model_config, **kwargs: (
          constructed_configs.append(model_config) or rollout_model
      ),
  )
  monkeypatch.setattr(runtime, 'block_until_ready', lambda tree: calls.append('drain'))
  monkeypatch.setattr(
      runtime, 'host_barrier', lambda config, name: calls.append(name)
  )
  monkeypatch.setattr(
      runtime.qwen3vl_vanilla_rollout,
      'Qwen3VLVanillaRollout',
      lambda **kwargs: types.SimpleNamespace(kwargs=kwargs),
  )

  rollout, constructed_model, rollout_config = runtime.build_rollout_engine(
      config,
      model=object(),
      model_config=actor_model_config,
      model_directory='/tmp/model',
      actor_mesh=object(),
      processor=types.SimpleNamespace(tokenizer=object()),
  )

  assert constructed_model is rollout_model
  assert rollout.kwargs['model'] is rollout_model
  assert rollout.kwargs['forced_vision_length'] is None
  assert rollout_config.max_tokens_to_generate == config.max_new_tokens
  assert rollout_config.return_logprobs is True
  assert constructed_configs[0] is not actor_model_config
  assert (
      constructed_configs[0].remat_config
      == model_lib.RematConfig.NONE
  )
  assert actor_model_config.remat_config == model_lib.RematConfig.BLOCK
  assert calls == [
      'model_load_06_before_vanilla_rollout',
      'drain',
      'model_load_07_after_vanilla_rollout',
  ]


@pytest.mark.unsupported_vllm
def test_vllm_rollout_factory_requests_behavior_logps(monkeypatch) -> None:
  config = dataclasses.replace(
      config_lib.TrainerConfig.from_env({}),
      rollout_engine='vllm',
      num_iterations=2,
      num_prompts=16,
      num_generations=8,
      rollout_batch_size=8,
  )
  captured = {}

  class FakeVllmRollout:
    def __init__(self, *args, **kwargs):
      captured['args'] = args
      captured['kwargs'] = kwargs

  import tunix.rl.rollout as rollout_package
  fake_module = types.SimpleNamespace(VllmRollout=FakeVllmRollout)
  monkeypatch.setitem(
      sys.modules, 'tunix.rl.rollout.vllm_rollout', fake_module
  )
  monkeypatch.setattr(
      rollout_package, 'vllm_rollout', fake_module, raising=False
  )
  monkeypatch.setattr(runtime.jax, 'process_count', lambda: 1)
  rollout, rollout_model, generation_config = runtime.build_rollout_engine(
      config,
      model=object(),
      model_config=object(),
      model_directory='/tmp/model',
      actor_mesh=object(),
      processor=types.SimpleNamespace(tokenizer=object()),
  )

  assert isinstance(rollout, FakeVllmRollout)
  assert rollout_model is None
  assert captured['kwargs']['rollout_config'].return_logprobs is True
  assert captured['kwargs']['rollout_config'].rollout_vllm_max_num_seqs == 8
  assert captured['kwargs']['rollout_config'].rollout_vllm_kwargs == {
      'mm_processor_kwargs': {'max_pixels': 512 * 512}
  }
  assert generation_config.max_prompt_length == config.rollout_prompt_len


@pytest.mark.unsupported_vllm
def test_vllm_rollout_factory_uses_global_process_mesh(monkeypatch) -> None:
  config = dataclasses.replace(
      config_lib.TrainerConfig.from_env({}),
      rollout_engine='vllm',
      vllm_global_mesh=True,
      rollout_batch_size=8,
  )
  captured = {}

  class FakeVllmRollout:
    def __init__(self, *args, **kwargs):
      captured['kwargs'] = kwargs

  import tunix.rl.rollout as rollout_package
  fake_module = types.SimpleNamespace(VllmRollout=FakeVllmRollout)
  monkeypatch.setitem(
      sys.modules, 'tunix.rl.rollout.vllm_rollout', fake_module
  )
  monkeypatch.setattr(
      rollout_package, 'vllm_rollout', fake_module, raising=False
  )
  monkeypatch.setattr(runtime.jax, 'process_count', lambda: 8)
  monkeypatch.setenv('TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS', '1')
  # build_rollout_engine intentionally exports this process-wide flag for
  # vLLM. Register it with monkeypatch first so the test restores the caller's
  # environment instead of leaking global-mesh mode into later tests.
  monkeypatch.setenv('QWEN3VL_VLLM_GLOBAL_MESH', '')

  runtime.build_rollout_engine(
      config,
      model=object(),
      model_config=object(),
      model_directory='/tmp/model',
      actor_mesh=object(),
      processor=types.SimpleNamespace(tokenizer=object()),
  )

  engine_config = captured['kwargs']['rollout_config']
  assert engine_config.data_parallel_size == 8
  assert engine_config.tensor_parallel_size == config.mesh_shape[1]
  assert engine_config.rollout_vllm_max_num_seqs == 64
  assert 'TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS' not in runtime.os.environ
  assert runtime.os.environ['QWEN3VL_VLLM_GLOBAL_MESH'] == '1'


@pytest.mark.unsupported_vllm
def test_vllm_rollout_factory_supports_wider_global_tp(monkeypatch) -> None:
  config = dataclasses.replace(
      config_lib.TrainerConfig.from_env({}),
      rollout_engine='vllm',
      vllm_global_mesh=True,
      vllm_dp=8,
      rollout_batch_size=1,
  )
  captured = {}

  class FakeVllmRollout:
    def __init__(self, *args, **kwargs):
      captured['kwargs'] = kwargs

  import tunix.rl.rollout as rollout_package
  fake_module = types.SimpleNamespace(VllmRollout=FakeVllmRollout)
  monkeypatch.setitem(
      sys.modules, 'tunix.rl.rollout.vllm_rollout', fake_module
  )
  monkeypatch.setattr(
      rollout_package, 'vllm_rollout', fake_module, raising=False
  )
  monkeypatch.setattr(runtime.jax, 'process_count', lambda: 16)
  monkeypatch.setattr(runtime.jax, 'device_count', lambda: 64)
  monkeypatch.setenv('QWEN3VL_VLLM_GLOBAL_MESH', '')

  runtime.build_rollout_engine(
      config,
      model=object(),
      model_config=object(),
      model_directory='/tmp/model',
      actor_mesh=object(),
      processor=types.SimpleNamespace(tokenizer=object()),
  )

  engine_config = captured['kwargs']['rollout_config']
  assert engine_config.data_parallel_size == 8
  assert engine_config.tensor_parallel_size == 8
  assert engine_config.rollout_vllm_max_num_seqs == 16


@pytest.mark.unsupported_vllm
def test_vllm_rollout_factory_rejects_multihost_local_engines(
    monkeypatch,
) -> None:
  config = dataclasses.replace(
      config_lib.TrainerConfig.from_env({}),
      rollout_engine='vllm',
      vllm_global_mesh=False,
  )
  monkeypatch.setattr(runtime.jax, 'process_count', lambda: 8)

  with pytest.raises(ValueError, match='VLLM_GLOBAL_MESH=1'):
    runtime.build_rollout_engine(
        config,
        model=object(),
        model_config=object(),
        model_directory='/tmp/model',
        actor_mesh=object(),
        processor=types.SimpleNamespace(tokenizer=object()),
    )
