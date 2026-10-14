"""Compose verl's trainer config with run.sh's overrides, without GPUs or verl imports.

  python check_config.py /path/to/verl [extra overrides]

Hydra rejects unknown keys (struct mode), so this catches a mistyped
override before a GPU job starts. It prints the resolved values that carry the
v3 recipe and checks them against the expected ones. Needs hydra-core and
omegaconf only (verl's environment has both).
"""

from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
EXPECTED = {
    'algorithm.adv_estimator': 'grpo',
    'algorithm.norm_adv_by_std_in_grpo': True,
    'algorithm.use_kl_in_reward': False,
    'algorithm.rollout_correction.bypass_mode': True,
    'algorithm.rollout_correction.loss_type': 'ppo_clip',
    'algorithm.rollout_correction.rollout_is': None,
    'algorithm.rollout_correction.rollout_rs': None,
    'data.train_batch_size': 32,
    'data.shuffle': False,
    'data.max_response_length': 4096,
    'actor_rollout_ref.actor.ppo_mini_batch_size': 32,
    'actor_rollout_ref.actor.ppo_epochs': 1,
    'actor_rollout_ref.actor.optim.lr': 2e-6,
    'actor_rollout_ref.actor.optim.lr_warmup_steps': 10,
    'actor_rollout_ref.actor.optim.lr_scheduler_type': 'constant',
    'actor_rollout_ref.actor.optim.weight_decay': 0.01,
    'actor_rollout_ref.actor.optim.clip_grad': 1.0,
    'actor_rollout_ref.actor.optim.betas': [0.9, 0.999],
    'actor_rollout_ref.actor.clip_ratio_low': 0.2,
    'actor_rollout_ref.actor.clip_ratio_high': 0.28,
    'actor_rollout_ref.actor.clip_ratio_c': 3.0,
    'actor_rollout_ref.actor.loss_agg_mode': 'token-mean',
    'actor_rollout_ref.actor.use_kl_loss': False,
    'actor_rollout_ref.actor.entropy_coeff': 0,
    'actor_rollout_ref.rollout.n': 8,
    'actor_rollout_ref.rollout.temperature': 1.0,
    'actor_rollout_ref.rollout.top_p': 1.0,
    'actor_rollout_ref.rollout.top_k': -1,
    'actor_rollout_ref.rollout.calculate_log_probs': True,
    'actor_rollout_ref.rollout.max_model_len': 5120,
    'actor_rollout_ref.rollout.agent.default_agent_loop': 'v3_single_turn',
    'actor_rollout_ref.rollout.agent.agent_loop_config_path': str(HERE / 'agent_loop.yaml'),
    'actor_rollout_ref.rollout.val_kwargs.do_sample': False,
    'reward.reward_manager.name': 'dapo',
    'reward.reward_kwargs.overlong_buffer_cfg.len': 1024,
    'reward.reward_kwargs.overlong_buffer_cfg.penalty_factor': 1.0,
    'reward.reward_kwargs.max_resp_len': 4096,
    'trainer.total_training_steps': 384,
    'trainer.test_freq': 16,
    'trainer.val_before_train': True,
    'trainer.max_actor_ckpt_to_keep': 2,
}


def run_sh_overrides(extra=(), model_dir='/model'):
  """The overrides run.sh passes, read by running it with a stand-in python3."""
  with tempfile.TemporaryDirectory() as shim:
    fake = Path(shim) / 'python3'
    fake.write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
    fake.chmod(0o755)
    env = {'PATH': f'{shim}:/usr/bin:/bin', 'MODEL_DIR': str(model_dir),
           'HOME': shim}
    out = subprocess.run(['bash', str(HERE / 'run.sh'), *extra], env=env,
                         capture_output=True, text=True, check=True).stdout.splitlines()
  assert out[:2] == ['-m', 'verl.trainer.main_ppo'], out[:2]
  return out[2:]


def main():
  verl_dir = Path(sys.argv[1]).resolve()
  overrides = run_sh_overrides(sys.argv[2:])
  with initialize_config_dir(str(verl_dir / 'verl/trainer/config'), version_base=None):
    config = compose('ppo_trainer', overrides=overrides)
  failures = []
  for key, want in EXPECTED.items():
    got = OmegaConf.select(config, key)
    got = OmegaConf.to_container(got) if OmegaConf.is_config(got) else got
    print(f'{key} = {got!r}')
    if got != want:
      failures.append(f'{key}: {got!r} != {want!r}')
  print(f'{len(overrides)} overrides composed against {verl_dir}')
  if failures:
    raise SystemExit('unexpected values:\n  ' + '\n  '.join(failures))
  print('CONFIG OK')


if __name__ == '__main__':
  main()
