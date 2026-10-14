#!/usr/bin/env bash
# Geo3K v3 GRPO recipe in verl v0.9.1 (Qwen3-VL-8B-Instruct). See README.md.
#   MODEL_DIR=... DATA_DIR=... bash run.sh [extra hydra overrides]
# Run from a verl v0.9.1 checkout's environment (README: Setup).
set -Eeuo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd -P)
: "${MODEL_DIR:?set MODEL_DIR to the Qwen3-VL-8B-Instruct download}"
# Absolute paths: verl's Ray workers read them, not necessarily from this cwd.
MODEL_DIR=$(realpath -m -- "$MODEL_DIR")
DATA_DIR=$(realpath -m -- "${DATA_DIR:-$HERE/data}")
OUT_DIR=$(realpath -m -- "${OUT_DIR:-$HERE/out}")
NGPUS=${NGPUS:-8}
NNODES=${NNODES:-1}
PROJECT=${WANDB_PROJECT:-qwen3vl-8b-geo3k-verl}
NAME=${EXPERIMENT_NAME:-geo3k-v3-verl-seed0}
# v3_agent_loop.py must be importable in verl's Ray workers.
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"

python3 -m verl.trainer.main_ppo \
  `# GRPO: group-normalized advantages (r - mean) / (std + 1e-6), no KL.` \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=True \
  algorithm.use_kl_in_reward=False \
  `# The ratio is against the sampler own log-probs, as on TPU (bypass mode).` \
  algorithm.rollout_correction.bypass_mode=True \
  algorithm.rollout_correction.loss_type=ppo_clip \
  `# Data: the v3 run: 12,288 prompt slots in order, 32 prompts per update.` \
  data.train_files="$DATA_DIR/train.parquet" \
  data.val_files="$DATA_DIR/test.parquet" \
  data.train_batch_size=32 \
  data.shuffle=False \
  data.validation_shuffle=False \
  data.max_prompt_length=1024 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=False \
  data.truncation=error \
  data.image_key=images \
  +data.mm_processor_kwargs.max_pixels=262144 \
  +data.mm_processor_kwargs.min_pixels=65536 \
  actor_rollout_ref.model.path="$MODEL_DIR" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.strategy=fsdp2 \
  `# One on-policy update per rollout: 32 prompts x 8 answers.` \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.shuffle=False \
  `# Micro-batching only changes memory; token-mean is over the whole update.` \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
  `# AdamW, LR 2e-6 with 10 linear warmup steps then constant.` \
  actor_rollout_ref.actor.optim.lr=2e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
  actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.optim.clip_grad=1.0 \
  `# DAPO clip-higher and dual clip, token-mean loss, no KL, no entropy.` \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.clip_ratio_c=3.0 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  `# Rollout: 8 answers, temperature 1, no top-p/top-k, 4,096 new tokens.` \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.prompt_length=1024 \
  actor_rollout_ref.rollout.response_length=4096 \
  `# Context = prompt + answer; verl's default is the model's 262,144 tokens,` \
  `# whose KV cache does not fit next to the weights.` \
  actor_rollout_ref.rollout.max_model_len=5120 \
  `# As on TPU, the stop token is not part of the answer (v3_agent_loop.py).` \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$HERE/agent_loop.yaml" \
  actor_rollout_ref.rollout.agent.default_agent_loop=v3_single_turn \
  actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP:-1} \
  actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY:-0.6} \
  `# Held-out: greedy, one answer per test problem.` \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.rollout.val_kwargs.temperature=0 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  `# Reward: single-boxed accuracy 0.9 + format 0.1, plus DAPO overlong.` \
  reward.custom_reward_function.path="$HERE/reward.py" \
  reward.custom_reward_function.name=compute_score \
  reward.reward_manager.name=dapo \
  +reward.reward_kwargs.overlong_buffer_cfg.enable=True \
  +reward.reward_kwargs.overlong_buffer_cfg.len=1024 \
  +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0 \
  +reward.reward_kwargs.overlong_buffer_cfg.log=True \
  +reward.reward_kwargs.max_resp_len=4096 \
  `# 384 updates; held-out at step 0 and every 16; checkpoints every 32, the` \
  `# last two kept (each holds fp32 weights and Adam moments, ~105 GB).` \
  trainer.total_epochs=1 \
  trainer.total_training_steps=384 \
  trainer.val_before_train=True \
  trainer.test_freq=16 \
  trainer.save_freq=32 \
  trainer.max_actor_ckpt_to_keep=2 \
  trainer.balance_batch=False \
  trainer.n_gpus_per_node="$NGPUS" \
  trainer.nnodes="$NNODES" \
  trainer.logger='["console","wandb"]' \
  trainer.project_name="$PROJECT" \
  trainer.experiment_name="$NAME" \
  trainer.default_local_dir="$OUT_DIR/checkpoints" \
  trainer.validation_data_dir="$OUT_DIR/validation" \
  trainer.rollout_data_dir="$OUT_DIR/rollouts" \
  "$@"
