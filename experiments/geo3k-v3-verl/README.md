# Geo3K v3 in verl

This directory reruns the Geo3K v3 GRPO recipe (Qwen3-VL-8B-Instruct) in
[verl](https://github.com/volcengine/verl) v0.9.1 on GPUs. The original run
was trained on a TPU v5p-64 with this repository's JAX trainer
([`../geo3k-v3`](../geo3k-v3), [`config/grpo/geo3k-8b.yaml`](../../config/grpo/geo3k-8b.yaml)).

Each verl step is one v3 optimizer update, on the same 32 questions in the
same order. The prompts are token-for-token the TPU run's, and the image
pixel values agree to 6e-8 (float32 rounding). The objective, rewards and
optimizer settings match.
The sampled answers won't be identical, because GPU and TPU kernels and
random number generators differ. Compare the learning curves and held-out
accuracy, not individual answers.

## `qwen3vl-tpu`'s geo3k grpo v3 run.

Greedy held-out accuracy on all 601 Geo3K test problems, 4,096-token answer
budget (verl step = v3 update):

| Update | 0 | 48 | 96 | 144 | 192 | 224 | 256 | 304 | 320 | 336 | 352 | 368 | 384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Correct / 601 | 350 | 356 | 389 | 408 | 422 | 427 | 440 | 444 | 432 | 445 | 435 | 453 | 442 |

At update 384 the held-out answers had 0 truncations and 0 extraction
failures. One evaluation's standard error is about ±2 points (±12 answers).

## Requirements

- One node with 8 GPUs of 80 GB (H100, H200 or A100 80GB). `NGPUS`,
  `NNODES`, `ROLLOUT_TP` and `ROLLOUT_GPU_MEMORY` in `run.sh` adapt it to
  other machines. These settings change memory use and speed, not what is
  trained. On several nodes, each node needs this directory at the same path
  on `PYTHONPATH` (`run.sh` sets it for the local node).
- verl v0.9.1 with its locked environment, plus a W&B login for the logs.
- Disk: about 20 GB for the model, 300 MB for the data, and about 105 GB
  per checkpoint (fp32 weights and Adam moments). `run.sh` keeps the last
  two; allow room for three while one is being written (about 350 GB).

## Setup

```bash
git clone https://github.com/volcengine/verl.git && cd verl
git checkout v0.9.1
uv sync --frozen --all-packages --extra vllm --extra fsdp
```

Run every command below from this directory inside that environment
(`uv run --frozen --all-packages --extra vllm --extra fsdp python ...` from the
verl checkout, or activate its `.venv`).

## Steps

1. **Data and model** (downloads the pinned dataset and model revisions):

   ```bash
   python prepare_data.py --out data --model-dir model
   ```

   This writes `data/train.parquet`, `data/test.parquet` and
   `data/manifest.json`. On our check the parquet hashes were:
   train `3abe1376…`, test `be34285f…`.

2. **Config check** (a few seconds, no GPU). Hydra rejects any key that
   verl doesn't have:

   ```bash
   python check_config.py /path/to/verl
   ```

   It must end with `CONFIG OK`.

3. **Prompt check** (a few minutes on CPU, no GPU). This runs verl's own
   prompt builder on every training question and test problem and compares
   it with the TPU run's prompts in `expected-prompts.json`:

   ```bash
   PYTHONPATH=/path/to/verl python check_prompts.py --model-dir model --data-dir data
   ```

   It must end with `PROMPTS OK: 2133 prompts identical to the TPU run`.
   On the way it compares a pixel fingerprint of 64 images with the TPU
   run's (ours differed by 1e-7, tolerance 1e-5) and checks that the pixel
   values the actor trains on equal the rollout's.

4. **Short trial** (2 updates, no held-out evaluation), to check that the GPU
   setup runs:

   ```bash
   MODEL_DIR=model DATA_DIR=data bash run.sh trainer.total_training_steps=2 \
     trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1
   ```

   Check that `out/rollouts/` holds 256 answers per step and that the step
   time looks reasonable. Then delete `out/`.

5. **Full run** (384 updates, held-out evaluation at step 0 and every 16
   steps, checkpoints every 32):

   ```bash
   MODEL_DIR=model DATA_DIR=data bash run.sh
   ```

   Set `WANDB_PROJECT`, `EXPERIMENT_NAME` and `OUT_DIR` as you like. The
   first sanity check is the step-0 evaluation: it is the base model, so it
   should be close to v3's 350 / 601 (58%). It won't be exactly equal, because
   greedy decoding still differs at the numerical level.

   If the run stops (a node failure, or a failed vLLM request, which stops
   verl's synchronous trainer), rerun the same command. verl resumes from the
   latest checkpoint in `out/checkpoints`, including the position in the
   question order, so up to 31 updates are redone.

## What to send back

- The W&B run link.
- Held-out accuracy at each evaluated step:
  `val-core/hiyouga/geometry3k/acc/mean@1`, plus
  `val-aux/hiyouga/geometry3k/format/mean@1` and
  `val-aux/hiyouga/geometry3k/extraction_failed/mean@1`, and the number of
  truncated answers (no stop token within 4,096 tokens): the rows of
  `out/validation/<step>.jsonl` with `overlong_reward` equal to -1. Use `acc`,
  not `score` (accuracy and format) or `reward` (`score` plus the length
  penalty).
- The training curves: reward, `acc`, response length, `pg_clipfrac`, grad
  norm.
- The output of steps 2 and 3, `data/manifest.json`, and `out/validation/`.

## How v3 maps to verl

| v3 (TPU) | verl override (`run.sh`) |
| --- | --- |
| 32 prompts × 8 answers, one on-policy update per rollout | `data.train_batch_size=32`, `rollout.n=8`, `actor.ppo_mini_batch_size=32`, `ppo_epochs=1` |
| 384 updates over a fixed order: 8 passes over 1,532 kept questions and 32 of a 9th (`train-order.json`) | `train.parquet` rows in that order, `data.shuffle=False`, `trainer.total_training_steps=384` |
| GRPO advantage (r − mean) / (std + 1e-6) | `algorithm.adv_estimator=grpo`, `norm_adv_by_std_in_grpo=True` |
| Ratio against the sampler's own log-probabilities | `algorithm.rollout_correction.bypass_mode=True` with `rollout.calculate_log_probs=True` (old log-probs = rollout log-probs, no recomputation); `loss_type=ppo_clip` is only read by verl's legacy trainer |
| Clip 0.2 / 0.28, dual clip 3.0, token-mean over the whole update | `clip_ratio_low=0.2`, `clip_ratio_high=0.28`, `clip_ratio_c=3.0`, `loss_agg_mode=token-mean` |
| No KL, no entropy bonus | `use_kl_loss=False`, `use_kl_in_reward=False`, `entropy_coeff=0` |
| AdamW (0.9, 0.999), LR 2e-6, weight decay 0.01, grad clip 1.0 | `optim.lr=2e-6`, `weight_decay=0.01`, `clip_grad=1.0` |
| LR ramps linearly from 0 over 10 updates, then constant | `optim.lr_warmup_steps=10`, `lr_scheduler_type=constant` |
| fp32 master weights, bf16 compute | verl's FSDP actor default (`model_dtype: fp32`) |
| Reward: 0.9 × correct (exactly one `\boxed{}`) + 0.1 × format | `reward.py` (`split == 'train'`) |
| DAPO overlong: min(−(L − 3,072) / 1,024, 0) | `reward.reward_manager.name=dapo` with `overlong_buffer_cfg` (1,024, 1.0), `max_resp_len=4096` |
| An answer ends before its stop token: the stop token is not trained on and not counted in L | `v3_agent_loop.py`, registered with `rollout.agent.agent_loop_config_path` and `default_agent_loop=v3_single_turn` |
| Sampling: temperature 1.0, no top-p or top-k, 4,096 new tokens | `rollout.temperature=1.0`, `top_p=1.0`, `top_k=-1`, `max_response_length=4096`, `max_model_len=5120` |
| Held-out: greedy, all 601, lenient last-`\boxed{}` grade | `val_kwargs.temperature=0` (verl's trainer reads this, not `do_sample`), `reward.py` (`split == 'test'`) |
| Images capped at 262,144 pixels, aspect kept | image `min/max_pixels` in the parquet and `+data.mm_processor_kwargs` |

`check_config.py` checks these values in the resolved config.
`tests/verl_v3_reward_test.py` in this repository checks that `reward.py` gives
the TPU reward.

## Known differences

- **Sampling and numerics.** vLLM and PyTorch versus JAX on TPU: same
  distributions, different random streams and rounding. Expect learning curves
  that agree within run-to-run noise, not identical numbers. A second verl
  seed (`actor_rollout_ref.rollout.seed`) would show how large that noise is.
- **Logits precision.** verl computes the LM-head logits in bf16, in vLLM and
  in the FSDP actor. v3 computed them in fp32 for rollout, evaluation and
  training.
- **Tokens vLLM never samples.** verl's vLLM sets the logits of the padded
  vocabulary tail (ids 151,669 to 151,935) and of the image and video
  placeholder tokens to −∞, so the rollout log-probs are normalized over the
  remaining tokens. The TPU sampler used the full vocabulary. The model gives
  these tokens almost no probability, so the effect on the ratio should be
  negligible; it has not been measured.
- **Length penalty on held-out answers.** verl's reward manager applies the
  overlong penalty to the held-out `reward` too; v3's evaluation had none.
  `acc` is unaffected.
- **Evaluation cadence.** v3 evaluated every 8 updates up to 48, then every 16.
  Here it's every 16 plus step 0. `trainer.test_freq=8` gives a superset of
  v3's points, at the cost of more evaluation time.
- **Rollout scheduling.** The TPU run decoded with continuous batching; vLLM
  schedules its own way. This affects speed, not the sampling distribution.
- **Libraries.** verl uses transformers 5.9 and `qwen-vl-utils` for images,
  where the TPU run used transformers 4.57.1. Step 3 checks that the prompts
  and images still come out the same.

## Files

| File | Purpose |
| --- | --- |
| `prepare_data.py` | Writes the parquet files from the pinned dataset revision and `train-order.json` |
| `train-order.json` | v3's fixed question order (SHA-256 `4a2b3c19…`; the first 12,288 entries are used) |
| `reward.py` | Training and held-out reward for verl |
| `run.sh` | The verl launch with v3's settings |
| `v3_agent_loop.py`, `agent_loop.yaml` | verl's single-turn agent loop without the stop token in the answer |
| `check_config.py` | Composes verl's config with `run.sh` and checks the v3 values |
| `check_prompts.py` | Compares verl's prompts with the TPU run's |
| `expected-prompts.json` | The TPU run's prompts (token ids hashed, image grids, pixel fingerprints) |
| `make_expected_prompts.py` | How `expected-prompts.json` was made (needs this repository's TPU stack) |

Pinned revisions: model `Qwen/Qwen3-VL-8B-Instruct@0c351dd`, dataset
`hiyouga/geometry3k@fd21e53`, verl v0.9.1. The release equals commit
`3efe38c` apart from its version file; everything here was checked against
that commit.
