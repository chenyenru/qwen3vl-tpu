# Vanilla GRPO

Supported GRPO uses the pure-JAX vanilla rollout.

## Prerequisites

- Complete [multihost setup and safety checks](00-prerequisites.md).
- Stage the Qwen3-VL model and training dataset locally on every worker.
- Keep a persistent Jobman hold running for the TPU.
- For online W&B, configure the worker credential file used by JAX process 0.

## Command

```bash
source ./config.sh

# Small smoke using the checked-in trainer configuration. Cloud runs require
# a staged model, the physical mesh, and a shared checkpoint directory.
bash scripts/run_rl_vanilla.sh \
  --config config/grpo/base.yaml \
  --set model.path="$MODEL_DIR" \
  --set runtime.mesh_shape="[$NUM_WORKERS, $CHIPS_PER_HOST]" \
  --set checkpoint.directory="$BUCKET_MOUNT/tunix_runs/grpo-smoke/checkpoints"

# Longer run; choose values validated for your topology.
bash scripts/run_rl_vanilla.sh \
  --config config/grpo/base.yaml \
  --set model.path="$MODEL_DIR" \
  --set runtime.mesh_shape="[$NUM_WORKERS, $CHIPS_PER_HOST]" \
  --set checkpoint.directory="$BUCKET_MOUNT/tunix_runs/grpo-long/checkpoints" \
  --set training.max_steps=100 \
  --set logging.wandb_enabled=true \
  --set logging.wandb_project=qwen3vl-grpo
```

The launcher fans `python -m qwen3vl.grpo` out to every worker and runs the
preflight before model loading.

The [YAML configuration guide](CONFIGURATION.md) and the
[checked-in baseline](../config/grpo/base.yaml) are the source of truth.

The former semantics switch, completion-count mini-batch alias, `MultiSteps`
gradient-accumulation knob, and partial-resume controls have been removed;
setting one of those legacy environment variables is an error.

ChartQA reward mixing uses one literal alpha:

```text
answer contribution = (1 - alpha) * binary_answer_score
format contribution = alpha * binary_format_score
total reward = answer contribution + format contribution
```

Set alpha with `QWEN3VL_REWARD_ALPHA` in `[0,1]`. For example, `0.2` gives
an exact 80% answer / 20% format mixture. The former
`QWEN3VL_FORMAT_REWARD` control is rejected because it multiplied a scorer
whose native positive value was already `0.1`, making its effective scale
ambiguous.

### Prompt sampling

Set `QWEN3VL_DATA_SHUFFLE_SEED` to an unsigned 32-bit integer to replay prompt
sampling exactly. Every JAX process receives the same root seed: Grain first
selects a disjoint process-local shard, then deterministically reshuffles that
shard on every epoch. The same seed also controls logical training-chunk order;
do not derive process- or host-specific seeds.

Use the same dataset, seed, sharding, and batch configuration when resuming.

### Resume

```bash
export QWEN3VL_RESUME_FROM=/path/to/checkpoints
export QWEN3VL_RESUME_FROM_STEP=120
export QWEN3VL_CKPT_DIR=/path/to/continuation/checkpoints
export QWEN3VL_WANDB=1
bash scripts/run_rl_vanilla.sh
```

Resume restores the model, optimizer, update count, and rollout step. W&B starts a new run unless native `WANDB_RUN_ID` and `WANDB_RESUME` options are supplied.

## Expected result

Each worker logs:

```text
BARRIER ARRIVAL ... post_rollout_<step>
BARRIER EXIT ... post_rollout_<step>
prompt_seq_len OK ...
loss=...
GRPO smoke complete
```

The compatibility log is `/tmp/qwen3vl_grpo_run_<user>.log`. Checkpoints are under `QWEN3VL_CKPT_DIR`.

## Verification

- All workers use the same checkout, imports, paths, and topology.
- The post-rollout barrier exits before prompt or trajectory all-gathers.
- PPO old log-probabilities are sampled rollout values and are finite.
- Loss, ratios, and gradients are finite.
- Restored counters match the checkpoint directory step.

## Common failures

| Failure | Action |
| --- | --- |
| Barrier timeout names one worker | Inspect that worker; do not remove the barrier |
| Worker preflight mismatch | Redeploy the same commit and environment |
| Restored counter mismatch | Resume with the matching checkpoint and training cadence |
| Persistent JAX cache is enabled | Keep `JAX_ENABLE_COMPILATION_CACHE=false` for multihost vanilla |
| HBM pressure | Reduce generations, rollout batch size, or sequence limits |

Next: [vanilla pass@k](05-passk-eval.md).
