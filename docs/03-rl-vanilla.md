# Vanilla GRPO

Supported GRPO uses the pure-JAX vanilla rollout.

## Prerequisites

- Complete [multihost setup and safety checks](00-prerequisites.md).
- Stage the Qwen3-VL model and training dataset locally on every worker.
- Keep a persistent Jobman hold running for the TPU.
- For online W&B, authenticate every worker through `~/.netrc`. Do not export
  an API key in the launch shell.

## Command

```bash
source ./config.sh

# Small smoke.
bash scripts/run_rl_vanilla.sh

# Longer run; choose values validated for your topology.
export RUN_NAME=my-vanilla-run
export QWEN3VL_CKPT_DIR="$BUCKET_MOUNT/tunix_runs/$RUN_NAME/checkpoints"
export QWEN3VL_MAX_STEPS=100
export QWEN3VL_WANDB=1
export WANDB_PROJECT=qwen3vl-grpo
bash scripts/run_rl_vanilla.sh
```

The launcher fans `python -m qwen3vl.grpo` out to every worker and runs the
fail-closed preflight before model loading.

[Launcher defaults](../scripts/grpo_launch.sh) and the
[configuration contract](../qwen3vl/grpo/config.py) are the source of truth.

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

Dataset identity, sampler semantics, sharding, process count, local prompt
count, seed, and Grain version are immutable resume settings. A checkpoint
created without the complete sampling provenance must start a new run rather
than silently resuming under different prompt-order semantics.

### Resume

```bash
export QWEN3VL_RESUME_FROM=/path/to/checkpoints
export QWEN3VL_RESUME_FROM_STEP=120
export QWEN3VL_CKPT_DIR=/path/to/continuation/checkpoints
export QWEN3VL_WANDB=1
bash scripts/run_rl_vanilla.sh
```

Resume requires a matching run manifest and complete Tunix model, optimizer,
update, and rollout state.

When W&B is enabled, the original ID, project, entity, and display name are
read from the resume source. The continuation uses the same W&B run and starts
at checkpoint step + 1. Do not set a new `WANDB_RUN_ID`. Checkpoint
continuation supports W&B `online` mode only.

The checkpoint root stores `wandb_run_metadata.json`,
`wandb_run_id.txt`, and `wandb_logged_until.txt`. Keep all three with the
checkpoint.

If W&B already contains later steps, resume stops. Set
`QWEN3VL_WANDB_REWIND=1` only when those later rows should be truncated.

## Expected result

Each worker logs:

```text
BARRIER ARRIVAL ... post_rollout_<step>
BARRIER EXIT ... post_rollout_<step>
prompt_seq_len OK ...
loss=...
GRPO smoke complete
```

The compatibility log is `/tmp/qwen3vl_grpo_run_<user>.log`. Checkpoints and
run/W&B metadata are under `QWEN3VL_CKPT_DIR`.

## Verification

- All workers use the same exact source manifest.
- The post-rollout barrier exits before prompt or trajectory all-gathers.
- PPO old log-probabilities are sampled rollout values and are finite.
- Loss, ratios, and gradients are finite.
- Restored counters match the checkpoint directory step.
- A resumed run reports the original W&B ID and appends at step + 1.

## Common failures

| Failure | Action |
| --- | --- |
| Barrier timeout names one worker | Inspect that worker; do not remove the barrier |
| Source/preflight mismatch | Redeploy the full exact SHA |
| Resume manifest mismatch | Use the original configuration or start a new run |
| W&B identity mismatch | Remove the conflicting override; use source metadata |
| W&B resume mode is not online | Resume online, or disable W&B for the continuation |
| W&B is ahead of checkpoint | Stop, or explicitly opt into rewind |
| Persistent JAX cache is enabled | Keep `JAX_ENABLE_COMPILATION_CACHE=false` for multihost vanilla |
| HBM pressure | Reduce generations, rollout batch size, or sequence limits |

Next: [vanilla pass@k](05-passk-eval.md).
