# Vanilla rollout prefill debugging

Use this when a worker enters vision prefill but never reaches the
post-rollout barrier.

## Capture

```bash
export QWEN3VL_DUMP_ROLLOUT_INPUTS=/tmp/qwen3vl_rollout_debug
export QWEN3VL_START_GRPOMON=1
bash scripts/run_rl_vanilla.sh
```

Watchdogs are opt-in. Re-arm them for each supervised debugging run.

## Reproduce

Use one small step with fixed shapes:

```bash
export QWEN3VL_NUM_PROMPTS=2
export QWEN3VL_NUM_GENERATIONS=4
export QWEN3VL_MAX_STEPS=1
export QWEN3VL_MAX_IMAGE_SIZE=512
export QWEN3VL_ROLLOUT_PROMPT_LEN=768
```

Replay a captured chunk:

```bash
python -m qwen3vl.replay_rollout_chunk \
  --dump /tmp/qwen3vl_rollout_debug/step1_proc3_chunk0.json \
  --repeat 5
```

## Interpret

- Failure follows one physical worker: suspect TPU/runtime health.
- Failure follows one dump: suspect input or sampler behavior.
- Only rollout FSDP fails: inspect local-device sharding and collectives.
- `WaitAtBarrier`: that host is healthy and waiting for another host.
- `TpuLoadedExecutable::Execute` plus `absl::Mutex`: suspect a TPU runtime
  wedge.

Never remove the post-rollout barrier to work around a stall.
