# 03 — Pipeline B: GRPO RL with the vanilla (pure-JAX) rollout

GRPO fine-tuning of `Qwen3-VL` on ChartQA, multi-host, with the **vanilla**
rollout: a replicated per-host copy of the model generates completions in pure
JAX (no vLLM in the loop). Simplest and most portable path; the default engine.

## Prerequisites

- [`00-prerequisites.md`](00-prerequisites.md) done (incl. `$BUCKET_MOUNT`
  gcsfuse mount for checkpoints, and `setup_env.sh`).
- Model staged ([`01-download-model.md`](01-download-model.md)).
- ChartQA is pulled automatically into `$HF_DATASETS_CACHE` on first run.

## Run it

```bash
bash scripts/run_rl_vanilla.sh        # 4-step smoke (defaults)
```

This fans `python -m qwen3vl.grpo` out to all workers via **pure-JAX
multi-host** (`TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1` — **no Ray**). Mesh defaults to
`(fsdp=NUM_WORKERS, tp=CHIPS_PER_HOST)`.

The package implements only `tunix-v1`: exact rollout token IDs,
completion-only masks, Tunix clipping/KL/loss aggregation, prompt-count
batching, and optimizer-update step semantics are unconditional. Resumes must
contain the Tunix run manifest plus full `model`, `optimizer`, `total_updates`,
and `rollout_step` state.

The former semantics switch, completion-count mini-batch alias, `MultiSteps`
gradient-accumulation knob, and partial-resume controls have been removed;
setting one of those legacy environment variables is an error.

### Reproduce the overfit reward-climb

The headline RL result — drive a tiny fixed batch to reward 1.0 and watch it
hold — uses the stabilized recipe (10× lower LR + grad clip + the same prompts
on every host):

```bash
QWEN3VL_OVERFIT=1 \
QWEN3VL_LR=3e-6 \
QWEN3VL_GRAD_CLIP=1.0 \
QWEN3VL_NUM_PROMPTS=2 \
QWEN3VL_NUM_GENERATIONS=4 \
QWEN3VL_MAX_STEPS=30 \
RUN_NAME=qwen3vl_${MODEL_SIZE}_chartqa_grpo_overfit \
  bash scripts/run_rl_vanilla.sh
```

Reward mean climbs `~0.375 → 0.875 → 1.000` (by ~step 3) and holds. When all
completions in a group are correct the advantages go to 0 (GRPO normalizes
within the group), so the policy "freezes" at the optimum — that flat 1.0 is the
*expected* signal of a learned policy, not a stuck run. See the curve in
[`results/overfit_reward_curve.png`](results/overfit_reward_curve.png).

## Watch it

```bash
# tail worker 0's log live (persists after the launcher SSH disconnects)
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone "$ZONE" --worker=0 \
  --command 'tail -F /tmp/qwen3vl_grpo_run.log'
```

## Artifacts

- **Checkpoints:** `$BUCKET_MOUNT/tunix_runs/<RUN_NAME>/<UTC-timestamp>/checkpoints/<step>/`
  (Orbax; saved every `QWEN3VL_CKPT_EVERY_N_STEPS`, default 2).
- **Per-worker log:** `/tmp/qwen3vl_grpo_run.log` on each host.
- **Launcher log:** `./logs/<timestamp>_<RUN_NAME>/launcher.log` locally.

## Tunables

Set as env vars before the script (full list in
[`grpo_launch.sh`](../scripts/grpo_launch.sh)):

| Var | Default | Meaning |
|---|---|---|
| `QWEN3VL_MODEL_SIZE` | `$MODEL_SIZE` | `4b` / `8b` (selects tunix ModelConfig) |
| `QWEN3VL_NUM_PROMPTS` | `2` | prompts per step (per process) |
| `QWEN3VL_NUM_GENERATIONS` | `4` | completions per prompt (**G ≥ 2** for GRPO) |
| `QWEN3VL_MAX_STEPS` | `4` | optimizer updates |
| `QWEN3VL_NUM_ITERATIONS` | `1` | optimizer passes over each rollout |
| `QWEN3VL_TRAIN_MICRO_BATCH_SIZE` | all prompts | global prompt count per logical optimizer update |
| `QWEN3VL_ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE` | `1` | local completion count used to accumulate one logical update |
| `QWEN3VL_LR` | `1e-6` | learning rate (`3e-6` for the overfit demo) |
| `QWEN3VL_GRAD_CLIP` | `0` | global-norm clip; `>0` enables (`1.0` for overfit) |
| `QWEN3VL_OVERFIT` | `0` | `1` = capture the batch once, reuse every step |
| `QWEN3VL_MAX_NEW_TOKENS` | `128` | generation length |
| `QWEN3VL_MAX_IMAGE_SIZE` | `512` | fixed square image size (see pitfall below) |
| `QWEN3VL_MESH_SHAPE` | `NUM_WORKERS,CHIPS_PER_HOST` | `fsdp,tp` |
| `RUN_NAME` | `qwen3vl_<size>_chartqa_grpo` | checkpoint/log subdir |
| `QWEN3VL_RESUME_FROM` / `_STEP` | – | resume a full Tunix model/optimizer/update/rollout checkpoint |

## Multi-host SPMD pitfalls (why the defaults are what they are)

These are the invariants that, when violated, cause a silent multi-host hang or
divergence — the trainer already enforces them, but know them before you tweak:

1. **Forced prompt length** (`QWEN3VL_ROLLOUT_PROMPT_LEN=768`): every JAX process
   must compile the *same* decode graph. Unpadded per-process data → different
   max lengths → different compiled programs → silent death.
2. **Replicated rollout model:** the vanilla rollout is a separate `(1,1)`
   per-host copy, not the sharded actor. Qwen3-VL scatters vision embeddings into
   hidden states; doing that with the hidden dim TP-sharded corrupts image
   tokens. The actor stays FSDP+TP sharded; generation runs replicated per host.
3. **Gather before reshard:** FSDP-sharded actor params are gathered with
   `process_allgather(x, tiled=True)` before being resharded onto the rollout
   mesh.
4. **Fixed image size:** variable image sizes → variable patch counts →
   per-process recompiles → launch-id mismatch. Images are resized to a fixed
   `QWEN3VL_MAX_IMAGE_SIZE` square.
5. **Post-rollout host barrier:** every host must finish eager generation before
   any prompt-length check, metric gather, or FSDP training collective begins.
   Keep the `post_rollout_<step>` barrier in this position.

## When X fails, check Y

| Symptom | Check |
|---|---|
| Hang ~5–7 min into the run, no error | An SPMD-uniformity invariant broke (above). Don't change `ROLLOUT_PROMPT_LEN` / image size unless you know why. |
| OOM at the train step | Lower `QWEN3VL_NUM_GENERATIONS` (G), or use pipeline C (vLLM) which fits larger G. |
| `G must be >= 2` / advantages all 0 at step 1 | `QWEN3VL_NUM_GENERATIONS` too small. |
| Checkpoints not appearing | `$BUCKET_MOUNT` gcsfuse mount missing on workers (see prereqs). |
| Slow cold start every run | `$JAX_COMPILATION_CACHE_DIR` must be a native `gs://` URL (not the mount). |

---

Next: [`04-rl-vllm.md`](04-rl-vllm.md) — the faster vLLM-rollout variant.
