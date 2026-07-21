# Qwen3-VL GRPO / Tunix Core-GRPO Parity Plan (archived)

> Historical design record only. The active trainer is the Tunix-v1-only
> `python -m qwen3vl.grpo` package; legacy execution and compatibility controls
> described below are no longer supported. See `docs/03-rl-vanilla.md` and the
> modules under `qwen3vl/grpo/` for current usage.

Status: archived implementation plan
Last updated: 2026-07-18
Primary implementation: `qwen3vl/grpo/`
Reference implementation: `vendor/tunix/tunix/rl/grpo/grpo_learner.py`

## Implementation status

As of 2026-07-18:

- [x] Core semantic configuration types and validation
- [x] Append-only run manifest and cross-semantic resume rejection
- [x] Exact raw rollout-token trajectory construction
- [x] Completion-only masks and sampler-matching M-RoPE continuation
- [x] Tunix grouped advantages, clipping, KL, and loss aggregation
- [x] Global prompt mini-batches and repeated GRPO iterations
- [x] Weighted completion micro-batch gradient accumulation
- [x] Vanilla teacher-forced and vLLM sampled behavior log-probability paths
- [x] Replay reports for tokens, masks, positions, and per-token log-probabilities
- [x] Bucket-backed Qwen3-VL-8B-Instruct smoke launcher and worker preflight
- [x] Globally aggregated Tunix/TRL-style train and rollout metrics
- [x] Exact EOS termination metadata and sampled-entropy cadence
- [x] Optimizer-update-aligned checkpoint cadence validation
- [ ] Switch the public default from `legacy-v0` to `tunix-v1`
- [x] Run the full local test suite (with 7 documented pre-existing failures)
- [x] Run the bucket-backed TPU vanilla gate
- [ ] Run the vLLM hardware gate and shared-trajectory engine comparison
- [ ] Migrate queued experiments and make legacy continuations explicit

Current verification evidence:

- Parity-focused CPU suite: 38 passed.
- Real Qwen3-VL-8B-Instruct bucket processor: exact prompt reconstruction,
  completion-only masking, and M-RoPE continuation passed on a saved rollout
  dump.
- Full repository CPU suite: 37 passed and 7 failed in pre-existing
  parameter/LoRA round-trip tests under `tests/qwen3vl_params_test.py`; none of
  the failing implementation files were changed by this parity work.
- Multi-host vanilla TPU gate: passed on all 8 workers of `zhuangl-v5p-64`
  using bucket model `/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct`.
  Run `qwen3vl8b_bucket_tunix_v1_parity_smoke_20260718_codex_r2` completed two
  optimizer updates; all workers exited 0 and finalized checkpoints 1 and 2.
  The manifest records `tunix-v1`, beta 0.04, clip 0.2/0.2, global prompt
  micro-batch 8, completion micro-batch 1, G=2, and optimizer-update step
  semantics. Both post-rollout barriers passed and worker 0 observed finite
  losses 0.0000 and 0.0014.
- Monitoring gate: a repository-contained device/OOM/process-death guard was
  armed and health-checked on every worker before training. The worker-0 stall
  and pre-kill py-spy coordinators were also armed. Every worker guard recorded
  clean completion and no trainer remained after the run.
- VERO-recipe integration attempt: run
  `qwen3vl8b_vero_recipe_tunix_v1_try_20260718` launched the bucket-backed
  Qwen3-VL-8B-Instruct model on all 8 workers with ChartQA, P=2 per host, G=8,
  LR 1e-6, 40 warmup updates, clip 0.0003/0.0004, beta 0, format reward 0.1,
  temperature 1.0, top-p 0.95, rollout FSDP=1, and local rollout chunks of 4.
  All workers loaded actor and vanilla rollout copies. Worker 0 completed its
  four rollout chunks in 61.22 seconds and reached the mandatory post-rollout
  barrier. Worker 2 (JAX process 4) wedged in its first vision-prefill dispatch;
  a native py-spy dump showed
  `TpuLoadedExecutable::Execute -> ExecutablesStart -> LoadRawExecutable -> absl::Mutex`.
  The barrier prevented the other hosts from entering training collectives.
  The run was terminated on all workers before any optimizer update, all
  worker guards exited cleanly, and the run directory contains only
  `grpo_run_config.json` with no model or optimizer checkpoint. This is a
  hardware/runtime gate failure and does not supersede the earlier successful
  vanilla parity smoke. The coordinated pre-kill capture is preserved at
  `/home/rebecca/.grpomon/pyspy_20260718T021540Z_qwen3vl8b_vero_recipe_tunix_v1_try_20260718/all_workers.txt`;
  it shows seven processes in `WaitAtBarrier` and worker 2 in the libtpu
  execution stack.
- VERO-recipe rollout-batch-1 retry: run
  `qwen3vl8b_vero_recipe_tunix_v1_rb1_retry_20260718` kept the same training
  configuration and changed only the local rollout batch from 4 to 1. All 8
  workers exited 0. Worker 0 completed 16 rollout chunks in 100.44 seconds;
  the post-rollout barrier passed after 11.95 seconds and prompt length 768 was
  identical across hosts. Both optimizer updates completed with final finite
  loss 0.0000. The worker guard observed peak HBM 49.6% and exited cleanly;
  no trainer or monitor remained afterward. Checkpoint writes were disabled,
  and the output contains only `grpo_run_config.json`. This retry demonstrates
  that local rollout batch 1 is a stable setting for the VERO logical training
  batch (global prompt mini-batch 8, local prompt mini-batch 1, G=8,
  completion micro-batch 1) on this pod.
- Global-metrics deterministic suite: 30 tests passed across
  `grpo_metrics_test.py`, `grpo_core_test.py`, `grpo_training_step_test.py`,
  and the vanilla rollout adapter test. Coverage includes global reward and
  length aggregation, collapsed reward groups, no-termination batches,
  cumulative timing/token accounting, signed-advantage clip regions,
  split-versus-unsplit completion metrics, exact per-update W&B emission,
  sampled-entropy cadence, and checkpoint-cadence validation.
- Global-metrics all-worker smoke: run
  `qwen3vl8b_global_metrics_offline_smoke_20260718` completed two optimizer
  updates on all 8 workers with P=2/host, G=8, completion and rollout
  micro-batch 1, checkpoints disabled, W&B offline, and sampled entropy
  enabled. The W&B protobuf contains steps 1 and 2 exactly once, with rollout
  metrics attached to step 2. Global metrics report 128 completions, 41,512
  prompt tokens, 9,632 completion tokens, 59 EOS-terminated completions, a
  0.5390625 truncation ratio, and a 64-completion/3,936-token entropy sample;
  all numeric values are finite. Prompt length 768 and the post-rollout barrier
  passed on every host, the guard peaked at 50.0% HBM on worker 0, all workers
  exited 0, and no checkpoint step directory was written.
- The first W&B-enabled full attempt exposed W&B's explicit-step default of
  `commit=False`: its final update stayed staged until the following rollout.
  Both logger paths now use `commit=True`, with a regression assertion on all
  16 calls. The corrected GPU-equivalent 1,760-update run
  `qwen3vl8b_vero_gpu256_tunix_v1_metrics_v3_u1760_20260718` starts from
  update 0 with 256 global prompts, G=8, a global prompt micro-batch of 16,
  entropy every 10 rollouts, and optimizer-aligned checkpoints every 224
  updates plus final. First-rollout verification passed: the online W&B spool
  contains 16 unique, finite rows at updates 1 through 16 immediately after
  rollout 1; the final row contains 2,048 global completions and sampled
  entropy over 128 completions, and rollout 2 started successfully. Detailed
  live evidence is tracked in `~/state.md`.

The trainer and shared launcher intentionally retain `legacy-v0` as their
temporary default until the deterministic suite and hardware gates pass. This
prevents a partially verified implementation from changing existing queued or
resumable experiments. The final parity patch performs the documented default
switch.

## Goal

Bring the Qwen3-VL trainer into core-GRPO semantic parity with Tunix while
retaining Qwen3-VL multimodal forwarding, TPU sharding, and the mandatory
post-rollout host barrier. Preserve the current trainer behavior behind an
explicit legacy mode so existing checkpoints and experiments cannot silently
change semantics.

Verification uses Qwen3-VL-8B-Instruct loaded directly from the bucket. The
earlier proposal to use a 4B model is superseded by this document.

## Scope

In scope:

- Exact rollout-token training
- Completion-only loss masking
- Grouped GRPO advantages
- Behavior-policy ratios and clipping
- Reference-policy KL
- Tunix-compatible loss aggregation
- Tunix-compatible iterations, batching, and optimizer-step accounting
- Vanilla and vLLM rollout paths
- Qwen3-VL multimodal inputs and M-RoPE positions
- Checkpoint compatibility and run manifests
- Deterministic CPU parity tests and TPU smoke tests

Out of scope for this parity pass:

- RLOO
- GSPO
- Tunix evaluation orchestration
- LoRA support
- Bitwise-identical stochastic samples between vanilla and vLLM

## 1. Version the semantic contract

Add a required internal semantic mode with this external configuration:

```bash
QWEN3VL_GRPO_SEMANTICS=tunix-v1   # new default
QWEN3VL_GRPO_SEMANTICS=legacy-v0  # existing behavior
```

`tunix-v1` covers exact rollout tokens, completion-only masking, Tunix
advantages, policy ratios and clipping, independent KL, Tunix loss
aggregation, and Tunix iteration/mini-batch semantics.

`legacy-v0` must preserve existing behavior closely enough to resume current
runs. Deprecated configuration aliases should emit explicit warnings.

## 2. Train on exact rollout trajectories

Replace decoded-text re-tokenization in `tunix-v1` with an exact trajectory
builder:

1. Preserve raw prompt and completion token IDs returned by rollout.
2. Use the processor only to reconstruct image tensors, prompt masks, and
   M-RoPE metadata.
3. Assert that reconstructed prompt IDs match the rollout prompt IDs.
4. Append raw completion IDs without decoding and re-encoding them.
5. Pad completions and construct the loss mask from actual generated lengths.
6. Extend Qwen3-VL M-RoPE positions across completion tokens exactly as the
   sampler does.
7. Use decoded completion text only for rewards, logs, and debugging.

Add diagnostic assertions for prompt token identity, completion/mask lengths,
position monotonicity, unsupervised padding, and exclusion of prompt or
assistant-wrapper tokens from the loss mask.

## 3. Align completion masking

In `tunix-v1`, the loss mask covers only tokens generated by rollout. It must
not include fixed assistant-message wrapper tokens such as
`<|im_start|>assistant`.

`legacy-v0` retains the existing full assistant-message construction.

## 4. Extract a testable GRPO objective

Create a pure objective layer that accepts:

- Current actor log probabilities
- Behavior-policy log probabilities
- Optional reference-policy log probabilities
- Completion mask
- Rewards grouped by prompt
- Core GRPO configuration

Use or mirror Tunix helpers for advantage normalization, KL divergence, policy
ratios, clipped surrogate loss, loss aggregation, and metrics. Keep
multimodal model execution separate from the mathematical parity surface.

## 5. Match advantages and validate groups

Match Tunix grouped advantage behavior:

- Group completions by prompt.
- Use sample standard deviation (`ddof=1`).
- Use the same numerical stabilizer as Tunix.
- Require `NUM_GENERATIONS > 1`.
- Assert that every prompt has exactly the configured number of completions.

Test constant rewards, mixed rewards, and incomplete groups.

## 6. Make clipping and KL independent

In `tunix-v1`:

1. Always form the current-to-behavior policy ratio.
2. Apply lower and upper clipping using the configured epsilon values.
3. Compute reference KL whenever `beta > 0`, independently of clipping.
4. Load or execute the reference model only when KL is enabled.
5. Report Tunix-compatible policy loss, KL, clip fraction, ratio, and total
   loss metrics.

This fixes the current path where KL can silently be inactive when clipping
configuration is absent.

## 7. Align loss aggregation

Add:

```bash
LOSS_AGG_MODE=sequence-mean-token-mean
```

Use Tunix's default as the `tunix-v1` default. Support the core-GRPO Tunix
aggregation modes that are applicable to this trainer.

Completion micro-batching must produce the same weighted gradient as the
unsplit logical mini-batch. Do not average equally across micro-batches with
different row or token counts.

## 8. Align mini-batches and iterations

Introduce Tunix-compatible settings:

```bash
NUM_ITERATIONS=1
TRAIN_MICRO_BATCH_SIZE=<global prompt count>
ACTOR_TRAIN_COMPLETION_MICRO_BATCH_SIZE=<local completion count>
DATA_SHUFFLE_SEED=<optional>
```

Required semantics:

- `TRAIN_MICRO_BATCH_SIZE` counts prompts, not completions.
- Keep all `G` completions for a prompt grouped in the logical training batch.
- Completion micro-batching is only a memory optimization.
- Accumulate correctly weighted gradients across completion micro-batches.
- Apply one optimizer update per logical prompt mini-batch.
- `NUM_ITERATIONS` repeats the prepared trajectory batch using frozen
  behavior-policy log probabilities.
- Do not reinterpret disjoint completion chunks as GRPO iterations.

## 9. Align step accounting

For `tunix-v1`, define `MAX_STEPS` as optimizer updates, matching Tunix. Track
and log `rollout_step` separately. Logs must expose the logical mini-batch,
completion micro-batch, rollout-step, and optimizer-step counters.

Provide a migration calculation for existing runs because they currently
interpret `MAX_STEPS` as outer rollout steps.

## 10. Correct behavior-policy log probabilities

- With `NUM_ITERATIONS=1`, behavior and initial current policy are identical;
  avoid unnecessary recomputation where this is mathematically safe.
- With `NUM_ITERATIONS>1`, cache behavior log probabilities before the first
  update and reuse them for all iterations.
- For vanilla rollout, teacher-force the exact multimodal trajectory through
  the frozen rollout policy.
- For vLLM rollout, retain sampled-token log probabilities when supplied by
  the engine.
- Never substitute post-update actor log probabilities for behavior-policy
  log probabilities.

Validate that behavior log probabilities align exactly with completion token
IDs and masks for both engines.

## 11. Preserve Qwen3-VL and multi-host requirements

Retain:

- Native image tensors and vision-grid inputs
- Qwen3-VL M-RoPE positions
- FSDP/sharding behavior
- Prompt-length checks
- The host-side `post_rollout_<step>` coordination-service barrier

The barrier remains immediately after rollout and before any global
collective. It is a correctness requirement for multi-host vanilla rollout
and must not be removed during parity refactoring.

## 12. Protect checkpoint compatibility

Write an append-only run manifest named `grpo_run_config.json` containing:

- Semantic version
- Aggregation mode
- Generation and iteration counts
- Clipping and KL settings
- Prompt mini-batch and completion micro-batch sizes
- Step interpretation
- Rollout engine
- Model identifier and resolved bucket path

Resume rules:

- Reject cross-semantic resumes between `tunix-v1` and `legacy-v0`.
- Treat old checkpoints without a manifest as legacy.
- Require explicit legacy configuration to resume an old checkpoint.
- Never silently change semantics within an existing run directory.

## 13. Add deterministic CPU parity tests

Using fixed token IDs, masks, rewards, and synthetic log probabilities,
compare the new objective directly with vendor Tunix.

Cover:

- Advantages
- Policy ratios
- Clipped and unclipped loss
- KL-enabled loss without clipping
- Completion-only masks
- Supported aggregation modes
- Metrics
- Parameter gradients
- One and multiple iterations
- Split and unsplit completion micro-batches
- Exact optimizer-update counts
- Raw trajectory construction and M-RoPE completion positions

Acceptance tolerance for deterministic float32 comparisons:

```text
absolute/relative error <= 1e-6
```

## 14. Extend rollout replay verification

Extend `qwen3vl/replay_rollout_chunk.py` to replay saved rollout artifacts
through the parity path and report:

- Raw prompt and completion IDs
- Reconstructed token identity
- Completion mask
- Position IDs
- Behavior and reference log probabilities
- Rewards and advantages
- Per-token and aggregated losses

This is the reproducible bridge between synthetic tests and real TPU
rollouts.

## 15. TPU gate: Qwen3-VL-8B-Instruct from the bucket

The TPU verification model is Qwen3-VL-8B-Instruct loaded directly from the
bucket. Do not use the previously proposed 4B model.

Before launch:

1. Resolve the bucket-backed model path used by the launcher.
2. Confirm the bucket/gcsfuse mount on every participating worker.
3. Verify that the config and required weight shards are readable.
4. Do not silently fall back to `/home/rebecca/models` or another local cache.
5. Record the resolved bucket path in the run manifest.

Run a tiny vanilla smoke test on a genuinely single-host TPU allocation:

```text
Model: Qwen3-VL-8B-Instruct
Source: bucket
Prompt batch: 1
Generations: 2
Iterations: 1 initially
Optimizer steps: 1-2
Rollout engine: vanilla
```

Validate model loading, exact prompt/completion tokens, completion-only masks,
M-RoPE positions, finite behavior/current/reference log probabilities, finite
losses, expected optimizer-update count, a finite nonzero parameter update,
and manifest creation. Smoke wrappers disable model/optimizer checkpoint
writes; checkpoint/resume behavior is covered separately by deterministic and
dedicated resume tests.

This must use a genuinely standalone TPU allocation, not only worker 0 of a
multi-host pod whose runtime expects all hosts. If no standalone TPU is
available, run the same tiny workload on all hosts.

## 16. Verify multi-host and both rollout engines

After the first TPU gate:

1. Run a tiny multi-host vanilla test with the same 8B bucket model.
2. Verify every host reaches the post-rollout barrier.
3. Verify identical logical-batch and update counts across hosts.
4. Run the equivalent vLLM-backed smoke test.
5. Replay a shared fixed trajectory through both training paths.
6. Compare objective inputs, loss components, and gradients.

Vanilla and vLLM need not sample identical stochastic completions. Objective
parity is measured on a shared fixed trajectory; end-to-end engine runs are
stability and integration gates.

## 17. Migrate existing experiments safely

Before changing queued jobs:

1. Pause affected queue entries.
2. Commit and push the implementation because jobman fresh-clones the repo.
3. For direct multi-host launches, deploy and verify identical file hashes on
   every worker.
4. Keep existing or partially completed Ahat runs explicitly on `legacy-v0`.
5. Start new sweep tasks on `tunix-v1`.
6. Convert their `MAX_STEPS` settings to optimizer-step budgets.
7. Configure completion micro-batching independently for memory control.
8. Use new checkpoint directories for changed semantics.

## Implementation order and gates

Use this sequence when implementing:

1. Semantic configuration and checkpoint manifest
2. Exact trajectory builder and completion mask
3. Pure GRPO objective and CPU parity tests
4. Tunix loss aggregation and weighted micro-batching
5. Iteration, mini-batch, and step semantics
6. Vanilla behavior/reference log probabilities
7. vLLM behavior log-probability integration
8. Replay-tool extensions
9. Full local test suite
10. Qwen3-VL-8B-Instruct bucket-backed TPU vanilla gate
11. Multi-host vanilla gate
12. vLLM gate and shared-trajectory comparison
13. Documentation/config migration and queue rollout

Do not proceed to a later hardware gate when the preceding deterministic or
single-host gate fails.

## Completion criteria

The implementations are considered on par when:

- Fixed-input objective values and gradients match Tunix within tolerance.
- Training consumes exact rollout token IDs without completion re-tokenization.
- Loss masks exclude prompts, padding, and fixed assistant wrappers.
- KL works independently from clipping.
- Iterations, prompt mini-batches, and optimizer-step counts match Tunix.
- Completion micro-batching does not change the resulting update.
- The real bucket-backed Qwen3-VL-8B-Instruct model passes the vanilla TPU
  gates on the available valid topology.
- The same model passes the vLLM integration gate.
- Existing legacy checkpoints cannot accidentally resume under new semantics.
