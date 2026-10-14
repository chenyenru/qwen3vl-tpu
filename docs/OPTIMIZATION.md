# Optimization guide

What made multimodal GRPO on multi-host TPU fast, and what made it learn.
Every number below was measured on Qwen3-VL-8B, Geo3K, a v5p-64 (8 hosts ×
4 chips), JAX 0.9.2, using the real trainer unless noted. Each entry names
the switch that controls it; the switches live in the `performance:` section
of the YAML config (see [`config/grpo/geo3k-8b.yaml`](../config/grpo/geo3k-8b.yaml))
and are exported as the `QWEN3VL_*` environment variables the modules read.

## Summary

Same workload throughout (about 3,000 answers per rollout step, mean answer
about 1,700 tokens, no held-out eval or checkpoint saves):

| Stage | Seconds per 1,000 answers | Speedup |
| --- | --- | --- |
| First run (1 chip per host for generation, 16 answers per chunk) | 884 | 1× |
| After the generation-layout fixes | 361 | 2.4× |
| Start of the decode/training work (estimate from components) | ~280 | 3.2× |
| Decode loop and training step changes | 178 | 5.0× |
| + continuous batching | 154 | 5.7× |
| + shorter rollout prompt width | **138** | **6.4×** |

Two caveats when you read these against a live run:

- A smaller batch gives back much of the gain. At 256 answers per update
  (4 prompts × 8 answers per host), the generation pool runs at 32 slots
  instead of 128. Fixed per-update costs, such as syncing about 21 GB of
  weights into the rollout model and the cross-host barriers, are spread
  over fewer answers. The v3 run measured about 238 s per 1,000 answers
  (1,444-token answers, evals excluded).
- Held-out evaluation adds its own time: about 5 minutes for 601 questions
  at 4,096 tokens.

The rule we used was: correctness first, then speed, and stop when the next
idea is worth less than about 5% of its phase.

## Generation

Generation was about three quarters of every step at the start. A rollout
step runs until its longest answer finishes, so the work is dominated by
decode steps at the tail.

### Generate on all chips of each host

- **Problem.** The rollout mesh was built from one device per host, leaving 3
  of 4 chips idle. It was a workaround for an old bug where tensor-parallel
  vision-token injection wrote image embeddings to the wrong positions.
- **Fix.** Shard the rollout weights with FSDP across the host's 4 chips.
  FSDP doesn't shard the hidden dimension, so the old bug can't recur.
- **Effect.** Decode at batch 16: 465 → 974 tokens/s per host (2.1×). Memory
  became even across chips (40.6 GiB each, from 43.3 on one chip).
- **Rejected.** Tensor parallelism across the 4 chips (`tp4`): 570–587
  tokens/s, slower than FSDP.
- **Switch.** `rollout.fsdp: true`.

### Per-image vision attention

- **Problem.** All images in a generation chunk were laid out as one patch
  sequence: 64 images × 1,024 patches = 65,536. The Splash attention kernel
  masked cross-image pairs only after computing them, because segment ids are
  known only at runtime. It computed 65,536² pairs to use 1/64 of them, and
  vision attention took 33.5 s of a 35.5 s prefill.
- **Fix.** Gather each image's patches into its own 1,024-slot window and run
  the same kernel batched over windows. This applies to the rollout's vision
  call only; the training vision path is unchanged.
- **Effect.** Batch-64 prefill: 35.7 → 3.0 s per chunk.
- **Check.** Matches a dense fp32 reference on CPU to 5e-7. On TPU it differs
  from the old path by 4–8%, the same as the old path's own drift when
  padding is added (bf16 over 27 layers).
- **Switch.** `performance.vision_window_max: 1024`.

### Bigger generation chunks

- **Fix.** Generate 64 answers per chunk instead of 16. This only became a
  gain after the vision fix: before it, vision cost grew with the square of
  the images in a chunk.
- **Effect.** Decode 1,960 → 3,020 tokens/s per host. Together with the two
  fixes above, generation is 4× faster, and the held-out eval went from 13.5
  to 5.3 minutes.
- **Limit.** A chunk of 128 ran out of memory in prefill (it needed a 67.4 GB
  reservation).
- **Switch.** `rollout.batch_size`.

### Shared KV-cache write

- **Problem.** Writing each row's new key/value at its own cursor
  (`vmap(dynamic_update_slice)`) lowered to a 1,152-iteration loop per decode
  step. That was about 7.5 of 19.9 ms per step.
- **Fix.** All rows write the same cache slot each step, with each row's own
  validity mask.
- **Effect.** 19.95 → 12.96 ms per decode step; rollout 517 → 390 s.
- **Check.** Greedy outputs identical on 128 of 128 rows.
- **Switch.** `performance.kv_write: shared_cond`.

### Grouped decode

- **Fix.** Decode two chunks together and merge the survivors as rows finish.
  Each row keeps its own sampling seed, so its sample does not depend on
  which rows share the batch.
- **Effect.** Decode for 2 × 64 rows: −38%.
- **Pitfall.** Merging the whole KV tree at once ran out of memory (about
  68 GB). Merge one array at a time.
- **Switch.** `performance.decode_group: 2`.

### Continuous batching

- **Problem.** Nearly every 64-answer chunk holds at least one answer that
  runs to the 4,096-token cap. At 2.4% truncation, 1 − 0.976⁶⁴ ≈ 79% of chunks
  do, so every chunk decoded for the full 4,096 steps.
- **Fix.** Keep a pool of slots. When 16 slots are free, prefill 16 new
  prompts and move them in; when the queue empties, shrink the pool (128 →
  64 → 32). The fast KV write needs every row to write the same slot, so the
  cache becomes a ring: each row writes slot `step mod (prompt width +
  max new tokens)` and its own mask selects its tokens. Each row counts its
  own steps for its random key.
- **Effect.** Slowest host's generation −26% on matched prompts; in the real
  trainer, 313 → 244 s, and the whole step 548 → 474 s.
- **Check.** Sampler-vs-trainer per-token log-prob error is the same as
  grouped decode. Held-out accuracy 55.86% vs 56.15% ± 0.57%.
- **Tuning.** Pool cost per decode step: 16 slots 7.2 ms, 32 slots 8.9 ms,
  64 slots 13.5 ms, 128 slots 23.0 ms. Size the pool to the answers each
  host generates per rollout (32 at 4 prompts × 8 answers).
- **Switches.** `performance.decode_cb_slots`, `decode_cb_admit`,
  `decode_cb_segment`, `decode_cb_min_slots`.

### Rollout prompt width

- **Fix.** Pad rollout prompts to 384 tokens instead of 1,024; the longest
  real Geo3K prompt is 350. Pair it with training length buckets
  [1024, 1536, 3072, 4096, 4480]. Keep the held-out eval at its own width
  so its shapes stay fixed.
- **Effect.** Update 50.8 → 44.0 s, generation 246 → 223 s, step 474 →
  424 s. Bucket efficiency 0.63 → 0.75.
- **Check.** fp32 log-probs identical to width 1,024 on real image rows.
- **Pitfall.** Buckets at odd multiples of 512 are slower per micro-step
  than the next even one: 2,560 costs more than 3,072.
- **Switches.** `rollout.prompt_length`, `training.sequence_buckets`,
  `evaluation.prompt_length`.

## Training step

### Pause Python garbage collection during updates

- **Problem.** Full garbage collections over about 3.1 M Python objects took
  1.4–1.6 s each and hit about 22% of micro-steps, about 38 s per update.
- **Fix.** Freeze and disable GC for the updates, then collect once after.
- **Effect.** Warm update 111 → 74 s (−33%).
- **Pitfall.** With GC off, reference cycles kept device buffers alive and
  caused an out-of-memory error. Drop the last gradient tree and run
  `gc.collect()` after the updates. `gc.freeze()` alone gave no gain.
- **Switch.** `performance.gc: update`.

### One jitted loss and metric merge per micro-step

- **Problem.** About 37 tiny device programs per micro-step accumulated the
  loss and metrics.
- **Fix.** One jitted merge.
- **Effect.** Update 119 → 111 s.
- **Switch.** None; always on.

### Gradients in the parameter sharding

- **Fix.** Constrain each micro-step's gradient to the parameter sharding,
  so XLA reduce-scatters instead of all-reducing.
- **Effect.** Micro-step −6% at micro-batch 1 (−4% at 2); 7.6–10.8 GiB less
  accumulator memory.
- **Check.** Gradient-norm relative difference 6e-5.
- **Switch.** `performance.grad_sharding: param`.

### Two answers per micro-step

- **Fix.** Train two completions per micro-step, with per-row vision padding.
- **Effect.** −15% time per row.
- **Requires** fp32 logits (see Numerics).
- **Switch.** `training.completion_micro_batch_size: 2`.

### One vision bucket

- **Fix.** Raise the smallest vision patch bucket to 1,024 for actor
  micro-batches and rollout chunks, so one shape covers every Geo3K image.
- **Effect.** The update compiles once instead of twice at startup (about
  1,200 → 670 s of compile).
- **Switch.** `performance.actor_vision_min_patches: 1024`.

### Longest-first micro-steps

- **Problem.** All 8 hosts take each micro-step together, and each pads to
  the longest sequence among them. In rollout order, 313 of 320 sequences
  landed in the top bucket and only 32% of trained tokens were real.
- **Fix.** Each host processes its micro-batches longest-first, so hosts
  line up by length, and add intermediate length buckets. Order only changes
  floating-point summation order.
- **Effect.** Together: padding efficiency 32% → 43%; update 105 → 92 s; time
  waiting on the slowest host 139 → 17 s.
- **Switch.** `performance.sort_micro_by_length: true`.

### No per-micro-step NaN sync

- **Fix.** Turn off the diagnostic probe that synchronized the host with
  every micro-step. A per-update finite check of loss, gradient norm and
  ratios still runs before every optimizer apply.
- **Effect.** Training phase −10% (median 66.5 → 60.1 s).
- **Switch.** `performance.debug_nonfinite: '0'` (`'1'` to localize a NaN to
  a micro-step; `lagged` does the same without the sync but has only been
  tested on CPU).

### Tried and kept off

- Splash attention for decoder training: +63% (1.34 vs 0.82 s).
- A phased decode window: +22%.
- Rematerialization `dots`: −2.8% at micro-batch 2, not worth the memory;
  `none` runs out of memory. Keep `block`.
- Paged decode: about 4.5× slower per step (93.1 vs 19.96 ms).
- A per-rank compilation cache: JAX 0.9.2 writes the cache only from
  process 0.

## Numerics that decide whether GRPO learns

These mattered more than any speedup. Before them, held-out accuracy stayed
flat at about 345 of 601 for 160 updates.

### fp32 master weights

- **Problem.** At learning rates of 1e-6 to 3e-6, Adam updates are smaller
  than half the bf16 spacing of most weights. bf16 parameters absorbed only
  about 2–4% of each update, so the model barely moved.
- **Fix.** Keep fp32 master weights and optimizer state, and run forward and
  backward on a bf16 cast.
- **Effect.** With the same recipe and data, held-out went 350 → 401 at 2.5
  passes over the training questions, where bf16 stayed at 350 (+51). It
  didn't slow training measurably.
- **Switch.** `training.master_weights_dtype: float32`.

### fp32 LM-head logits

- **Problem.** bf16 logits are rounded (step 0.125 for |logit| in 16–32).
  XLA fused the cast away at micro-batch 1 but not at micro-batch 2, which
  made per-token log-prob error about 15× worse at micro-batch 2.
- **Effect.** With fp32 logits, micro-batch 2 matches micro-batch 1 (pooled
  error 1.01×). The sampler-vs-trainer spread halves: mean |Δ| 0.015–0.020 →
  0.007–0.009, and out-of-clip tokens 0.3–0.4% → 0.02–0.06%.
- **Switch.** `performance.logits_f32: true`.

### Index-based causal mask

- **Problem.** A position-based mask let image tokens attend to later image
  tokens, because Qwen3-VL's multimodal positions repeat within an image.
- **Effect.** KL to the Hugging Face reference: 0.12 → 0.017.
- **Switch.** `performance.causal_mask: index` (the default).

### Finite gate and transient NaNs

The trainer refuses to apply an update whose loss, gradient norm or ratios
aren't finite, and the process exits. Two runs with 768 answers per update
each hit one NaN (at updates 31 and 21). In both cases a replay from the last
checkpoint reproduced every earlier update exactly and passed the failing
one. So the NaN was a transient runtime fault, not divergence. Keep
checkpoints frequent enough that a replay is cheap. Use
`debug_nonfinite: '1'` only when a NaN reproduces.

### Things that are inherent, not bugs

- bf16 gradients point in a slightly different direction than fp32 ones even
  on exactly on-policy rows (cosine 0.73 at micro-batch 1, 0.88 at 2).
- Single-token importance ratios up to about 13 appear on repeated-text rows.
  They are the same bf16 tail, and the clipped loss handles them.

## Batch size, learning rate and reward

Same data order, held-out correct of 601 at matched passes over the 1,532
training questions:

| Passes | 256 answers/update, LR 2e-6 | 768 answers/update, LR 2e-6 | 768 answers/update, LR 3e-6 |
| --- | --- | --- | --- |
| 1 | 356 | 362 | 344 |
| 2 | 389 | 345 | stopped |
| 3 | 408 | 372 | |
| 4 | **422** | 380 | |

- **256 answers per update learned the most per pass.** It makes 3× as
  many updates per pass at the same step size: +42 at 4 passes.
- **The big batch is faster per pass** (about 42 vs 66 minutes) but still
  learned less per hour.
- **Raising the learning rate at 768 made it worse.** Answers shortened
  faster, gradient norm doubled, and it hit a NaN.
- **Single-boxed training reward.** With a reward that accepted any
  `\boxed{}` answer, an earlier run peaked at 458 and then learned to repeat
  boxed answers until cut off, collapsing to 63 of 601 (519 extraction
  failures) by 15 passes. Requiring exactly one `\boxed{}` in training
  (`training.geo3k_single_boxed: true`) kept extraction failures at 3–8 of
  601 through 7 passes. The held-out scorer is unchanged.
- **Drop questions the base model always solves.** They give zero-variance
  groups and no gradient. The recipe drops 569 of 2,101
  (`data.exclude_indices_file`).

## Multi-host pitfalls

- JAX process 0 is not necessarily TPU worker 0; W&B runs on process 0 and
  reads that host's `~/.netrc`.
- Don't call JAX APIs before `jax.distributed.initialize`.
- `jax.make_array_from_process_local_data` needs every non-FSDP dimension to
  match on all hosts. Gather the shapes once (through the coordination
  service, not the TPU) before any sharded call, and make every host join
  that gather even after a local error, or the others hang.
- When profiling, turn off the Python tracer
  (`ProfileOptions.python_tracer_level = 0`). Don't convert large traces on a
  small controller VM.

## Open ideas

Each is at or below the 5%-per-phase stop rule:

- pad admission prefills to measured vision sizes (prefill is about 21 of
  223 s);
- micro-batch 4 (peak HBM 81.8 of 95.7 GiB);
- a mesh with less tensor parallelism (all-reduces are about 8% of device
  time);
- compile time (about 11 minutes per start);
- grouping 3 chunks;
- host load balancing;
- chunked prefill.
