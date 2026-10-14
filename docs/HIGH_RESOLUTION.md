# High-resolution images (up to ~10 megapixels)

The trainer takes images of about 10 million pixels (3162 × 3162 or
4000 × 2500) through every stage: data loading and the Qwen3-VL processor,
the rollout vision tower and prefill, the actor forward/backward, and
held-out evaluation. Two VisualProbe configs show the two ways to run them:

| Config | Image area cap | Patches / vision tokens per image | Prompt width | Batch per update |
| --- | --- | --- | --- | --- |
| [`visualprobe-8b-native.yaml`](../config/grpo/visualprobe-8b-native.yaml) | 3168² = 10,036,224 px | 39,204 / 9,801 | 10,240 | 8 prompts × 8 |
| [`visualprobe-8b-1024.yaml`](../config/grpo/visualprobe-8b-1024.yaml) | 1024² = 1,048,576 px | 4,096 / 1,024 | 1,152 | 32 prompts × 8 |

Both keep the aspect ratio: the processor resizes an image to sides that are
multiples of 32 with an area of at most `vision.max_image_pixels`. A 3162²
image becomes 3168² (198 × 198 patches); 4000 × 2500 becomes 4000 × 2496
(250 × 156); a 7360 × 4912 VisualProbe photo is downscaled to 3872 × 2560
(242 × 160). The Geo3K recipe (262,144 px, 1,024 patches) is unchanged.

## What has to be sized together

Qwen3-VL cuts an image into 16 × 16 patches and merges 2 × 2 patches into one
text token, so an area cap `A` allows at most `A // 1024 * 4` patches per
image (`TrainerConfig.max_image_patches`).

- **Prompt width** (`rollout.prompt_length`, `evaluation.prompt_length`):
  every vision token sits in the prompt. 9,801 image tokens + 95 tokens for
  the longest VisualProbe question and the chat template = 9,896, padded to
  10,240. A prompt that doesn't fit stops the run instead of being truncated.
- **KV cache and training length**: `rollout.cache_size` and
  `training.max_sequence_length` must hold prompt + `max_new_tokens`
  (10,240 + 2,048 = 12,288). The KV cache costs 144 KiB per token, 1.7 GiB per
  12,288-token row.
- **Vision attention window** (`performance.vision_window_max`): the rollout
  attends within each image in fixed windows, so the window must hold the
  largest image: 39,204 rounded up to a multiple of 128 = 39,296. The config
  loader rejects a smaller window.
- **Rollout vision caps** (`vision.forced_length/windows/hw`): one generation
  chunk's patches: 8 rows × 39,204 = 313,632, with 9 windows (8 images and
  one padding window). Each chunk pads to the next of 65,536 … 524,288
  patches, or the cap.
- **Actor vision shape**: each training row owns one image and is padded to a
  per-row bucket. `max_image_patches` is now one of the buckets, so a
  39,204-patch image pads to 39,204 instead of the next power of two (65,536,
  which would cost 2.8× the vision attention); a rare larger row takes the
  next bucket, up to the `vision.forced_*` caps. The native config sets
  `actor_vision_min_patches: 39204` so every row has that one shape and the
  update compiles once per sequence bucket.
- **Decoder attention**: the XLA decoder materializes
  [rows, 32 heads, 10,240, 12,288] scores at prefill, tens of GiB per layer.
  The native config uses `model.decoder_attention: splash-position-gqa-v1`.

One fix in the model was needed for this scale: packing the rollout's flat
vision features into text rows allocated `rows × every vision token in the
chunk` per feature tensor. Rows are now as wide as the text, so 8 native rows
pack into 8 × 10,240 slots instead of 8 × 78,408 (four tensors of
[8, 78,408, 4,096] bf16 would have been 20 GiB).

## Cost

Forward FLOPs per image for the vision tower (27 blocks, hidden 1,152). Within
an image, attention is quadratic in the patches, so a 10-megapixel image costs
about 220× a Geo3K image:

| Patches | Dense layers | Attention | Total |
| --- | --- | --- | --- |
| 1,024 (Geo3K) | 0.8 TFLOP | 0.1 TFLOP | 1.0 TFLOP |
| 4,096 (1024²) | 3.4 TFLOP | 2.1 TFLOP | 5.5 TFLOP |
| 39,204 (10 Mpx) | 32 TFLOP | 191 TFLOP | 224 TFLOP |

A 10,240-token prompt costs another ~230 TFLOP of decoder prefill per row. On
the host, the processor takes about 1 s per 10-megapixel image (0.2 s at
1024²) and produces 230 MiB of float32 pixels. It runs for every rollout and
training row, so each prompt's image was processed 24 times per step (8 for
the rollout shape measurement, 8 rollout rows, 8 actor rows). The shape
measurement now processes each image once, and with `prefill_once` so does
the rollout: 10 times per step.

Measured on a v5p-64 (8 hosts × 4 chips) in the smoke runs below (rank 0,
warm second step unless noted):

| | Native (≤ 10,036,224 px) | 1024² |
| --- | --- | --- |
| Rollout chunk per host | 8 rows, 313,632 patches, 10,240-token prompts | 32 rows in two 16-row admission groups, 1,152-token prompts |
| Rollout prefill (device; host image processing comes on top) | 128 s (178 s with compile) | 3.2 s per 16-row group (38 s with compile) |
| Whole rollout step (answers ≤ 1.6k tokens) | 139–146 s | 31 s (continuous batching) |
| Held-out chunk of 4 rows, prefill | 70 s | 1.0 s |
| Actor rows | 8 per host, (39,204 patches, 11,264 tokens), one compiled shape | 16 micro-batches of 2 rows per host, (4,096 patches, 2,048 or 3,200 tokens) |
| Peak HBM per chip | 53.4 of 95.7 GiB (19.2 GiB between steps) | 80.2 of 95.7 GiB (18.9 GiB between steps) |
| Trainer start to exit (2 updates, 2 held-out evals, all compiles) | 36.6 min | 13.2 min |

The smoke-run numbers above are without `performance.prefill_once`; see
the next section for what it changes.

## Where the native rollout time goes

`scripts/profile_rollout_prefill.py` builds the rollout exactly as the
trainer does and times one 8-row native prefill (one 4990 × 3327 VisualProbe
photo, capped to 39,204 patches) on every host, with an xprof trace on
process 0. Warm, per host, before `prefill_once`:

| Part | Time |
| --- | --- |
| Host image processing (8 copies) | 7 s |
| Vision tower | 122 s |
| Decoder prefill (8 × 10,240 tokens, Splash) | about 6 s |
| Whole prefill | 135 s |

In the trace, 97% of the vision time is the per-image Splash attention kernel
(`splash_mha_fwd_segment`, 119 s per TensorCore). It runs 9 windows of 39,296
patches: 8 copies of the same image and the structural padding window, each
replicated on all 4 chips. That is about 15 TFLOP/s per chip. The dense
vision layers, the decoder and its attention take a few seconds together.

### Prefill once per prompt

The 8 generations of a GRPO prompt have the same prompt and the same image,
so their prefill is identical. With `performance.prefill_once: true` (on in
both VisualProbe configs) the sampler encodes and prefills each distinct
prompt once, copies its logits and KV cache to its rows, and samples each row
with its own seed as before. The vision target shrinks with it (one image and
the padding window: 2 windows instead of 9), and the processor runs once per
prompt in the rollout. Warm native prefill: 135 s → 29.4 s per host (all 8
hosts 29.2–29.7 s).

Rerunning both smoke runs with it on (commit 95e5b02, same data and
overrides):

| Warm rollout step (rank 0) | Before | With `prefill_once` |
| --- | --- | --- |
| Native, 8 rows per host | 139 s (prefill 128 s) | 34 s (prefill 28.5 s) |
| 1024², 32 rows per host | 31 s (prefill 15.0 s) | 11.6 s (prefill 2.6 s) |
| Trainer start to exit, native / 1024² | 36.6 / 13.2 min | 33.2 / 13.5 min |

Both exited 0 on 8/8 hosts. Every group's 8 answers were distinct; peak
HBM was unchanged (53.4 and 80.2 GiB). The held-out chunks hold distinct
questions, so evaluation is unaffected. Most of the remaining wall time in
these short runs is compilation and the two held-out evaluations.

It changes only floating-point rounding. Against the per-row path, on all 8
hosts, prefill-once gives the same first sampled token in 64 of 64 rows and
first-token log-probabilities within 0.043. Its K/V caches differ by 1–11%
(K) and 4–24% (V) relative RMS from the first to the last layer, which is
exactly the difference from the per-row path with one extra empty padding
window (62 of 64 first tokens equal): bf16 results depend on array shapes,
and this stack's KV values already move that much with padding alone.

### Skip the padding window, larger Splash blocks

After prefill-once the Splash kernel was still 24.4 s of 28.4 s of device
time per TensorCore (2 windows), with the decoder's attention another 2.6 s.
Two changes address it:

- **Skip the padding window.** `pad_vision_inputs` marks its grid as
  structurally padded. The rollout's per-window attention then leaves out the
  last window: in a padded grid that is always the padding window or an
  empty fill window, never an image, and its outputs are discarded. Always
  on; exact.
- **Splash block sizes.** The kernel ran with Splash's default 128 × 128
  blocks: 307 × 307 tiles per head for a 39,296-patch window, with 72-wide
  heads. `performance.vision_splash_blocks` sets them, and windows are rounded
  up to a multiple of both blocks (39,296 → 39,936 for 1,024).
  `scripts/bench_vision_splash.py` timed one window and layer on one v5p
  chip:

| Blocks (q, kv, kv_compute) | 39,204-patch window | 4,096-patch window |
| --- | --- | --- |
| 128, 128, 128 (default) | 0.470 s (15 TFLOP/s) | 5.1 ms |
| 256, 256, 256 | 0.140 s | 2.0 ms |
| 512, 512, 512 | 0.055 s | 1.2 ms |
| **1024, 1024, 512** (both configs) | **0.043 s (164 TFLOP/s)** | **1.1 ms** |
| 1024, 2048, 512 | 0.042 s | 1.0 ms |
| 2048, 2048, 1024 | out of on-chip memory | out of on-chip memory |

On the real native prefill (prefill once, warm, every host; `scripts/profile_rollout_prefill.py --compare-vision 1024,1024,512`):

| | Vision tower | Whole prefill | Against the row above |
| --- | --- | --- | --- |
| Full padding window | 25.1 s | 29.4 s | |
| Skip it | 12.5 s | 16.8 s | bit-identical KV caches and log-probabilities |
| Skip it, blocks 1024, 1024, 512 | 1.8 s | 6.1 s | first tokens 64 / 64 equal, log-probabilities within 0.09, KV differences at the bf16 level above |

From the first profile to here, a native 8-row prefill went from 135 s to
6.1 s per host.

The smoke runs again with both (commit 10ee904; rank 0, warm second step):

| | Original | `prefill_once` | + skip + blocks |
| --- | --- | --- | --- |
| Native rollout step | 139 s (prefill 128 s) | 34 s (prefill 28.5 s) | **12.0 s (prefill 4.9 s)** |
| 1024² rollout step | 31 s (prefill 15.0 s) | 11.6 s (prefill 2.6 s) | **9.7 s (prefill 1.9 s)** |
| Trainer start to exit, native / 1024² | 36.6 / 13.2 min | 33.2 / 13.5 min | 29.0 / 13.3 min |

Both exited 0 on 8/8 hosts with healthy updates (gradient norms 1.1–1.9);
peak HBM was unchanged (53.9 and 80.2 GiB). Decode time depends on how long
the sampled answers are, so the 1024² steps vary more than their prefill.

### Actor vision attention blocks

Training (the actor) runs the row-owned vision attention forward and
backward, also with the 128 defaults. `performance.actor_vision_splash_blocks`
sets its forward, dK/dV and dQ blocks (3, 6 or 8 values; 6 fuses the dQ and
dK/dV backward). Rows are padded to a multiple of every block.
`scripts/bench_vision_splash.py --actor`, one row and layer on one v5p chip:

| Blocks: fwd / dkv / dq | 39,204 patches, fwd + bwd | 4,096 patches |
| --- | --- | --- |
| 128 everywhere (default) | 2.187 s | 23.9 ms |
| fwd 1024, 1024, 512; bwd 128 | 1.841 s | 19.8 ms |
| fwd + dkv + dq all 1024 / 512 | 0.261 s | 3.2 ms |
| **fwd 1024, 1024, 512 + fused bwd 1024, 1024, 512** (both configs) | **0.202 s** | **2.5 ms** |

Gradients differ from the defaults by 0.02–0.27% relative RMS (dq is the
largest, with the fused backward).

Both smoke configs, default vs tuned actor blocks (`QWEN3VL_MICRO_TIMING=1`,
commit 7e309b5, rank 0):

| | Native, default | Native, tuned | 1024², default | 1024², tuned |
| --- | --- | --- | --- | --- |
| Update 1 (with compile) | 793 s | 375 s | 405 s | 398 s |
| Warm update | 626 s | **216 s** | 25.3 s | **13.8 s** |
| Trainer start to exit | 29.2 min | **15.3 min** | 13.4 min | 13.1 min |
| Peak HBM per chip | 53.9 GiB | 54.3 GiB | 80.2 GiB | 80.5 GiB |

Step-1 rollouts are deterministic and were identical in each pair, so update
1 trained on the same batch. Its loss agreed to 1e-4 (native −0.00420 vs
−0.00407; 1024² 0.170106 vs 0.170093). The gradient norm moved more (native
1.10 → 1.31, 1024² 1.47 → 0.76). It is set by a few tokens whose policy ratio
against the sampler is extreme (up to 5.9), and rounding alone moves those:
padding the actor rows further, which is exact in real arithmetic, moved it
to 1.17 (native, 65,536 patches) and to 1.04 (1024², 8,192 patches). The
unfused backward gave 0.761754 against the fused 0.761759, so the backward
kernel is not the cause. The tuned blocks stay at the rounding level; a
longer run would show any effect on learning.

What is left at native resolution is mostly decode, the remaining actor
update (decoder forward/backward for 11k-token rows) and about 1 s of host
image processing. Further options: split each vision window over a host's 4
chips (every chip computes all of it, in rollout and in the actor's
tensor-parallel group), and share one vision encoding across a prompt's 8
actor rows.

The smoke runs again with both (commit 10ee904; rank 0, warm second step):

| | Original | `prefill_once` | + skip + blocks |
| --- | --- | --- | --- |
| Native rollout step | 139 s (prefill 128 s) | 34 s (prefill 28.5 s) | **12.0 s (prefill 4.9 s)** |
| 1024² rollout step | 31 s (prefill 15.0 s) | 11.6 s (prefill 2.6 s) | **9.7 s (prefill 1.9 s)** |
| Trainer start to exit, native / 1024² | 36.6 / 13.2 min | 33.2 / 13.5 min | 29.0 / 13.3 min |

Both exited 0 on 8/8 hosts with healthy updates (gradient norms 1.1–1.9);
peak HBM was unchanged (53.9 and 80.2 GiB). Decode time depends on how long
the sampled answers are, so the 1024² steps vary more than their prefill.

What is left is small: the dense vision layers, the decoder prefill and about
1 s of host image processing. Further options are splitting each window over
a host's 4 chips (every chip still computes all of it) and the same block
sizes for the actor's vision attention, which also replicates the tower over
its 4 tensor-parallel chips and still uses the 128 defaults in both
directions.

## Smoke runs

On 2026-10-14 both configs ran on `zhuangl-v5p-64` (us-central1-a) from
commits a8b3897 (native) and 8db194d (1024², after the review fixes). Each
run did two optimizer updates plus held-out evaluation at updates 0 and 2,
with checkpoints and W&B off. Data was a pinned subset: the first 16 rows of
`Mini-o3/VisualProbe_train@5bab6af` (3023 × 1700 to 7152 × 4719 photos, so
both native-size and capped images) and the first 8 rows of
`Mini-o3/VisualProbe_Hard@bbe9b7a`. Overrides:
`training.max_steps=2 checkpoint.disabled=true evaluation.max_examples=8`,
plus `data.train_epochs=4` for 1024² (16 rows, 32 prompts per update).

| | Native | 1024² |
| --- | --- | --- |
| Hosts finished (exit 0) | 8 / 8 | 8 / 8 |
| Rollout vision shapes | one (313,632 patches, 9 windows); held-out chunks 131,072 | one (131,072, 33); held-out 16,384 |
| Actor vision shapes | (39,204, 2, 39,204) for every row | (4,096, 2, 4,096) for every row |
| Update 1: loss, gradient norm, mean ratio | 0.195, 2.83, 0.9996 | 0.209, 1.49, 0.9999 |
| Update 2: loss, gradient norm, mean ratio | −0.006, 1.27, 1.0004 | 0.219, 2.08, 0.9997 |
| Training bucket efficiency | 0.86, 0.88 | 0.62, 0.55 |
| Held-out (greedy, 8 Hard questions), update 0 and 2 | 3 / 8 and 3 / 8 | 3 / 8 and 3 / 8 |
| Held-out truncated / extraction failures | 1 / 1 | 0 / 0 |

The format reward was 0 throughout: Qwen3-VL-8B-Instruct answers with
`\boxed{}` but without `<think>` tags. Eight questions is far too few to
compare the two resolutions; the runs show that every stage works, not
accuracy.

## Limits

- One image per question. The caps and padding are sized per image; several
  high-resolution images per prompt would multiply every width above.
- Every actor row recomputes the vision tower forward and backward for its
  prompt's image (8× per prompt). Sharing it across a group's rows (summing
  their gradients through one encoding) would cut that by up to 8×.
- The VisualProbe reward is a normalized (or literal) exact match of the
  last `\boxed{}`. Mini-o3 grades with an LLM judge, which accepts
  paraphrases this rule rejects.
- `TrainerConfig.max_image_patches` assumes the area cap is above the
  processor's 65,536-pixel minimum; the processor upsamples images below it
  to up to about 180k pixels. With a cap below that, such rows still train
  (they take the next actor bucket), but the rollout's vision window must be
  raised to hold them.
