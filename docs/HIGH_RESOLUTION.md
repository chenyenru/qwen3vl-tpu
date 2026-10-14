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
training row, so each prompt's image is processed 24 times per step (8 for
the rollout shape measurement, 8 rollout rows, 8 actor rows).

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

Rollout prefill is the slow part at native resolution. Per-image vision
attention runs replicated on each host's 4 chips (the windowed Splash call
is not sharded over windows), and each prompt's image is encoded once per
generation. Sharding the windows over the local chips and encoding each image
once per prompt would cut it by up to 4× and 8×.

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
- The rollout encodes each prompt's image once per generation (8×), and every
  actor row recomputes its own vision tower. Encoding each image once per
  group would cut rollout vision work by 8×.
- The VisualProbe reward is a normalized (or literal) exact match of the
  last `\boxed{}`. Mini-o3 grades with an LLM judge, which accepts
  paraphrases this rule rejects.
- `TrainerConfig.max_image_patches` assumes the area cap is above the
  processor's 65,536-pixel minimum; the processor upsamples images below it
  to up to about 180k pixels. With a cap below that, such rows still train
  (they take the next actor bucket), but the rollout's vision window must be
  raised to hold them.
