"""CPU: a ~10-megapixel image through the processor, vision tower, rollout and actor.

The 8B model is never materialized: ``jax.eval_shape`` traces the real
Qwen3-VL-8B graph on abstract parameters, so every shape (and the absence of
the old O(rows x total-patches) feature packing) is checked without TPU memory.
On CPU the vision and decoder attention take their dense reference paths; the
TPU Splash kernels are exercised by the hardware smoke run.

Tests that need the real tokenizer read QWEN3VL_TEST_MODEL_DIR (a Qwen3-VL
checkpoint directory) and are skipped without it.
"""

import functools
import os
from pathlib import Path
import types

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
import pytest
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
    smart_resize,
)

from qwen3vl import model as model_lib
from qwen3vl import vision
from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib
from qwen3vl.grpo import runtime
from qwen3vl.grpo import training
from qwen3vl.utils import encode_batch, load_processor

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = os.environ.get('QWEN3VL_TEST_MODEL_DIR')
needs_tokenizer = pytest.mark.skipif(
    not MODEL_DIR, reason='QWEN3VL_TEST_MODEL_DIR is not set'
)
# Longest VisualProbe question + instruction + chat template, in Qwen3-VL
# tokens besides the image (train split; Hard/Medium/Easy are shorter).
MAX_TEXT_TOKENS = 95
# The checkpoint's own preprocessor_config.json (Qwen/Qwen3-VL-8B-Instruct).
CHECKPOINT_IMAGE_PROCESSOR = {
    'size': {'longest_edge': 16777216, 'shortest_edge': 65536},
    'patch_size': 16, 'temporal_patch_size': 2, 'merge_size': 2,
    'image_mean': [0.5, 0.5, 0.5], 'image_std': [0.5, 0.5, 0.5],
}
QUESTION = (
    'What is written on the small sign to the left of the second bridge? '
    + data_lib.visualprobe_reward.INSTRUCTION
)


def _recipe(name, monkeypatch):
  for variable in ('MODEL_DIR', 'BUCKET_MOUNT', 'REMOTE_HOME',
                   'VISUALPROBE_TRAIN_DIR', 'VISUALPROBE_HARD_DIR'):
    monkeypatch.setenv(variable, f'/{variable.lower()}')
  return config_lib.TrainerConfig.from_yaml(ROOT / 'config/grpo' / name)


@pytest.fixture
def native(monkeypatch):
  return _recipe('visualprobe-8b-native.yaml', monkeypatch)


@pytest.fixture
def downscaled(monkeypatch):
  return _recipe('visualprobe-8b-1024.yaml', monkeypatch)


def _image(width, height, seed=0):
  pixels = np.random.default_rng(seed).integers(
      0, 255, (height, width, 3), dtype=np.uint8)
  return Image.fromarray(pixels)


def _image_processor(max_pixels):
  processor = types.SimpleNamespace(
      image_processor=Qwen2VLImageProcessor.from_dict(CHECKPOINT_IMAGE_PROCESSOR))
  runtime.set_max_image_pixels(processor, max_pixels)
  return processor.image_processor


@functools.cache
def _abstract_8b(decoder_attention='xla'):
  config = model_lib.ModelConfig.qwen3vl_8b()
  config.decoder_attention_backend = decoder_attention
  abstract = nnx.eval_shape(lambda: model_lib.Qwen3VL(config, rngs=nnx.Rngs(0)))
  graphdef, state = nnx.split(abstract)
  return config, abstract, graphdef, state


def _patches(height, width, max_pixels):
  h, w = smart_resize(height, width, factor=32, min_pixels=65536,
                      max_pixels=max_pixels)
  return (h // 16) * (w // 16)


# --------------------------------------------------------------------------
# Recipes
# --------------------------------------------------------------------------


@pytest.mark.parametrize('name', ['native', 'downscaled'])
def test_recipe_shapes_hold_the_largest_image(name, request):
  config = request.getfixturevalue(name)
  rows = config.rollout_batch_size
  cap = config.max_image_patches
  assert (config.forced_vision_length, config.forced_vision_windows,
          config.forced_vision_hw) == (rows * cap, rows + 1, rows * cap)
  window = config.performance.vision_window_max
  assert window >= cap and window % 128 == 0
  assert config.performance.actor_vision_min_patches == cap
  for width in (config.rollout_prompt_len, config.evaluation.prompt_length):
    assert width >= cap // 4 + MAX_TEXT_TOKENS and width % 128 == 0
  assert config.rollout_cache_size >= config.rollout_prompt_len + config.max_new_tokens
  assert config.train_micro_batch_size == config.num_prompts * config.mesh_shape[0]
  assert config.num_prompts * config.num_generations == rows
  admit = config.performance.decode_cb_admit
  if config.performance.decode_cb_slots:
    assert (config.forced_vision_length * admit) % rows == 0


def test_native_recipe_is_about_ten_megapixels(native, downscaled):
  assert native.max_image_pixels == 3168**2 == 10_036_224
  assert native.max_image_patches == 39_204  # 9,801 merged vision tokens
  assert native.decoder_attention_backend == 'splash-position-gqa-v1'
  assert downscaled.max_image_pixels == 1024**2
  assert downscaled.max_image_patches == 4096


# --------------------------------------------------------------------------
# Processor
# --------------------------------------------------------------------------


@pytest.mark.parametrize('size,grid', [
    ((3162, 3162), (1, 198, 198)),  # 9,998,244 px: kept, sides rounded to 32
    ((4000, 2500), (1, 156, 250)),  # 10,000,000 px: kept
    ((7360, 4912), (1, 160, 242)),  # 36 Mpx VisualProbe photo: downscaled
])
def test_processor_native_cap(native, size, grid):
  processor = _image_processor(native.max_image_pixels)
  out = processor(images=[_image(*size)], return_tensors=None)
  np.testing.assert_array_equal(out['image_grid_thw'], [grid])
  patches = int(np.prod(grid))
  assert np.asarray(out['pixel_values']).shape == (patches, 3 * 2 * 16 * 16)
  assert patches <= native.max_image_patches


def test_processor_downscaled_cap(downscaled):
  processor = _image_processor(downscaled.max_image_pixels)
  out = processor(images=[_image(3162, 3162)], return_tensors=None)
  np.testing.assert_array_equal(out['image_grid_thw'], [[1, 64, 64]])
  assert np.asarray(out['pixel_values']).shape == (4096, 1536)


@pytest.mark.parametrize('max_pixels', [3168**2, 10_000_000, 1024**2, 512**2])
def test_patch_cap_bounds_every_aspect_ratio(max_pixels):
  config = config_lib.TrainerConfig.from_dict(
      {'vision': {'max_image_pixels': max_pixels}})
  rng = np.random.default_rng(0)
  sizes = [(3162, 3162), (2500, 4000), (4912, 7360), (200, 30000),
           *rng.integers(64, 12000, size=(500, 2)).tolist()]
  worst = max(_patches(h, w, max_pixels) for h, w in sizes
              if max(h, w) / min(h, w) <= 200)
  assert worst <= config.max_image_patches


# --------------------------------------------------------------------------
# Vision encoder
# --------------------------------------------------------------------------


def test_vision_window_admits_a_ten_megapixel_frame(native, monkeypatch):
  grid = np.asarray([[1, 198, 198]], dtype=np.int32)
  vcfg = model_lib.ModelConfig.qwen3vl_8b().vision_config
  monkeypatch.setattr(vision, 'VISION_WINDOW_MAX',
                      native.performance.vision_window_max)
  data = vision.compute_grid_data(grid, vcfg, row_image_counts=[1])
  assert np.asarray(data.cu_seqlens).tolist() == [0, 39204]
  monkeypatch.setattr(vision, 'VISION_WINDOW_MAX', 1024)  # the Geo3K window
  with pytest.raises(ValueError, match='exceeds QWEN3VL_VISION_WINDOW_MAX'):
    vision.compute_grid_data(grid, vcfg, row_image_counts=[1])


def _padded_rollout_grid(grids, caps):
  vcfg = model_lib.ModelConfig.qwen3vl_8b().vision_config
  grid = vision.compute_grid_data(
      np.asarray(grids, dtype=np.int32), vcfg, row_image_counts=[1] * len(grids))
  patches = int(sum(np.prod(g) for g in grids))
  # Pixels are padded separately; one channel keeps this test small.
  _, padded = vision.pad_vision_inputs(
      np.zeros((patches, 1), np.float32), grid, target_patches=caps[0],
      target_windows=caps[1], target_hw=caps[2])
  return padded


def test_vision_tower_shapes_rollout_and_actor(native):
  config, _, graphdef, state = _abstract_8b()
  caps = (native.forced_vision_length, native.forced_vision_windows,
          native.forced_vision_hw)
  rollout_grid = _padded_rollout_grid([[1, 198, 198]] * 8, caps)

  def encode(state, pixels, grid):
    return nnx.merge(graphdef, state).encode_vision(pixels, grid)

  rollout = jax.eval_shape(
      encode, state, jax.ShapeDtypeStruct((caps[0], 1536), jnp.bfloat16),
      rollout_grid)
  assert rollout.tokens.shape == (caps[0] // 4, 4096)
  assert [f.shape for f in rollout.deepstack] == [(caps[0] // 4, 4096)] * 3

  vcfg = config.vision_config
  flat = vision.compute_grid_data(
      np.asarray([[1, 198, 198], [1, 156, 250]], dtype=np.int32), vcfg,
      row_image_counts=[1, 1])
  _, owned = vision.pad_vision_rows(
      np.zeros((39204 + 39000, 1), np.float32), flat,
      target_patches=native.max_image_patches, target_windows=2,
      target_hw=native.max_image_patches, spatial_merge_size=2)
  actor = jax.eval_shape(
      encode, state, jax.ShapeDtypeStruct((2, 39204, 1536), jnp.bfloat16), owned)
  assert actor.tokens.shape == (2, 9801, 4096)
  np.testing.assert_array_equal(owned.row_token_counts, [9801, 9750])


def test_row_packing_is_bounded_by_text_width():
  rng = np.random.default_rng(0)
  counts = jnp.asarray([3, 1, 2], dtype=jnp.int32)
  features = vision.VisionEmbeddings(
      tokens=jnp.asarray(rng.normal(size=(6, 5)), jnp.float32),
      deepstack=(jnp.asarray(rng.normal(size=(6, 5)), jnp.float32),))
  full = features.with_batch_dim(3, row_token_counts=counts)
  bounded = features.with_batch_dim(3, row_token_counts=counts, max_row_tokens=4)
  assert full.tokens.shape == (3, 6, 5) and bounded.tokens.shape == (3, 4, 5)
  np.testing.assert_array_equal(bounded.tokens, full.tokens[:, :4])
  np.testing.assert_array_equal(bounded.deepstack[0], full.deepstack[0][:, :4])
  mask = jnp.asarray([[0, 1, 1, 1], [1, 0, 0, 0], [0, 0, 1, 1]], dtype=bool)
  hidden = jnp.zeros((3, 4, 5))
  np.testing.assert_array_equal(
      model_lib.Qwen3VL._inject_vision(hidden, mask, bounded.tokens),
      model_lib.Qwen3VL._inject_vision(hidden, mask, full.tokens))


def test_rollout_vision_buckets(native):
  caps = (native.forced_vision_length, native.forced_vision_windows,
          native.forced_vision_hw)
  def bucket(patches, windows):
    return runtime.resolve_actor_vision_padding_targets(
        np.asarray([[[patches, windows, patches]]]), max_patches=caps[0],
        max_windows=caps[1], max_hw=caps[2])[0][0]
  assert bucket(8 * 39204, 9) == caps[0]          # 8 native frames: the cap
  assert bucket(4 * 39204, 5) == 262144           # a held-out chunk of 4
  assert bucket(8 * 10920, 9) == 131072           # 8 x 2000 x 1398 photos


# --------------------------------------------------------------------------
# Rollout prompt and prefill, actor batch and gradient (real tokenizer)
# --------------------------------------------------------------------------


@pytest.fixture(scope='module')
def processor():
  return load_processor(MODEL_DIR)


@needs_tokenizer
def test_rollout_prompt_and_prefill(native, processor, monkeypatch):
  runtime.set_max_image_pixels(processor, native.max_image_pixels)
  monkeypatch.setattr(vision, 'VISION_WINDOW_MAX',
                      native.performance.vision_window_max)
  config, abstract, graphdef, state = _abstract_8b(native.decoder_attention_backend)
  rows = native.rollout_batch_size
  image = _image(3162, 3162)
  prompt = data_lib.apply_chat_template(processor, QUESTION, native.system_prompt)
  # Exactly what Qwen3VLSampler._start_generation does with forced shapes.
  batch = encode_batch(
      processor, [prompt] * rows, [[image]] * rows, vcfg=config.vision_config,
      max_length=native.rollout_prompt_len, padding='max_length',
      truncation=False, pad_to_multiple_of=None, padding_side='left')
  assert batch.input_tokens.shape == (rows, native.rollout_prompt_len)
  np.testing.assert_array_equal(
      (batch.input_tokens == config.vision_config.image_pad_id).sum(axis=1),
      [9801] * rows)
  pixels, grid = vision.pad_vision_inputs(
      batch.pixel_values, batch.vision_grid,
      target_patches=native.forced_vision_length,
      target_windows=native.forced_vision_windows,
      target_hw=native.forced_vision_hw)
  assert pixels.shape == (native.forced_vision_length, 1536)
  assert np.asarray(grid.cu_seqlens).shape == (native.forced_vision_windows + 1,)

  def prefill(state, tokens, positions, pixels, grid, mask):
    qwen = nnx.merge(graphdef, state)
    cache = qwen.init_cache(rows, native.rollout_cache_size, jnp.bfloat16)
    return qwen(tokens, positions, pixels, grid, cache, mask,
                last_token_logits_only=True)

  logits, cache = jax.eval_shape(
      prefill, state, batch.input_tokens, batch.positions,
      jax.ShapeDtypeStruct(pixels.shape, jnp.bfloat16), grid,
      batch.input_mask.astype(bool))
  assert logits.shape == (rows, 1, config.vocab_size)
  assert cache['layer_0']['k'].shape[:2] == (rows, native.rollout_cache_size)


@needs_tokenizer
def test_actor_batch_and_gradient(native, processor, monkeypatch):
  runtime.set_max_image_pixels(processor, native.max_image_pixels)
  monkeypatch.setattr(runtime, 'ACTOR_VISION_MIN_PATCHES',
                      native.performance.actor_vision_min_patches)
  config, _, graphdef, state = _abstract_8b(native.decoder_attention_backend)
  images = [_image(3162, 3162), _image(4000, 2500, seed=1)]
  prompts = [data_lib.apply_chat_template(processor, QUESTION, native.system_prompt)] * 2
  rollout_prompt = encode_batch(
      processor, prompts, [[image] for image in images], vcfg=config.vision_config,
      max_length=native.rollout_prompt_len, padding='max_length',
      truncation=False, pad_to_multiple_of=None, padding_side='left')
  completions = [np.arange(700, dtype=np.int32) + 10,
                 np.arange(300, dtype=np.int32) + 10]
  bucket = runtime.select_sequence_length_bucket(
      native.rollout_prompt_len + 700, native.train_seq_len_buckets)
  encoded = data_lib.build_exact_trajectory(
      processor, prompts, images, rollout_prompt.input_tokens, completions,
      vcfg=config.vision_config, max_seq_len=bucket)
  assert encoded.input_tokens.shape == (2, 11264)
  assert int(encoded.completion_mask.sum()) == 1000
  shape = vision.row_vision_shapes(
      encoded.pixel_values, encoded.vision_grid, spatial_merge_size=2)
  assert shape == (39204, 2, 39204)
  # The runner's actor targets: the per-image cap is an extra bucket.
  def target_for(row_shape):
    return runtime.resolve_actor_vision_padding_targets(
        np.asarray([[row_shape]]), max_patches=native.forced_vision_length,
        max_windows=native.forced_vision_windows,
        max_hw=native.forced_vision_hw,
        patch_buckets=(*runtime.ACTOR_VISION_PATCH_BUCKETS,
                       native.max_image_patches))[0]
  target = target_for(shape)
  assert target == (39204, 2, 39204)
  # Smaller images pad to the same single actor shape; an unexpectedly larger
  # row takes the next bucket instead of failing.
  assert target_for((10920, 2, 10920)) == target
  assert target_for((39300, 2, 39300)) == (65536, 2, 65536)
  pixels, grid = vision.pad_vision_rows(
      encoded.pixel_values, encoded.vision_grid, target_patches=target[0],
      target_windows=target[1], target_hw=target[2], spatial_merge_size=2)
  assert pixels.shape == (2, 39204, 1536)

  def gradient(state, tokens, positions, pixels, grid, mask, completion):
    qwen = nnx.merge(graphdef, state)
    return training._completion_grad_step_impl(
        qwen, tokens, positions, pixels, grid, mask, completion,
        jnp.ones((2,), jnp.float32), jnp.zeros((2, tokens.shape[1] - 1)),
        loss_agg_mode='token-mean')

  loss, _, grads = jax.eval_shape(
      gradient, state, encoded.input_tokens, encoded.positions,
      jax.ShapeDtypeStruct(pixels.shape, jnp.bfloat16), grid,
      encoded.input_mask.astype(bool), encoded.completion_mask)
  assert loss.shape == ()
  patch_kernel = grads['visual']['patch_embed']['proj']['kernel']
  assert patch_kernel.shape == (1536, 1152)
