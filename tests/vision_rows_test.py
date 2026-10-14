"""CPU tests for per-row vision padding (completion micro-batch > 1 with ragged images)."""

import dataclasses

from flax import nnx
import numpy as np
import pytest

from qwen3vl import model
from qwen3vl import vision
from tests.vision_ownership_test import _config as _base_config

GRIDS = np.asarray([[1, 4, 4], [1, 4, 8], [1, 8, 4]], dtype=np.int32)  # 16, 32, 32 patches


def _config():
  return dataclasses.replace(_base_config(), num_position_embeddings=16)


def _flat(grids=GRIDS):
  grid = vision.compute_grid_data(grids, _config(), row_image_counts=[1] * len(grids))
  patches = int(np.sum(np.prod(grids, axis=1)))
  rng = np.random.default_rng(0)
  return rng.normal(size=(patches, 12)).astype(np.float32), grid


def _fields(grid):
  return {f.name: np.asarray(getattr(grid, f.name)) for f in dataclasses.fields(grid)
          if f.metadata.get('pytree_node', True)}


def test_split_rows_equals_per_row_grid_data() -> None:
  pixels, grid = _flat()
  rows = vision.split_vision_rows(pixels, grid, spatial_merge_size=2)
  start = 0
  for r, (row_pixels, row_grid) in enumerate(rows):
    width = int(np.prod(GRIDS[r]))
    want = vision.compute_grid_data(GRIDS[r:r + 1], _config(), row_image_counts=[1])
    np.testing.assert_array_equal(row_pixels, pixels[start:start + width])
    got_f, want_f = _fields(row_grid), _fields(want)
    for name in want_f:
      np.testing.assert_array_equal(got_f[name], want_f[name], err_msg=name)
    start += width


def test_row_shapes_and_padding_match_single_row_padding() -> None:
  pixels, grid = _flat()
  assert vision.row_vision_shapes(pixels, grid, spatial_merge_size=2) == (32, 2, 32)
  target = (64, 2, 64)  # room for a pad window in every row
  owned_pixels, owned = vision.pad_vision_rows(
      pixels, grid, target_patches=target[0], target_windows=target[1],
      target_hw=target[2], spatial_merge_size=2)
  assert owned_pixels.shape == (3, 64, 12)
  assert owned.cu_seqlens.shape == (3, 3)
  assert owned.pos_embed_idx.shape == (3, 4, 64)
  np.testing.assert_array_equal(owned.row_token_counts, [4, 8, 8])
  for r, (row_pixels, row_grid) in enumerate(
      vision.split_vision_rows(pixels, grid, spatial_merge_size=2)):
    want_pixels, want = vision.pad_vision_inputs(
        row_pixels, row_grid, target_patches=target[0],
        target_windows=target[1], target_hw=target[2])
    np.testing.assert_array_equal(owned_pixels[r], want_pixels)
    for name, value in _fields(want).items():
      if name != 'row_token_counts':
        np.testing.assert_array_equal(np.asarray(getattr(owned, name))[r], value, err_msg=name)
  # Pad patches live in their own window after the real ones.
  np.testing.assert_array_equal(owned.cu_seqlens[0], [0, 16, 64])


def test_padded_rows_encode_like_micro_batch_one() -> None:
  """Each row's real vision tokens equal the micro-batch-1 (single owner, padded) result."""
  config = model.ModelConfig(
      num_layers=1, vocab_size=16, embed_dim=4, hidden_dim=8, num_heads=1,
      head_dim=4, num_kv_heads=1, rope_theta=10_000, norm_eps=1e-6,
      vision_config=_config(),
  )
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(0))
  pixels, grid = _flat()
  target = (64, 2, 64)
  owned_pixels, owned = vision.pad_vision_rows(
      pixels, grid, target_patches=target[0], target_windows=target[1],
      target_hw=target[2], spatial_merge_size=2)
  batched = qwen.encode_vision(owned_pixels, owned)
  for r, (row_pixels, row_grid) in enumerate(
      vision.split_vision_rows(pixels, grid, spatial_merge_size=2)):
    mb1_pixels, mb1_grid = vision.with_row_owner_axis(
        *vision.pad_vision_inputs(row_pixels, row_grid, target_patches=target[0],
                                  target_windows=target[1], target_hw=target[2]),
        spatial_merge_size=2)
    mb1 = qwen.encode_vision(mb1_pixels, mb1_grid)
    real = int(row_grid.row_token_counts[0])
    np.testing.assert_array_equal(np.asarray(batched.tokens[r, :real]),
                                  np.asarray(mb1.tokens[0, :real]))
    # And the pad window does not leak into the real tokens at all.
    unpadded = qwen.encode_vision(row_pixels, row_grid)
    np.testing.assert_allclose(np.asarray(batched.tokens[r, :real]),
                               np.asarray(unpadded.tokens), rtol=1e-5, atol=1e-6)


def test_split_rejects_padded_or_misaligned_inputs() -> None:
  pixels, grid = _flat()
  padded_pixels, padded = vision.pad_vision_inputs(
      pixels, grid, target_patches=96, target_windows=4, target_hw=96)
  with pytest.raises(ValueError, match='unpadded'):
    vision.split_vision_rows(padded_pixels, padded, spatial_merge_size=2)


def test_actor_vision_min_patches_floors_small_buckets(monkeypatch) -> None:
  from qwen3vl.grpo import runtime
  gathered = np.asarray([[[512, 2, 512], [1024, 2, 1024]],
                         [[300, 2, 300], [700, 2, 700]]], dtype=np.int32)
  caps = dict(max_patches=65536, max_windows=2, max_hw=65536)
  assert runtime.resolve_actor_vision_padding_targets(gathered, **caps) == (
      (512, 2, 512), (1024, 2, 1024))
  monkeypatch.setattr(runtime, 'ACTOR_VISION_MIN_PATCHES', 1024)
  assert runtime.resolve_actor_vision_padding_targets(gathered, **caps) == (
      (1024, 2, 1024), (1024, 2, 1024))
