"""CPU (Splash interpret): skipping the structural padding window and larger blocks."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import vision
from tests.vision_ownership_test import _config

HEADS, DIM = 2, 72  # Qwen3-VL vision heads are 72 wide


def _padded_cu(target=(512, 3, 512)):
  """cu_seqlens of two images padded like a rollout chunk: [0, 128, 328, 512]."""
  config = dataclasses.replace(_config(), num_position_embeddings=None)
  grids = np.asarray([[1, 8, 16], [1, 10, 20]], np.int32)  # 128 and 200 patches
  grid = vision.compute_grid_data(grids, config, row_image_counts=[1, 1])
  _, padded = vision.pad_vision_inputs(
      np.zeros((328, 1), np.float32), grid, target_patches=target[0],
      target_windows=target[1], target_hw=target[2])
  return padded


def _qkv(patches=512, seed=0):
  keys = jax.random.split(jax.random.key(seed), 3)
  return [jax.random.normal(key, (HEADS, patches, DIM), jnp.float32) for key in keys]


def _dense_windows(q, k, v, cu, scale):
  out = np.zeros(q.shape, np.float32)
  for start, end in zip(cu[:-1], cu[1:]):
    if end > start:
      s = np.einsum('hqd,hkd->hqk', q[:, start:end], k[:, start:end]) * scale
      w = np.exp(s - s.max(-1, keepdims=True))
      out[:, start:end] = np.einsum('hqk,hkd->hqd', w / w.sum(-1, keepdims=True),
                                    v[:, start:end])
  return out


def test_pad_vision_inputs_marks_structural_padding():
  padded = _padded_cu()
  assert padded.structural_padding
  np.testing.assert_array_equal(padded.cu_seqlens, [0, 128, 328, 512])
  assert not vision.compute_grid_data(
      np.asarray([[1, 8, 16]], np.int32), _config()).structural_padding


@pytest.mark.parametrize('cu_target', [(512, 3, 512), (512, 4, 512)])
def test_skipping_the_last_window_keeps_every_image_patch(cu_target):
  # (512, 3): the last window is the padding window [328, 512); (512, 4): the
  # padding window is window 2 and the last one is an empty fill window.
  cu = np.asarray(_padded_cu(target=cu_target).cu_seqlens)
  q, k, v = _qkv()
  scale = DIM ** -0.5
  attend = lambda **kw: np.asarray(vision._windowed_splash_vision_attention(
      q, k, v, jnp.asarray(cu), scale=scale, window=256, interpret=True, **kw))
  full, skipped = attend(), attend(skip_last_window=True)
  np.testing.assert_array_equal(skipped[:, :328], full[:, :328])
  np.testing.assert_allclose(
      full[:, :328], _dense_windows(np.asarray(q), np.asarray(k), np.asarray(v),
                                    cu, scale)[:, :328], rtol=2e-5, atol=2e-5)
  if cu_target[1] == 3:
    assert not skipped[:, 328:].any()  # skipped padding patches are zeros


def test_larger_blocks_round_the_window_up():
  cu = np.asarray(_padded_cu().cu_seqlens)
  q, k, v = _qkv(seed=1)
  attend = lambda **kw: np.asarray(vision._windowed_splash_vision_attention(
      q, k, v, jnp.asarray(cu), scale=DIM ** -0.5, window=256, interpret=True,
      skip_last_window=True, **kw))
  default = attend()
  # Slot 256 -> 384, and -> lcm(384, 256) = 768 for blocks that do not divide
  # each other.
  for blocks in ((384, 384, 128), (384, 256, 128)):
    blocked = attend(blocks=blocks)
    np.testing.assert_allclose(
        blocked[:, :328], default[:, :328], rtol=2e-5, atol=2e-5)


def test_block_parsing():
  assert vision.parse_splash_blocks('') is None
  assert vision.parse_splash_blocks('1024,1024,512') == (1024, 1024, 512)
  for bad in ('1024,1024', '1000,1024,512', '512,512,1024'):
    with pytest.raises(ValueError):
      vision.parse_splash_blocks(bad)


@pytest.mark.parametrize('blocks', [
    (256, 256, 128),                                # forward only
    (256, 256, 128, 256, 256, 128, 256, 256),       # separate dq / dkv
    (256, 256, 128, 256, 256, 128),                 # fused backward
])
def test_actor_blocks_keep_outputs_and_gradients(blocks):
  """Row-owned actor attention: tuned blocks match the 128 defaults."""
  keys = jax.random.split(jax.random.key(2), 4)
  shape = (2, HEADS, 328, DIM)  # two owners, padded to 384 or 512 inside
  q, k, v, cotangent = (jax.random.normal(key, shape, jnp.float32) for key in keys)
  cu = jnp.asarray([[0, 200, 328], [0, 128, 328]], jnp.int32)

  def loss(q, k, v, blocks):
    out = vision._splash_vision_attention(
        q, k, v, cu, scale=DIM ** -0.5, interpret=True, blocks=blocks)
    return jnp.sum(out * cotangent), out

  (_, want), want_grads = jax.value_and_grad(
      loss, argnums=(0, 1, 2), has_aux=True)(q, k, v, None)
  (_, got), got_grads = jax.value_and_grad(
      loss, argnums=(0, 1, 2), has_aux=True)(q, k, v, blocks)
  np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5)
  for name, a, b in zip('qkv', got_grads, want_grads):
    np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-4, err_msg=f'd{name}')
  assert vision.splash_sequence_unit(blocks) == 256


def test_actor_block_parsing():
  assert vision.parse_splash_blocks('1024,1024,512', lengths=(3, 6, 8)) == (1024, 1024, 512)
  assert len(vision.parse_splash_blocks('512,512,512,512,512,256', lengths=(3, 6, 8))) == 6
  with pytest.raises(ValueError):
    vision.parse_splash_blocks('512,512,512,512,256,512', lengths=(3, 6, 8))  # kv_dkv % compute
  with pytest.raises(ValueError):
    vision.parse_splash_blocks('512,512,512,512', lengths=(3, 6, 8))
  bs = vision._splash_block_sizes((512, 512, 256, 512, 512, 256))
  assert bs.use_fused_bwd_kernel and bs.block_q_dq is None
  bs = vision._splash_block_sizes((512, 512, 256))
  assert bs.block_q_dkv == 128 and not bs.use_fused_bwd_kernel
