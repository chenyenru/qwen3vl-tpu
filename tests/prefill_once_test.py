"""CPU: QWEN3VL_PREFILL_ONCE prefills each repeated prompt once with unchanged results."""

import dataclasses
import types

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model
from qwen3vl import sampler
from qwen3vl import utils
from qwen3vl import vision
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from tests.vision_ownership_test import _config as _base_vision_config

PAD, IMAGE_PAD, WIDTH, CACHE = 0, 99, 16, 32
GRID = np.asarray([[1, 4, 4]], np.int32)  # 16 patches -> 4 vision tokens
TEXT = {'a': [5, 6, 7], 'b': [8, 9]}


def _vision_config():
  return dataclasses.replace(
      _base_vision_config(), out_hidden_size=32, mrope_section=(2, 1, 1),
      image_pad_id=IMAGE_PAD)


def _sampler():
  config = model.ModelConfig(
      num_layers=2, vocab_size=128, embed_dim=32, hidden_dim=48, num_heads=4,
      head_dim=8, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=jnp.float32, decoder_attention_backend='xla',
      vision_config=_vision_config(),
  )
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(3))
  keys = iter(jax.random.split(jax.random.key(7), 256))
  nnx.update(qwen, jax.tree.map(
      lambda x: (0.3 * jax.random.normal(next(keys), x.shape)).astype(x.dtype)
      if x.ndim > 1 else x,
      nnx.state(qwen, nnx.Param)))
  processor = types.SimpleNamespace(
      tokenizer=types.SimpleNamespace(
          pad_token_id=PAD, eos_token_id=2,
          decode=lambda ids, skip_special_tokens=True: ' '.join(map(str, ids))))
  return sampler.Qwen3VLSampler(qwen, processor, CACHE)


def _fake_encode_batch(calls):
  """Left-padded rows: text tokens, then 4 image pads per image (16 patches)."""

  def encode(processor, texts, images, *, vcfg, max_length, **_):
    calls.append(len(texts))
    tokens = np.full((len(texts), max_length), PAD, np.int32)
    mask = np.zeros_like(tokens)
    for row, (text, row_images) in enumerate(zip(texts, images)):
      ids = TEXT[text] + [IMAGE_PAD] * 4 * len(row_images)
      tokens[row, max_length - len(ids):] = ids
      mask[row, max_length - len(ids):] = 1
    positions = np.maximum(np.cumsum(mask, axis=1) - 1, 0).astype(np.int32)
    flat = [image for row_images in images for image in row_images]
    grid = vision.compute_grid_data(
        np.repeat(GRID, len(flat), axis=0), vcfg,
        row_image_counts=[len(row_images) for row_images in images])
    return utils.EncodedBatch(
        input_tokens=tokens, input_mask=mask,
        completion_mask=np.zeros(tokens.shape, bool),
        positions=np.broadcast_to(positions, (3,) + tokens.shape).copy(),
        pixel_values=np.concatenate(flat), vision_grid=grid)

  return encode


def _generate(monkeypatch, enabled, prompts, images, **kwargs):
  calls = []
  monkeypatch.setattr(sampler, 'PREFILL_ONCE', enabled)
  monkeypatch.setattr(sampler, 'encode_batch', _fake_encode_batch(calls))
  out = _sampler().generate_with_tokens(
      prompts=prompts, images=images, max_new_tokens=8, temperature=1.0,
      top_p=1.0, row_seeds=list(range(11, 11 + len(prompts))),
      forced_prompt_length=WIDTH, return_logprobs=True, **kwargs)
  return out, calls


@pytest.mark.parametrize('caps', [None, (80, 5, 80)])
def test_shared_prompts_give_identical_rollouts(monkeypatch, caps) -> None:
  rng = np.random.default_rng(0)
  image_a = rng.normal(size=(16, 12)).astype(np.float32)
  image_b = rng.normal(size=(16, 12)).astype(np.float32)
  prompts = ['a', 'a', 'b', 'b']
  images = [image_a, image_a, image_b, image_b]
  vision_kwargs = {} if caps is None else dict(
      forced_vision_length=caps[0], forced_vision_windows=caps[1],
      forced_vision_hw=caps[2])
  base, base_calls = _generate(monkeypatch, False, prompts, images, **vision_kwargs)
  once, once_calls = _generate(monkeypatch, True, prompts, images, **vision_kwargs)
  assert base_calls == [4] and once_calls == [2]
  np.testing.assert_array_equal(once['prompt_tokens'], base['prompt_tokens'])
  for got, want in zip(once['completion_tokens'], base['completion_tokens']):
    np.testing.assert_array_equal(got, want)
  for got, want in zip(once['completion_logprobs'], base['completion_logprobs']):
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
  assert once['completion_terminated'] == base['completion_terminated']
  # Rows of a group still sample differently from their own seeds.
  assert not np.array_equal(once['completion_tokens'][0], once['completion_tokens'][1])


def test_distinct_or_unequal_rows_are_not_shared(monkeypatch) -> None:
  rng = np.random.default_rng(1)
  image = rng.normal(size=(16, 12)).astype(np.float32)
  copy = image.copy()  # equal pixels but another object: not shared
  _, calls = _generate(monkeypatch, True, ['a', 'a'], [image, copy])
  assert calls == [2]
  _, calls = _generate(monkeypatch, True, ['a', 'a', 'b'], [image, image, image])
  assert calls == [3]


def test_shared_row_helpers() -> None:
  image = object()
  assert sampler._shared_prompt_rows(['a', 'b'], [[image], [image]]) is None
  unique, inverse = sampler._shared_prompt_rows(
      ['a', 'b', 'a', 'b'], [[image]] * 4)
  np.testing.assert_array_equal(unique, [0, 1])
  np.testing.assert_array_equal(inverse, [0, 1, 0, 1])
  assert sampler._shared_prompt_rows(['a', 'a', 'b'], [[]] * 3) is None
  # 8 native rows of one prompt -> one 39,204-patch image and its pad window.
  assert sampler._scale_vision_target((313632, 9, 313632), 1, 8) == (39204, 2, 39204)
  assert sampler._scale_vision_target((65536, 17, 65536), 2, 16) == (8192, 3, 8192)
  assert sampler._scale_vision_target((100, 9, 100), 1, 8) is None
  # 16,388 / 4 = 4,097 patches cannot be merged 2 x 2: do not share.
  assert sampler._scale_vision_target((16388, 5, 16388), 1, 4) is None


def test_shape_measurement_processes_each_image_once() -> None:
  processed = []

  def image_processor(images, return_tensors=None):
    processed.append(len(images))
    sizes = {id(image): image.shape for image in images}
    return {'image_grid_thw': [[1, *sizes[id(image)]] for image in images]}

  rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout.__new__(
      qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout)
  rollout._processor = types.SimpleNamespace(image_processor=image_processor)
  big, small = np.zeros((198, 198)), np.zeros((64, 64))
  shape = rollout.measure_vision_shape([big] * 8 + [small] * 8)
  assert processed == [2]
  assert shape == (8 * 39204 + 8 * 4096, 17, 8 * 39204 + 8 * 4096)
