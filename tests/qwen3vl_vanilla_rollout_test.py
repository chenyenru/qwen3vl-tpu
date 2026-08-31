# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Qwen3VLVanillaRollout.

These tests stub out the underlying Qwen3VLSampler so they run on CPU in
under a second — they verify the adapter contract (RolloutOutput shape,
prompt padding, image staging), not the model logic.
"""

import types
import unittest
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

# We import the module under test after defining the stubs so that
# ``Qwen3VLSampler`` can be patched.
from tunix.rl.rollout import base_rollout
from qwen3vl.rollout import qwen3vl_vanilla_rollout as rollout_lib


class _FakeTokenizer:

  def __init__(self):
    self.pad_token_id = 0
    self.eos_token_id = 999

  def decode(self, ids, skip_special_tokens=True):
    return ' '.join(str(int(i)) for i in ids)


class _FakeProcessor:

  def __init__(self):
    self.tokenizer = _FakeTokenizer()


class _FakeSampler:
  """Minimal stand-in for Qwen3VLSampler: returns canned token arrays."""

  def __init__(self, model, processor, cache_size):
    del model, cache_size
    self._processor = processor
    self.last_kwargs = None
    self._config = types.SimpleNamespace(remat_config='NONE')
    self._model_state = {'owned': object()}
    self._flattened_model_state = ()
    self._model_graphdef = None
    self._model = object()  # opaque; only identity checked

  def generate_with_tokens(self, **kwargs):
    self.last_kwargs = kwargs
    prompts = kwargs['prompts']
    bsz = len(prompts)
    prompt_tokens = np.array(
        [[0, 0, 1, 2, 3]] * bsz, dtype=np.int32  # 2 left-pad zeros
    )
    completion_tokens = [np.array([10, 11, 999, 12], dtype=np.int32)] * bsz
    # Pretend the sampler trimmed at EOS (999): completion is [10, 11].
    trimmed = [c[:2] for c in completion_tokens]
    texts = ['10 11'] * bsz
    return {
        'texts': texts,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': trimmed,
        'completion_terminated': [True] * bsz,
        'completion_logprobs': None,
        'token_buffer': None,
        'prompt_seq_len': prompt_tokens.shape[1],
    }


class _TinyModel(nnx.Module):

  def __init__(self, value):
    self.config = types.SimpleNamespace(remat_config='NONE')
    self.w = nnx.Param(jnp.asarray(value, dtype=jnp.bfloat16))


class _LifecycleSampler:

  def __init__(self, model, processor, cache_size):
    del cache_size
    self._processor = processor
    self._config = model.config
    self._model_graphdef = nnx.graphdef(model)
    self._model_state = nnx.variables(model)
    self._flattened_model_state = jax.tree.leaves(
        self._model_state, is_leaf=lambda x: isinstance(x, nnx.Variable)
    )

  @property
  def _model(self):
    return nnx.merge(self._model_graphdef, self._flattened_model_state)


class RolloutTest(unittest.TestCase):

  def _make(self):
    with mock.patch.object(
        rollout_lib.qwen3vl_sampler_lib, 'Qwen3VLSampler', _FakeSampler
    ):
      proc = _FakeProcessor()
      cache_cfg = base_rollout.CacheConfig(
          cache_size=128, num_layers=1, num_kv_heads=1, head_dim=1
      )
      return rollout_lib.Qwen3VLVanillaRollout(
          model=types.SimpleNamespace(), processor=proc, cache_config_or_size=cache_cfg
      )

  def _make_with_vision_caps(self):
    with mock.patch.object(
        rollout_lib.qwen3vl_sampler_lib, 'Qwen3VLSampler', _FakeSampler
    ):
      return rollout_lib.Qwen3VLVanillaRollout(
          model=types.SimpleNamespace(),
          processor=_FakeProcessor(),
          cache_config_or_size=128,
          forced_vision_length=4096,
          forced_vision_windows=5,
          forced_vision_hw=4096,
      )

  def test_generate_returns_rollout_output(self):
    r = self._make()
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4,
        max_prompt_length=8,
        temperature=0.0,
    )
    out = r.generate(prompts=['p1', 'p2'], rollout_config=cfg)
    self.assertEqual(len(out.text), 2)
    self.assertEqual(out.text[0], '10 11')
    self.assertEqual(len(out.tokens), 2)
    self.assertEqual(out.terminated, [True, True])
    self.assertEqual(out.prompt_seq_len, 8)
    np.testing.assert_array_equal(out.tokens[0], [10, 11])
    # Prompt should be left-padded to 8 (pad_value=0 from fake tokenizer).
    self.assertEqual(out.left_padded_prompt_tokens.shape, (2, 8))
    np.testing.assert_array_equal(
        out.left_padded_prompt_tokens[0], [0, 0, 0, 0, 0, 1, 2, 3]
    )

  def test_readiness_accessors_do_not_materialize_a_model(self):
    rollout = self._make()
    self.assertIs(rollout.model_config, rollout._sampler._config)
    self.assertIs(rollout.parameter_state(), rollout._sampler._model_state)

  def test_release_and_sync_rehydrate_exact_rollout_parameters(self):
    with mock.patch.object(
        rollout_lib.qwen3vl_sampler_lib,
        'Qwen3VLSampler',
        _LifecycleSampler,
    ):
      rollout = rollout_lib.Qwen3VLVanillaRollout(
          model=_TinyModel([1, 2, 3]),
          processor=_FakeProcessor(),
          cache_config_or_size=8,
      )
    released_bytes = rollout.release_parameter_buffers()
    self.assertGreater(released_bytes, 0)
    self.assertTrue(rollout.parameters_released)
    self.assertTrue(all(
        isinstance(value, jax.ShapeDtypeStruct)
        for value in jax.tree.leaves(rollout.parameter_state())
    ))
    with self.assertRaisesRegex(RuntimeError, 'released for actor training'):
      rollout.generate(
          prompts=['p'],
          rollout_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=1,
              max_prompt_length=1,
              temperature=0.0,
          ),
      )

    actor = _TinyModel([4, 5, 6])
    rollout.sync_from_actor(nnx.state(actor, nnx.Param))
    self.assertFalse(rollout.parameters_released)
    np.testing.assert_array_equal(
        np.asarray(rollout.model().w), np.asarray([4, 5, 6])
    )

  def test_generate_rejects_prompts_longer_than_max(self):
    r = self._make()
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4,
        max_prompt_length=3,
        temperature=0.0,
    )
    with self.assertRaisesRegex(ValueError, 'Refusing to drop'):
      r.generate(prompts=['p1'], rollout_config=cfg)

  def test_multi_host_seed_is_process_local(self):
    r = self._make()
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4,
        max_prompt_length=8,
        temperature=1.0,
        top_p=0.95,
        seed=7,
    )
    with (
        mock.patch.object(rollout_lib.jax, 'process_count', return_value=2),
        mock.patch.object(rollout_lib.jax, 'process_index', return_value=0),
    ):
      r.generate(prompts=['p1'], rollout_config=cfg)
      process_zero_seed = r._sampler.last_kwargs['seed']
    with (
        mock.patch.object(rollout_lib.jax, 'process_count', return_value=2),
        mock.patch.object(rollout_lib.jax, 'process_index', return_value=1),
    ):
      r.generate(prompts=['p1'], rollout_config=cfg)
      process_one_seed = r._sampler.last_kwargs['seed']

    self.assertNotEqual(process_zero_seed, process_one_seed)

  def test_replay_can_mark_seed_as_already_process_local(self):
    r = self._make()
    r.seed_is_process_local = True

    with (
        mock.patch.object(rollout_lib.jax, 'process_count', return_value=16),
        mock.patch.object(rollout_lib.jax, 'process_index', return_value=9),
    ):
      self.assertEqual(r.effective_seed(1234), 1234)

  def test_pending_images_forwarded_to_sampler(self):
    r = self._make()
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4, max_prompt_length=8, temperature=0.0,
    )
    fake_imgs = [object(), object()]
    r.set_pending_images(fake_imgs)
    r.generate(prompts=['a', 'b'], rollout_config=cfg)
    self.assertEqual(r._sampler.last_kwargs['images'], fake_imgs)
    # After one generate(), pending_images should be consumed (=None).
    self.assertIsNone(r._pending_images)

  def test_explicit_images_kwarg_overrides_pending(self):
    r = self._make()
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4, max_prompt_length=8, temperature=0.0,
    )
    fake_pending = [object(), object()]
    fake_explicit = [object(), object()]
    r.set_pending_images(fake_pending)
    r.generate(prompts=['a', 'b'], rollout_config=cfg, images=fake_explicit)
    self.assertEqual(r._sampler.last_kwargs['images'], fake_explicit)

  def test_image_count_mismatch_raises(self):
    r = self._make()
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4, max_prompt_length=8, temperature=0.0,
    )
    with self.assertRaisesRegex(ValueError, 'must match'):
      r.generate(
          prompts=['a', 'b'], rollout_config=cfg, images=[object()]
      )

  def test_pad_and_eos_ids(self):
    r = self._make()
    self.assertEqual(r.pad_id(), 0)
    self.assertEqual(r.eos_id(), 999)

  def test_negative_top_k_is_normalized_to_unrestricted(self):
    r = self._make()
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4,
        max_prompt_length=8,
        temperature=1.0,
        top_k=-1,
    )
    r.generate(prompts=['p1'], rollout_config=cfg)
    self.assertIsNone(r._sampler.last_kwargs['top_k'])

  def test_forced_vision_caps_are_forwarded_to_sampler(self):
    r = self._make_with_vision_caps()
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4, max_prompt_length=8, temperature=1.0
    )
    r.generate(prompts=['p1'], rollout_config=cfg, images=[object()])
    self.assertEqual(r._sampler.last_kwargs['forced_vision_length'], 4096)
    self.assertEqual(r._sampler.last_kwargs['forced_vision_windows'], 5)
    self.assertEqual(r._sampler.last_kwargs['forced_vision_hw'], 4096)

  def test_dynamic_vision_target_replaces_but_cannot_exceed_hard_caps(self):
    r = self._make_with_vision_caps()
    r.set_vision_padding_target((1024, 2, 2048))
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=4, max_prompt_length=8, temperature=1.0
    )
    r.generate(prompts=['p1'], rollout_config=cfg, images=[object()])
    self.assertEqual(r._sampler.last_kwargs['forced_vision_length'], 1024)
    self.assertEqual(r._sampler.last_kwargs['forced_vision_windows'], 2)
    self.assertEqual(r._sampler.last_kwargs['forced_vision_hw'], 2048)
    with self.assertRaisesRegex(ValueError, 'exceeds hard caps'):
      r.set_vision_padding_target((8192, 2, 4096))

  def test_partial_forced_vision_caps_are_rejected(self):
    with mock.patch.object(
        rollout_lib.qwen3vl_sampler_lib, 'Qwen3VLSampler', _FakeSampler
    ):
      with self.assertRaisesRegex(ValueError, 'must be set together'):
        rollout_lib.Qwen3VLVanillaRollout(
            model=types.SimpleNamespace(),
            processor=_FakeProcessor(),
            cache_config_or_size=128,
            forced_vision_length=4096,
        )

  def test_get_per_token_logps_raises_until_implemented(self):
    r = self._make()
    with self.assertRaises(NotImplementedError):
      r.get_per_token_logps(
          prompt_tokens=np.zeros((1, 1)),
          completion_tokens=np.zeros((1, 1)),
      )


if __name__ == '__main__':
  unittest.main()
