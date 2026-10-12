"""Tests for model projection layouts that do not require a device mesh."""

import dataclasses
import types

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import decoder_attention
from qwen3vl import model
from qwen3vl.grpo import training


def _tiny_config() -> model.ModelConfig:
  return model.ModelConfig(
      num_layers=1,
      vocab_size=16,
      embed_dim=4,
      hidden_dim=6,
      num_heads=1,
      head_dim=4,
      num_kv_heads=1,
      rope_theta=10_000,
      norm_eps=1e-6,
  )


def test_mlp_canonical_projection_matches_dense_reference() -> None:
  mlp = model.MLP(
      _tiny_config(), rngs=nnx.Rngs(0), param_dtype=jnp.float32
  )
  gate_weight = jnp.arange(24, dtype=jnp.float32).reshape(4, 6) / 17
  up_weight = jnp.arange(24, dtype=jnp.float32).reshape(4, 6) / 23
  down_weight = jnp.arange(24, dtype=jnp.float32).reshape(6, 4) / 29
  mlp.gate_proj.kernel[...] = gate_weight
  mlp.up_proj.kernel[...] = up_weight
  mlp.down_proj.kernel[...] = down_weight
  hidden = jnp.arange(16, dtype=jnp.float32).reshape(2, 2, 4) / 13

  actual = mlp(hidden)

  gate = jnp.einsum('BTD,DF->BTF', hidden, gate_weight)
  up = jnp.einsum('BTD,DF->BTF', hidden, up_weight)
  expected = jnp.einsum(
      'BTF,FD->BTD', nnx.silu(gate) * up, down_weight
  )
  np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_mlp_block_remat_preserves_output_and_parameter_gradients() -> None:
  plain_config = _tiny_config()
  remat_config = dataclasses.replace(
      plain_config, remat_config=model.RematConfig.BLOCK
  )
  plain = model.MLP(
      plain_config, rngs=nnx.Rngs(11), param_dtype=jnp.float32
  )
  rematerialized = model.MLP(
      remat_config, rngs=nnx.Rngs(11), param_dtype=jnp.float32
  )
  gate_weight = jnp.arange(24, dtype=jnp.float32).reshape(4, 6) / 17
  up_weight = (jnp.arange(24, dtype=jnp.float32).reshape(4, 6) + 1) / 23
  down_weight = (jnp.arange(24, dtype=jnp.float32).reshape(6, 4) - 7) / 29
  for module in (plain, rematerialized):
    module.gate_proj.kernel[...] = gate_weight
    module.up_proj.kernel[...] = up_weight
    module.down_proj.kernel[...] = down_weight
  hidden = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4) / 19

  def loss_fn(module):
    output = module(hidden)
    return jnp.sum(jnp.square(output)), output

  (plain_loss, plain_output), plain_grads = nnx.value_and_grad(
      loss_fn, has_aux=True
  )(plain)
  (remat_loss, remat_output), remat_grads = nnx.value_and_grad(
      loss_fn, has_aux=True
  )(rematerialized)

  np.testing.assert_allclose(remat_output, plain_output, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(remat_loss, plain_loss, rtol=1e-6, atol=1e-6)
  plain_grad_leaves = jax.tree.leaves(plain_grads)
  remat_grad_leaves = jax.tree.leaves(remat_grads)
  assert len(remat_grad_leaves) == len(plain_grad_leaves)
  assert any(np.any(np.asarray(grad) != 0) for grad in plain_grad_leaves)
  for remat_grad, plain_grad in zip(remat_grad_leaves, plain_grad_leaves):
    np.testing.assert_allclose(
        remat_grad, plain_grad, rtol=1e-6, atol=1e-6
    )


def test_decoder_norm_mlp_remat_preserves_output_and_parameter_gradients() -> None:
  plain_config = dataclasses.replace(_tiny_config(), param_dtype=jnp.float32)
  remat_config = dataclasses.replace(
      plain_config, remat_config=model.RematConfig.BLOCK
  )
  plain = model.DecoderLayer(plain_config, rngs=nnx.Rngs(17))
  rematerialized = model.DecoderLayer(remat_config, rngs=nnx.Rngs(17))
  gate_weight = jnp.arange(24, dtype=jnp.float32).reshape(4, 6) / 17
  up_weight = (jnp.arange(24, dtype=jnp.float32).reshape(4, 6) + 1) / 23
  down_weight = (jnp.arange(24, dtype=jnp.float32).reshape(6, 4) - 7) / 29
  for layer in (plain, rematerialized):
    layer.mlp.gate_proj.kernel[...] = gate_weight
    layer.mlp.up_proj.kernel[...] = up_weight
    layer.mlp.down_proj.kernel[...] = down_weight
  hidden = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4) / 19

  def loss_fn(layer, *, remat):
    if remat:
      output = nnx.remat(layer.norm_mlp_block.__func__)(layer, hidden)
    else:
      output = layer.norm_mlp_block(hidden)
    return jnp.sum(jnp.square(output)), output

  (plain_loss, plain_output), plain_grads = nnx.value_and_grad(
      lambda layer: loss_fn(layer, remat=False), has_aux=True
  )(plain)
  (remat_loss, remat_output), remat_grads = nnx.value_and_grad(
      lambda layer: loss_fn(layer, remat=True), has_aux=True
  )(rematerialized)

  np.testing.assert_allclose(remat_output, plain_output, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(remat_loss, plain_loss, rtol=1e-6, atol=1e-6)
  plain_grad_leaves = jax.tree.leaves(plain_grads)
  remat_grad_leaves = jax.tree.leaves(remat_grads)
  assert len(remat_grad_leaves) == len(plain_grad_leaves)
  assert any(np.any(np.asarray(grad) != 0) for grad in plain_grad_leaves)
  for remat_grad, plain_grad in zip(remat_grad_leaves, plain_grad_leaves):
    np.testing.assert_allclose(
        remat_grad, plain_grad, rtol=1e-6, atol=1e-6
    )


def test_decoder_norm_qkv_remat_preserves_output_and_parameter_gradients() -> None:
  plain_config = dataclasses.replace(_tiny_config(), param_dtype=jnp.float32)
  remat_config = dataclasses.replace(
      plain_config, remat_config=model.RematConfig.BLOCK
  )
  plain = model.DecoderLayer(plain_config, rngs=nnx.Rngs(29))
  rematerialized = model.DecoderLayer(remat_config, rngs=nnx.Rngs(29))
  hidden = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4) / 19
  positions = jnp.asarray(
      [
          [[0, 1, 2], [0, 2, 3]],
          [[0, 1, 2], [0, 2, 3]],
          [[0, 1, 2], [0, 2, 3]],
      ],
      dtype=jnp.int32,
  )

  def loss_fn(layer, *, remat):
    if remat:
      projected = nnx.remat(
          layer.norm_attention_inputs_block.__func__
      )(layer, hidden, positions)
    else:
      projected = layer.norm_attention_inputs_block(hidden, positions)
    loss = sum(jnp.sum(jnp.square(value)) for value in projected)
    return loss, projected

  (plain_loss, plain_output), plain_grads = nnx.value_and_grad(
      lambda layer: loss_fn(layer, remat=False), has_aux=True
  )(plain)
  (remat_loss, remat_output), remat_grads = nnx.value_and_grad(
      lambda layer: loss_fn(layer, remat=True), has_aux=True
  )(rematerialized)

  for remat_value, plain_value in zip(remat_output, plain_output):
    np.testing.assert_allclose(
        remat_value, plain_value, rtol=1e-6, atol=1e-6
    )
  np.testing.assert_allclose(remat_loss, plain_loss, rtol=1e-6, atol=1e-6)
  plain_grad_leaves = jax.tree.leaves(plain_grads)
  remat_grad_leaves = jax.tree.leaves(remat_grads)
  assert len(remat_grad_leaves) == len(plain_grad_leaves)
  assert any(np.any(np.asarray(grad) != 0) for grad in plain_grad_leaves)
  for remat_grad, plain_grad in zip(remat_grad_leaves, plain_grad_leaves):
    np.testing.assert_allclose(
        remat_grad, plain_grad, rtol=1e-6, atol=1e-6
    )


def test_splash_full_model_logps_and_grad_compose_with_block_remat() -> None:
  if len(jax.devices()) < 2:
    pytest.skip('requires a nontrivial FSDP mesh')
  decoder_attention._decoder_splash_kernel.cache_clear()
  decoder_attention._decoder_splash_shard_map.cache_clear()
  devices = np.asarray(jax.devices()[:2], dtype=object).reshape((2, 1))
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  config = model.ModelConfig(
      num_layers=2,
      vocab_size=32,
      embed_dim=16,
      hidden_dim=32,
      num_heads=2,
      head_dim=8,
      num_kv_heads=2,
      rope_theta=10_000,
      norm_eps=1e-6,
      remat_config=model.RematConfig.BLOCK,
      decoder_attention_backend=(
          decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
      ),
  )
  policy = model.Qwen3VL(config, rngs=nnx.Rngs(23))
  batch, length = 2, 17
  row_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec('fsdp', None)
  )
  position_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(None, 'fsdp', None)
  )
  input_tokens = jax.device_put(
      jnp.arange(batch * length, dtype=jnp.int32).reshape(batch, length)
      % config.vocab_size,
      row_sharding,
  )
  positions = jax.device_put(
      jnp.broadcast_to(
          jnp.arange(length, dtype=jnp.int32), (3, batch, length)
      ),
      position_sharding,
  )
  padding_mask = jax.device_put(
      jnp.ones((batch, length), dtype=jnp.bool_), row_sharding
  )

  @nnx.jit
  def gradient_step(policy, tokens, token_positions, token_mask):
    def loss_fn(current_policy):
      logits, _ = current_policy(
          tokens,
          token_positions,
          None,
          None,
          cache=None,
          padding_mask=token_mask,
      )
      return jnp.mean(logits.astype(jnp.float32))

    return nnx.value_and_grad(loss_fn)(policy)

  with jax.set_mesh(mesh):
    logps = training.logps_step(
        policy,
        input_tokens,
        positions,
        None,
        None,
        padding_mask,
    )
    loss, grads = gradient_step(
        policy, input_tokens, positions, padding_mask
    )

  assert logps.shape == (batch, length - 1)
  assert bool(jnp.all(jnp.isfinite(logps)))
  assert bool(jnp.isfinite(loss))
  assert all(
      bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(grads)
  )


def test_rms_norm_canonicalizes_reduction_axis(monkeypatch) -> None:
  shardings = []

  def _record_sharding(value, sharding):
    shardings.append(sharding)
    return value

  monkeypatch.setattr(model, 'shard', _record_sharding)
  config = _tiny_config()
  norm = model.RMSNorm(
      config.embed_dim,
      norm_eps=config.norm_eps,
      rngs=nnx.Rngs(0),
      shd_config=config.shd_config,
      param_dtype=jnp.float32,
  )
  norm.w[...] = jnp.asarray([1.0, 1.5, 2.0, 2.5], dtype=jnp.float32)
  inputs = jnp.arange(16, dtype=jnp.float32).reshape(2, 2, 4) / 7

  actual = norm(inputs)

  inputs_f32 = inputs.astype(jnp.float32)
  expected = norm.w * (
      inputs_f32
      * jax.lax.rsqrt(
          jnp.mean(inputs_f32**2, axis=-1, keepdims=True) + config.norm_eps
      )
  )
  assert shardings == [
      (config.shd_config.act_btd[0], None, None),
      (None,),
  ]
  np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('mesh_context', ['modern', 'legacy'])
def test_rms_norm_reduction_constraint_survives_mesh_context(
    monkeypatch, mesh_context
) -> None:
  """Lower the real RMSNorm with D sharded, not a mocked shard helper."""
  devices = jax.local_devices()
  if len(devices) < 4:
    pytest.skip('requires four devices; CPU virtual devices are sufficient')
  mesh = jax.sharding.Mesh(
      np.asarray(devices[:4], dtype=object).reshape(2, 2), ('fsdp', 'tp')
  )
  norm = model.RMSNorm(8, rngs=nnx.Rngs(0), param_dtype=jnp.float32)
  values = np.arange(64, dtype=np.float32).reshape(4, 2, 8) / 7
  inputs = jax.device_put(
      values,
      jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec('fsdp', None, 'tp')
      ),
  )
  context = jax.set_mesh(mesh) if mesh_context == 'modern' else mesh
  with context:
    # Production deliberately skips constraints on CPU. Override only that
    # platform check while tracing; all arrays, meshes, constraint primitives,
    # lowering, compilation, and execution use real JAX CPU devices.
    with monkeypatch.context() as patch:
      patch.setattr(
          model.jax, 'devices', lambda: [types.SimpleNamespace(platform='tpu')]
      )
      forward = lambda x: norm(x)
      traced = jax.make_jaxpr(forward)(inputs)
      lowered = jax.jit(forward).lower(inputs)
    actual = lowered.compile()(inputs)

  constraints = [
      equation for equation in traced.jaxpr.eqns
      if equation.primitive.name == 'sharding_constraint'
  ]
  assert len(constraints) == 2
  assert constraints[0].params['sharding'].spec == (
      jax.sharding.PartitionSpec('fsdp', None, None)
  )
  assert constraints[1].params['sharding'].spec == (
      jax.sharding.PartitionSpec(None)
  )
  # The constrained value must actually feed normalization, not be dead code.
  assert any(
      constraints[0].outvars[0] in equation.invars
      for equation in traced.jaxpr.eqns
      if equation.primitive.name == 'integer_pow'
  )
  expected = values / np.sqrt(np.mean(values**2, axis=-1, keepdims=True) + 1e-6)
  np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_attention_reports_configured_head_count() -> None:
  config = _tiny_config()
  config.num_heads = 2
  attention = model.Attention(
      config, rngs=nnx.Rngs(0), param_dtype=jnp.float32
  )

  assert attention.q_proj.shape == (
      config.embed_dim,
      config.num_heads,
      config.head_dim,
  )
  assert attention.num_heads == config.num_heads


def test_apply_rope_text_only_uses_temporal_positions() -> None:
  inputs = jnp.arange(16, dtype=jnp.float32).reshape(1, 2, 2, 4) / 7
  positions = jnp.asarray(
      [
          [[0, 3]],
          [[101, 103]],
          [[201, 203]],
      ],
      dtype=jnp.int32,
  )

  actual = model.apply_rope(
      inputs,
      positions,
      head_dim=inputs.shape[-1],
      rope_theta=10_000,
      mrope_section=None,
  )
  expected = model.apply_rope(
      inputs,
      positions.at[1:].set(positions[0]),
      head_dim=inputs.shape[-1],
      rope_theta=10_000,
      mrope_section=(inputs.shape[-1] // 2, 0, 0),
  )

  np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_attention_passes_configured_rope_theta(monkeypatch) -> None:
  rope_thetas = []

  def _record_rope_theta(inputs, *args, rope_theta, **kwargs):
    del args, kwargs
    rope_thetas.append(rope_theta)
    return inputs

  monkeypatch.setattr(model, 'apply_rope', _record_rope_theta)
  config = _tiny_config()
  attention = model.Attention(
      config, rngs=nnx.Rngs(0), param_dtype=jnp.float32
  )
  hidden = jnp.ones((1, 2, config.embed_dim), dtype=jnp.float32)
  positions = jnp.zeros((3, 1, 2), dtype=jnp.int32)
  mask = jnp.ones((1, 2, 2), dtype=jnp.bool_)

  attention.block(hidden, positions, None, mask)

  assert rope_thetas == [config.rope_theta, config.rope_theta]


def test_attention_cache_updates_each_rows_own_end_index(monkeypatch) -> None:
  monkeypatch.setattr(model, 'apply_rope', lambda inputs, *args, **kwargs: inputs)
  config = _tiny_config()
  attention = model.Attention(
      config, rngs=nnx.Rngs(0), param_dtype=jnp.float32
  )
  attention.q_proj.w[...] = jnp.ones_like(attention.q_proj.w)
  attention.k_proj.w[...] = jnp.ones_like(attention.k_proj.w)
  attention.v_proj.w[...] = jnp.ones_like(attention.v_proj.w)
  attention.o_proj.w[...] = jnp.ones_like(attention.o_proj.w)
  hidden = jnp.ones((2, 1, config.embed_dim), dtype=jnp.float32)
  positions = jnp.zeros((3, 2, 1), dtype=jnp.int32)
  cache = {
      'k': jnp.zeros(
          (2, 6, config.num_kv_heads, config.head_dim), dtype=jnp.float32
      ),
      'v': jnp.zeros(
          (2, 6, config.num_kv_heads, config.head_dim), dtype=jnp.float32
      ),
      'end_index': jnp.asarray([1, 4], dtype=jnp.int32),
  }
  mask = jnp.ones((2, 1, 6), dtype=jnp.bool_)

  new_cache, _ = attention.block(hidden, positions, cache, mask)

  np.testing.assert_array_equal(new_cache['end_index'], [2, 5])
  assert np.any(np.asarray(new_cache['k'][0, 1]) != 0)
  assert np.all(np.asarray(new_cache['k'][0, 4]) == 0)
  assert np.any(np.asarray(new_cache['k'][1, 4]) != 0)
  assert np.all(np.asarray(new_cache['k'][1, 1]) == 0)


def test_attention_cache_does_not_wrap_past_capacity(monkeypatch) -> None:
  monkeypatch.setattr(model, 'apply_rope', lambda inputs, *args, **kwargs: inputs)
  config = _tiny_config()
  attention = model.Attention(
      config, rngs=nnx.Rngs(0), param_dtype=jnp.float32
  )
  attention.q_proj.w[...] = jnp.ones_like(attention.q_proj.w)
  attention.k_proj.w[...] = jnp.ones_like(attention.k_proj.w)
  attention.v_proj.w[...] = jnp.ones_like(attention.v_proj.w)
  attention.o_proj.w[...] = jnp.ones_like(attention.o_proj.w)
  hidden = jnp.ones((1, 1, config.embed_dim), dtype=jnp.float32)
  positions = jnp.zeros((3, 1, 1), dtype=jnp.int32)
  cache = {
      'k': jnp.zeros(
          (1, 6, config.num_kv_heads, config.head_dim), dtype=jnp.float32
      ),
      'v': jnp.zeros(
          (1, 6, config.num_kv_heads, config.head_dim), dtype=jnp.float32
      ),
      'end_index': jnp.asarray([7], dtype=jnp.int32),
  }
  mask = jnp.ones((1, 1, 6), dtype=jnp.bool_)

  new_cache, _ = attention.block(hidden, positions, cache, mask)

  assert np.all(np.asarray(new_cache['k'][0, 1]) == 0)
  assert np.any(np.asarray(new_cache['k'][0, -1]) != 0)
