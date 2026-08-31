"""Tests for explicit text-row ownership of flattened vision features."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
import pytest

from qwen3vl import model
from qwen3vl import vision
from qwen3vl.grpo import runtime


def _config() -> vision.VisionModelConfig:
  return vision.VisionModelConfig(
      hidden_size=8,
      out_hidden_size=2,
      depth=1,
      num_heads=1,
      intermediate_size=8,
      patch_size=2,
      temporal_patch_size=1,
      spatial_merge_size=2,
      window_size=2,
      in_channels=3,
      num_position_embeddings=None,
      deepstack_visual_indexes=(),
      mrope_section=(1, 1, 0),
      image_pad_id=99,
  )


def test_vision_actor_mlp_remat_preserves_output_and_parameter_gradients() -> None:
  plain = vision.VisionMLP(
      8,
      16,
      dtype=jnp.float32,
      param_dtype=jnp.float32,
      rngs=nnx.Rngs(29),
  )
  rematerialized = vision.VisionMLP(
      8,
      16,
      dtype=jnp.float32,
      param_dtype=jnp.float32,
      rngs=nnx.Rngs(29),
  )
  hidden = jnp.arange(48, dtype=jnp.float32).reshape(2, 3, 8) / 31

  def loss_fn(module, *, remat):
    output = module(hidden, remat=remat)
    return jnp.sum(jnp.square(output)), output

  (plain_loss, plain_output), plain_grads = nnx.value_and_grad(
      lambda module: loss_fn(module, remat=False), has_aux=True
  )(plain)
  (remat_loss, remat_output), remat_grads = nnx.value_and_grad(
      lambda module: loss_fn(module, remat=True), has_aux=True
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


def test_vision_actor_norm_mlp_remat_preserves_block_output_and_gradients() -> None:
  spec = _config()
  plain = vision.VisionBlock(
      spec,
      dtype=jnp.float32,
      param_dtype=jnp.float32,
      rngs=nnx.Rngs(31),
  )
  rematerialized = vision.VisionBlock(
      spec,
      dtype=jnp.float32,
      param_dtype=jnp.float32,
      rngs=nnx.Rngs(31),
  )
  hidden = jnp.arange(32, dtype=jnp.float32).reshape(1, 4, 8) / 37
  cos = jnp.ones((1, 4, 8), dtype=jnp.float32)
  sin = jnp.zeros((1, 4, 8), dtype=jnp.float32)
  cu_seqlens = jnp.asarray([[0, 4]], dtype=jnp.int32)

  def loss_fn(module, *, actor):
    output = module(
        hidden,
        cos,
        sin,
        cu_seqlens,
        data_axis='fsdp' if actor else None,
    )
    return jnp.sum(jnp.square(output)), output

  (plain_loss, plain_output), plain_grads = nnx.value_and_grad(
      lambda module: loss_fn(module, actor=False), has_aux=True
  )(plain)
  (remat_loss, remat_output), remat_grads = nnx.value_and_grad(
      lambda module: loss_fn(module, actor=True), has_aux=True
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


@pytest.mark.parametrize('use_postshuffle_norm', [False, True])
def test_vision_actor_merger_remat_preserves_output_and_parameter_gradients(
    use_postshuffle_norm: bool,
) -> None:
  def make_merger():
    return vision.VisionPatchMerger(
        context_dim=4,
        out_dim=3,
        spatial_merge_size=2,
        use_postshuffle_norm=use_postshuffle_norm,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=nnx.Rngs(37),
    )

  plain = make_merger()
  rematerialized = make_merger()
  hidden = jnp.arange(64, dtype=jnp.float32).reshape(1, 16, 4) / 43

  def loss_fn(module, *, remat):
    output = module(hidden, remat=remat)
    return jnp.sum(jnp.square(output)), output

  (plain_loss, plain_output), plain_grads = nnx.value_and_grad(
      lambda module: loss_fn(module, remat=False), has_aux=True
  )(plain)
  (remat_loss, remat_output), remat_grads = nnx.value_and_grad(
      lambda module: loss_fn(module, remat=True), has_aux=True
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


def test_vision_embeddings_preserve_distinct_row_ownership() -> None:
  tokens = jnp.arange(12, dtype=jnp.float32).reshape(6, 2)
  deepstack = tokens + 100
  packed = vision.VisionEmbeddings(
      tokens=tokens,
      deepstack=(deepstack,),
  ).with_batch_dim(3, row_token_counts=jnp.asarray([2, 1, 3]))

  np.testing.assert_array_equal(np.asarray(packed.tokens[0, :2]), tokens[:2])
  np.testing.assert_array_equal(np.asarray(packed.tokens[1, :1]), tokens[2:3])
  np.testing.assert_array_equal(np.asarray(packed.tokens[2, :3]), tokens[3:6])
  np.testing.assert_array_equal(np.asarray(packed.tokens[0, 2:]), 0)
  np.testing.assert_array_equal(np.asarray(packed.tokens[1, 1:]), 0)
  np.testing.assert_array_equal(np.asarray(packed.tokens[2, 3:]), 0)
  np.testing.assert_array_equal(
      np.asarray(packed.deepstack[0][2, :3]), np.asarray(deepstack[3:6])
  )


def test_process_local_owner_block_repeats_without_mixing_rows() -> None:
  tokens = jnp.arange(8, dtype=jnp.float32).reshape(4, 2)
  packed = vision.VisionEmbeddings(tokens=tokens).with_batch_dim(
      4, row_token_counts=jnp.asarray([1, 3])
  )

  np.testing.assert_array_equal(np.asarray(packed.tokens[0, :1]), tokens[:1])
  np.testing.assert_array_equal(np.asarray(packed.tokens[1, :3]), tokens[1:4])
  np.testing.assert_array_equal(packed.tokens[2], packed.tokens[0])
  np.testing.assert_array_equal(packed.tokens[3], packed.tokens[1])


def test_grid_data_records_merged_token_counts_per_text_row() -> None:
  grid = np.asarray([
      [1, 4, 4],
      [1, 2, 4],
      [2, 2, 2],
  ], dtype=np.int32)
  data = vision.compute_grid_data(
      grid, _config(), row_image_counts=[2, 1]
  )

  np.testing.assert_array_equal(data.row_token_counts, [6, 2])


def test_forced_padding_preserves_real_row_token_counts() -> None:
  grid = np.asarray([[1, 4, 4]], dtype=np.int32)
  data = vision.compute_grid_data(grid, _config(), row_image_counts=[1])
  pixels = jnp.ones((16, 12), dtype=jnp.float32)

  _, padded = vision.pad_vision_inputs(
      pixels,
      data,
      target_patches=20,
      target_windows=int(data.cu_seqlens.shape[0]),
      target_hw=int(data.pos_embed_idx.shape[1]),
  )

  np.testing.assert_array_equal(padded.row_token_counts, [4])


def test_splash_vision_attention_matches_segmented_dense_reference() -> None:
  # Exercise the helper's internal 128-patch alignment as well as segmentation.
  length = 103
  heads = 2
  head_dim = 8
  q = jax.random.normal(
      jax.random.key(1), (heads, length, head_dim), dtype=jnp.bfloat16
  )
  k = jax.random.normal(
      jax.random.key(2), (heads, length, head_dim), dtype=jnp.bfloat16
  )
  v = jax.random.normal(
      jax.random.key(3), (heads, length, head_dim), dtype=jnp.bfloat16
  )
  cu_seqlens = jnp.asarray([0, 73, length], dtype=jnp.int32)
  scale = head_dim**-0.5

  actual = vision._splash_vision_attention(  # pylint: disable=protected-access
      q, k, v, cu_seqlens, scale=scale, interpret=True
  )
  segment_ids = vision._segment_ids_from_cu_seqlens(  # pylint: disable=protected-access
      cu_seqlens, length
  )
  scores = jnp.einsum('hqd,hkd->hqk', q, k) * scale
  mask = segment_ids[:, None] == segment_ids[None, :]
  weights = jax.nn.softmax(
      jnp.where(mask, scores, jnp.finfo(jnp.bfloat16).min).astype(
          jnp.float32
      ),
      axis=-1,
  ).astype(jnp.bfloat16)
  expected = jnp.einsum('hqk,hkd->hqd', weights, v)

  np.testing.assert_allclose(
      np.asarray(actual, dtype=np.float32),
      np.asarray(expected, dtype=np.float32),
      rtol=0.03,
      atol=0.01,
  )


def test_splash_vision_attention_has_finite_backward() -> None:
  length = 103
  q = jnp.ones((1, length, 8), dtype=jnp.bfloat16)
  k = jnp.ones((1, length, 8), dtype=jnp.bfloat16)
  v = jnp.ones((1, length, 8), dtype=jnp.bfloat16)
  cu_seqlens = jnp.asarray([0, 67, length], dtype=jnp.int32)

  def loss(query: jax.Array) -> jax.Array:
    return vision._splash_vision_attention(  # pylint: disable=protected-access
        query,
        k,
        v,
        cu_seqlens,
        scale=8**-0.5,
        interpret=True,
    ).astype(jnp.float32).sum()

  gradient = jax.grad(loss)(q)
  assert gradient.shape == q.shape
  assert bool(jnp.all(jnp.isfinite(gradient)))


def test_splash_kernel_cache_does_not_leak_across_jit_traces() -> None:
  vision._vision_splash_kernel.cache_clear()  # pylint: disable=protected-access
  length = 103
  q = jnp.ones((1, length, 8), dtype=jnp.bfloat16)
  cu_seqlens = jnp.asarray([0, 67, length], dtype=jnp.int32)

  def attention(query: jax.Array) -> jax.Array:
    return vision._splash_vision_attention(  # pylint: disable=protected-access
        query,
        query,
        query,
        cu_seqlens,
        scale=8**-0.5,
        interpret=True,
    )

  # The second, independent trace reuses the cached kernel.  Splash mask
  # metadata must be concrete constants rather than tracers from the first.
  output = jax.jit(attention)(q)
  gradient = jax.jit(jax.grad(lambda query: attention(query).sum()))(q)

  assert output.shape == q.shape
  assert gradient.shape == q.shape
  assert bool(jnp.all(jnp.isfinite(output)))
  assert bool(jnp.all(jnp.isfinite(gradient)))


def test_splash_shard_map_uses_stable_top_level_local_callable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  captured = []

  def fake_shard_map(local_callable, **unused_kwargs):
    captured.append(local_callable)
    return local_callable

  monkeypatch.setattr(jax, 'shard_map', fake_shard_map)
  vision._vision_splash_shard_map.cache_clear()  # pylint: disable=protected-access
  first_mesh = jax.sharding.AbstractMesh((1,), ('fsdp',))
  second_mesh = jax.sharding.AbstractMesh((1,), ('other',))

  vision._vision_splash_shard_map(  # pylint: disable=protected-access
      first_mesh, None, interpret=False
  )
  vision._vision_splash_shard_map(  # pylint: disable=protected-access
      second_mesh, None, interpret=False
  )
  vision._vision_splash_shard_map(  # pylint: disable=protected-access
      first_mesh, None, interpret=True
  )

  assert captured[0] is captured[1]
  assert captured[0] is vision._local_splash_vision_attention_compiled
  assert captured[2] is vision._local_splash_vision_attention_interpret


def test_splash_vision_attention_runs_inside_active_mesh() -> None:
  devices = np.asarray(jax.devices()[:1], dtype=object).reshape((1, 1))
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  length = 103
  q = jnp.ones((1, length, 8), dtype=jnp.bfloat16)
  cu_seqlens = jnp.asarray([0, 67, length], dtype=jnp.int32)

  with jax.set_mesh(mesh):
    output = vision._splash_vision_attention(  # pylint: disable=protected-access
        q,
        q,
        q,
        cu_seqlens,
        scale=8**-0.5,
        interpret=True,
    )

  assert output.shape == q.shape
  assert bool(jnp.all(jnp.isfinite(output)))


def test_splash_uses_legacy_actor_mesh_with_globally_sharded_state() -> None:
  if len(jax.devices()) < 2:
    pytest.skip('requires a nontrivial actor mesh')
  devices = np.asarray(jax.devices()[:2], dtype=object).reshape((2, 1))
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  state = jax.device_put(
      jnp.ones((8, 8), dtype=jnp.float32),
      jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec('fsdp', None)
      ),
  )
  q = jnp.ones((2, 1, 103, 8), dtype=jnp.bfloat16)
  cu_seqlens = jnp.asarray(
      [[0, 67, 103], [0, 67, 103]], dtype=jnp.int32
  )

  def attention(query: jax.Array) -> jax.Array:
    return vision._splash_vision_attention(  # pylint: disable=protected-access
        query,
        query,
        query,
        cu_seqlens,
        scale=8**-0.5,
        data_axis='fsdp',
        interpret=True,
    )

  @jax.jit
  def actor_forward(actor_state, query):
    return attention(query), actor_state.sum()

  @jax.jit
  def actor_gradient(actor_state, query):
    return jax.grad(
        lambda value: (
            attention(value).astype(jnp.float32).sum()
            + actor_state.sum() * 0.0
        )
    )(query)

  # Production GRPO currently uses the legacy ``with mesh:`` context. It
  # exposes only ``physical_mesh``; selecting a single-device fallback inside
  # the actor JIT makes Splash incompatible with the globally sharded state.
  with mesh:
    output, state_sum = actor_forward(state, q)
    gradient = actor_gradient(state, q)

  assert output.shape == q.shape
  assert gradient.shape == q.shape
  assert float(state_sum) == 64.0
  assert bool(jnp.all(jnp.isfinite(output)))
  assert bool(jnp.all(jnp.isfinite(gradient)))


def test_splash_recovers_named_sharding_mesh_without_active_mesh() -> None:
  devices = np.asarray(jax.devices()[:1], dtype=object).reshape((1, 1))
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec()
  )
  q = jax.device_put(
      jnp.ones((1, 103, 8), dtype=jnp.bfloat16), sharding
  )

  assert jax.sharding.get_abstract_mesh().empty
  assert (
      vision._vision_splash_execution_mesh(q)  # pylint: disable=protected-access
      == mesh
  )
  output = vision._splash_vision_attention(  # pylint: disable=protected-access
      q,
      q,
      q,
      jnp.asarray([0, 67, 103], dtype=jnp.int32),
      scale=8**-0.5,
      interpret=True,
  )

  assert output.shape == q.shape
  assert bool(jnp.all(jnp.isfinite(output)))


def test_batched_splash_preserves_fsdp_owner_axis_and_gradient() -> None:
  if len(jax.devices()) < 2:
    pytest.skip('requires two CPU devices to exercise a nontrivial FSDP axis')
  devices = np.asarray(jax.devices()[:2], dtype=object).reshape((2, 1))
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  length = 103
  q = jnp.ones((2, 1, length, 8), dtype=jnp.bfloat16)
  cu_seqlens = jnp.asarray(
      [[0, 67, length], [0, 67, length]], dtype=jnp.int32
  )

  def attention(query: jax.Array) -> jax.Array:
    return vision._splash_vision_attention(  # pylint: disable=protected-access
        query,
        query,
        query,
        cu_seqlens,
        scale=8**-0.5,
        data_axis='fsdp',
        interpret=True,
    )

  with jax.set_mesh(mesh):
    output = jax.jit(attention)(q)
    gradient = jax.jit(
        jax.grad(lambda query: attention(query).astype(jnp.float32).sum())
    )(q)

  assert output.shape == q.shape
  assert gradient.shape == q.shape
  assert bool(jnp.all(jnp.isfinite(output)))
  assert bool(jnp.all(jnp.isfinite(gradient)))


def test_splash_cache_isolates_local_then_batched_actor_trace() -> None:
  if len(jax.devices()) < 2:
    pytest.skip('requires a nontrivial FSDP mesh')
  vision._vision_splash_kernel.cache_clear()  # pylint: disable=protected-access
  vision._vision_splash_shard_map.cache_clear()  # pylint: disable=protected-access
  devices = np.asarray(jax.devices()[:2], dtype=object).reshape((2, 1))
  mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  replicated = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec()
  )
  length = 103
  local_q = jax.device_put(
      jnp.ones((1, length, 8), dtype=jnp.bfloat16), replicated
  )
  local_segments = jax.device_put(
      jnp.asarray([0, 67, length], dtype=jnp.int32), replicated
  )
  local_output = vision._splash_vision_attention(  # pylint: disable=protected-access
      local_q,
      local_q,
      local_q,
      local_segments,
      scale=8**-0.5,
      interpret=True,
  )
  jax.block_until_ready(local_output)

  actor_q = jnp.ones((2, 1, length, 8), dtype=jnp.bfloat16)
  actor_segments = jnp.asarray(
      [[0, 67, length], [0, 67, length]], dtype=jnp.int32
  )

  def actor_attention(query):
    return vision._splash_vision_attention(  # pylint: disable=protected-access
        query,
        query,
        query,
        actor_segments,
        scale=8**-0.5,
        data_axis='fsdp',
        interpret=True,
    )

  with jax.set_mesh(mesh):
    actor_output = jax.jit(actor_attention)(actor_q)
    actor_gradient = jax.jit(
        jax.grad(
            lambda query: actor_attention(query).astype(jnp.float32).sum()
        )
    )(actor_q)

  assert actor_output.shape == actor_q.shape
  assert actor_gradient.shape == actor_q.shape
  assert bool(jnp.all(jnp.isfinite(actor_output)))
  assert bool(jnp.all(jnp.isfinite(actor_gradient)))


def test_splash_prefill_jit_recovers_local_rollout_array_mesh() -> None:
  if len(jax.devices()) < 2:
    pytest.skip('requires a nontrivial local rollout mesh')
  vision._vision_splash_kernel.cache_clear()  # pylint: disable=protected-access
  vision._vision_splash_shard_map.cache_clear()  # pylint: disable=protected-access
  mesh = jax.sharding.Mesh(
      np.asarray(jax.devices()[:2], dtype=object).reshape((2, 1)),
      ('fsdp', 'tp'),
  )
  replicated = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec()
  )
  length = 103
  q = jax.device_put(
      jnp.ones((1, length, 8), dtype=jnp.bfloat16), replicated
  )
  cu_seqlens = jax.device_put(
      jnp.asarray([0, 67, length], dtype=jnp.int32), replicated
  )

  @jax.jit
  def prefill(query, segments):
    return vision._splash_vision_attention(  # pylint: disable=protected-access
        query,
        query,
        query,
        segments,
        scale=8**-0.5,
        interpret=True,
    )

  with jax.set_mesh(mesh):
    first = prefill(q, cu_seqlens)
    second = prefill(q + jnp.asarray(1, q.dtype), cu_seqlens)

  assert first.shape == q.shape
  assert second.shape == q.shape
  assert bool(jnp.all(jnp.isfinite(first)))
  assert bool(jnp.all(jnp.isfinite(second)))


def test_actor_vision_targets_bucket_host_divergent_images() -> None:
  # Micro-batch 0 is small on host 0 and large on host 1; micro-batch 1 is
  # the reverse. Every host must resolve the same non-FSDP width per call.
  gathered = np.asarray([
      [[256, 2, 256], [1024, 2, 1024]],
      [[1024, 2, 1024], [256, 2, 256]],
  ], dtype=np.int32)
  targets = runtime.resolve_actor_vision_padding_targets(
      gathered,
      max_patches=65536,
      max_windows=2,
      max_hw=65536,
  )
  assert targets == ((1024, 2, 1024), (1024, 2, 1024))

  owned_shapes = []
  for patches in (256, 1024):
    side = int(np.sqrt(patches))
    grid = vision.compute_grid_data(
        np.asarray([[1, side, side]], dtype=np.int32),
        _config(),
        row_image_counts=[1],
    )
    pixels = np.ones((patches, 12), dtype=np.float32)
    pixels, grid = vision.pad_vision_inputs(
        pixels,
        grid,
        target_patches=targets[0][0],
        target_windows=targets[0][1],
        target_hw=targets[0][2],
    )
    owned_pixels, owned_grid = vision.with_row_owner_axis(
        pixels, grid, spatial_merge_size=2
    )
    owned_shapes.append((
        owned_pixels.shape,
        owned_grid.cu_seqlens.shape,
        owned_grid.pos_embed_idx.shape,
    ))
    assert isinstance(pixels, np.ndarray)
    assert isinstance(grid.cos, np.ndarray)
  assert owned_shapes[0] == owned_shapes[1]


def test_actor_vision_targets_fail_closed_above_hard_cap() -> None:
  gathered = np.asarray([[[1024, 2, 1024]]], dtype=np.int32)
  with np.testing.assert_raises_regex(ValueError, 'hard caps'):
    runtime.resolve_actor_vision_padding_targets(
        gathered,
        max_patches=512,
        max_windows=2,
        max_hw=1024,
    )


def test_row_owner_axis_preserves_process_local_row_order() -> None:
  grid = np.asarray([
      [1, 4, 4],
      [1, 4, 4],
  ], dtype=np.int32)
  data = vision.compute_grid_data(
      grid, _config(), row_image_counts=[1, 1]
  )
  pixels = np.arange(32 * 12, dtype=np.float32).reshape(32, 12)

  owned_pixels, owned_grid = vision.with_row_owner_axis(
      pixels, data, spatial_merge_size=2
  )

  np.testing.assert_array_equal(owned_pixels[0], pixels[:16])
  np.testing.assert_array_equal(owned_pixels[1], pixels[16:])
  np.testing.assert_array_equal(owned_grid.row_token_counts, [4, 4])
  np.testing.assert_array_equal(
      owned_grid.cu_seqlens, [[0, 16], [0, 16]]
  )
  np.testing.assert_array_equal(
      owned_grid.pos_embed_gather[0], data.pos_embed_gather[:16]
  )
  np.testing.assert_array_equal(
      owned_grid.pos_embed_gather[1],
      np.zeros(16, dtype=np.int32),
  )


def test_row_owner_axis_keeps_single_row_structural_padding() -> None:
  grid = np.asarray([[1, 4, 4]], dtype=np.int32)
  data = vision.compute_grid_data(grid, _config(), row_image_counts=[1])
  pixels = jnp.ones((16, 12), dtype=jnp.float32)
  pixels, data = vision.pad_vision_inputs(
      pixels,
      data,
      target_patches=20,
      target_windows=int(data.cu_seqlens.shape[0]),
      target_hw=int(data.pos_embed_idx.shape[1]),
  )

  owned_pixels, owned_grid = vision.with_row_owner_axis(
      pixels, data, spatial_merge_size=2
  )

  assert owned_pixels.shape == (1, 20, 12)
  assert owned_grid.cos.shape[0] == 1
  assert owned_grid.cu_seqlens.shape[0] == 1
  np.testing.assert_array_equal(owned_grid.row_token_counts, [4])


def test_batched_vision_owner_matches_independent_rows() -> None:
  config = model.ModelConfig(
      num_layers=1,
      vocab_size=16,
      embed_dim=4,
      hidden_dim=8,
      num_heads=1,
      head_dim=4,
      num_kv_heads=1,
      rope_theta=10_000,
      norm_eps=1e-6,
      vision_config=_config(),
  )
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(0))
  grid = np.asarray([
      [1, 4, 4],
      [1, 4, 4],
  ], dtype=np.int32)
  flat_grid = vision.compute_grid_data(
      grid, _config(), row_image_counts=[1, 1]
  )
  pixels = (
      np.arange(32 * 12, dtype=np.float32).reshape(32, 12) / 100
  )
  owned_pixels, owned_grid = vision.with_row_owner_axis(
      pixels, flat_grid, spatial_merge_size=2
  )

  batched = qwen.encode_vision(owned_pixels, owned_grid)
  for row in range(2):
    row_grid = vision.VisionGridData(
        cos=owned_grid.cos[row],
        sin=owned_grid.sin[row],
        cu_seqlens=owned_grid.cu_seqlens[row],
        pos_embed_idx=owned_grid.pos_embed_idx[row],
        pos_embed_weights=owned_grid.pos_embed_weights[row],
        pos_embed_gather=owned_grid.pos_embed_gather[row],
        row_token_counts=owned_grid.row_token_counts[row:row + 1],
    )
    independent = qwen.encode_vision(owned_pixels[row], row_grid)
    np.testing.assert_array_equal(
        np.asarray(batched.tokens[row]), np.asarray(independent.tokens)
    )


def test_production_dense_injection_preserves_row_ownership() -> None:
  hidden = jnp.arange(16, dtype=jnp.float32).reshape(2, 4, 2)
  visual_mask = jnp.asarray([
      [False, True, True, False],
      [True, False, True, False],
  ])
  features = jnp.asarray([
      [[101.0, 102.0], [103.0, 104.0], [999.0, 999.0]],
      [[201.0, 202.0], [203.0, 204.0], [888.0, 888.0]],
  ])

  result = model.Qwen3VL._inject_vision(hidden, visual_mask, features)

  np.testing.assert_array_equal(result[0, 1], features[0, 0])
  np.testing.assert_array_equal(result[0, 2], features[0, 1])
  np.testing.assert_array_equal(result[1, 0], features[1, 0])
  np.testing.assert_array_equal(result[1, 2], features[1, 1])
  np.testing.assert_array_equal(result[0, 0], hidden[0, 0])
  np.testing.assert_array_equal(result[1, 3], hidden[1, 3])


def test_production_dense_deepstack_preserves_row_ownership() -> None:
  hidden = jnp.ones((2, 4, 2), dtype=jnp.float32)
  visual_mask = jnp.asarray([
      [False, True, True, False],
      [True, False, True, False],
  ])
  features = jnp.asarray([
      [[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]],
      [[5.0, 6.0], [7.0, 8.0], [88.0, 88.0]],
  ])

  result = model.Qwen3VL._apply_deepstack(
      hidden, visual_mask, features
  )

  np.testing.assert_array_equal(result[0, 1], [2.0, 3.0])
  np.testing.assert_array_equal(result[0, 2], [4.0, 5.0])
  np.testing.assert_array_equal(result[1, 0], [6.0, 7.0])
  np.testing.assert_array_equal(result[1, 2], [8.0, 9.0])
  np.testing.assert_array_equal(result[:, 3], 1.0)


def _text_only_config(*, use_tied_embedding: bool) -> model.ModelConfig:
  return model.ModelConfig(
      num_layers=1,
      vocab_size=16,
      embed_dim=4,
      hidden_dim=8,
      num_heads=1,
      head_dim=4,
      num_kv_heads=1,
      rope_theta=10_000,
      norm_eps=1e-6,
      use_tied_embedding=use_tied_embedding,
      param_dtype=jnp.float32,
  )


def test_untied_logits_decoder_matches_dense_projection_and_rows() -> None:
  qwen = model.Qwen3VL(
      _text_only_config(use_tied_embedding=False), rngs=nnx.Rngs(0)
  )
  row = jnp.arange(12, dtype=jnp.float32).reshape(1, 3, 4) / 10
  hidden = jnp.repeat(row, 4, axis=0)

  actual = qwen.decode_logits(hidden)
  expected = jnp.einsum('BTD,DV->BTV', hidden, qwen.lm_head.w)

  np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
  np.testing.assert_array_equal(actual, jnp.repeat(actual[:1], 4, axis=0))


def test_tied_logits_decoder_matches_embedding_projection_and_rows() -> None:
  qwen = model.Qwen3VL(
      _text_only_config(use_tied_embedding=True), rngs=nnx.Rngs(0)
  )
  row = jnp.arange(12, dtype=jnp.float32).reshape(1, 3, 4) / 10
  hidden = jnp.repeat(row, 4, axis=0)

  actual = qwen.decode_logits(hidden)
  expected = jnp.einsum(
      'BTD,VD->BTV', hidden, qwen.embedder.input_embedding
  )

  np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
  np.testing.assert_array_equal(actual, jnp.repeat(actual[:1], 4, axis=0))


def test_last_token_logits_only_matches_full_forward_final_row() -> None:
  qwen = model.Qwen3VL(
      _text_only_config(use_tied_embedding=False), rngs=nnx.Rngs(0)
  )
  tokens = jnp.asarray([[1, 2, 3]], dtype=jnp.int32)
  positions = jnp.broadcast_to(jnp.arange(3, dtype=jnp.int32), (3, 1, 3))
  mask = jnp.ones_like(tokens, dtype=jnp.bool_)

  full, _ = qwen(tokens, positions, None, None, None, mask)
  final, _ = qwen(
      tokens, positions, None, None, None, mask,
      last_token_logits_only=True,
  )

  assert full.shape == (1, 3, 16)
  assert final.shape == (1, 1, 16)
  np.testing.assert_array_equal(final, full[:, -1:, :])


def test_stable_parity_math_full_forward_preserves_identical_rows() -> None:
  config = _text_only_config(use_tied_embedding=False)
  config.param_dtype = jnp.bfloat16
  config.stable_parity_math = True
  config.vision_config = _config()
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(0))
  tokens = jnp.asarray([[1, 2, 3], [1, 2, 3]], dtype=jnp.int32)
  positions = jnp.broadcast_to(
      jnp.arange(3, dtype=jnp.int32),
      (3, 2, 3),
  )

  logits, cache = qwen(
      tokens,
      positions,
      None,
      None,
      None,
      jnp.ones_like(tokens, dtype=jnp.bool_),
  )

  assert cache is None
  assert logits.dtype == jnp.float32
  assert np.isfinite(np.asarray(logits)).all()
  np.testing.assert_array_equal(logits[0], logits[1])
