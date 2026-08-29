# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Memory-bounded TPU decoder attention with exact Qwen3-VL masking.

Qwen3-VL uses the temporal M-RoPE coordinate for its decoder mask: key ``j``
is visible to query ``i`` when ``position[j] <= position[i]``.  This differs
from a simple triangular mask because all tokens belonging to one image share
the same temporal coordinate and therefore attend bidirectionally within that
image.

Splash Attention already provides GQA, forward, and backward TPU kernels.  Its
dynamic ``SegmentIds`` input normally applies an equality predicate.  The
version-gated compatibility hook below reserves negative IDs for the decoder:

* positive IDs keep Splash's original equality semantics (used by vision),
* negative IDs apply ``q_id <= kv_id`` and reject non-negative KV sentinels.

Encoding a temporal position ``p`` as ``-(p + 1)`` makes that predicate
exactly ``kv_position <= q_position``.  Invalid/padded keys use zero.  This
keeps the mask O(B * sequence) instead of materializing O(B * sequence^2).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
from typing import Any, NamedTuple

import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas.ops.tpu import splash_attention
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel as _splash_kernel,
)
from jax.interpreters import pxla
import numpy as np


DECODER_ATTENTION_BACKEND_XLA = 'xla'
DECODER_ATTENTION_BACKEND_SPLASH = 'splash-position-gqa-v1'
DECODER_ATTENTION_SEMANTICS = (
    'tpu-splash-gqa-dynamic-position-mask-legacy-mesh-shard-map-v2'
)
DECODER_ATTENTION_REMAT_POLICY = (
    'splash-custom-vjp-projection-prefix-remat-jax-0.9.2-v2'
)

_SPLASH_BLOCK_SIZE = 128
_EXPECTED_JAX_VERSION = '0.9.2'
_EXPECTED_APPLY_MASK_SHA256 = (
    'e6e6e019bb353953115b9f383e2c54f9588e92528dff948d7c30c7cb01c7b587'
)
_PATCH_MARKER = '_qwen3vl_decoder_position_mask_semantics'


class DecoderAttentionMask(NamedTuple):
  """Compact mask inputs shared by dense and Splash implementations."""

  query_positions: jax.Array  # [B, T]
  key_positions: jax.Array  # [B, S]
  key_valid: jax.Array  # [B, S]


def materialize_decoder_attention_mask(
    mask: DecoderAttentionMask,
) -> jax.Array:
  """Materialize the exact dense boolean oracle mask as ``[B, T, S]``."""
  return (
      mask.key_positions[:, None, :] <= mask.query_positions[:, :, None]
  ) & mask.key_valid[:, None, :].astype(jnp.bool_)


def dense_decoder_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    mask: DecoderAttentionMask,
    *,
    scale: float,
) -> jax.Array:
  """Dense GQA oracle used by regression tests and the legacy backend."""
  dense_mask = materialize_decoder_attention_mask(mask)
  return jax.nn.dot_product_attention(
      query,
      key,
      value,
      mask=dense_mask[:, None, :, :],
      scale=scale,
  )


def _apply_mask_and_soft_cap_position_aware(
    qk: jax.Array,
    mask_value: float,
    should_not_mask,
    mask_ref,
    q_sequence_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    *,
    attn_logits_soft_cap: float | None,
    k_slice: pl.Slice,
    k_offset: int | jax.Array,
    bq: int,
    k_in_lanes=True,
    mask_function=None,
) -> jax.Array:
  """JAX 0.9.2 Splash mask helper plus tagged decoder-position IDs.

  This function intentionally mirrors JAX's private helper byte-for-byte
  except for the marked segment predicate.  ``_install_position_mask_hook``
  verifies the upstream source hash before installing it, so an incompatible
  JAX upgrade fails closed instead of silently changing attention semantics.
  """
  assert mask_ref is None or q_sequence_ref is None
  assert (q_sequence_ref is None) == (mask_function is None)

  masks = []
  if mask_ref is not None:
    if k_in_lanes:
      mask = mask_ref[:, k_slice]
    else:
      mask = mask_ref[k_slice, :]

    masks.append(
        jnp.bitwise_or(mask, jnp.broadcast_to(should_not_mask, mask.shape))
    )
  if mask_function is not None:
    assert q_sequence_ref is not None
    if k_in_lanes:
      assert q_sequence_ref.shape == (bq, _splash_kernel.NUM_LANES)

      k_sequence = k_offset + jax.lax.broadcasted_iota(
          jnp.int32, (bq, k_slice.size), 1
      )

      repeats, rem = divmod(k_slice.size, _splash_kernel.NUM_LANES)
      assert rem == 0
      q_sequence = jnp.tile(q_sequence_ref[...], (1, repeats))
    else:
      assert q_sequence_ref.shape == (_splash_kernel.NUM_SUBLANES, bq)

      k_sequence = k_offset + jax.lax.broadcasted_iota(
          jnp.int32, (k_slice.size, bq), 0
      )
      q_sequence = q_sequence_ref[:1, :]
      q_sequence = jnp.broadcast_to(q_sequence, (k_slice.size, bq))

    assert q_sequence.shape == k_sequence.shape
    computed_mask = mask_function(q_sequence, k_sequence)
    if computed_mask.dtype != jnp.dtype(jnp.bool_):
      raise ValueError(
          'Mask function must return a boolean-valued array, but got:'
          f' {computed_mask.dtype}'
      )
    masks.append(computed_mask)

  if q_segment_ids_ref is not None:
    if k_in_lanes:
      kv_ids = kv_segment_ids_ref[:1, k_slice]
      repeats, rem = divmod(kv_ids.shape[1], _splash_kernel.NUM_LANES)
      if rem:
        raise NotImplementedError(
            'block_kv must be a multiple of '
            f'{_splash_kernel.NUM_LANES}'
        )
      q_ids = jnp.tile(q_segment_ids_ref[:], (1, repeats))
    else:
      assert bq == q_segment_ids_ref.shape[-1]
      repeats, rem = divmod(bq, _splash_kernel.NUM_LANES)
      if rem:
        raise NotImplementedError(
            'block_q must be a multiple of '
            f'{_splash_kernel.NUM_LANES}'
        )
      kv_ids = jnp.tile(kv_segment_ids_ref[k_slice, :], (1, repeats))
      q_ids = q_segment_ids_ref[:1, :]

    # Qwen3-VL decoder extension. Positive IDs retain upstream segment
    # equality exactly, so installing the hook does not alter vision Splash.
    decoder_ids = q_ids < 0
    decoder_position_mask = (
        decoder_ids & (kv_ids < 0) & (q_ids <= kv_ids)
    )
    # Express the tagged dispatch in boolean algebra instead of ``where``.
    # Mosaic on TPU v5p cannot lower the latter's i1->i8 select layout for a
    # [128, 128] mask tile.
    masks.append(
        decoder_position_mask
        | (jnp.logical_not(decoder_ids) & (q_ids == kv_ids))
    )

  def cap_logits(logits):
    if attn_logits_soft_cap is not None:
      logits = jnp.tanh(qk / attn_logits_soft_cap)
      return logits * attn_logits_soft_cap
    else:
      return logits

  if masks:
    mask = functools.reduce(jnp.logical_and, masks)
    qk = cap_logits(qk)
    qk = jnp.where(mask, qk, mask_value)
  else:
    qk = cap_logits(qk)
  return qk


def _install_position_mask_hook() -> None:
  """Install the decoder predicate only for the audited JAX implementation."""
  installed = getattr(_splash_kernel, _PATCH_MARKER, None)
  if installed == DECODER_ATTENTION_SEMANTICS:
    return
  if installed is not None:
    raise RuntimeError(
        'A different Splash segment-mask extension is already installed: '
        f'{installed!r}.'
    )
  if jax.__version__ != _EXPECTED_JAX_VERSION:
    raise RuntimeError(
        'Decoder Splash attention was audited for JAX '
        f'{_EXPECTED_JAX_VERSION}, found {jax.__version__}.'
    )
  upstream_source = inspect.getsource(
      _splash_kernel._apply_mask_and_soft_cap  # pylint: disable=protected-access
  )
  upstream_hash = hashlib.sha256(upstream_source.encode()).hexdigest()
  if upstream_hash != _EXPECTED_APPLY_MASK_SHA256:
    raise RuntimeError(
        'Unexpected JAX Splash mask helper source; refusing private-API '
        f'patch. expected={_EXPECTED_APPLY_MASK_SHA256} actual={upstream_hash}'
    )
  _splash_kernel._apply_mask_and_soft_cap = (  # pylint: disable=protected-access
      _apply_mask_and_soft_cap_position_aware
  )
  setattr(_splash_kernel, _PATCH_MARKER, DECODER_ATTENTION_SEMANTICS)


@functools.lru_cache(maxsize=64)
def _decoder_splash_kernel(
    num_query_heads: int,
    query_length: int,
    key_length: int,
    *,
    trace_scope: tuple[str, ...],
    interpret: bool,
) -> Any:
  """Build a reusable local GQA kernel for one padded static shape.

  ``trace_scope`` deliberately participates in the LRU key. A Splash callable
  first traced under the local rollout shard-map cannot be reused safely under
  the global actor shard-map in JAX 0.9.2; doing so leaks ``ShardMapTracer``
  state into the actor's outer JIT. The scope does not alter mask semantics.
  """
  del trace_scope
  _install_position_mask_hook()
  with jax.ensure_compile_time_eval():
    full = splash_attention.FullMask((query_length, key_length))
    mask = splash_attention.MultiHeadMask(
        tuple(full for _ in range(num_query_heads))
    )
    return splash_attention.make_splash_mha(
        mask,
        block_sizes=splash_attention.BlockSizes.get_default(),
        head_shards=1,
        q_seq_shards=1,
        interpret=interpret,
    )


def _local_decoder_splash_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    query_ids: jax.Array,
    key_ids: jax.Array,
    *,
    trace_scope: tuple[str, ...],
    interpret: bool,
) -> jax.Array:
  """Run one per-device batched GQA kernel inside ``shard_map``."""
  kernel = _decoder_splash_kernel(
      int(query.shape[1]),
      int(query.shape[2]),
      int(key.shape[2]),
      trace_scope=trace_scope,
      interpret=interpret,
  )
  segments = splash_attention.SegmentIds(q=query_ids, kv=key_ids)
  return jax.vmap(kernel)(query, key, value, segments)


@functools.lru_cache(maxsize=32)
def _decoder_splash_local_callable(
    trace_scope: tuple[str, ...], interpret: bool
) -> Any:
  """Return one stable local callable for each actor/rollout mesh scope.

  The shard-map cache can be missed when JAX constructs an equivalent mesh
  object for a new outer actor trace. Creating a fresh ``partial`` on that
  miss makes the nested Splash function look newly defined to JAX and causes
  expensive per-layer retracing. Cache the partial independently by its
  structural scope so equivalent mesh objects share the same function
  identity.
  """
  return functools.partial(
      _local_decoder_splash_attention,
      trace_scope=trace_scope,
      interpret=interpret,
  )


@functools.lru_cache(maxsize=32)
def _decoder_splash_shard_map(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    batch_axis: str | None,
    head_axis: str | None,
    *,
    interpret: bool,
) -> Any:
  """Build the explicit SPMD boundary required by Mosaic kernels."""
  axis_names = tuple(getattr(mesh, 'axis_names', ()))
  if not axis_names:
    axis_names = tuple(getattr(mesh, 'shape', {}).keys())
  trace_scope = (
      f'batch={batch_axis}',
      f'head={head_axis}',
      *(f'{axis}={int(mesh.shape[axis])}' for axis in axis_names),
  )
  query_spec = jax.sharding.PartitionSpec(
      batch_axis, head_axis, None, None
  )
  key_spec = jax.sharding.PartitionSpec(batch_axis, head_axis, None, None)
  ids_spec = jax.sharding.PartitionSpec(batch_axis, None)
  return jax.shard_map(
      _decoder_splash_local_callable(trace_scope, interpret),
      mesh=mesh,
      in_specs=(query_spec, key_spec, key_spec, ids_spec, ids_spec),
      out_specs=query_spec,
      check_vma=False,
  )


@functools.lru_cache(maxsize=16)
def _single_device_mesh(device: jax.Device) -> jax.sharding.Mesh:
  return jax.sharding.Mesh(np.asarray([device], dtype=object), ('splash',))


def _execution_mesh(
    value: jax.Array,
) -> jax.sharding.Mesh | jax.sharding.AbstractMesh:
  mesh = jax.sharding.get_abstract_mesh()
  if not mesh.empty:
    return mesh
  # GRPO actor calls still use ``with mesh:``, which only populates JAX's
  # legacy physical mesh. A decoder activation tracer may advertise one local
  # device even while the actor state is global, so recover the active actor
  # mesh before inspecting value-carried sharding. Otherwise shard_map and the
  # outer NNX JIT are compiled for incompatible device sets.
  legacy_mesh = pxla.thread_resources.env.physical_mesh
  if not legacy_mesh.empty:
    return legacy_mesh
  sharding = getattr(value, 'sharding', None)
  array_mesh = getattr(sharding, 'mesh', None)
  if array_mesh is not None and not array_mesh.empty:
    return array_mesh
  device_set = getattr(sharding, 'device_set', ())
  device = (
      next(iter(device_set))
      if len(device_set) == 1
      else jax.local_devices()[0]
  )
  return _single_device_mesh(device)


def _axis_if_present(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    axis: str | None,
) -> str | None:
  if axis is None:
    return None
  axis_names = tuple(getattr(mesh, 'axis_names', ()))
  if not axis_names:
    axis_names = tuple(getattr(mesh, 'shape', {}).keys())
  return axis if axis in axis_names else None


def _axis_if_divisible(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    axis: str | None,
    *dimension_sizes: int,
) -> str | None:
  """Use an optional mesh axis only when every mapped dimension can shard."""
  axis = _axis_if_present(mesh, axis)
  if axis is None:
    return None
  axis_size = int(mesh.shape[axis])
  return (
      axis
      if all(int(size) % axis_size == 0 for size in dimension_sizes)
      else None
  )


def _pad_length(length: int) -> int:
  return (
      (length + _SPLASH_BLOCK_SIZE - 1) // _SPLASH_BLOCK_SIZE
  ) * _SPLASH_BLOCK_SIZE


def splash_decoder_attention(
    query: jax.Array,  # [B, T, N, H]
    key: jax.Array,  # [B, S, K, H]
    value: jax.Array,  # [B, S, K, H]
    mask: DecoderAttentionMask,
    *,
    scale: float,
    batch_axis: str | None,
    head_axis: str | None,
    interpret: bool = False,
) -> jax.Array:
  """Apply block-aligned, memory-bounded GQA with the exact compact mask."""
  if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
    raise ValueError('Decoder attention q/k/v must all be rank four.')
  batch, query_length, num_query_heads, head_dim = query.shape
  key_batch, key_length, num_kv_heads, key_head_dim = key.shape
  if value.shape != key.shape:
    raise ValueError(f'Key/value shapes differ: {key.shape} vs {value.shape}.')
  if batch != key_batch or head_dim != key_head_dim:
    raise ValueError('Decoder attention q/k batch or head dimensions differ.')
  if num_query_heads % num_kv_heads:
    raise ValueError(
        f'GQA query heads {num_query_heads} must divide KV heads '
        f'{num_kv_heads}.'
    )
  expected_query_shape = (batch, query_length)
  expected_key_shape = (batch, key_length)
  if mask.query_positions.shape != expected_query_shape:
    raise ValueError(
        'Unexpected query-position shape: '
        f'{mask.query_positions.shape}, expected {expected_query_shape}.'
    )
  if (
      mask.key_positions.shape != expected_key_shape
      or mask.key_valid.shape != expected_key_shape
  ):
    raise ValueError(
        'Unexpected key mask shapes: '
        f'{mask.key_positions.shape}/{mask.key_valid.shape}, expected '
        f'{expected_key_shape}.'
    )

  padded_query_length = _pad_length(query_length)
  padded_key_length = _pad_length(key_length)
  query_padding = padded_query_length - query_length
  key_padding = padded_key_length - key_length
  if query_padding:
    query = jnp.pad(
        query, ((0, 0), (0, query_padding), (0, 0), (0, 0))
    )
    last_query_position = mask.query_positions[:, -1:]
    query_positions = jnp.concatenate(
        (
            mask.query_positions,
            jnp.broadcast_to(
                last_query_position, (batch, query_padding)
            ),
        ),
        axis=1,
    )
  else:
    query_positions = mask.query_positions
  if key_padding:
    key = jnp.pad(key, ((0, 0), (0, key_padding), (0, 0), (0, 0)))
    value = jnp.pad(
        value, ((0, 0), (0, key_padding), (0, 0), (0, 0))
    )
    key_positions = jnp.pad(
        mask.key_positions, ((0, 0), (0, key_padding))
    )
    key_valid = jnp.pad(
        mask.key_valid,
        ((0, 0), (0, key_padding)),
        constant_values=False,
    )
  else:
    key_positions = mask.key_positions
    key_valid = mask.key_valid

  query_ids = -(query_positions.astype(jnp.int32) + jnp.int32(1))
  key_ids = jnp.where(
      key_valid.astype(jnp.bool_),
      -(key_positions.astype(jnp.int32) + jnp.int32(1)),
      jnp.int32(0),
  )
  query = query * jnp.asarray(scale, dtype=query.dtype)
  query = query.transpose(0, 2, 1, 3)
  key = key.transpose(0, 2, 1, 3)
  value = value.transpose(0, 2, 1, 3)

  mesh = _execution_mesh(query)
  # Rollout batches can be smaller than the local FSDP mesh (the memory probe
  # intentionally uses B=1 on four local chips). In that case the surrounding
  # model carries a replicated batch even though its canonical activation
  # spec names ``fsdp``. Do not ask shard_map to split an indivisible axis.
  batch_axis = _axis_if_divisible(mesh, batch_axis, batch)
  head_axis = _axis_if_divisible(
      mesh, head_axis, num_query_heads, num_kv_heads
  )
  output = _decoder_splash_shard_map(
      mesh,
      batch_axis,
      head_axis,
      interpret=interpret,
  )(query, key, value, query_ids, key_ids)
  return output[:, :, :query_length, :].transpose(0, 2, 1, 3)
