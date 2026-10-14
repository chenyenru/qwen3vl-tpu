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

"""Qwen3-VL vision encoder implementation."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import math
import os
from typing import Any, Optional

from flax import nnx
from flax import struct
import jax
from jax.experimental.pallas.ops.tpu import splash_attention
from jax import numpy as jnp
from jax.interpreters import pxla
import numpy as np


def rotate_half(x: jax.Array) -> jax.Array:
  """Rotate half the hidden dims of the input"""
  x1, x2 = jnp.split(x, 2, axis=-1)
  return jnp.concatenate((-x2, x1), axis=-1)


_VISION_SPLASH_BLOCK_SIZE = 128
# Per-window vision attention for unbatched (local rollout) calls: when > 0, attention is computed per
# cu_seqlens window of at most this many patches instead of one FullMask Splash call over every image in the
# chunk (whose cost grows with the square of the chunk's total patches). 0 keeps the previous path.
VISION_WINDOW_MAX = int(os.environ.get('QWEN3VL_VISION_WINDOW_MAX', '0'))


def parse_splash_blocks(
    text: str, lengths: tuple[int, ...] = (3,)
) -> tuple[int, ...] | None:
  """Parse comma-separated Splash block sizes (empty: Splash defaults).

  3 values: block_q,block_kv,block_kv_compute (forward). 6 values add
  block_q_dkv,block_kv_dkv,block_kv_dkv_compute for a fused backward kernel
  (dq computed in the dkv kernel); 8 values add block_q_dq,block_kv_dq for
  separate dq and dkv kernels. ``lengths`` lists the accepted counts.
  """
  if not text.strip():
    return None
  blocks = tuple(int(value) for value in text.split(','))
  if (len(blocks) not in lengths
      or any(value <= 0 or value % 128 for value in blocks)
      or blocks[1] % blocks[2]
      or (len(blocks) >= 6 and blocks[4] % blocks[5])):
    raise ValueError(
        f'vision Splash blocks must be {"/".join(map(str, lengths))} positive '
        'multiples of 128 (block_q,block_kv,block_kv_compute[,block_q_dkv,'
        'block_kv_dkv,block_kv_dkv_compute[,block_q_dq,block_kv_dq]]), each '
        f'kv block a multiple of its compute block; got {text!r}.')
  return blocks


def _splash_block_sizes(blocks: tuple[int, ...] | None) -> Any:
  """Splash BlockSizes for parse_splash_blocks output; unset ones keep 128."""
  default = splash_attention.BlockSizes.get_default()
  if blocks is None:
    return default
  fields = dict(block_q=blocks[0], block_kv=blocks[1],
                block_kv_compute=blocks[2])
  if len(blocks) == 3:
    fields.update(
        block_q_dkv=default.block_q_dkv, block_kv_dkv=default.block_kv_dkv,
        block_kv_dkv_compute=default.block_kv_dkv_compute,
        block_q_dq=default.block_q_dq, block_kv_dq=default.block_kv_dq)
  else:
    fields.update(block_q_dkv=blocks[3], block_kv_dkv=blocks[4],
                  block_kv_dkv_compute=blocks[5])
    if len(blocks) == 8:
      fields.update(block_q_dq=blocks[6], block_kv_dq=blocks[7])
    else:
      fields.update(use_fused_bwd_kernel=True)
  return splash_attention.BlockSizes(**fields)


def splash_sequence_unit(blocks: tuple[int, ...] | None) -> int:
  """Sequence lengths must be a multiple of every q and kv block."""
  if blocks is None:
    return _VISION_SPLASH_BLOCK_SIZE
  sizes = [blocks[0], blocks[1]] + list(blocks[3:5]) + list(blocks[6:8])
  return math.lcm(*sizes)


# Forward Splash block sizes of the rollout's per-window vision attention
# (QWEN3VL_VISION_SPLASH_BLOCKS=block_q,block_kv,block_kv_compute; empty keeps
# Splash's 128 defaults). Windows are rounded up to a multiple of both blocks.
VISION_SPLASH_BLOCKS = parse_splash_blocks(
    os.environ.get('QWEN3VL_VISION_SPLASH_BLOCKS', ''))
# Splash block sizes of the actor's (row-owned, rank-4) vision attention,
# forward and backward: QWEN3VL_ACTOR_VISION_SPLASH_BLOCKS with 3, 6 or 8
# values (see parse_splash_blocks). Rows are padded to a multiple of every
# block; empty keeps Splash's 128 defaults.
ACTOR_VISION_SPLASH_BLOCKS = parse_splash_blocks(
    os.environ.get('QWEN3VL_ACTOR_VISION_SPLASH_BLOCKS', ''),
    lengths=(3, 6, 8))
# The rollout's per-window attention skips the structural padding window of
# pad_vision_inputs, whose outputs are discarded. Exact; a switch only so the
# profile script can compare against the full computation.
SKIP_PADDING_WINDOW = True
VISION_ATTENTION_SEMANTICS = (
    'tpu-splash-batched-fsdp-legacy-mesh-actor-norm-mlp-merger-remat-full-v9'
)


@functools.lru_cache(maxsize=32)
def _vision_splash_kernel(
    num_heads: int,
    sequence_length: int,
    *,
    batched: bool,
    interpret: bool = False,
    role: str = 'default',
    blocks: tuple[int, int, int] | None = None,
) -> Any:
  """Build one reusable full-attention Splash kernel for a static shape.

  ``make_splash_mha`` converts its processed mask metadata to JAX arrays.  A
  model call reaches this helper while JAX is tracing, so without the explicit
  compile-time boundary those arrays become tracers and the LRU cache leaks
  them into the next forward/backward trace. The kernel callable also acquires
  transformation state: reusing one object first unbatched by the local
  rollout and then under the actor's batch vmap leaks a ``ShardMapTracer`` at
  the outer NNX JIT boundary. ``batched`` is therefore an intentional cache
  discriminator even though it does not alter the static mask. ``role`` keeps
  the windowed rollout kernel (batched over image windows) separate from the
  actor's batched kernel even when their shapes coincide.
  """
  with jax.ensure_compile_time_eval():
    full = splash_attention.FullMask((sequence_length, sequence_length))
    mask = splash_attention.MultiHeadMask(
        tuple(full for _ in range(num_heads))
    )
    return splash_attention.make_splash_mha(
        mask,
        block_sizes=_splash_block_sizes(blocks),
        head_shards=1,
        q_seq_shards=1,
        interpret=interpret,
    )


def _local_splash_vision_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    *,
    interpret: bool,
    role: str = 'default',
    blocks: tuple[int, int, int] | None = None,
) -> jax.Array:
  """Execute one per-device Splash kernel inside a shard-map boundary."""
  kernel = _vision_splash_kernel(
      int(q.shape[-3]),
      int(q.shape[-2]),
      batched=q.ndim == 4,
      role=role,
      interpret=interpret,
      blocks=blocks,
  )
  segments = splash_attention.SegmentIds(q=segment_ids, kv=segment_ids)
  if q.ndim == 3:
    return kernel(q, k, v, segments)
  if q.ndim == 4:
    return jax.vmap(kernel)(q, k, v, segments)
  raise ValueError(f'Vision Splash expects rank-3/4 QKV, got {q.shape}.')


def _local_splash_vision_attention_compiled(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
) -> jax.Array:
  """Stable compiled-mode callable used by every vision shard-map trace."""
  return _local_splash_vision_attention(
      q, k, v, segment_ids, interpret=False
  )


def _local_splash_vision_attention_interpret(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
) -> jax.Array:
  """Stable interpret-mode callable used by CPU regression tests."""
  return _local_splash_vision_attention(
      q, k, v, segment_ids, interpret=True
  )


@functools.lru_cache(maxsize=16)
def _vision_splash_shard_map(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    batch_axis: str | None,
    *,
    interpret: bool,
    role: str = 'default',
    blocks: tuple[int, int, int] | None = None,
) -> Any:
  """Build the explicit per-device boundary for a Mosaic Splash call.

  Mosaic kernels cannot be passed through JAX's automatic SPMD partitioner.
  Actor calls enter with ``[owner, head, patch, dim]`` and shard the owner
  batch directly over ``fsdp`` at this one boundary.  This avoids nesting a
  shard-map for Splash inside ``vmap(spmd_axis_name='fsdp')``, which loses the
  vmap axis during multi-host lowering.  The vision heads stay replicated
  across tensor parallel devices.  Local rollout calls are unbatched and
  replicated exactly as before.
  """
  qkv_spec = (
      jax.sharding.PartitionSpec(batch_axis, None, None, None)
      if batch_axis is not None
      else jax.sharding.PartitionSpec()
  )
  segment_spec = (
      jax.sharding.PartitionSpec(batch_axis, None)
      if batch_axis is not None
      else jax.sharding.PartitionSpec()
  )
  local_attention = (
      _local_splash_vision_attention_interpret
      if interpret
      else _local_splash_vision_attention_compiled
  )
  if role != 'default' or blocks is not None:
    local_attention = functools.partial(
        _local_splash_vision_attention, interpret=interpret, role=role,
        blocks=blocks,
    )
  return jax.shard_map(
      local_attention,
      mesh=mesh,
      in_specs=(qkv_spec, qkv_spec, qkv_spec, segment_spec),
      out_specs=qkv_spec,
      check_vma=False,
  )


@functools.lru_cache(maxsize=16)
def _vision_splash_single_device_mesh(device: jax.Device) -> jax.sharding.Mesh:
  """Create a shard-map boundary even for an otherwise unmeshed call."""
  return jax.sharding.Mesh(
      np.asarray([device], dtype=object), ('splash',)
  )


def _vision_splash_execution_mesh(
    value: jax.Array,
) -> jax.sharding.Mesh | jax.sharding.AbstractMesh:
  """Resolve the mesh that would otherwise auto-partition Splash.

  Actor calls use ``jax.set_mesh`` and expose an abstract mesh directly.
  Vanilla rollout is eager, but its arrays retain the four-device local FSDP
  ``NamedSharding`` even though ``get_abstract_mesh()`` is empty.  Recovering
  that array mesh is essential: calling Mosaic directly in that situation
  asks GSPMD to partition the kernel and fails during lowering.
  """
  mesh = jax.sharding.get_abstract_mesh()
  if not mesh.empty:
    return mesh

  # GRPO still enters actor forward/gradient calls with ``with mesh:``. In
  # JAX 0.9.2 that legacy context populates ``physical_mesh`` but deliberately
  # leaves ``get_abstract_mesh()`` empty. Vision QKV tracers can meanwhile
  # carry only a process-local ``SingleDeviceSharding`` even though the model
  # state spans the global actor mesh. Prefer the active legacy mesh before
  # inspecting the value, or the nested shard_map is built for one device and
  # is incompatible with the 64-device state at the outer JIT boundary.
  legacy_mesh = pxla.thread_resources.env.physical_mesh
  if not legacy_mesh.empty:
    return legacy_mesh

  sharding = getattr(value, 'sharding', None)
  array_mesh = getattr(sharding, 'mesh', None)
  if array_mesh is not None and not array_mesh.empty:
    return array_mesh

  device_set = getattr(sharding, 'device_set', ())
  if len(device_set) == 1:
    device = next(iter(device_set))
  else:
    device = jax.local_devices()[0]
  return _vision_splash_single_device_mesh(device)


def _segment_ids_from_cu_seqlens(
    cu_seqlens: jax.Array, sequence_length: int
) -> jax.Array:
  """Expand cumulative frame boundaries into per-patch segment IDs."""
  positions = jnp.arange(sequence_length, dtype=jnp.int32)
  cu_seqlens = jnp.asarray(cu_seqlens, dtype=jnp.int32)
  if cu_seqlens.ndim > 1:
    boundaries = cu_seqlens[..., 1:]
    positions = positions.reshape(
        (1,) * (boundaries.ndim - 1) + (sequence_length, 1)
    )
    return jnp.sum(
        positions >= boundaries[..., None, :], axis=-1
    ).astype(jnp.int32)
  boundaries = cu_seqlens[1:]
  return jnp.sum(
      positions[:, None] >= boundaries[None, :], axis=-1
  ).astype(jnp.int32)


def _vision_batch_axis(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    requested_axis: str | None,
    batch_size: int,
) -> str | None:
  """Use the actor data axis only when it exists and divides the batch."""
  if requested_axis is None:
    return None
  axis_names = tuple(getattr(mesh, 'axis_names', ()))
  if not axis_names:
    axis_names = tuple(getattr(mesh, 'shape', {}).keys())
  if requested_axis not in axis_names:
    return None
  return (
      requested_axis
      if batch_size % int(mesh.shape[requested_axis]) == 0
      else None
  )


def _splash_vision_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    cu_seqlens: jax.Array,
    *,
    scale: float,
    data_axis: str | None = None,
    interpret: bool = False,
    blocks: tuple[int, ...] | None = None,
) -> jax.Array:
  """Run memory-bounded full attention with dynamic frame segmentation.

  Splash requires block-aligned sequence lengths. Any internal alignment
  patches receive a fresh segment ID, just like the explicit structural
  padding produced by :func:`pad_vision_inputs`, and are removed afterward.
  ``blocks`` (parse_splash_blocks) sets the forward/backward block sizes.
  """
  if q.ndim not in (3, 4) or k.shape != q.shape or v.shape != q.shape:
    raise ValueError(
        f'Vision Splash expects equal rank-3/4 QKV, got '
        f'{q.shape}/{k.shape}/{v.shape}.'
    )
  sequence_length = int(q.shape[-2])
  unit = splash_sequence_unit(blocks)
  padded_length = (sequence_length + unit - 1) // unit * unit
  padding = padded_length - sequence_length
  if padding:
    pad_width = [(0, 0)] * q.ndim
    pad_width[-2] = (0, padding)
    q = jnp.pad(q, pad_width)
    k = jnp.pad(k, pad_width)
    v = jnp.pad(v, pad_width)

  segment_ids = _segment_ids_from_cu_seqlens(
      cu_seqlens, padded_length
  )
  q = q * jnp.asarray(scale, dtype=q.dtype)
  mesh = _vision_splash_execution_mesh(q)
  batch_axis = _vision_batch_axis(
      mesh,
      data_axis,
      int(q.shape[0]) if q.ndim == 4 else 1,
  )
  out = _vision_splash_shard_map(
      mesh, batch_axis, interpret=interpret, blocks=blocks
  )(q, k, v, segment_ids)
  return out[..., :sequence_length, :]


def _windowed_splash_vision_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    cu_seqlens: jax.Array,
    *,
    scale: float,
    window: int,
    interpret: bool = False,
    skip_last_window: bool = False,
    blocks: tuple[int, int, int] | None = None,
) -> jax.Array:
  """Attention within each ``cu_seqlens`` window, computed window by window.

  Same math as :func:`_splash_vision_attention` for every window of at most
  ``window`` patches (each image/frame is one window; ``compute_grid_data``
  rejects larger frames when this path is enabled), but the work grows with the
  number of windows instead of the square of the chunk's total patches. Each
  window is gathered into a fixed ``[window]`` slot; unused slots get their own
  segment ID so they never mix with real patches. Positions of a longer window
  (only the structural padding window) beyond ``window`` produce zeros: that
  window is isolated padding whose outputs are discarded downstream.

  ``skip_last_window`` (inputs from :func:`pad_vision_inputs`) leaves the
  last window out: there it is always the structural padding window or an
  empty fill window, never an image, so its patches just get zeros. With
  ``blocks`` the slot is rounded up to a multiple of both Splash blocks.
  """
  if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
    raise ValueError(
        f'Windowed vision attention expects rank-3 [heads, patches, dim] QKV, '
        f'got {q.shape}/{k.shape}/{v.shape}.'
    )
  if window <= 0 or window % _VISION_SPLASH_BLOCK_SIZE:
    raise ValueError(f'Vision window must be a positive multiple of {_VISION_SPLASH_BLOCK_SIZE}; got {window}.')
  sequence_length = int(q.shape[-2])
  cu_seqlens = jnp.asarray(cu_seqlens, dtype=jnp.int32)
  if skip_last_window and cu_seqlens.shape[0] > 2:
    cu_seqlens = cu_seqlens[:-1]
  if blocks is not None:
    unit = math.lcm(blocks[0], blocks[1])
    window = -(-window // unit) * unit
  starts = cu_seqlens[:-1]
  lengths = cu_seqlens[1:] - starts
  slot = jnp.arange(window, dtype=jnp.int32)
  index = starts[:, None] + slot[None, :]                     # [windows, window]
  valid = slot[None, :] < lengths[:, None]
  gather_index = jnp.where(valid, index, 0)

  def to_windows(x):  # [heads, patches, dim] -> [windows, heads, window, dim]
    return jnp.moveaxis(x[:, gather_index, :], 1, 0)

  qw = to_windows(q) * jnp.asarray(scale, dtype=q.dtype)
  kw = to_windows(k)
  vw = to_windows(v)
  segment_ids = jnp.where(valid, 0, 1).astype(jnp.int32)       # [windows, window]
  mesh = _vision_splash_execution_mesh(qw)
  out = _vision_splash_shard_map(
      mesh, None, interpret=interpret, role='rollout-windowed', blocks=blocks
  )(qw, kw, vw, segment_ids)                                                            # [windows, heads, window, dim]
  out = jnp.moveaxis(out, 0, 1)                                # [heads, windows, window, dim]
  scatter_index = jnp.where(valid, index, sequence_length)     # invalid slots are dropped
  return jnp.zeros_like(q).at[:, scatter_index, :].set(out, mode='drop')


@struct.dataclass
class VisionEmbeddings:
  """Container for vision tower outputs: tokens + optional deepstack features"""

  tokens: jax.Array
  deepstack: tuple[jax.Array, ...] = ()

  @classmethod
  def concatenate(
      cls, embeds: Sequence["VisionEmbeddings"]
  ) -> "VisionEmbeddings":
    if not embeds:
      return cls(tokens=jnp.zeros((0, 0), dtype=jnp.float16), deepstack=())
    tokens = jnp.concatenate([e.tokens for e in embeds], axis=0)
    base_len = len(embeds[0].deepstack)
    for e in embeds[1:]:
      if len(e.deepstack) != base_len:
        raise ValueError("All VisionEmbeddings must have same deepstack length")
    deepstack = tuple(
        jnp.concatenate([e.deepstack[i] for e in embeds], axis=0)
        for i in range(base_len)
    )
    return cls(tokens=tokens, deepstack=deepstack)

  def cast(self, dtype: jnp.dtype) -> "VisionEmbeddings":
    return VisionEmbeddings(
        tokens=self.tokens.astype(dtype),
        deepstack=tuple(f.astype(dtype) for f in self.deepstack),
    )

  def with_batch_dim(
      self,
      batch: int,
      row_token_counts: jax.Array | None = None,
      max_row_tokens: int | None = None,
  ) -> "VisionEmbeddings":
    """Pack concatenated vision features into their owning text rows.

    The vision tower emits one flat sequence containing every image in
    processor order.  ``row_token_counts`` records how many merged vision
    tokens belong to each process-local text row.  Packing by cumulative
    offsets prevents the old behavior from copying the entire flat image
    sequence into every row of a distinct-image batch.

    A distributed actor can have a global text batch larger than the
    process-local vision-owner batch.  In that case the complete owner block
    is repeated across the global batch; FSDP materializes only the local row
    shard from the process-local vision replica.  Crucially, distinct owners
    within that local block retain separate feature slices.

    ``max_row_tokens`` (the text width) bounds every row's vision tokens, so
    each packed row needs only that many slots instead of the whole flat
    sequence: 8 rows of 9,801-token images would otherwise pack to
    [8, 78,408, hidden] for each of the four feature tensors.
    """
    if self.tokens.ndim == 3:
      if self.tokens.shape[0] != batch:
        raise ValueError(
            'Already-batched vision features have batch '
            f'{self.tokens.shape[0]}, expected {batch}.'
        )
      return self
    if row_token_counts is None:
      if batch != 1:
        raise ValueError(
            'row_token_counts is required when packing vision features for '
            f'batch={batch}.'
        )
      row_token_counts = jnp.asarray([self.tokens.shape[0]], dtype=jnp.int32)

    counts = jnp.asarray(row_token_counts, dtype=jnp.int32)
    if counts.ndim != 1:
      raise ValueError(
          f'row_token_counts must be rank 1, got shape {counts.shape}.'
      )
    owner_batch = counts.shape[0]
    if owner_batch == 0 or batch % owner_batch:
      raise ValueError(
          f'Global batch {batch} must be a positive multiple of the '
          f'vision-owner batch {owner_batch}.'
      )

    def _pack(feat: jax.Array) -> jax.Array:
      if feat.ndim != 2:
        raise ValueError(
            f'Unbatched vision features must be rank 2, got {feat.shape}.'
        )
      total = feat.shape[0]
      width = total if max_row_tokens is None else min(total, max_row_tokens)
      offsets = jnp.cumsum(counts, dtype=jnp.int32) - counts
      within_row = jnp.arange(width, dtype=jnp.int32)
      indices = offsets[:, None] + within_row[None, :]
      valid = within_row[None, :] < counts[:, None]
      safe_indices = jnp.clip(indices, 0, max(total - 1, 0))
      packed = feat[safe_indices]
      packed = jnp.where(valid[..., None], packed, jnp.zeros_like(packed))
      repeats = batch // owner_batch
      if repeats > 1:
        packed = jnp.tile(packed, (repeats, 1, 1))
      return packed

    return VisionEmbeddings(
        tokens=_pack(self.tokens),
        deepstack=tuple(_pack(feat) for feat in self.deepstack),
    )


@struct.dataclass
class VisionGridData:
  """Pre-computed positional data derived from grid_thw.

  All fields are static (no model weights needed). Create via
  compute_grid_data() outside the JIT boundary, then pass into the
  JIT-compiled forward pass.
  """

  cos: jax.Array  # [total_patches, rotary_dim*2]   float32
  sin: jax.Array  # [total_patches, rotary_dim*2]   float32
  cu_seqlens: jax.Array  # [num_frames + 1]                int32
  pos_embed_idx: jax.Array  # [4, total_hw]  int32   bilinear corner indices
  pos_embed_weights: jax.Array  # [4, total_hw]  float32 bilinear weights
  pos_embed_gather: (
      jax.Array
  )  # [total_patches] int32  temporal-repeat + merge reorder
  row_token_counts: jax.Array | None = None  # [process-local batch] int32
  # Set by pad_vision_inputs: the window after the real ones is structural
  # padding, so the last window never holds an image (static).
  structural_padding: bool = struct.field(pytree_node=False, default=False)


def with_row_owner_axis(
    pixel_values: "np.ndarray | jax.Array",
    data: VisionGridData,
    *,
    spatial_merge_size: int,
) -> "tuple[jax.Array, VisionGridData]":
  """Give flattened process-local vision inputs an explicit text-row owner.

  The model's distributed text batch is sharded over FSDP, so vision inputs
  must carry the same leading owner axis before entering the vision tower.
  For ChartQA each row owns one fixed-size image.  A single-row input may also
  contain the existing structural padding used by the rollout diagnostic.

  Multi-row ragged images must be padded per row before calling this helper;
  silently flattening them again would lose the ownership this representation
  is designed to preserve.
  """
  pixels = np.asarray(pixel_values)
  counts = np.asarray(data.row_token_counts, dtype=np.int32)
  if counts.ndim != 1 or counts.size == 0:
    raise ValueError(
        'row_token_counts must be a non-empty rank-1 owner vector; got '
        f'{counts.shape}.'
    )
  owner_count = int(counts.size)
  unit = int(spatial_merge_size) ** 2
  real_patch_counts = counts.astype(np.int64) * unit
  total_patches = int(pixels.shape[0])

  def _owned(value: Any, axis: int = 0) -> np.ndarray:
    array = np.asarray(value)
    return np.expand_dims(array, axis=axis)

  if owner_count == 1:
    return (
        jnp.asarray(pixels[None, ...]),
        VisionGridData(
            cos=jnp.asarray(_owned(data.cos)),
            sin=jnp.asarray(_owned(data.sin)),
            cu_seqlens=jnp.asarray(_owned(data.cu_seqlens)),
            pos_embed_idx=jnp.asarray(_owned(data.pos_embed_idx)),
            pos_embed_weights=jnp.asarray(
                _owned(data.pos_embed_weights)
            ),
            pos_embed_gather=jnp.asarray(
                _owned(data.pos_embed_gather)
            ),
            row_token_counts=jnp.asarray(counts),
        ),
    )

  if total_patches != int(np.sum(real_patch_counts)):
    raise ValueError(
        'Multi-row owner packing requires padding to be represented per row: '
        f'pixels={total_patches}, real={int(np.sum(real_patch_counts))}.'
    )
  if not np.all(real_patch_counts == real_patch_counts[0]):
    raise ValueError(
        'Multi-row vision owners must have one fixed patch width; got '
        f'{real_patch_counts.tolist()}.'
    )
  patch_width = int(real_patch_counts[0])
  total_hw = int(np.asarray(data.pos_embed_idx).shape[1])
  if total_hw not in (0, total_patches):
    raise ValueError(
        'Multi-row owner packing currently requires one temporal image per '
        'row so total_hw equals total_patches.'
    )
  hw_width = total_hw // owner_count
  expected_cu = np.arange(
      owner_count + 1, dtype=np.asarray(data.cu_seqlens).dtype
  ) * patch_width
  if not np.array_equal(np.asarray(data.cu_seqlens), expected_cu):
    raise ValueError(
        'Multi-row owner packing requires one attention window per row; got '
        f'{np.asarray(data.cu_seqlens).tolist()}.'
    )

  gather = np.asarray(data.pos_embed_gather).reshape(
      owner_count, patch_width
  )
  gather = gather - (
      np.arange(owner_count, dtype=gather.dtype)[:, None] * hw_width
  )
  return (
      jnp.asarray(
          pixels.reshape(owner_count, patch_width, pixels.shape[-1])
      ),
      VisionGridData(
          cos=jnp.asarray(
              np.asarray(data.cos).reshape(
                  owner_count, patch_width, data.cos.shape[-1]
              )
          ),
          sin=jnp.asarray(
              np.asarray(data.sin).reshape(
                  owner_count, patch_width, data.sin.shape[-1]
              )
          ),
          cu_seqlens=jnp.asarray(
              np.broadcast_to(
                  np.asarray([0, patch_width], dtype=expected_cu.dtype),
                  (owner_count, 2),
              )
          ),
          pos_embed_idx=jnp.asarray(
              np.asarray(data.pos_embed_idx)
              .reshape(4, owner_count, hw_width)
              .transpose(1, 0, 2)
          ),
          pos_embed_weights=jnp.asarray(
              np.asarray(data.pos_embed_weights)
              .reshape(4, owner_count, hw_width)
              .transpose(1, 0, 2)
          ),
          pos_embed_gather=jnp.asarray(gather),
          row_token_counts=jnp.asarray(counts),
      ),
  )


def compute_grid_data(
    grid_thw,
    spec: "VisionModelConfig",
    row_image_counts: Sequence[int] | None = None,
) -> VisionGridData:
  """Compute static positional data from grid_thw.

  Call outside the JIT boundary.

  Args:
    grid_thw: image/video grid sizes, array-like of shape [N, 3] with columns
      (temporal, height, width).
    spec: VisionModelConfig describing the model geometry.
    row_image_counts: Number of images owned by each text row, in processor
      order. If omitted, all images are treated as belonging to one row.

  Returns:
    VisionGridData with all fields as JAX arrays ready to be passed into JIT.
  """
  grid = np.asarray(grid_thw, dtype=np.int32)  # [N, 3]
  merge = spec.spatial_merge_size
  if VISION_WINDOW_MAX and grid.size:
    frame_patches = grid[:, 1].astype(np.int64) * grid[:, 2]
    if int(frame_patches.max()) > VISION_WINDOW_MAX:
      raise ValueError(
          f'Vision frame of {int(frame_patches.max())} patches exceeds '
          f'QWEN3VL_VISION_WINDOW_MAX={VISION_WINDOW_MAX}; raise the window or lower max_image_pixels.'
      )
  rotary_dim = (spec.hidden_size // spec.num_heads) // 2

  # ── rotary position ids ───
  pos_chunks = []
  for i in range(grid.shape[0]):
    t, h, w = int(grid[i, 0]), int(grid[i, 1]), int(grid[i, 2])
    hpos = np.repeat(np.arange(h)[:, None], w, axis=1)  # [h, w]
    wpos = np.repeat(np.arange(w)[None, :], h, axis=0)  # [h, w]
    hpos = (
        hpos.reshape(h // merge, merge, w // merge, merge)
        .transpose(0, 2, 1, 3)
        .reshape(-1)
    )
    wpos = (
        wpos.reshape(h // merge, merge, w // merge, merge)
        .transpose(0, 2, 1, 3)
        .reshape(-1)
    )
    pos = np.stack([hpos, wpos], axis=-1)  # [h*w, 2]
    pos_chunks.append(np.tile(pos, (t, 1)))  # [t*h*w, 2]

  pos_ids = (
      np.concatenate(pos_chunks, axis=0)
      if pos_chunks
      else np.zeros((0, 2), dtype=np.int32)
  )
  max_grid = int(np.max(grid[:, 1:])) if grid.size > 0 else 1
  inv_freq = 1.0 / (
      10000.0 ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim)
  )
  rotary_table = np.outer(
      np.arange(max_grid, dtype=np.float32), inv_freq
  )  # [max_grid, rotary_dim//2]
  rotary_emb = rotary_table[pos_ids].reshape(
      pos_ids.shape[0], -1
  )  # [total_patches, rotary_dim]
  emb = np.concatenate([rotary_emb, rotary_emb], axis=-1)
  cos = np.cos(emb).astype(np.float32)
  sin = np.sin(emb).astype(np.float32)

  # ── cu_seqlens ───
  frame_sizes = np.repeat(grid[:, 1] * grid[:, 2], grid[:, 0])
  cu_seqlens = np.concatenate([[0], np.cumsum(frame_sizes)]).astype(np.int32)

  # ── bilinear interpolation indices / weights for pos_embed ───
  total_patches = int(np.sum(grid[:, 0] * grid[:, 1] * grid[:, 2]))
  if spec.num_position_embeddings is not None:
    num_g = int(spec.num_position_embeddings**0.5)
    idx_list: list[list[np.ndarray]] = [[] for _ in range(4)]
    weight_list: list[list[np.ndarray]] = [[] for _ in range(4)]
    for i in range(grid.shape[0]):
      h, w = int(grid[i, 1]), int(grid[i, 2])
      h_f = np.linspace(0, num_g - 1, h, dtype=np.float32)
      w_f = np.linspace(0, num_g - 1, w, dtype=np.float32)
      hfl = h_f.astype(np.int32)
      wfl = w_f.astype(np.int32)
      hce = np.clip(hfl + 1, 0, num_g - 1)
      wce = np.clip(wfl + 1, 0, num_g - 1)
      dh = h_f - hfl
      dw = w_f - wfl
      bh = hfl * num_g
      bhc = hce * num_g
      for k, (ri, rw) in enumerate([
          (bh[:, None] + wfl[None], (1.0 - dh)[:, None] * (1.0 - dw)[None]),
          (bh[:, None] + wce[None], (1.0 - dh)[:, None] * dw[None]),
          (bhc[:, None] + wfl[None], dh[:, None] * (1.0 - dw)[None]),
          (bhc[:, None] + wce[None], dh[:, None] * dw[None]),
      ]):
        idx_list[k].append(ri.reshape(-1))
        weight_list[k].append(rw.reshape(-1).astype(np.float32))
    pos_embed_idx = np.stack(
        [np.concatenate(idx_list[k]) for k in range(4)], axis=0
    ).astype(np.int32)
    pos_embed_weights = np.stack(
        [np.concatenate(weight_list[k]) for k in range(4)], axis=0
    ).astype(np.float32)

    # ── gather index (temporal repeat + spatial merge reorder) ──────────────
    # Maps output position j to patch_pos_embeds source index.
    # Output layout after repeat+reshape+transpose: (t, h//m, w//m, m, m)
    # Row-major strides:  [h*w, w*m, m*m, m, 1]
    gather_idx = np.empty(total_patches, dtype=np.int32)
    offset_hw, offset_thw = 0, 0
    for i in range(grid.shape[0]):
      t, h, w = int(grid[i, 0]), int(grid[i, 1]), int(grid[i, 2])
      j = np.arange(t * h * w)
      rem = j % (h * w)
      hc = rem // (w * merge)
      rem1 = rem % (w * merge)
      wc = rem1 // (merge * merge)
      rem2 = rem1 % (merge * merge)
      mh = rem2 // merge
      mw = rem2 % merge
      source = (hc * merge + mh) * w + (wc * merge + mw)
      gather_idx[offset_thw : offset_thw + t * h * w] = offset_hw + source
      offset_hw += h * w
      offset_thw += t * h * w
  else:
    pos_embed_idx = np.zeros((4, 0), dtype=np.int32)
    pos_embed_weights = np.zeros((4, 0), dtype=np.float32)
    gather_idx = np.zeros(total_patches, dtype=np.int32)

  image_token_counts = (
      np.prod(grid, axis=1, dtype=np.int64) // (merge * merge)
  ).astype(np.int32)
  if row_image_counts is None:
    row_token_counts = np.asarray(
        [int(np.sum(image_token_counts))], dtype=np.int32
    )
  else:
    row_image_counts = np.asarray(row_image_counts, dtype=np.int32)
    if row_image_counts.ndim != 1:
      raise ValueError(
          'row_image_counts must be rank 1, got '
          f'shape {row_image_counts.shape}.'
      )
    if int(np.sum(row_image_counts)) != int(grid.shape[0]):
      raise ValueError(
          'row_image_counts must account for every image grid: '
          f'{int(np.sum(row_image_counts))} != {grid.shape[0]}.'
      )
    row_token_counts = np.zeros(row_image_counts.shape, dtype=np.int32)
    image_offset = 0
    for row, image_count in enumerate(row_image_counts.tolist()):
      row_token_counts[row] = int(np.sum(
          image_token_counts[image_offset:image_offset + image_count]
      ))
      image_offset += image_count

  return VisionGridData(
      # Grid construction is explicitly outside JIT. Keep these host-backed
      # until the caller has globally aligned variable image shapes; eager
      # device dispatch here can race a fast host into the next collective.
      cos=cos,
      sin=sin,
      cu_seqlens=cu_seqlens,
      pos_embed_idx=pos_embed_idx,
      pos_embed_weights=pos_embed_weights,
      pos_embed_gather=gather_idx,
      row_token_counts=row_token_counts,
  )


def pad_vision_inputs(
    pixel_values: "np.ndarray | jax.Array",
    data: VisionGridData,
    *,
    target_patches: int,
    target_windows: int,
    target_hw: int,
) -> "tuple[jax.Array, VisionGridData]":
  """Pad pixel_values + VisionGridData to fixed shapes for a multi-host rollout.

  WHY: in an SPMD rollout every host encodes its *own* image shard, whose patch
  count, attention-window count and hw (pos-embed) count all vary with the
  images it happened to receive. Under an FSDP-sharded rollout model the vision
  forward runs eagerly and issues a cross-host collective per primitive, so
  hosts that compile differently-shaped vision graphs desynchronise and
  deadlock (worker 0 stuck mid-``encode_vision`` while the rest have moved on).
  Padding every ragged dimension to a fixed size makes all hosts run the
  identical graph. This is the vision analogue of ``forced_prompt_length``.

  The padded patches are made numerically inert:
    * they occupy their OWN attention window -- an extra ``cu_seqlens`` boundary
      at ``target_patches`` isolates them from every real patch
      (``_create_attention_mask`` would otherwise argmax them into window 0);
    * ``pos_embed_gather`` for the pad region is 0 (its output is discarded);
    * RoPE is identity there (cos=1, sin=0);
    * the text-injection site (``_inject`` in model.py) already drops surplus
      vision embeddings via ``size=num_vis, fill_value=-1``, so padded patches
      never reach the language model.

  Caps must satisfy ``target_windows >= real_windows + 1`` (room for the pad
  window) and be identical across hosts. Derive them from the rollout config
  (max images/prompt * max patches/image at ``QWEN3VL_MAX_IMAGE_SIZE``).

  Returns padded ``(pixel_values, VisionGridData)``.
  """
  n = int(pixel_values.shape[0])
  w = int(data.cu_seqlens.shape[0])          # real windows + 1
  hw = int(data.pos_embed_idx.shape[1])
  if n > target_patches or w > target_windows or hw > target_hw:
    raise ValueError(
        'vision shard exceeds forced caps: '
        f'patches {n}/{target_patches}, cu_seqlens {w}/{target_windows}, '
        f'hw {hw}/{target_hw}. Raise the caps (they must bound the largest '
        'per-host image shard).'
    )
  # This is deliberately host NumPy rather than jnp.pad. Datasets such as
  # Geo3K supply variable-resolution images; compiling seven padding graphs for every raw
  # input width would defeat the bounded output buckets and create thousands
  # of throwaway TPU executables before the actual model calls.
  dp = target_patches - n
  pv = np.pad(np.asarray(pixel_values), [(0, dp), (0, 0)])
  cos = np.pad(
      np.asarray(data.cos), [(0, dp), (0, 0)], constant_values=1.0
  )
  sin = np.pad(
      np.asarray(data.sin), [(0, dp), (0, 0)], constant_values=0.0
  )
  gather = np.pad(np.asarray(data.pos_embed_gather), [(0, dp)])
  idx = np.pad(
      np.asarray(data.pos_embed_idx), [(0, 0), (0, target_hw - hw)]
  )
  wts = np.pad(
      np.asarray(data.pos_embed_weights),
      [(0, 0), (0, target_hw - hw)],
  )
  # Close the pad window at target_patches, then fill to the fixed window count
  # with target_patches (yielding empty [target_patches, target_patches) windows
  # that own no positions). ``data.cu_seqlens`` currently ends at n.
  real_cu = np.asarray(data.cu_seqlens)
  fill = np.full(
      (target_windows + 1 - w,), target_patches, dtype=real_cu.dtype
  )
  cu = np.concatenate([real_cu, fill])
  return pv, VisionGridData(
      cos=cos, sin=sin, cu_seqlens=cu,
      pos_embed_idx=idx, pos_embed_weights=wts, pos_embed_gather=gather,
      row_token_counts=np.asarray(data.row_token_counts),
      structural_padding=True,
  )


def split_vision_rows(
    pixel_values: "np.ndarray | jax.Array",
    data: VisionGridData,
    *,
    spatial_merge_size: int,
) -> "list[tuple[np.ndarray, VisionGridData]]":
  """Split flat multi-row vision inputs into one flat input per text row.

  Each row's result equals ``compute_grid_data`` on that row's own images:
  cos/sin, the bilinear pos-embed indices/weights and the pixels are per-image
  and only sliced; ``cu_seqlens`` and ``pos_embed_gather`` are rebased to the
  row. Requires one temporal frame per image (total_hw == total_patches), as
  the owner packing does.
  """
  pixels = np.asarray(pixel_values)
  counts = np.asarray(data.row_token_counts, dtype=np.int64)
  unit = int(spatial_merge_size) ** 2
  patch_counts = counts * unit
  total = int(pixels.shape[0])
  if counts.ndim != 1 or int(patch_counts.sum()) != total:
    raise ValueError(
        'Row split needs unpadded flat inputs whose patches equal the row '
        f'token counts: patches={total} rows={(counts * unit).tolist()}.'
    )
  idx = np.asarray(data.pos_embed_idx)
  if idx.shape[1] != total:
    raise ValueError(
        'Row split requires one temporal frame per image (total_hw == '
        f'total_patches); got hw={idx.shape[1]} patches={total}.'
    )
  cu = np.asarray(data.cu_seqlens)
  cos, sin = np.asarray(data.cos), np.asarray(data.sin)
  wts = np.asarray(data.pos_embed_weights)
  gather = np.asarray(data.pos_embed_gather)
  rows = []
  start = 0
  for row, width in enumerate(patch_counts.tolist()):
    end = start + int(width)
    if start not in cu or end not in cu:
      raise ValueError(
          f'Row {row} patches [{start}, {end}) do not align with the '
          f'attention windows {cu.tolist()}.'
      )
    row_cu = cu[(cu >= start) & (cu <= end)] - start
    row_gather = gather[start:end] - start
    if row_gather.size and (row_gather.min() < 0 or row_gather.max() >= width):
      raise ValueError(f'Row {row} pos-embed gather leaves its own image.')
    rows.append((
        pixels[start:end],
        VisionGridData(
            cos=cos[start:end],
            sin=sin[start:end],
            cu_seqlens=row_cu.astype(cu.dtype),
            pos_embed_idx=idx[:, start:end],
            pos_embed_weights=wts[:, start:end],
            pos_embed_gather=row_gather.astype(gather.dtype),
            row_token_counts=np.asarray([counts[row]], dtype=np.int32),
        ),
    ))
    start = end
  return rows


def row_vision_shapes(
    pixel_values: "np.ndarray | jax.Array",
    data: VisionGridData,
    *,
    spatial_merge_size: int,
) -> tuple[int, int, int]:
  """Largest per-row (patches, cu_seqlens length, hw) of a multi-row input."""
  rows = split_vision_rows(
      pixel_values, data, spatial_merge_size=spatial_merge_size
  )
  return tuple(
      max(values) for values in zip(*(
          (int(p.shape[0]), int(g.cu_seqlens.shape[0]),
           int(g.pos_embed_idx.shape[1]))
          for p, g in rows
      ))
  )


def pad_vision_rows(
    pixel_values: "np.ndarray | jax.Array",
    data: VisionGridData,
    *,
    target_patches: int,
    target_windows: int,
    target_hw: int,
    spatial_merge_size: int,
) -> "tuple[np.ndarray, VisionGridData]":
  """Pad every text row's vision input to one per-row shape and stack them.

  Returns row-owned host arrays with a leading owner axis (the layout
  ``with_row_owner_axis`` produces): pixels/cos/sin/pos_embed_gather
  [rows, target_patches, ...], cu_seqlens [rows, target_windows + 1],
  pos_embed_idx/weights [rows, 4, target_hw]. Each row is padded exactly like
  ``pad_vision_inputs`` pads a one-row micro-batch, so its pad patches sit in
  their own attention window and its real patches see the same windows as
  with micro-batch 1. The model's per-row feature alignment drops each row's
  pad tail.
  """
  padded = [
      pad_vision_inputs(
          pixels, grid,
          target_patches=target_patches,
          target_windows=target_windows,
          target_hw=target_hw,
      )
      for pixels, grid in split_vision_rows(
          pixel_values, data, spatial_merge_size=spatial_merge_size
      )
  ]
  stack = lambda values: np.stack([np.asarray(v) for v in values])
  grids = [grid for _, grid in padded]
  return stack(p for p, _ in padded), VisionGridData(
      cos=stack(g.cos for g in grids),
      sin=stack(g.sin for g in grids),
      cu_seqlens=stack(g.cu_seqlens for g in grids),
      pos_embed_idx=stack(g.pos_embed_idx for g in grids),
      pos_embed_weights=stack(g.pos_embed_weights for g in grids),
      pos_embed_gather=stack(g.pos_embed_gather for g in grids),
      row_token_counts=np.concatenate(
          [np.asarray(g.row_token_counts, dtype=np.int32) for g in grids]
      ),
      structural_padding=True,
  )


@dataclasses.dataclass
class VisionModelConfig:
  hidden_size: int
  out_hidden_size: int
  depth: int
  num_heads: int
  intermediate_size: int
  patch_size: int
  temporal_patch_size: int
  spatial_merge_size: int
  window_size: int
  in_channels: int
  num_position_embeddings: Optional[int]
  deepstack_visual_indexes: Sequence[int]
  mrope_section: Sequence[int]
  image_pad_id: int


class VisionRotaryEmbedding(nnx.Module):

  def __init__(self, dim: int, theta: float = 10000.0):
    self.dim = dim
    self.theta = theta

  def __call__(self, seq_len: int) -> jax.Array:
    inv_freq = 1.0 / (
        self.theta ** (jnp.arange(0, self.dim, 2, dtype=jnp.float32) / self.dim)
    )
    return jnp.outer(jnp.arange(seq_len, dtype=jnp.float32), inv_freq)


class VisionPatchEmbed(nnx.Module):

  def __init__(
      self,
      embed_dim: int,
      patch_volume: int,
      *,
      dtype: jnp.dtype = jnp.bfloat16,
      param_dtype: jnp.dtype = jnp.bfloat16,
      rngs: nnx.Rngs,
  ):
    self.dtype = dtype
    self.proj = nnx.Linear(
        patch_volume,
        embed_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    return self.proj(x.astype(self.dtype))


class VisionAttention(nnx.Module):

  def __init__(
      self,
      hidden_size: int,
      num_heads: int,
      *,
      dtype: jnp.dtype = jnp.bfloat16,
      param_dtype: jnp.dtype = jnp.bfloat16,
      rngs: nnx.Rngs,
  ):
    self.hidden_size = hidden_size
    self.num_heads = num_heads
    self.dtype = dtype
    self.head_dim = self.hidden_size // self.num_heads
    self.scale = self.head_dim**-0.5
    self.qkv_proj = nnx.Linear(
        hidden_size,
        3 * self.hidden_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.out_proj = nnx.Linear(
        hidden_size,
        self.hidden_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )

  def _create_attention_mask(
      self, cu_seqlens: jax.Array, seq_len: int
  ) -> jax.Array:
    """Create block-diagonal attention mask from cumulative sequence lengths.

    Args:
        cu_seqlens: Cumulative sequence lengths of shape (num_windows + 1,)
        seq_len: Total sequence length

    Returns:
        Attention bias mask of shape (1, 1, seq_len, seq_len)
    """
    positions = jnp.arange(seq_len)
    starts = cu_seqlens[..., :-1]
    ends = cu_seqlens[..., 1:]
    positions = positions.reshape(
        (1,) * (cu_seqlens.ndim - 1) + (seq_len, 1)
    )

    # Determine which window each position belongs to
    in_segment = (positions >= starts[..., None, :]) & (
        positions < ends[..., None, :]
    )
    segment_ids = jnp.argmax(in_segment.astype(jnp.int32), axis=-1)

    # Create block-diagonal mask
    same_segment = (
        segment_ids[..., :, None] == segment_ids[..., None, :]
    )
    attention_mask = jnp.where(
        same_segment, 0.0, jnp.finfo(self.dtype).min
    ).astype(self.dtype)

    return attention_mask[..., None, :, :]

  def __call__(
      self,
      x: jax.Array,
      cos: jax.Array,
      sin: jax.Array,
      cu_seqlens: jax.Array,
      *,
      data_axis: str | None = None,
      skip_padding_window: bool = False,
  ) -> jax.Array:
    qkv = self.qkv_proj(x)
    q, k, v = jnp.split(qkv, 3, axis=-1)

    seq_len = x.shape[-2]
    q = q.reshape(*q.shape[:-1], self.num_heads, self.head_dim)
    k = k.reshape(*k.shape[:-1], self.num_heads, self.head_dim)
    v = v.reshape(*v.shape[:-1], self.num_heads, self.head_dim)

    # Apply RoPE in float32 then cast back, matching PyTorch's
    # apply_rotary_pos_emb_vision: q,k = q.float(), k.float(); ...to(orig_dtype)
    cos_f = cos[..., : self.head_dim][..., None, :]
    sin_f = sin[..., : self.head_dim][..., None, :]
    q_f = q.astype(jnp.float32)
    k_f = k.astype(jnp.float32)
    q = (q_f * cos_f + rotate_half(q_f) * sin_f).astype(self.dtype)
    k = (k_f * cos_f + rotate_half(k_f) * sin_f).astype(self.dtype)

    # Move heads before patches: [..., num_heads, seq_len, head_dim].
    q = jnp.swapaxes(q, -3, -2)
    k = jnp.swapaxes(k, -3, -2)
    v = jnp.swapaxes(v, -3, -2)

    if jax.default_backend() == 'tpu' and VISION_WINDOW_MAX and q.ndim == 3:
      # Local rollout: many images share one sequence; attend per image window.
      out = _windowed_splash_vision_attention(
          q, k, v, cu_seqlens, scale=self.scale, window=VISION_WINDOW_MAX,
          skip_last_window=skip_padding_window and SKIP_PADDING_WINDOW,
          blocks=VISION_SPLASH_BLOCKS,
      )
    elif jax.default_backend() == 'tpu':
      # Qwen's production vision path uses Flash Attention. The previous eager
      # formulation materialized [heads, patches, patches], which exceeds the
      # TPU compiler's int32 allocation bound at the supported 65,536-patch
      # image cap. Splash tiles the identical full bidirectional attention and
      # accepts dynamic segment IDs, so real frames and structural padding
      # remain isolated without an O(patches**2) HBM value.
      out = _splash_vision_attention(
          q,
          k,
          v,
          cu_seqlens,
          scale=self.scale,
          data_axis=data_axis,
          blocks=ACTOR_VISION_SPLASH_BLOCKS if q.ndim == 4 else None,
      )
    else:
      # QK in bfloat16, matching PyTorch eager: torch.matmul(query, key.T) in
      # query dtype. Keep this compact reference path on CPU/GPU for parity
      # diagnostics and small unit tests.
      scores = (
          jnp.einsum("...hqd,...hkd->...hqk", q, k) * self.scale
      )

      # Create and apply attention mask.
      attn_mask = self._create_attention_mask(cu_seqlens, seq_len)
      scores = scores + attn_mask

      # Softmax in float32, cast to bfloat16, then bfloat16 AV.
      weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(
          self.dtype
      )
      out = jnp.einsum("...hqk,...hkd->...hqd", weights, v)

    # Move patches before heads and merge the head dimensions.
    out = jnp.swapaxes(out, -3, -2).reshape(
        *out.shape[:-3], seq_len, self.hidden_size
    )
    return self.out_proj(out)


class VisionMLP(nnx.Module):

  def __init__(
      self,
      hidden_size: int,
      intermediate_size: int,
      *,
      dtype: jnp.dtype = jnp.bfloat16,
      param_dtype: jnp.dtype = jnp.bfloat16,
      rngs: nnx.Rngs,
  ):
    self.linear1 = nnx.Linear(
        hidden_size,
        intermediate_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.linear2 = nnx.Linear(
        intermediate_size,
        hidden_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )

  def block(self, x: jax.Array) -> jax.Array:
    x = self.linear1(x)
    x = jax.nn.gelu(x, approximate=True)
    x = self.linear2(x)
    return x

  def __call__(self, x: jax.Array, *, remat: bool = False) -> jax.Array:
    # A max-area 65,536-patch actor row otherwise retains the 4,304-wide MLP
    # intermediate for every one of the 27 vision blocks. Rematerializing this
    # pure projection sub-block avoids the actor gradient's HBM reservation
    # failure without nesting the vision Splash shard-map inside remat.
    if remat:
      return nnx.remat(self.block.__func__)(self, x)
    return self.block(x)


class VisionBlock(nnx.Module):

  def __init__(
      self,
      spec: VisionModelConfig,
      *,
      dtype: jnp.dtype = jnp.bfloat16,
      param_dtype: jnp.dtype = jnp.bfloat16,
      rngs: nnx.Rngs,
  ):
    self.norm1 = nnx.LayerNorm(
        spec.hidden_size,
        epsilon=1e-6,
        use_fast_variance=False,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.norm2 = nnx.LayerNorm(
        spec.hidden_size,
        epsilon=1e-6,
        use_fast_variance=False,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.attn = VisionAttention(
        spec.hidden_size,
        spec.num_heads,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.mlp = VisionMLP(
        spec.hidden_size,
        spec.intermediate_size,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )

  def norm_mlp_block(self, x: jax.Array) -> jax.Array:
    """Pure post-attention sub-block that is safe to rematerialize."""
    return self.mlp.block(self.norm2(x))

  def __call__(
      self,
      x: jax.Array,
      cos: jax.Array,
      sin: jax.Array,
      cu_seqlens: jax.Array,
      *,
      data_axis: str | None = None,
      skip_padding_window: bool = False,
  ) -> jax.Array:
    x = x + self.attn(
        self.norm1(x),
        cos,
        sin,
        cu_seqlens,
        data_axis=data_axis,
        skip_padding_window=skip_padding_window,
    )
    if data_axis is not None:
      # Keep norm2 inside the checkpoint. With it outside, each of the 27
      # actor vision layers retained another [owner, patches, hidden] BF16
      # tensor even though the MLP projections themselves were recomputed.
      # This sub-block is pure dense math and contains no Splash shard_map.
      mlp_out = nnx.remat(self.norm_mlp_block.__func__)(self, x)
    else:
      mlp_out = self.norm_mlp_block(x)
    x = x + mlp_out
    return x


class VisionPatchMerger(nnx.Module):

  def __init__(
      self,
      context_dim: int,
      out_dim: int,
      spatial_merge_size: int,
      use_postshuffle_norm: bool = False,
      *,
      dtype: jnp.dtype = jnp.bfloat16,
      param_dtype: jnp.dtype = jnp.bfloat16,
      rngs: nnx.Rngs,
  ):
    self.context_dim = context_dim
    self.use_postshuffle_norm = use_postshuffle_norm
    self.unit = spatial_merge_size**2
    self.hidden_size = context_dim * self.unit
    norm_dim = self.hidden_size if use_postshuffle_norm else context_dim
    self.norm = nnx.LayerNorm(
        norm_dim,
        epsilon=1e-6,
        use_fast_variance=False,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.linear_fc1 = nnx.Linear(
        self.hidden_size,
        self.hidden_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.linear_fc2 = nnx.Linear(
        self.hidden_size,
        out_dim,
        use_bias=True,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )

  def block(self, x: jax.Array) -> jax.Array:
    if self.use_postshuffle_norm:
      x = x.reshape(
          *x.shape[:-2], -1, self.unit * self.context_dim
      )
      x = self.norm(x)
    else:
      x = self.norm(x)
      x = x.reshape(
          *x.shape[:-2], -1, self.unit * self.context_dim
      )
    x = jax.nn.gelu(self.linear_fc1(x), approximate=False)
    return self.linear_fc2(x)

  def __call__(self, x: jax.Array, *, remat: bool = False) -> jax.Array:
    # At the maximum image area, each merger's first projection produces a
    # large [owner, merged_patches, unit * context_dim] activation. Actor
    # backward needs only the merger outputs, so recompute this pure
    # projection block instead of retaining its intermediate. This remains
    # outside every vision Splash call and therefore does not introduce the
    # JAX 0.9.2 shard_map/remat composition failure.
    if remat:
      return nnx.remat(self.block.__func__)(self, x)
    return self.block(x)


class VisionModel(nnx.Module):

  def __init__(
      self,
      config: VisionModelConfig,
      *,
      dtype: jnp.dtype = jnp.bfloat16,
      param_dtype: jnp.dtype = jnp.bfloat16,
      rngs: nnx.Rngs,
  ):
    self.spec = config
    self.dtype = dtype
    patch_vol = (
        self.spec.in_channels
        * self.spec.temporal_patch_size
        * self.spec.patch_size**2
    )
    self.patch_embed = VisionPatchEmbed(
        self.spec.hidden_size,
        patch_vol,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.num_grid_per_side = None
    if self.spec.num_position_embeddings:
      self.pos_embed = nnx.Embed(
          self.spec.num_position_embeddings,
          self.spec.hidden_size,
          dtype=dtype,
          param_dtype=param_dtype,
          rngs=rngs,
      )
      self.num_grid_per_side = int(self.spec.num_position_embeddings**0.5)
    else:
      self.pos_embed = None
    rotary_dim = (self.spec.hidden_size // self.spec.num_heads) // 2
    self.rotary = VisionRotaryEmbedding(rotary_dim)
    self.blocks = nnx.List([
        VisionBlock(
            self.spec, dtype=self.dtype, param_dtype=param_dtype, rngs=rngs
        )
        for _ in range(self.spec.depth)
    ])
    self.merger = VisionPatchMerger(
        self.spec.hidden_size,
        self.spec.out_hidden_size,
        self.spec.spatial_merge_size,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.deepstack_visual_indexes = tuple(self.spec.deepstack_visual_indexes)
    self.deepstack_mergers = nnx.List([
        VisionPatchMerger(
            self.spec.hidden_size,
            self.spec.out_hidden_size,
            self.spec.spatial_merge_size,
            use_postshuffle_norm=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        for _ in self.deepstack_visual_indexes
    ])

  def compute_grid_data(self, grid_thw) -> VisionGridData:
    """Compute static positional data from grid_thw outside the JIT boundary.

    Delegates to the module-level :func:`compute_grid_data`. Call before JIT.

    Args:
      grid_thw: image/video grid sizes, array-like of shape [N, 3] with
        columns (temporal, height, width).

    Returns:
      VisionGridData with all static fields as JAX arrays.
    """
    return compute_grid_data(grid_thw, self.spec)

  def __call__(
      self,
      pixel_values: jax.Array,
      precomputed: VisionGridData,
      *,
      data_axis: str | None = None,
  ) -> tuple[jax.Array, tuple]:
    x = self.patch_embed(pixel_values)

    # Apply learned position embeddings using precomputed static indices.
    # Three pure JAX ops — safe inside JIT.
    if self.pos_embed is not None and precomputed.pos_embed_gather.shape[0] > 0:
      raw = self.pos_embed.embedding[
          precomputed.pos_embed_idx
      ]  # [4, total_hw, hidden]
      patch_embeds = (
          raw * precomputed.pos_embed_weights[..., None]
      ).sum(axis=-3)
      pos_embeds = jnp.take_along_axis(
          patch_embeds,
          precomputed.pos_embed_gather[..., None],
          axis=-2,
      )
      x = x + pos_embeds.astype(x.dtype)

    cos, sin, cu_seqlens = (
        precomputed.cos,
        precomputed.sin,
        precomputed.cu_seqlens,
    )

    deepstack_feats = []
    for i, block in enumerate(self.blocks):
      x = block(
          x,
          cos,
          sin,
          cu_seqlens,
          data_axis=data_axis,
          skip_padding_window=precomputed.structural_padding,
      )
      if i in self.deepstack_visual_indexes:
        feat = self.deepstack_mergers[len(deepstack_feats)](
            x, remat=data_axis is not None
        )
        deepstack_feats.append(feat)

    x = self.merger(x, remat=data_axis is not None)
    return x, tuple(deepstack_feats)
