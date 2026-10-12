"""Length-aware decode attention over a paged KV cache.

Enabled with ``QWEN3VL_PAGED_DECODE=1`` (off by default). The dense sampler path
stores ``[batch, slots, kv_heads, head_dim]`` and, on every decode step, attends
over all ``slots`` with a mask, so every step reads the whole cache from HBM.
This module instead:

* stores each layer's cache as ``[kv_heads, batch, slots, head_dim]``; reshaping
  that to ``[kv_heads, batch * slots / page, page, head_dim]`` is free and is
  exactly the page layout of JAX's Pallas ``paged_attention`` kernel;
* writes each row's real prompt tokens to slots ``[0, real_len)`` during prefill
  (left padding is shifted out), so a row's valid keys are always a prefix;
* attends on decode with ``paged_attention(..., lengths=end_index + 1)``, which
  only reads pages that hold valid tokens.

Positions are explicit (M-RoPE), so moving cache slots does not change results.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.paged_attention import paged_attention

ENABLED = os.environ.get('QWEN3VL_PAGED_DECODE', '0') == '1'
PAGE_SIZE = int(os.environ.get('QWEN3VL_PAGED_DECODE_PAGE_SIZE', '128'))
PAGES_PER_COMPUTE_BLOCK = int(
    os.environ.get('QWEN3VL_PAGED_DECODE_PAGES_PER_BLOCK', '8')
)
# 'kernel' (Pallas, TPU or forced TPU-interpret mode) or 'reference' (plain JAX).
IMPL = os.environ.get('QWEN3VL_PAGED_DECODE_IMPL', '')
# Split the kernel over a megacore chip's two TensorCores (v4/v5p): '' (off),
# 'kv_head' or 'batch'. Falls back to off when the local shard cannot split.
MEGACORE = os.environ.get('QWEN3VL_PAGED_DECODE_MEGACORE', '')


def cache_shape(
    batch_size: int, cache_size: int, num_kv_heads: int, head_dim: int
) -> tuple[int, int, int, int]:
  if cache_size % PAGE_SIZE:
    raise ValueError(
        f'Paged decode needs cache_size divisible by page size {PAGE_SIZE}; '
        f'got {cache_size}.'
    )
  return (num_kv_heads, batch_size, cache_size, head_dim)


def prefill_real_lengths(attn_mask: jax.Array, seq_len: int) -> jax.Array:
  """Real prompt tokens per row from the left-padded prefill mask.

  ``attn_mask`` is the boolean causal + padding mask ``[B, T, cache]``. Prompts
  are left padded, so the final query is a real token and attends to exactly
  the row's real keys.
  """
  if attn_mask.ndim != 3:
    raise ValueError(
        f'Paged decode prefill expects a [B, T, keys] mask; got {attn_mask.shape}.'
    )
  return jnp.sum(attn_mask[:, -1, :seq_len].astype(jnp.int32), axis=-1)


def write_prefill(
    cache: jax.Array, new: jax.Array, real_len: jax.Array
) -> jax.Array:
  """Write a left-padded prefill ``new`` [B, T, K, H] so real tokens start at slot 0.

  Assumes an empty cache (one prefill per cache). Slots ``[real_len, T)`` receive
  the rotated padding and are never read (they lie beyond ``lengths``).
  """
  batch, seq_len = new.shape[0], new.shape[1]
  shift = seq_len - real_len  # left padding per row
  index = (jnp.arange(seq_len)[None, :] + shift[:, None]) % seq_len  # [B, T]
  shifted = jnp.take_along_axis(new, index[:, :, None, None], axis=1)
  shifted = jnp.transpose(shifted, (2, 0, 1, 3)).astype(cache.dtype)  # [K,B,T,H]
  return jax.lax.dynamic_update_slice(cache, shifted, (0, 0, 0, 0))


def write_decode(
    cache: jax.Array, new: jax.Array, end_index: jax.Array
) -> jax.Array:
  """Write one decode token ``new`` [B, 1, K, H] at each row's cursor."""
  update = jnp.transpose(new, (0, 2, 1, 3)).astype(cache.dtype)  # [B, K, 1, H]

  def one(row_cache, row_update, row_end):  # [K, S, H], [K, 1, H], []
    return jax.lax.dynamic_update_slice(row_cache, row_update, (0, row_end, 0))

  return jax.vmap(one, in_axes=(1, 0, 0), out_axes=1)(cache, update, end_index)


def _reference_attention(q, k_cache, v_cache, lengths):
  """Plain-JAX oracle: q [B, Nq, H] (already scaled); caches [K, B, S, H]."""
  num_kv_heads, batch, slots, head_dim = k_cache.shape
  group = q.shape[1] // num_kv_heads
  qg = q.reshape(batch, num_kv_heads, group, head_dim).astype(jnp.float32)
  k = jnp.transpose(k_cache, (1, 0, 2, 3)).astype(jnp.float32)  # [B, K, S, H]
  v = jnp.transpose(v_cache, (1, 0, 2, 3)).astype(jnp.float32)
  logits = jnp.einsum('bkgh,bksh->bkgs', qg, k)
  valid = jnp.arange(slots)[None, :] < lengths[:, None]  # [B, S]
  logits = jnp.where(valid[:, None, None, :], logits, -jnp.inf)
  weights = jax.nn.softmax(logits, axis=-1)
  out = jnp.einsum('bkgs,bksh->bkgh', weights, v)
  return out.reshape(batch, num_kv_heads * group, head_dim).astype(q.dtype)


def _kernel_attention(q, k_cache, v_cache, lengths):
  """Per-device Pallas paged attention on a local [K, b, S, H] cache shard."""
  num_kv_heads, batch, slots, head_dim = k_cache.shape
  pages_per_sequence = slots // PAGE_SIZE
  k_pages = k_cache.reshape(num_kv_heads, batch * pages_per_sequence, PAGE_SIZE, head_dim)
  v_pages = v_cache.reshape(num_kv_heads, batch * pages_per_sequence, PAGE_SIZE, head_dim)
  page_indices = (
      jnp.arange(batch, dtype=jnp.int32)[:, None] * pages_per_sequence
      + jnp.arange(pages_per_sequence, dtype=jnp.int32)[None, :]
  )
  block = PAGES_PER_COMPUTE_BLOCK
  while pages_per_sequence % block:
    block //= 2
  megacore = MEGACORE or None
  if megacore == 'kv_head' and num_kv_heads % 2:
    megacore = None
  if megacore == 'batch' and batch % 2:
    megacore = None
  return paged_attention(
      q,
      k_pages,
      v_pages,
      lengths.astype(jnp.int32),
      page_indices,
      pages_per_compute_block=max(block, 1),
      megacore_mode=megacore,
  )


def decode_attention(
    query: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    lengths: jax.Array,
    *,
    scale: float,
    batch_axis: str | None,
    head_axis: str | None = None,
) -> jax.Array:
  """Single-token decode attention: query [B, 1, Nq, H] -> [B, 1, Nq, H].

  Runs per device under ``shard_map``: batch rows over ``batch_axis`` and,
  when both the query and KV head counts divide it, heads over ``head_axis``
  (contiguous head blocks keep each query head with its GQA KV head).
  """
  # Imported lazily: decoder_attention imports model-free helpers only.
  from qwen3vl import decoder_attention

  if query.shape[1] != 1:
    raise ValueError(f'Paged decode attends one query token; got {query.shape}.')
  q = (query[:, 0] * jnp.asarray(scale, dtype=query.dtype)).astype(query.dtype)
  impl = IMPL or ('kernel' if jax.default_backend() == 'tpu' else 'reference')
  local = _kernel_attention if impl == 'kernel' else _reference_attention
  mesh = decoder_attention._execution_mesh(q)  # pylint: disable=protected-access
  axis = decoder_attention._axis_if_divisible(  # pylint: disable=protected-access
      mesh, batch_axis, int(q.shape[0])
  )
  heads = decoder_attention._axis_if_divisible(  # pylint: disable=protected-access
      mesh, head_axis, int(q.shape[1]), int(k_cache.shape[0])
  )
  if heads is not None and heads == axis:
    heads = None
  P = jax.sharding.PartitionSpec
  out = jax.shard_map(
      local,
      mesh=mesh,
      in_specs=(P(axis, heads, None), P(heads, axis, None, None),
                P(heads, axis, None, None), P(axis)),
      out_specs=P(axis, heads, None),
      check_vma=False,
  )(q, k_cache, v_cache, lengths)
  return out[:, None]
