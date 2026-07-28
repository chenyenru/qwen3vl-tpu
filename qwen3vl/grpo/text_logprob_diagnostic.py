"""Deep one-example decomposition of actor/sampler log-probability parity."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils
from jax import sharding as shd
import numpy as np
from tunix.rl import utils as tunix_utils
from tunix.rl.rollout import base_rollout

from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl import vision as vision_lib
from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib
from qwen3vl.grpo import runtime as runtime_lib


logger = logging.getLogger(__name__)


def _flat_params(model: Any) -> dict[tuple[Any, ...], jax.Array]:
  flat, _ = tunix_utils.to_flat_dict(nnx.state(model, nnx.Param))
  return flat


def _path_text(path: tuple[Any, ...]) -> str:
  return '/'.join(map(str, path))


def _full_array(value: jax.Array) -> np.ndarray:
  """Materialize one global array identically on every process."""
  if value.is_fully_addressable:
    return np.asarray(value)
  return np.asarray(multihost_utils.process_allgather(value, tiled=True))


def _full_parameter_verification(
    actor: Any, sampler: Any
) -> dict[str, Any]:
  """Compare every parameter value after canonical global materialization."""
  actor_flat = _flat_params(actor)
  sampler_flat = _flat_params(sampler)
  actor_paths = set(actor_flat)
  sampler_paths = set(sampler_flat)
  if actor_paths != sampler_paths:
    return {
        'exact': False,
        'actor_only_paths': sorted(_path_text(path) for path in actor_paths - sampler_paths),
        'sampler_only_paths': sorted(_path_text(path) for path in sampler_paths - actor_paths),
    }

  actor_digest = hashlib.sha256()
  sampler_digest = hashlib.sha256()
  details: list[dict[str, Any]] = []
  total_values = 0
  total_mismatches = 0
  for leaf_index, path in enumerate(sorted(actor_paths, key=_path_text)):
    actor_value = _full_array(actor_flat[path])
    sampler_value = _full_array(sampler_flat[path])
    if actor_value.shape != sampler_value.shape:
      details.append({
          'path': _path_text(path),
          'actor_shape': list(actor_value.shape),
          'sampler_shape': list(sampler_value.shape),
          'exact': False,
      })
      continue
    header = json.dumps({
        'path': _path_text(path),
        'shape': list(actor_value.shape),
        'dtype': str(actor_value.dtype),
    }, sort_keys=True, separators=(',', ':')).encode()
    actor_digest.update(header)
    sampler_digest.update(header)
    actor_digest.update(actor_value.tobytes(order='C'))
    sampler_digest.update(sampler_value.tobytes(order='C'))
    mismatch_count = int(np.count_nonzero(actor_value != sampler_value))
    total_values += int(actor_value.size)
    total_mismatches += mismatch_count
    detail = {
        'path': _path_text(path),
        'shape': list(actor_value.shape),
        'dtype': str(actor_value.dtype),
        'values': int(actor_value.size),
        'mismatches': mismatch_count,
        'exact': mismatch_count == 0,
    }
    if mismatch_count:
      difference = np.abs(
          actor_value.astype(np.float32) - sampler_value.astype(np.float32)
      )
      detail['max_abs_difference'] = float(np.max(difference))
      detail['first_mismatch_flat_index'] = int(
          np.flatnonzero(actor_value.reshape(-1) != sampler_value.reshape(-1))[0]
      )
    details.append(detail)
    logger.info(
        '[text-parity] parameter leaf %d/%d path=%s values=%d mismatches=%d',
        leaf_index + 1, len(actor_paths), _path_text(path), actor_value.size,
        mismatch_count,
    )

  actor_hash = actor_digest.hexdigest()
  sampler_hash = sampler_digest.hexdigest()
  return {
      'exact': total_mismatches == 0 and all(
          detail.get('exact', False) for detail in details
      ),
      'actor_sha256': actor_hash,
      'sampler_sha256': sampler_hash,
      'hashes_equal': actor_hash == sampler_hash,
      'leaf_count': len(details),
      'total_values': total_values,
      'total_mismatches': total_mismatches,
      'leaves': details,
  }


def _selected_logits_impl(
    model: Any,
    input_tokens: jax.Array,
    positions: jax.Array,
    pixel_values: jax.Array | None,
    vision_grid: Any,
    padding_mask: jax.Array,
    prediction_indices: jax.Array,
) -> jax.Array:
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  return logits[0, prediction_indices, :].astype(jnp.float32)


_selected_logits_step = nnx.jit(_selected_logits_impl)


def _selected_logits_all_impl(
    model: Any,
    input_tokens: jax.Array,
    positions: jax.Array,
    pixel_values: jax.Array | None,
    vision_grid: Any,
    padding_mask: jax.Array,
    prediction_indices: jax.Array,
) -> jax.Array:
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  return logits[:, prediction_indices, :].astype(jnp.float32)


_selected_logits_all_step = nnx.jit(_selected_logits_all_impl)


def _selected_token_metrics_impl(
    model: Any,
    input_tokens: jax.Array,
    positions: jax.Array,
    pixel_values: jax.Array | None,
    vision_grid: Any,
    padding_mask: jax.Array,
    prediction_indices: jax.Array,
    target_token_ids: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Return sampled-token logprobs and top-1 IDs without gathering vocab."""
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  selected = logits[:, prediction_indices, :].astype(jnp.float32)
  targets = jnp.broadcast_to(
      target_token_ids[None, :, None],
      (selected.shape[0], target_token_ids.shape[0], 1),
  )
  target_logits = jnp.take_along_axis(selected, targets, axis=-1)[..., 0]
  target_logprobs = target_logits - jax.nn.logsumexp(selected, axis=-1)
  return target_logprobs, target_logits, jnp.argmax(selected, axis=-1)


_selected_token_metrics_step = nnx.jit(_selected_token_metrics_impl)


def _vision_trace_impl(
    model: Any,
    input_tokens: jax.Array,
    pixel_values: jax.Array,
    vision_grid: Any,
) -> tuple[jax.Array, ...]:
  """Expose the vision tensors used by the production model injection path."""
  hidden = model.embedder.encode(input_tokens)
  raw = model.encode_vision(pixel_values, vision_grid)
  packed = raw.cast(model.config.param_dtype).with_batch_dim(
      input_tokens.shape[0],
      row_token_counts=vision_grid.row_token_counts,
  )
  image_pad_id = jnp.int32(model.config.vision_config.image_pad_id)
  visual_mask = input_tokens == image_pad_id
  feature_indices = jnp.maximum(
      jnp.cumsum(visual_mask, axis=1, dtype=jnp.int32) - 1,
      jnp.int32(0),
  )
  batch_indices = jnp.arange(input_tokens.shape[0], dtype=jnp.int32)[:, None]
  owned_tokens = packed.tokens[batch_indices, feature_indices]
  injected = jnp.where(
      visual_mask[..., None],
      owned_tokens.astype(hidden.dtype),
      hidden,
  )
  return (
      raw.tokens,
      *raw.deepstack,
      packed.tokens,
      *packed.deepstack,
      injected,
  )


_vision_trace_step = nnx.jit(_vision_trace_impl)


def _vision_layer_trace_impl(
    model: Any,
    pixel_values: jax.Array,
    vision_grid: Any,
) -> tuple[jax.Array, ...]:
  """Expose the vision tower stages that feed text-token injection."""
  visual = model.visual
  x = visual.patch_embed(pixel_values)
  taps = [x]

  if (
      visual.pos_embed is not None
      and vision_grid.pos_embed_gather.shape[0] > 0
  ):
    raw = visual.pos_embed.embedding[vision_grid.pos_embed_idx]
    patch_embeds = (
        raw * vision_grid.pos_embed_weights[..., None]
    ).sum(0)
    pos_embeds = patch_embeds[vision_grid.pos_embed_gather]
    x = x + pos_embeds.astype(x.dtype)
  taps.append(x)

  checkpoints = {
      0,
      1,
      2,
      *visual.deepstack_visual_indexes,
      len(visual.blocks) - 1,
  }
  deepstack_features = []
  for index, block in enumerate(visual.blocks):
    x = block(
        x,
        vision_grid.cos,
        vision_grid.sin,
        vision_grid.cu_seqlens,
    )
    if index in checkpoints:
      taps.append(x)
    if index in visual.deepstack_visual_indexes:
      feature = visual.deepstack_mergers[len(deepstack_features)](x)
      deepstack_features.append(feature)

  taps.extend(deepstack_features)
  taps.append(visual.merger(x))
  return tuple(taps)


_vision_layer_trace_step = nnx.jit(_vision_layer_trace_impl)


def _materialize_process_local_array(value: jax.Array) -> np.ndarray:
  """Reassemble a process-local tensor replicated over actor FSDP."""
  if value.is_fully_addressable:
    return np.asarray(value)
  shards = sorted(
      value.addressable_shards,
      key=lambda item: _index_text(item.index),
  )
  arrays = [np.asarray(item.data) for item in shards]
  if not arrays:
    raise RuntimeError('No addressable shards for process-local vision tap.')
  if arrays[0].shape == value.shape:
    return arrays[0]

  # Vision activations are replicated over FSDP and split only over their
  # trailing hidden dimension by TP. Each process therefore owns a complete
  # set of contiguous trailing-axis shards.
  prefixes = [item.index[:-1] for item in shards]
  trailing = [item.index[-1] for item in shards]
  if not all(
      all(
          isinstance(index, slice)
          and index.start is None
          and index.stop is None
          for index in prefix
      )
      for prefix in prefixes
  ):
    raise RuntimeError(
        f'Unexpected process-local vision sharding: {value.sharding}.'
    )
  starts = [
      0 if index.start is None else int(index.start)
      for index in trailing
  ]
  order = np.argsort(starts)
  materialized = np.concatenate(
      [arrays[int(index)] for index in order], axis=-1
  )
  if materialized.shape != value.shape:
    raise RuntimeError(
        'Process-local vision shards did not reconstruct the global tensor: '
        f'{materialized.shape} != {value.shape}.'
    )
  return materialized


def _decoder_layer_only_impl(
    layer: Any,
    hidden: jax.Array,
    positions: jax.Array,
    causal_mask: jax.Array,
) -> jax.Array:
  """Run one decoder layer without cache."""
  _, hidden = layer(hidden, positions, None, causal_mask)
  return hidden


_decoder_layer_only_step = nnx.jit(_decoder_layer_only_impl)


def _attention_only_impl(
    attention: Any,
    hidden: jax.Array,
    positions: jax.Array,
    causal_mask: jax.Array,
) -> jax.Array:
  """Run attention without the decoder-layer residual path."""
  _, output = attention(hidden, positions, None, causal_mask)
  return output


_attention_only_step = nnx.jit(_attention_only_impl)


def _attention_component_trace_impl(
    attention: Any,
    hidden: jax.Array,
    positions: jax.Array,
    causal_mask: jax.Array,
) -> tuple[jax.Array, ...]:
  """Expose the canonical attention stages used by production."""
  batch_axis = attention.shd_config.act_btd[0]
  hidden_replicated_d = model_lib.shard(
      hidden, (batch_axis, None, None)
  )
  q_weight = model_lib.shard(
      attention.q_proj.w,
      (None, attention.shd_config.q_weight_dnh[1], None),
  )
  k_weight = model_lib.shard(
      attention.k_proj.w,
      (None, attention.shd_config.kv_weight_dnh[1], None),
  )
  v_weight = model_lib.shard(
      attention.v_proj.w,
      (None, attention.shd_config.kv_weight_dnh[1], None),
  )
  query_proj = jnp.einsum(
      'BTD,DNH->BTNH', hidden_replicated_d, q_weight
  )
  key_proj = jnp.einsum(
      'BSD,DKH->BSKH', hidden_replicated_d, k_weight
  )
  value_proj = jnp.einsum(
      'BSD,DKH->BSKH', hidden_replicated_d, v_weight
  )

  def _head_norm(
      inputs: jax.Array, norm: Any
  ) -> jax.Array:
    dtype = inputs.dtype
    inputs_f32 = inputs.astype(jnp.float32)
    rms_inv = jax.lax.rsqrt(
        jnp.mean(inputs_f32**2, axis=-1, keepdims=True)
        + norm.norm_eps
    )
    weight = model_lib.shard(norm.w, (None,))
    return weight * (inputs_f32 * rms_inv).astype(dtype)

  query_norm = _head_norm(query_proj, attention.q_norm)
  key_norm = _head_norm(key_proj, attention.k_norm)
  query_sharded = model_lib.shard(
      query_norm, attention.shd_config.act_btnh
  )
  key_sharded = model_lib.shard(
      key_norm, attention.shd_config.act_btnh
  )
  value_sharded = model_lib.shard(
      value_proj, attention.shd_config.act_btnh
  )
  mrope_section = None
  if attention.config.vision_config is not None:
    mrope_section = attention.config.vision_config.mrope_section
  query_rope = model_lib.apply_rope(
      query_sharded,
      positions,
      head_dim=attention.head_dim,
      rope_theta=attention.config.rope_theta,
      mrope_section=mrope_section,
  )
  key_rope = model_lib.apply_rope(
      key_sharded,
      positions,
      head_dim=attention.head_dim,
      rope_theta=attention.config.rope_theta,
      mrope_section=mrope_section,
  )
  mask = jnp.expand_dims(causal_mask, -3)
  qkv = jax.nn.dot_product_attention(
      query_rope,
      key_rope,
      value_sharded,
      mask=mask,
      scale=attention.scale,
  )
  qkv_f32 = jax.nn.dot_product_attention(
      query_rope.astype(jnp.float32),
      key_rope.astype(jnp.float32),
      value_sharded.astype(jnp.float32),
      mask=mask,
      scale=attention.scale,
  )
  qkv_f32_to_bf16 = qkv_f32.astype(qkv.dtype)
  qkv_row_map = jax.lax.map(
      lambda row: jax.nn.dot_product_attention(
          row[0],
          row[1],
          row[2],
          mask=row[3],
          scale=attention.scale,
      ),
      (query_rope, key_rope, value_sharded, mask),
  )

  # A fused-attention result can depend on the global mesh even when q/k/v
  # are bit-identical.  Evaluate the same operation as fixed-shape per-row
  # float32 contractions so the actor and local reference use the same
  # reduction shape and precision.  This is diagnostic-only until it proves
  # that the fused TPU attention kernel is the remaining parity boundary.
  def _manual_attention_row(
      row: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
  ) -> jax.Array:
    query_row, key_row, value_row, mask_row = row
    key_row = jnp.repeat(key_row, attention.n_rep, axis=1)
    value_row = jnp.repeat(value_row, attention.n_rep, axis=1)
    scores = jnp.einsum(
        'TNH,SNH->NTS',
        query_row.astype(jnp.float32),
        key_row.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    scores = scores * jnp.asarray(attention.scale, dtype=jnp.float32)
    scores = jnp.where(
        mask_row,
        scores,
        jnp.asarray(jnp.finfo(jnp.float32).min, dtype=jnp.float32),
    )
    probabilities = jax.nn.softmax(scores, axis=-1)
    output = jnp.einsum(
        'NTS,SNH->TNH',
        probabilities,
        value_row.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    return output.astype(query_row.dtype)

  qkv_manual_row_f32 = jax.lax.map(
      _manual_attention_row,
      (query_rope, key_rope, value_sharded, mask),
  )
  o_weight = model_lib.shard(
      attention.o_proj.w,
      (attention.shd_config.o_weight_nhd[0], None, None),
  )
  output_replicated_d = jnp.einsum(
      'BTNH,NHD->BTD', qkv, o_weight
  )
  output_replicated_d = model_lib.shard(
      output_replicated_d, (batch_axis, None, None)
  )
  output_act_btd = model_lib.shard(
      output_replicated_d, attention.shd_config.act_btd
  )
  f32_attention_output_replicated_d = jnp.einsum(
      'BTNH,NHD->BTD', qkv_f32_to_bf16, o_weight
  )
  f32_attention_output_replicated_d = model_lib.shard(
      f32_attention_output_replicated_d, (batch_axis, None, None)
  )
  f32_attention_output_act_btd = model_lib.shard(
      f32_attention_output_replicated_d,
      attention.shd_config.act_btd,
  )
  row_map_output_replicated_d = jnp.einsum(
      'BTNH,NHD->BTD', qkv_row_map, o_weight
  )
  row_map_output_replicated_d = model_lib.shard(
      row_map_output_replicated_d, (batch_axis, None, None)
  )
  row_map_output_act_btd = model_lib.shard(
      row_map_output_replicated_d, attention.shd_config.act_btd
  )
  manual_row_f32_output_replicated_d = jnp.einsum(
      'BTNH,NHD->BTD', qkv_manual_row_f32, o_weight
  )
  manual_row_f32_output_replicated_d = model_lib.shard(
      manual_row_f32_output_replicated_d, (batch_axis, None, None)
  )
  manual_row_f32_output_act_btd = model_lib.shard(
      manual_row_f32_output_replicated_d,
      attention.shd_config.act_btd,
  )
  return (
      query_proj,
      key_proj,
      value_proj,
      query_norm,
      key_norm,
      query_rope,
      key_rope,
      qkv,
      qkv_f32,
      qkv_f32_to_bf16,
      qkv_row_map,
      qkv_manual_row_f32,
      output_replicated_d,
      output_act_btd,
      f32_attention_output_replicated_d,
      f32_attention_output_act_btd,
      row_map_output_replicated_d,
      row_map_output_act_btd,
      manual_row_f32_output_replicated_d,
      manual_row_f32_output_act_btd,
  )


_attention_component_trace_step = nnx.jit(
    _attention_component_trace_impl
)


def _mlp_only_impl(mlp: Any, hidden: jax.Array) -> jax.Array:
  return mlp(hidden)


_mlp_only_step = nnx.jit(_mlp_only_impl)


def _mlp_component_trace_impl(
    mlp: Any,
    hidden: jax.Array,
) -> tuple[jax.Array, ...]:
  """Expose MLP projections and test the missing output constraint."""
  gate = mlp.gate_proj(hidden)
  up = mlp.up_proj(hidden)
  activated_gate = nnx.silu(gate)
  product_before_constraint = activated_gate * up
  product_after_constraint = model_lib.shard(
      product_before_constraint, mlp.shd_config.act_btf
  )
  down_before_constraint = mlp.down_proj(product_after_constraint)
  down_after_constraint = model_lib.shard(
      down_before_constraint, mlp.shd_config.act_btd
  )
  return (
      gate,
      up,
      activated_gate,
      product_before_constraint,
      product_after_constraint,
      down_before_constraint,
      down_after_constraint,
  )


_mlp_component_trace_step = nnx.jit(_mlp_component_trace_impl)


def _mlp_canonical_tp_trace_impl(
    mlp: Any,
    hidden: jax.Array,
) -> tuple[jax.Array, ...]:
  """Run one MLP with conventional column/row tensor parallelism.

  The production layout shards the input ``D`` activation over ``tp`` while
  gate/up weights shard ``D`` over ``fsdp`` and ``F`` over ``tp``. That forces
  a two-axis reshard inside each projection. This A/B instead replicates the
  contracted ``D`` axis across TP for the column-parallel projections, keeps
  ``F`` sharded over TP, and performs the down projection row-parallel.
  """
  hidden_replicated_d = model_lib.shard(
      hidden, ('fsdp', None, None)
  )
  gate_weight = model_lib.shard(
      mlp.gate_proj.kernel, (None, 'tp')
  )
  up_weight = model_lib.shard(
      mlp.up_proj.kernel, (None, 'tp')
  )
  gate = jnp.einsum('BTD,DF->BTF', hidden_replicated_d, gate_weight)
  up = jnp.einsum('BTD,DF->BTF', hidden_replicated_d, up_weight)
  product = nnx.silu(gate) * up
  product = model_lib.shard(product, ('fsdp', None, 'tp'))

  down_weight = model_lib.shard(
      mlp.down_proj.kernel, ('tp', None)
  )
  down_replicated_d = jnp.einsum(
      'BTF,FD->BTD', product, down_weight
  )
  down_replicated_d = model_lib.shard(
      down_replicated_d, ('fsdp', None, None)
  )
  down_act_btd = model_lib.shard(
      down_replicated_d, mlp.shd_config.act_btd
  )
  return gate, up, product, down_replicated_d, down_act_btd


_mlp_canonical_tp_trace_step = nnx.jit(_mlp_canonical_tp_trace_impl)


def _final_norm_only_impl(norm: Any, hidden: jax.Array) -> jax.Array:
  return norm(hidden)


_final_norm_only_step = nnx.jit(_final_norm_only_impl)


def _embedder_decode_only_impl(
    embedder: Any, hidden: jax.Array
) -> jax.Array:
  return embedder.decode(hidden)


_embedder_decode_only_step = nnx.jit(_embedder_decode_only_impl)


def _lm_head_only_impl(lm_head: Any, hidden: jax.Array) -> jax.Array:
  return lm_head(hidden)


_lm_head_only_step = nnx.jit(_lm_head_only_impl)


def _decode_logits_only_impl(
    model: Any, hidden: jax.Array
) -> jax.Array:
  return model.decode_logits(hidden)


_decode_logits_only_step = nnx.jit(_decode_logits_only_impl)


def _add_owned_deepstack(
    hidden: jax.Array,
    visual_mask: jax.Array,
    features: jax.Array,
) -> jax.Array:
  """Add row-owned vision features without a scatter custom fusion."""
  feature_indices = jnp.maximum(
      jnp.cumsum(visual_mask, axis=1, dtype=jnp.int32) - 1,
      jnp.int32(0),
  )
  batch_indices = jnp.arange(hidden.shape[0], dtype=jnp.int32)[:, None]
  aligned = features[batch_indices, feature_indices]
  return hidden + jnp.where(
      visual_mask[..., None],
      aligned.astype(hidden.dtype),
      jnp.zeros_like(hidden),
  )


_add_owned_deepstack_step = jax.jit(_add_owned_deepstack)


def _sequential_decoder_trace(
    model: Any,
    inputs: dict[str, Any],
) -> tuple[jax.Array, jax.Array]:
  """Trace decoder layers through small compilation boundaries.

  The monolithic trace caused a TPU ``scatter_custom_fusion`` core halt even
  though the production forward is healthy. Reusing the proven vision trace
  and compiling one decoder layer at a time avoids that diagnostic-only
  fusion.
  """
  vision_trace = _vision_trace_step(
      model,
      inputs['input_tokens'],
      inputs['pixel_values'],
      inputs['vision_grid'],
  )
  num_deepstack = len(model.config.vision_config.deepstack_visual_indexes)
  packed_deepstack = vision_trace[
      num_deepstack + 2:2 * num_deepstack + 2
  ]
  hidden = vision_trace[-1]
  prediction_indices = inputs['prediction_indices']
  taps = [hidden[:, prediction_indices, :].astype(jnp.float32)]
  causal_mask = model_lib.make_causal_mask_from_positions(
      inputs['positions'][0], inputs['padding_mask']
  )
  visual_mask = (
      inputs['input_tokens']
      == jnp.int32(model.config.vision_config.image_pad_id)
  )

  for layer_index, layer in enumerate(model.layers):
    hidden = _decoder_layer_only_step(
        layer, hidden, inputs['positions'], causal_mask
    )
    if layer_index < num_deepstack:
      hidden = _add_owned_deepstack_step(
          hidden, visual_mask, packed_deepstack[layer_index]
      )
    taps.append(hidden[:, prediction_indices, :].astype(jnp.float32))

  hidden = _final_norm_only_step(model.final_norm, hidden)
  taps.append(hidden[:, prediction_indices, :].astype(jnp.float32))
  logits = _decode_logits_only_step(model, hidden)
  return (
      jnp.stack(taps, axis=1),
      logits[:, prediction_indices, :].astype(jnp.float32),
  )


def _decoder_layer0_subtrace(
    model: Any,
    inputs: dict[str, Any],
) -> tuple[jax.Array, ...]:
  """Trace the coarse internal stages of decoder layer 0.

  Each parameterized stage has its own compilation boundary. This avoids the
  production vision scatter fusion while distinguishing normalization,
  attention, MLP, residual, and deepstack ownership effects.
  """
  vision_trace = _vision_trace_step(
      model,
      inputs['input_tokens'],
      inputs['pixel_values'],
      inputs['vision_grid'],
  )
  num_deepstack = len(model.config.vision_config.deepstack_visual_indexes)
  packed_deepstack = vision_trace[
      num_deepstack + 2:2 * num_deepstack + 2
  ]
  hidden = vision_trace[-1]
  prediction_indices = inputs['prediction_indices']
  causal_mask = model_lib.make_causal_mask_from_positions(
      inputs['positions'][0], inputs['padding_mask']
  )
  visual_mask = (
      inputs['input_tokens']
      == jnp.int32(model.config.vision_config.image_pad_id)
  )
  layer = model.layers[0]

  taps = [hidden[:, prediction_indices, :].astype(jnp.float32)]
  normalized = _final_norm_only_step(layer.input_layernorm, hidden)
  taps.append(normalized[:, prediction_indices, :].astype(jnp.float32))
  attention_components = _attention_component_trace_step(
      layer.attn, normalized, inputs['positions'], causal_mask
  )
  taps.extend(
      (
          component[:, prediction_indices, :, :].astype(jnp.float32)
          if component.ndim == 4
          else component[:, prediction_indices, :].astype(jnp.float32)
      )
      for component in attention_components
  )
  attention_output = _attention_only_step(
      layer.attn, normalized, inputs['positions'], causal_mask
  )
  taps.append(attention_output[:, prediction_indices, :].astype(jnp.float32))
  attention_residual = attention_output + hidden
  taps.append(
      attention_residual[:, prediction_indices, :].astype(jnp.float32)
  )
  post_attention_norm = _final_norm_only_step(
      layer.post_attention_layernorm, attention_residual
  )
  taps.append(
      post_attention_norm[:, prediction_indices, :].astype(jnp.float32)
  )
  mlp_output = _mlp_only_step(layer.mlp, post_attention_norm)
  taps.append(mlp_output[:, prediction_indices, :].astype(jnp.float32))
  mlp_components = _mlp_component_trace_step(
      layer.mlp, post_attention_norm
  )
  taps.extend(
      component[:, prediction_indices, :].astype(jnp.float32)
      for component in mlp_components
  )
  canonical_components = _mlp_canonical_tp_trace_step(
      layer.mlp, post_attention_norm
  )
  taps.extend(
      component[:, prediction_indices, :].astype(jnp.float32)
      for component in canonical_components
  )
  layer_output = attention_residual + mlp_output
  taps.append(layer_output[:, prediction_indices, :].astype(jnp.float32))
  if packed_deepstack:
      layer_output = _add_owned_deepstack_step(
        layer_output, visual_mask, packed_deepstack[0]
    )
  taps.append(layer_output[:, prediction_indices, :].astype(jnp.float32))
  return tuple(taps)


def _index_text(index: Any) -> str:
  if isinstance(index, tuple):
    return ','.join(_index_text(value) for value in index)
  if isinstance(index, slice):
    return f'{index.start}:{index.stop}:{index.step}'
  return str(index)


def _array_metadata(value: Any) -> dict[str, Any]:
  """Return local hashes and sharding without gathering a large global array."""
  if not isinstance(value, jax.Array):
    array = np.asarray(value)
    return {
        'shape': list(array.shape),
        'dtype': str(array.dtype),
        'sharding': 'numpy',
        'sha256': hashlib.sha256(array.tobytes(order='C')).hexdigest(),
    }

  sharding = value.sharding
  spec = getattr(sharding, 'spec', None)
  shards = []
  digest = hashlib.sha256()
  for shard in sorted(
      value.addressable_shards,
      key=lambda item: (
          int(item.device.process_index),
          int(item.device.id),
          _index_text(item.index),
      ),
  ):
    data = np.asarray(shard.data)
    shard_hash = hashlib.sha256(data.tobytes(order='C')).hexdigest()
    item = {
        'process_index': int(shard.device.process_index),
        'device_id': int(shard.device.id),
        'index': _index_text(shard.index),
        'shape': list(data.shape),
        'sha256': shard_hash,
    }
    shards.append(item)
    digest.update(json.dumps(item, sort_keys=True).encode())
  return {
      'shape': list(value.shape),
      'dtype': str(value.dtype),
      'is_fully_addressable': bool(value.is_fully_addressable),
      'sharding_type': type(sharding).__name__,
      'partition_spec': None if spec is None else str(spec),
      'local_shard_digest': digest.hexdigest(),
      'addressable_shards': shards,
  }


def _vision_grid_metadata(grid: Any) -> dict[str, Any] | None:
  if grid is None:
    return None
  return {
      name: _array_metadata(getattr(grid, name))
      for name in (
          'cos',
          'sin',
          'cu_seqlens',
          'pos_embed_idx',
          'pos_embed_weights',
          'pos_embed_gather',
          'row_token_counts',
      )
      if getattr(grid, name) is not None
  }


def _make_process_global_array(
    actor_mesh: Any,
    local_value: Any,
    partition_spec: tuple[Any, ...],
    *,
    dtype: Any,
) -> jax.Array:
  """Construct one global array from process-major local rows."""
  batch_axes = [
      index for index, axis_name in enumerate(partition_spec)
      if axis_name == 'fsdp'
  ]
  if len(batch_axes) != 1:
    raise ValueError(
        'Ownership diagnostic arrays must have exactly one fsdp batch axis; '
        f'got {partition_spec}.'
    )
  return runtime_lib.make_process_global_array(
      actor_mesh,
      local_value,
      batch_axis=batch_axes[0],
      dtype=dtype,
  )


def _build_teacher_inputs(
    case: dict[str, Any],
    *,
    actor_mesh: Any | None = None,
    globalize_batch_major: bool = False,
) -> tuple[dict[str, Any], jax.Array]:
  """Build direct-local or explicit process-major model inputs.

  The direct control retains the original flattened local vision tensors.
  The explicit path adds their row-owner axis and globalizes it with the same
  FSDP process ordering as text.
  """
  local_rows = int(np.asarray(case['tokens']).shape[0])
  local_row_ids = (
      jax.process_index() * local_rows
      + np.arange(local_rows, dtype=np.int32)
  )
  if not globalize_batch_major:
    return ({
        'input_tokens': jnp.asarray(case['tokens'], dtype=jnp.int32),
        'positions': jnp.asarray(case['positions'], dtype=jnp.int32),
        'pixel_values': jnp.asarray(
            case['pixel_values'], dtype=jnp.bfloat16
        ),
        'vision_grid': case['vision_grid'],
        'padding_mask': jnp.asarray(case['mask'], dtype=jnp.bool_),
        'prediction_indices': jnp.asarray(
            case['prediction_indices'], dtype=jnp.int32
        ),
    }, jnp.asarray(local_row_ids))

  if actor_mesh is None:
    raise ValueError('actor_mesh is required for explicit global inputs.')
  pixel_values, vision_grid = runtime_lib.make_process_global_vision_inputs(
      actor_mesh,
      case['pixel_values'],
      case['vision_grid'],
      spatial_merge_size=2,
      dtype=jnp.bfloat16,
  )
  return ({
      'input_tokens': _make_process_global_array(
          actor_mesh, case['tokens'], ('fsdp', None), dtype=np.int32
      ),
      'positions': _make_process_global_array(
          actor_mesh,
          case['positions'],
          (None, 'fsdp', None),
          dtype=np.int32,
      ),
      'pixel_values': pixel_values,
      'vision_grid': vision_grid,
      'padding_mask': _make_process_global_array(
          actor_mesh, case['mask'], ('fsdp', None), dtype=np.bool_
      ),
      'prediction_indices': jnp.asarray(
          case['prediction_indices'], dtype=jnp.int32
      ),
  }, _make_process_global_array(
      actor_mesh, local_row_ids, ('fsdp',), dtype=np.int32
  ))


def _repeat_local_text_batch(
    inputs: dict[str, Any], batch_size: int
) -> dict[str, Any]:
  """Repeat batch-major text inputs while retaining one local vision owner.

  This gives the fully addressable rollout mesh the same global text batch
  extent as the distributed actor.  The flat pixel/grid inputs intentionally
  stay unchanged; ``VisionEmbeddings.with_batch_dim`` repeats that one owner
  into each identical text row, exactly as it does for the H0 actor control.
  """
  if inputs['input_tokens'].shape[0] != 1:
    raise ValueError(
        'Local batch-shape control expects one source row, got '
        f'{inputs["input_tokens"].shape[0]}.'
    )
  repeated = dict(inputs)
  repeated['input_tokens'] = jnp.repeat(
      inputs['input_tokens'], batch_size, axis=0
  )
  repeated['positions'] = jnp.repeat(
      inputs['positions'], batch_size, axis=1
  )
  repeated['padding_mask'] = jnp.repeat(
      inputs['padding_mask'], batch_size, axis=0
  )
  return repeated


def _trace_metadata(
    trace: tuple[jax.Array, ...], deepstack_count: int
) -> dict[str, Any]:
  raw_count = 1 + deepstack_count
  packed_start = raw_count
  packed_end = packed_start + raw_count
  raw_names = ['tokens'] + [
      f'deepstack_{index}' for index in range(deepstack_count)
  ]
  return {
      'raw_vision_features': {
          name: _array_metadata(trace[index])
          for index, name in enumerate(raw_names)
      },
      'packed_vision_features': {
          name: _array_metadata(trace[packed_start + index])
          for index, name in enumerate(raw_names)
      },
      'injected_embeddings': _array_metadata(trace[packed_end]),
  }


def _execute_teacher_path(
    model: Any,
    case: dict[str, Any],
    *,
    mesh: Any,
    actor_mesh: Any | None = None,
    globalize_batch_major: bool = False,
    local_phase_barrier: tuple[config_lib.TrainerConfig, str] | None = None,
) -> tuple[jax.Array, np.ndarray, dict[str, Any]]:
  """Run selected teacher-forced logits and capture the production inputs."""
  with mesh:
    inputs, row_ids = _build_teacher_inputs(
        case,
        actor_mesh=actor_mesh,
        globalize_batch_major=globalize_batch_major,
    )
    logits = _selected_logits_all_step(model, **inputs)
  runtime_lib.block_until_ready(logits)
  if local_phase_barrier is not None:
    barrier_config, barrier_prefix = local_phase_barrier
    logger.info(
        '[input-ownership] proc=%d local phase selected_logits ready %s',
        jax.process_index(),
        barrier_prefix,
    )
    runtime_lib.host_barrier(
        barrier_config,
        f'{barrier_prefix}_selected_logits',
        timeout_ms=int(os.environ.get(
            'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
        )),
    )

  with mesh:
    trace = _vision_trace_step(
        model,
        input_tokens=inputs['input_tokens'],
        pixel_values=inputs['pixel_values'],
        vision_grid=inputs['vision_grid'],
    )
  runtime_lib.block_until_ready(trace)
  if local_phase_barrier is not None:
    barrier_config, barrier_prefix = local_phase_barrier
    logger.info(
        '[input-ownership] proc=%d local phase vision_trace ready %s',
        jax.process_index(),
        barrier_prefix,
    )
    runtime_lib.host_barrier(
        barrier_config,
        f'{barrier_prefix}_vision_trace',
        timeout_ms=int(os.environ.get(
            'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
        )),
    )

  materialized = _full_array(logits).astype(np.float32)
  metadata = {
      'batch_major_globalized': globalize_batch_major,
      'vision_ownership': (
          'explicit FSDP row owner before vision encoding'
          if globalize_batch_major
          else 'direct process-local flattened vision control'
      ),
      'inputs': {
          'tokens': _array_metadata(inputs['input_tokens']),
          'positions': _array_metadata(inputs['positions']),
          'padding_mask': _array_metadata(inputs['padding_mask']),
          'pixel_values': _array_metadata(inputs['pixel_values']),
          'vision_grid': _vision_grid_metadata(inputs['vision_grid']),
          'prediction_indices': _array_metadata(
              inputs['prediction_indices']
          ),
          'row_ids': _array_metadata(row_ids),
      },
      'outputs': {
          'logits': _array_metadata(logits),
          **_trace_metadata(
              trace, len(model.config.vision_config.deepstack_visual_indexes)
          ),
      },
  }
  return logits, materialized, metadata


def _repeat_teacher_logits(
    model: Any,
    case: dict[str, Any],
    *,
    mesh: Any,
    actor_mesh: Any | None = None,
    globalize_batch_major: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Repeat only the logits path using newly constructed equivalent inputs."""
  with mesh:
    inputs, row_ids = _build_teacher_inputs(
        case,
        actor_mesh=actor_mesh,
        globalize_batch_major=globalize_batch_major,
    )
    logits = _selected_logits_all_step(model, **inputs)
  runtime_lib.block_until_ready(logits)
  return _full_array(logits).astype(np.float32), {
      'logits': _array_metadata(logits),
      'row_ids': _array_metadata(row_ids),
  }


def _teacher_logits(model: Any, case: dict[str, Any]) -> np.ndarray:
  logits = _selected_logits_step(
      model,
      input_tokens=jnp.asarray(case['tokens'], dtype=jnp.int32),
      positions=jnp.asarray(case['positions'], dtype=jnp.int32),
      pixel_values=(
          None if case['pixel_values'] is None
          else jnp.asarray(case['pixel_values'], dtype=jnp.bfloat16)
      ),
      vision_grid=case['vision_grid'],
      padding_mask=jnp.asarray(case['mask'], dtype=jnp.bool_),
      prediction_indices=jnp.asarray(case['prediction_indices'], dtype=jnp.int32),
  )
  runtime_lib.block_until_ready(logits)
  return _full_array(logits).astype(np.float32)


def _teacher_logits_all(model: Any, case: dict[str, Any]) -> np.ndarray:
  """Return selected full-vocabulary logits for every batch row."""
  logits = _selected_logits_all_step(
      model,
      input_tokens=jnp.asarray(case['tokens'], dtype=jnp.int32),
      positions=jnp.asarray(case['positions'], dtype=jnp.int32),
      pixel_values=jnp.asarray(case['pixel_values'], dtype=jnp.bfloat16),
      vision_grid=case['vision_grid'],
      padding_mask=jnp.asarray(case['mask'], dtype=jnp.bool_),
      prediction_indices=jnp.asarray(case['prediction_indices'], dtype=jnp.int32),
  )
  runtime_lib.block_until_ready(logits)
  return _full_array(logits).astype(np.float32)


def _cached_batch_logits(
    sampler: Any,
    case: dict[str, Any],
    completion_ids: np.ndarray | None,
    *,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Run cached prefill/decode and retain logits for every batch row."""
  model = sampler._model  # pylint: disable=protected-access
  dtype = sampler._dtype  # pylint: disable=protected-access
  cache_size = sampler._cache_size  # pylint: disable=protected-access
  tokenizer = sampler._tokenizer  # pylint: disable=protected-access
  pad_id = (
      tokenizer.pad_token_id
      if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
  )
  prompt_tokens = np.asarray(case['prompt_tokens'], dtype=np.int32)
  prompt_positions = np.asarray(case['prompt_positions'], dtype=np.int32)
  prompt_mask = np.asarray(case['prompt_mask'], dtype=bool)
  batch_size, prompt_len = prompt_tokens.shape
  cache = model.init_cache(batch_size, cache_size, dtype)
  logits, cache = model(
      jnp.asarray(prompt_tokens),
      jnp.asarray(prompt_positions),
      jnp.asarray(case['prompt_pixel_values'], dtype=dtype),
      case['prompt_vision_grid'],
      cache,
      jnp.asarray(prompt_mask, dtype=jnp.bool_),
  )
  runtime_lib.block_until_ready((logits, cache))

  token_buffer = np.full(
      (batch_size, cache_size), int(pad_id), dtype=np.int32
  )
  token_buffer[:, :prompt_len] = prompt_tokens
  token_valid_mask = np.zeros((batch_size, cache_size), dtype=bool)
  token_valid_mask[:, :prompt_len] = prompt_mask
  masked_positions = np.where(prompt_mask, prompt_positions[0], -1)
  next_positions = np.max(masked_positions, axis=-1).astype(np.int32) + 1
  selected_ids: list[int] = []
  selected_logits: list[np.ndarray] = []
  for index in range(count):
    current_logits = np.asarray(logits[:, -1, :], dtype=np.float32)
    target = (
        int(np.argmax(current_logits[0]))
        if completion_ids is None else int(completion_ids[index])
    )
    selected_ids.append(target)
    selected_logits.append(current_logits)
    token_buffer[:, prompt_len + index] = target
    token_valid_mask[:, prompt_len + index] = True
    if index + 1 == count:
      break
    position = next_positions + index
    logits, cache = model(
        jnp.full((batch_size, 1), target, dtype=jnp.int32),
        jnp.broadcast_to(
            jnp.asarray(position)[None, :, None], (3, batch_size, 1)
        ),
        None,
        None,
        cache,
        jnp.asarray(token_valid_mask, dtype=jnp.bool_),
    )
    runtime_lib.block_until_ready((logits, cache))
  return (
      np.asarray(selected_ids, dtype=np.int32),
      np.stack(selected_logits, axis=1).astype(np.float32),
  )


def _cached_sequence_logits(
    sampler: Any,
    *,
    prompt_tokens: np.ndarray,
    prompt_positions: np.ndarray,
    prompt_mask: np.ndarray,
    pixel_values: Any,
    vision_grid: Any,
    completion_ids: np.ndarray | None,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Run the production sampler model through prefill and forced decode."""
  model = sampler._model  # pylint: disable=protected-access
  dtype = sampler._dtype  # pylint: disable=protected-access
  cache_size = sampler._cache_size  # pylint: disable=protected-access
  tokenizer = sampler._tokenizer  # pylint: disable=protected-access
  pad_id = (
      tokenizer.pad_token_id
      if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
  )
  prompt_tokens = np.asarray(prompt_tokens, dtype=np.int32)
  prompt_positions = np.asarray(prompt_positions, dtype=np.int32)
  prompt_mask = np.asarray(prompt_mask, dtype=bool)
  prompt_len = int(prompt_tokens.shape[1])
  cache = model.init_cache(1, cache_size, dtype)
  logits, cache = model(
      jnp.asarray(prompt_tokens),
      jnp.asarray(prompt_positions),
      None if pixel_values is None else jnp.asarray(pixel_values, dtype=dtype),
      vision_grid,
      cache,
      jnp.asarray(prompt_mask, dtype=jnp.bool_),
  )
  runtime_lib.block_until_ready((logits, cache))

  token_buffer = np.full((1, cache_size), int(pad_id), dtype=np.int32)
  token_buffer[:, :prompt_len] = prompt_tokens
  token_valid_mask = np.zeros((1, cache_size), dtype=bool)
  token_valid_mask[:, :prompt_len] = prompt_mask
  next_position = int(np.max(prompt_positions[0, 0, prompt_mask[0]])) + 1
  selected_ids: list[int] = []
  selected_logits: list[np.ndarray] = []
  for index in range(count):
    current_logits = np.asarray(logits[:, -1, :], dtype=np.float32)[0]
    target = (
        int(np.argmax(current_logits))
        if completion_ids is None else int(completion_ids[index])
    )
    selected_ids.append(target)
    selected_logits.append(current_logits)
    token_buffer[0, prompt_len + index] = target
    token_valid_mask[0, prompt_len + index] = True
    if index + 1 == count:
      break
    position = next_position + index
    logits, cache = model(
        jnp.asarray([[target]], dtype=jnp.int32),
        jnp.full((3, 1, 1), position, dtype=jnp.int32),
        None,
        None,
        cache,
        jnp.asarray(token_valid_mask, dtype=jnp.bool_),
    )
    runtime_lib.block_until_ready((logits, cache))
  return (
      np.asarray(selected_ids, dtype=np.int32),
      np.stack(selected_logits).astype(np.float32),
  )


def _log_softmax_rows(logits: np.ndarray) -> np.ndarray:
  maximum = np.max(logits, axis=-1, keepdims=True)
  shifted = logits - maximum
  return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _comparison_rows(
    case_name: str,
    test_name: str,
    targets: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    *,
    first_label: str,
    second_label: str,
) -> list[dict[str, Any]]:
  first_logps = _log_softmax_rows(first)
  second_logps = _log_softmax_rows(second)
  rows: list[dict[str, Any]] = []
  for position, target in enumerate(targets.tolist()):
    difference = first[position] - second[position]
    max_index = int(np.argmax(np.abs(difference)))
    first_lse = float(first[position, target] - first_logps[position, target])
    second_lse = float(second[position, target] - second_logps[position, target])
    rows.append({
        'case': case_name,
        'test': test_name,
        'position': position,
        'target_token_id_from_rollout': target,
        'target_token_id_from_trainer': target,
        f'{first_label}_target_logit': float(first[position, target]),
        f'{second_label}_target_logit': float(second[position, target]),
        f'{first_label}_logsumexp': first_lse,
        f'{second_label}_logsumexp': second_lse,
        f'{first_label}_raw_logprob': float(first_logps[position, target]),
        f'{second_label}_raw_logprob': float(second_logps[position, target]),
        'logprob_difference': float(
            first_logps[position, target] - second_logps[position, target]
        ),
        f'{first_label}_top1_token_id': int(np.argmax(first[position])),
        f'{second_label}_top1_token_id': int(np.argmax(second[position])),
        f'{first_label}_top1_logit': float(np.max(first[position])),
        f'{second_label}_top1_logit': float(np.max(second[position])),
        'max_abs_full_vocab_logit_difference': float(
            np.max(np.abs(difference))
        ),
        'max_difference_token_id': max_index,
        'signed_logit_difference_at_max_token': float(difference[max_index]),
    })
  return rows


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
  return {
      'exact_logits': all(
          row['max_abs_full_vocab_logit_difference'] == 0.0 for row in rows
      ),
      'max_abs_logit_difference': max(
          row['max_abs_full_vocab_logit_difference'] for row in rows
      ),
      'max_abs_logprob_difference': max(
          abs(row['logprob_difference']) for row in rows
      ),
      'rows': rows,
  }


def _text_case(
    tokenizer: Any,
    prompt: str,
    completion_ids: np.ndarray,
    *,
    name: str,
) -> dict[str, Any]:
  prompt_ids = np.asarray(
      tokenizer.encode(prompt, add_special_tokens=False), dtype=np.int32
  )
  sequence = np.concatenate([prompt_ids, completion_ids])[None, :]
  seq_len = sequence.shape[1]
  return {
      'name': name,
      'prompt': prompt,
      'prompt_tokens': prompt_ids[None, :],
      'prompt_positions': np.broadcast_to(
          np.arange(prompt_ids.size, dtype=np.int32)[None, None, :],
          (3, 1, prompt_ids.size),
      ).copy(),
      'prompt_mask': np.ones((1, prompt_ids.size), dtype=bool),
      'tokens': sequence,
      'positions': np.broadcast_to(
          np.arange(seq_len, dtype=np.int32)[None, None, :], (3, 1, seq_len)
      ).copy(),
      'mask': np.ones(sequence.shape, dtype=bool),
      'pixel_values': None,
      'vision_grid': None,
      'prompt_pixel_values': None,
      'prompt_vision_grid': None,
      'completion_ids': completion_ids,
      'prediction_indices': np.arange(
          prompt_ids.size - 1, seq_len - 1, dtype=np.int32
      ),
  }


def _vision_case(
    config: config_lib.TrainerConfig,
    processor: Any,
    rollout: Any,
    model_config: Any,
) -> tuple[dict[str, Any], list[float]]:
  dataset = data_lib._load_hf_dataset(  # pylint: disable=protected-access
      config.dataset_id, config.dataset_split
  )
  sample = data_lib.PrepareChartQA(config.max_image_size).map(dataset[0])
  prompt = data_lib.apply_chat_template(
      processor, sample['question'], config.system_prompt
  )
  generation_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=2,
      max_prompt_length=config.rollout_prompt_len,
      temperature=0.0,
      top_p=None,
      top_k=None,
      seed=0,
      return_logprobs=True,
  )
  rollout_output = rollout.generate(
      [prompt], generation_config, images=[sample['image']]
  )
  completion_ids = np.asarray(rollout_output.tokens[0], dtype=np.int32)
  if completion_ids.size == 0:
    raise RuntimeError('Vision diagnostic greedy rollout returned no tokens.')
  encoded = data_lib.build_exact_trajectory(
      processor,
      [prompt],
      [sample['image']],
      np.asarray(rollout_output.left_padded_prompt_tokens, dtype=np.int32),
      [completion_ids],
      vcfg=model_config.vision_config,
      max_seq_len=config.max_seq_len,
  )
  prompt_length = int(rollout_output.prompt_seq_len)
  prompt_pixels = encoded.pixel_values
  prompt_grid = encoded.vision_grid
  if config.forced_vision_length is not None:
    prompt_pixels, prompt_grid = vision_lib.pad_vision_inputs(
        prompt_pixels,
        prompt_grid,
        target_patches=config.forced_vision_length,
        target_windows=config.forced_vision_windows,
        target_hw=config.forced_vision_hw,
    )
  prediction_indices = np.flatnonzero(encoded.completion_mask[0, 1:])
  case = {
      'name': 'vision_greedy_production',
      'prompt': prompt,
      'question': sample['question'],
      'label': sample['label'],
      'prompt_tokens': encoded.input_tokens[:, :prompt_length],
      'prompt_positions': encoded.positions[:, :, :prompt_length],
      'prompt_mask': encoded.input_mask[:, :prompt_length],
      'tokens': encoded.input_tokens,
      'positions': encoded.positions,
      'mask': encoded.input_mask,
      'pixel_values': prompt_pixels,
      'vision_grid': prompt_grid,
      'prompt_pixel_values': prompt_pixels,
      'prompt_vision_grid': prompt_grid,
      'completion_ids': completion_ids,
      'prediction_indices': prediction_indices.astype(np.int32),
  }
  return case, [float(value) for value in rollout_output.logprobs[0]]


def _prepare_vision_batch_case(
    config: config_lib.TrainerConfig,
    processor: Any,
    model_config: Any,
    samples: list[dict[str, Any]],
    completion_ids: np.ndarray,
    *,
    name: str,
) -> dict[str, Any]:
  """Build fixed-shape sampler/trainer inputs for a controlled image batch."""
  prompts = [
      data_lib.apply_chat_template(
          processor, sample['question'], config.system_prompt
      )
      for sample in samples
  ]
  images = [sample['image'] for sample in samples]
  prompt_batch = data_lib.encode_batch(
      processor,
      prompts,
      [[image] for image in images],
      vcfg=model_config.vision_config,
      max_length=config.rollout_prompt_len,
      padding='max_length',
      truncation=False,
      pad_to_multiple_of=128,
      padding_side='left',
  )
  prompt_pixels = prompt_batch.pixel_values
  prompt_grid = prompt_batch.vision_grid
  if config.forced_vision_length is not None:
    prompt_pixels, prompt_grid = vision_lib.pad_vision_inputs(
        prompt_pixels,
        prompt_grid,
        target_patches=config.forced_vision_length,
        target_windows=config.forced_vision_windows,
        target_hw=config.forced_vision_hw,
    )

  batch_size, prompt_len = prompt_batch.input_tokens.shape
  completion_ids = np.asarray(completion_ids, dtype=np.int32)
  tokens = np.full(
      (batch_size, config.max_seq_len),
      int(processor.tokenizer.pad_token_id),
      dtype=np.int32,
  )
  mask = np.zeros(tokens.shape, dtype=bool)
  positions = np.zeros((3, batch_size, config.max_seq_len), dtype=np.int32)
  tokens[:, :prompt_len] = prompt_batch.input_tokens
  mask[:, :prompt_len] = prompt_batch.input_mask.astype(bool)
  positions[:, :, :prompt_len] = prompt_batch.positions
  for row in range(batch_size):
    end = prompt_len + completion_ids.size
    tokens[row, prompt_len:end] = completion_ids
    mask[row, prompt_len:end] = True
    next_position = int(
        np.max(prompt_batch.positions[0, row, prompt_batch.input_mask[row].astype(bool)])
    ) + 1
    positions[:, row, prompt_len:end] = np.arange(
        next_position, next_position + completion_ids.size, dtype=np.int32
    )[None, :]

  image_pad_id = int(model_config.vision_config.image_pad_id)
  valid_vision_tokens = np.sum(
      prompt_batch.input_tokens == image_pad_id, axis=1
  ).astype(np.int32)
  return {
      'name': name,
      'prompts': prompts,
      'images': images,
      'questions': [sample['question'] for sample in samples],
      'prompt_tokens': np.asarray(prompt_batch.input_tokens, dtype=np.int32),
      'prompt_positions': np.asarray(prompt_batch.positions, dtype=np.int32),
      'prompt_mask': np.asarray(prompt_batch.input_mask, dtype=bool),
      'prompt_pixel_values': prompt_pixels,
      'prompt_vision_grid': prompt_grid,
      'tokens': tokens,
      'positions': positions,
      'mask': mask,
      'pixel_values': prompt_pixels,
      'vision_grid': prompt_grid,
      'completion_ids': completion_ids,
      'prediction_indices': np.arange(
          prompt_len - 1, prompt_len + completion_ids.size - 1,
          dtype=np.int32,
      ),
      'valid_vision_tokens': valid_vision_tokens,
  }


def _array_difference(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
  first = np.asarray(first, dtype=np.float32)
  second = np.asarray(second, dtype=np.float32)
  if first.shape != second.shape:
    return {
        'exact': False,
        'first_shape': list(first.shape),
        'second_shape': list(second.shape),
    }
  difference = np.abs(first - second)
  return {
      'exact': bool(np.array_equal(first, second)),
      'shape': list(first.shape),
      'max_abs_difference': float(np.max(difference)) if difference.size else 0.0,
      'mean_abs_difference': float(np.mean(difference)) if difference.size else 0.0,
      'first_sha256': hashlib.sha256(first.tobytes(order='C')).hexdigest(),
      'second_sha256': hashlib.sha256(second.tobytes(order='C')).hexdigest(),
  }


def _vision_features(
    sampler: Any, case: dict[str, Any]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
  """Return raw concatenated and post-with_batch_dim vision features."""
  model = sampler._model  # pylint: disable=protected-access
  dtype = sampler._dtype  # pylint: disable=protected-access
  embeddings = model.encode_vision(
      jnp.asarray(case['prompt_pixel_values'], dtype=dtype),
      case['prompt_vision_grid'],
  )
  packed = embeddings.cast(dtype).with_batch_dim(
      case['prompt_tokens'].shape[0],
      row_token_counts=case['prompt_vision_grid'].row_token_counts,
  )
  runtime_lib.block_until_ready((embeddings, packed))
  raw = [np.asarray(embeddings.tokens, dtype=np.float32)] + [
      np.asarray(value, dtype=np.float32) for value in embeddings.deepstack
  ]
  batched = [np.asarray(packed.tokens, dtype=np.float32)] + [
      np.asarray(value, dtype=np.float32) for value in packed.deepstack
  ]
  return raw, batched


def _vision_feature_report(
    singles: list[tuple[list[np.ndarray], list[np.ndarray]]],
    batch_features: tuple[list[np.ndarray], list[np.ndarray]],
    counts: np.ndarray,
    reference_indices: list[int],
) -> dict[str, Any]:
  """Compare raw image segments and injected per-row features to B=1."""
  raw_batch, packed_batch = batch_features
  offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
  feature_names = ['tokens'] + [
      f'deepstack_{index}' for index in range(len(raw_batch) - 1)
  ]
  report: dict[str, Any] = {}
  for feature_index, feature_name in enumerate(feature_names):
    rows = []
    for row, reference_index in enumerate(reference_indices):
      count = int(counts[row])
      reference_raw, reference_packed = singles[reference_index]
      rows.append({
          'row': row,
          'reference_single_index': reference_index,
          'valid_vision_tokens': count,
          'raw_segment_vs_single': _array_difference(
              raw_batch[feature_index][offsets[row]:offsets[row + 1]],
              reference_raw[feature_index][:count],
          ),
          'packed_row_vs_single': _array_difference(
              packed_batch[feature_index][row, :count],
              reference_packed[feature_index][0, :count],
          ),
      })
    report[feature_name] = rows
  return report


def _logit_batch_report(
    batch_logits: np.ndarray,
    single_logits: list[np.ndarray],
    reference_indices: list[int],
    completion_ids: np.ndarray,
    *,
    name: str,
) -> dict[str, Any]:
  rows: dict[str, Any] = {}
  for row, reference_index in enumerate(reference_indices):
    comparison = _comparison_rows(
        name,
        f'row_{row}_vs_single_{reference_index}',
        completion_ids,
        batch_logits[row],
        single_logits[reference_index][0],
        first_label='batch',
        second_label='single',
    )
    rows[str(row)] = _summarize_rows(comparison)
  return rows


def _production_output_report(output: Any) -> dict[str, Any]:
  return {
      'tokens': [np.asarray(row, dtype=np.int32).tolist() for row in output.tokens],
      'logprobs': (
          None if output.logprobs is None else
          [np.asarray(row, dtype=np.float32).tolist() for row in output.logprobs]
      ),
      'prompt_seq_len': int(output.prompt_seq_len),
  }


def _run_vision_batch_diagnostic(
    config: config_lib.TrainerConfig,
    *,
    processor: Any,
    rollout: Any,
    rollout_model: Any,
    model_config: Any,
) -> None:
  """Isolate B=1, repeated-image B=4, and distinct-image B=4 behavior."""
  output_dir = Path(config.logprob_parity_dir)
  dataset = data_lib._load_hf_dataset(  # pylint: disable=protected-access
      config.dataset_id, config.dataset_split
  )
  prepare = data_lib.PrepareChartQA(config.max_image_size)
  samples = [prepare.map(dataset[index]) for index in range(4)]
  categories = {
      'single_0': [samples[0]],
      'repeated_4': [samples[0]] * 4,
      'distinct_4': samples,
  }
  generation_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=2,
      max_prompt_length=config.rollout_prompt_len,
      temperature=0.0,
      top_p=None,
      top_k=None,
      seed=0,
      return_logprobs=True,
  )
  production_outputs: dict[str, Any] = {}
  raw_outputs: dict[str, Any] = {}
  for name, category_samples in categories.items():
    prompts = [
        data_lib.apply_chat_template(
            processor, sample['question'], config.system_prompt
        )
        for sample in category_samples
    ]
    logger.info(
        '[vision-batch] production rollout name=%s batch=%d',
        name, len(category_samples),
    )
    output = rollout.generate(
        prompts,
        generation_config,
        images=[sample['image'] for sample in category_samples],
    )
    raw_outputs[name] = output
    production_outputs[name] = _production_output_report(output)

  completion_ids = np.asarray(raw_outputs['single_0'].tokens[0], dtype=np.int32)
  if completion_ids.size != 2:
    raise RuntimeError(
        'Vision batch diagnostic expected two greedy tokens from B=1; got '
        f'{completion_ids.tolist()}.'
    )

  single_cases = [
      _prepare_vision_batch_case(
          config, processor, model_config, [sample], completion_ids,
          name=f'single_{index}',
      )
      for index, sample in enumerate(samples)
  ]
  repeated_case = _prepare_vision_batch_case(
      config, processor, model_config, categories['repeated_4'], completion_ids,
      name='repeated_4',
  )
  distinct_case = _prepare_vision_batch_case(
      config, processor, model_config, categories['distinct_4'], completion_ids,
      name='distinct_4',
  )

  logger.info('[vision-batch] computing B=1 reference features and logits')
  single_features = [
      _vision_features(rollout._sampler, case)  # pylint: disable=protected-access
      for case in single_cases
  ]
  single_teacher = [
      _teacher_logits_all(rollout_model, case) for case in single_cases
  ]
  single_cached = [
      _cached_batch_logits(
          rollout._sampler, case, completion_ids, count=completion_ids.size
      )[1]  # pylint: disable=protected-access
      for case in single_cases
  ]

  batch_reports: dict[str, Any] = {}
  for case, references in (
      (repeated_case, [0, 0, 0, 0]),
      (distinct_case, [0, 1, 2, 3]),
  ):
    logger.info('[vision-batch] computing comparisons name=%s', case['name'])
    features = _vision_features(
        rollout._sampler, case  # pylint: disable=protected-access
    )
    teacher = _teacher_logits_all(rollout_model, case)
    _, cached = _cached_batch_logits(
        rollout._sampler, case, completion_ids, count=completion_ids.size
    )  # pylint: disable=protected-access
    batch_reports[case['name']] = {
        'questions': case['questions'],
        'valid_vision_tokens': case['valid_vision_tokens'].tolist(),
        'features': _vision_feature_report(
            single_features,
            features,
            case['valid_vision_tokens'],
            references,
        ),
        'teacher_logits': _logit_batch_report(
            teacher, single_teacher, references, completion_ids,
            name=f'{case["name"]}_teacher',
        ),
        'cached_logits': _logit_batch_report(
            cached, single_cached, references, completion_ids,
            name=f'{case["name"]}_cached',
        ),
    }

  runtime_lib.host_barrier(config, 'vision_batch_diagnostic_complete')
  if jax.process_index() != 0:
    logger.info('[vision-batch] process %d complete', jax.process_index())
    return

  report = {
      'status': 'complete',
      'parameters_updated': False,
      'completion_token_ids': completion_ids.tolist(),
      'single_questions': [case['questions'][0] for case in single_cases],
      'production': production_outputs,
      'batches': batch_reports,
  }
  output_dir.mkdir(parents=True, exist_ok=True)
  report_path = output_dir / 'vision_batch_diagnostic_report.json'
  report_path.write_text(
      json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8'
  )
  logger.info(
      '[vision-batch] diagnostic complete report=%s; no parameters updated',
      report_path,
  )


def _numpy_token_metrics(
    logits: np.ndarray, target_token_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Compute compact sampled-token metrics from selected full-vocab logits."""
  logits = np.asarray(logits, dtype=np.float32)
  target_token_ids = np.asarray(target_token_ids, dtype=np.int32)
  target_logits = np.take_along_axis(
      logits,
      np.broadcast_to(
          target_token_ids[None, :, None],
          (logits.shape[0], target_token_ids.size, 1),
      ),
      axis=-1,
  )[..., 0]
  logsumexp = np.logaddexp.reduce(logits, axis=-1)
  return target_logits - logsumexp, target_logits, np.argmax(logits, axis=-1)


def _metric_comparison(
    first: tuple[np.ndarray, np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
  """Summarize two [global-row, token] metric tuples."""
  first_logprob, first_logit, first_top1 = first
  second_logprob, second_logit, second_top1 = second
  logprob_difference = np.asarray(first_logprob) - np.asarray(second_logprob)
  logit_difference = np.asarray(first_logit) - np.asarray(second_logit)
  return {
      'exact_logprobs': bool(np.array_equal(first_logprob, second_logprob)),
      'max_abs_logprob_difference': float(np.max(np.abs(logprob_difference))),
      'mean_abs_logprob_difference': float(np.mean(np.abs(logprob_difference))),
      'max_abs_target_logit_difference': float(
          np.max(np.abs(logit_difference))
      ),
      'top1_mismatch_count': int(np.count_nonzero(first_top1 != second_top1)),
      'per_row_max_abs_logprob_difference': np.max(
          np.abs(logprob_difference), axis=1
      ).tolist(),
      'per_token_max_abs_logprob_difference': np.max(
          np.abs(logprob_difference), axis=0
      ).tolist(),
      'first_difference': (
          None
          if not np.any(logprob_difference)
          else np.argwhere(logprob_difference != 0)[0].tolist()
      ),
  }


def _allgather_local_rows(value: np.ndarray) -> np.ndarray:
  """Gather one or more fully-addressable local rows in process order."""
  gathered = multihost_utils.process_allgather(
      jnp.asarray(value), tiled=True
  )
  return np.asarray(gathered)


def _run_long_decode_diagnostic(
    config: config_lib.TrainerConfig,
    *,
    model: Any,
    processor: Any,
    rollout: Any,
    rollout_model: Any,
    model_config: Any,
    actor_mesh: Any,
) -> None:
  """Compare cached and teacher-forced logprobs for 128 forced tokens."""
  output_dir = Path(config.logprob_parity_dir)
  token_count = int(os.environ.get(
      'QWEN3VL_LONG_DECODE_TOKENS', '128'
  ))
  if token_count < 1:
    raise ValueError('QWEN3VL_LONG_DECODE_TOKENS must be positive.')
  dataset = data_lib._load_hf_dataset(  # pylint: disable=protected-access
      config.dataset_id, config.dataset_split
  )
  sample = data_lib.PrepareChartQA(config.max_image_size).map(dataset[0])
  empty_case = _prepare_vision_batch_case(
      config,
      processor,
      model_config,
      [sample],
      np.empty((0,), dtype=np.int32),
      name='vision_long_decode_seed',
  )
  logger.info(
      '[long-decode] proc=%d generating %d forced greedy tokens with cache',
      jax.process_index(),
      token_count,
  )
  completion_ids, cached_logits = _cached_batch_logits(
      rollout._sampler,  # pylint: disable=protected-access
      empty_case,
      completion_ids=None,
      count=token_count,
  )
  case = _prepare_vision_batch_case(
      config,
      processor,
      model_config,
      [sample],
      completion_ids,
      name='vision_long_decode_128',
  )

  logger.info('[long-decode] proc=%d sampler teacher forcing', jax.process_index())
  sampler_teacher_logits = _teacher_logits_all(rollout_model, case)
  sampler_teacher_local = _numpy_token_metrics(
      sampler_teacher_logits, completion_ids
  )
  sampler_cached_local = _numpy_token_metrics(cached_logits, completion_ids)
  cached_full_vocab_max_local = np.max(
      np.abs(cached_logits - sampler_teacher_logits), axis=-1
  )

  logger.info('[long-decode] proc=%d global actor teacher forcing', jax.process_index())
  with actor_mesh:
    actor_inputs, actor_row_ids = _build_teacher_inputs(
        case, actor_mesh=actor_mesh, globalize_batch_major=True
    )
    actor_first = _selected_token_metrics_step(
        model,
        **actor_inputs,
        target_token_ids=jnp.asarray(completion_ids, dtype=jnp.int32),
    )
    actor_second = _selected_token_metrics_step(
        model,
        **actor_inputs,
        target_token_ids=jnp.asarray(completion_ids, dtype=jnp.int32),
    )
  runtime_lib.block_until_ready((actor_first, actor_second))

  actor_first_np = tuple(_full_array(value) for value in actor_first)
  actor_second_np = tuple(_full_array(value) for value in actor_second)
  sampler_teacher_np = tuple(
      _allgather_local_rows(value) for value in sampler_teacher_local
  )
  sampler_cached_np = tuple(
      _allgather_local_rows(value) for value in sampler_cached_local
  )
  cached_full_vocab_max = _allgather_local_rows(
      cached_full_vocab_max_local
  )
  row_ids = _full_array(actor_row_ids).astype(np.int32)

  runtime_lib.host_barrier(config, 'long_decode_diagnostic_complete')
  if jax.process_index() != 0:
    logger.info('[long-decode] process %d complete', jax.process_index())
    return

  report = {
      'status': 'complete',
      'parameters_updated': False,
      'diagnostic': 'vision_128_token_cached_teacher_actor',
      'token_count': token_count,
      'completion_token_ids': completion_ids.tolist(),
      'actor_row_ids': row_ids.tolist(),
      'tests': {
          'A_actor_teacher_self': _metric_comparison(
              actor_first_np, actor_second_np
          ),
          'B_sampler_teacher_vs_actor_teacher': _metric_comparison(
              sampler_teacher_np, actor_first_np
          ),
          'C_sampler_cached_vs_sampler_teacher': {
              **_metric_comparison(
                  sampler_cached_np, sampler_teacher_np
              ),
              'max_abs_full_vocab_logit_difference': float(
                  np.max(cached_full_vocab_max)
              ),
              'per_row_max_abs_full_vocab_logit_difference': np.max(
                  cached_full_vocab_max, axis=1
              ).tolist(),
              'per_token_max_abs_full_vocab_logit_difference': np.max(
                  cached_full_vocab_max, axis=0
              ).tolist(),
          },
      },
  }
  output_dir.mkdir(parents=True, exist_ok=True)
  report_path = output_dir / 'long_decode_diagnostic_report.json'
  report_path.write_text(
      json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8'
  )
  logger.info(
      '[long-decode] diagnostic complete report=%s; no parameters updated',
      report_path,
  )


def _shorten_two_token_case(case: dict[str, Any]) -> dict[str, Any]:
  """Keep exactly the sequence prefix needed to predict two forced tokens."""
  prompt_length = int(np.asarray(case['prompt_tokens']).shape[1])
  sequence_length = prompt_length + 1
  shortened = dict(case)
  shortened['tokens'] = np.asarray(
      case['tokens'][:, :sequence_length], dtype=np.int32
  )
  shortened['positions'] = np.asarray(
      case['positions'][:, :, :sequence_length], dtype=np.int32
  )
  shortened['mask'] = np.asarray(
      case['mask'][:, :sequence_length], dtype=bool
  )
  expected = np.asarray(
      [prompt_length - 1, prompt_length], dtype=np.int32
  )
  actual = np.asarray(case['prediction_indices'], dtype=np.int32)
  if actual.size < 2 or not np.array_equal(actual[:2], expected):
    raise RuntimeError(
        'Two-token ownership diagnostic received unexpected prediction '
        f'indices {actual.tolist()}; expected prefix {expected.tolist()}.'
    )
  shortened['prediction_indices'] = expected
  shortened['completion_ids'] = np.asarray(
      case['completion_ids'][:2], dtype=np.int32
  )
  return shortened


def _prepare_ownership_case(
    config: config_lib.TrainerConfig,
    processor: Any,
    model_config: Any,
    *,
    text_sample: dict[str, Any],
    image_sample: dict[str, Any],
    completion_ids: np.ndarray,
    case_name: str,
    vision_mode: str,
) -> dict[str, Any]:
  sample = {
      'question': text_sample['question'],
      'label': text_sample['label'],
      'image': image_sample['image'],
  }
  if vision_mode == 'native_1024':
    case_config = dataclasses.replace(
        config,
        forced_vision_length=None,
        forced_vision_windows=None,
        forced_vision_hw=None,
    )
  elif vision_mode == 'forced_4096':
    case_config = dataclasses.replace(
        config,
        forced_vision_length=4096,
        forced_vision_windows=5,
        forced_vision_hw=4096,
    )
  else:
    raise ValueError(f'Unknown vision mode: {vision_mode}')
  case = _prepare_vision_batch_case(
      case_config,
      processor,
      model_config,
      [sample],
      completion_ids,
      name=f'{case_name}_{vision_mode}',
  )
  case = _shorten_two_token_case(case)
  patch_count = int(np.asarray(case['pixel_values']).shape[0])
  expected_patches = 1024 if vision_mode == 'native_1024' else 4096
  if patch_count != expected_patches:
    raise RuntimeError(
        f'{case["name"]} produced {patch_count} patches; expected '
        f'{expected_patches}.'
    )
  return case


def _batch_comparison(
    first: np.ndarray,
    second: np.ndarray,
    targets: np.ndarray,
    *,
    name: str,
    first_label: str,
    second_label: str,
) -> dict[str, Any]:
  first = np.asarray(first, dtype=np.float32)
  second = np.asarray(second, dtype=np.float32)
  if first.shape != second.shape:
    return {
        'compatible': False,
        'first_shape': list(first.shape),
        'second_shape': list(second.shape),
    }
  per_row: dict[str, Any] = {}
  all_rows: list[dict[str, Any]] = []
  for row in range(first.shape[0]):
    rows = _comparison_rows(
        name,
        f'{name}_row_{row}',
        targets,
        first[row],
        second[row],
        first_label=first_label,
        second_label=second_label,
    )
    per_row[str(row)] = _summarize_rows(rows)
    all_rows.extend(rows)
  summary = _summarize_rows(all_rows)
  return {
      'compatible': True,
      'exact_logits': summary['exact_logits'],
      'max_abs_logit_difference': summary['max_abs_logit_difference'],
      'max_abs_logprob_difference': summary['max_abs_logprob_difference'],
      'rows': per_row,
  }


def _first_token_max_abs_logprob(comparison: dict[str, Any]) -> float:
  if not comparison.get('compatible', False):
    return float('inf')
  return max(
      abs(float(row_report['rows'][0]['logprob_difference']))
      for row_report in comparison['rows'].values()
  )


def _gather_process_rows(local_rows: np.ndarray) -> np.ndarray:
  """Gather fully addressable process-local leading rows in process order."""
  gathered = multihost_utils.process_allgather(
      jnp.asarray(local_rows), tiled=True
  )
  return np.asarray(gathered)


def _choose_direct_reference(
    direct: np.ndarray,
    local_reference: np.ndarray,
    global_reference: np.ndarray,
) -> tuple[np.ndarray, str]:
  if direct.shape[0] == local_reference.shape[0]:
    return local_reference, 'same_process_local_rows'
  if direct.shape[0] == global_reference.shape[0]:
    return global_reference, 'process_major_global_rows'
  raise RuntimeError(
      'Direct actor output has an unexplained row count: '
      f'{direct.shape[0]} versus local={local_reference.shape[0]} and '
      f'global={global_reference.shape[0]}.'
  )


def _run_repeated_b4_control(
    config: config_lib.TrainerConfig,
    *,
    processor: Any,
    rollout_model: Any,
    rollout_mesh: Any,
    model_config: Any,
    sample: dict[str, Any],
    completion_ids: np.ndarray,
) -> dict[str, Any]:
  """Run identical B4 rows on the fully addressable local rollout mesh."""
  result: dict[str, Any] = {}
  for vision_mode in ('native_1024', 'forced_4096'):
    if vision_mode == 'native_1024':
      case_config = dataclasses.replace(
          config,
          forced_vision_length=None,
          forced_vision_windows=None,
          forced_vision_hw=None,
      )
    else:
      case_config = dataclasses.replace(
          config,
          forced_vision_length=4096,
          forced_vision_windows=5,
          forced_vision_hw=4096,
      )
    case = _prepare_vision_batch_case(
        case_config,
        processor,
        model_config,
        [sample] * 4,
        completion_ids,
        name=f'repeated_b4_{vision_mode}',
    )
    case = _shorten_two_token_case(case)
    _, first, metadata = _execute_teacher_path(
        rollout_model, case, mesh=rollout_mesh
    )
    second, second_metadata = _repeat_teacher_logits(
        rollout_model, case, mesh=rollout_mesh
    )
    row_zero = np.broadcast_to(first[0:1], first.shape)
    row_comparison = _batch_comparison(
        first,
        row_zero,
        completion_ids,
        name=f'repeated_b4_rows_{vision_mode}',
        first_label='row',
        second_label='row_zero',
    )
    self_comparison = _batch_comparison(
        first,
        second,
        completion_ids,
        name=f'repeated_b4_self_{vision_mode}',
        first_label='first',
        second_label='second',
    )
    result[vision_mode] = {
        'execution': metadata,
        'repeat_execution': second_metadata,
        'identical_rows': row_comparison,
        'self_repeat': self_comparison,
        'acceptance': {
            'identical_rows_exact': bool(
                row_comparison.get('exact_logits', False)
            ),
            'self_repeat_exact': bool(
                self_comparison.get('exact_logits', False)
            ),
        },
    }
  return result


def _run_input_ownership_diagnostic(
    config: config_lib.TrainerConfig,
    *,
    model: Any,
    processor: Any,
    rollout_model: Any,
    model_config: Any,
    actor_mesh: Any,
) -> None:
  """Run H0-H3 process-local input ownership and repeated-B4 controls."""
  output_dir = Path(config.logprob_parity_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  process_index = jax.process_index()
  process_count = jax.process_count()
  dataset = data_lib._load_hf_dataset(  # pylint: disable=protected-access
      config.dataset_id, config.dataset_split
  )
  prepare = data_lib.PrepareChartQA(config.max_image_size)
  samples = [prepare.map(dataset[index]) for index in range(process_count)]
  forced = np.asarray(
      processor.tokenizer.encode(' Yes.', add_special_tokens=False),
      dtype=np.int32,
  )
  if forced.size < 2:
    raise RuntimeError(
        f'Fixed forced continuation produced fewer than two tokens: {forced}.'
    )
  completion_ids = forced[:2]
  rollout_mesh = runtime_lib.make_local_rollout_mesh(config.rollout_fsdp)
  logger.info(
      '[input-ownership] proc=%d/%d forced_tokens=%s text=%r',
      process_index,
      process_count,
      completion_ids.tolist(),
      processor.tokenizer.decode(completion_ids.tolist()),
  )

  local_sample = samples[process_index]
  cases = {
      'H0_same_text_same_image': (samples[0], samples[0], 0, 0),
      'H1_different_text_same_image': (
          local_sample, samples[0], process_index, 0
      ),
      'H2_same_text_different_image': (
          samples[0], local_sample, 0, process_index
      ),
      'H3_different_text_different_image': (
          local_sample, local_sample, process_index, process_index
      ),
  }
  b4_only = (
      os.environ.get('QWEN3VL_INPUT_OWNERSHIP_B4_ONLY', '0') == '1'
  )
  process_report: dict[str, Any] = {
      'process_index': process_index,
      'process_count': process_count,
      'local_device_ids': [int(device.id) for device in jax.local_devices()],
      'actor_mesh_shape': {
          name: int(size) for name, size in actor_mesh.shape.items()
      },
      'rollout_mesh_shape': {
          name: int(size) for name, size in rollout_mesh.shape.items()
      },
      'completion_token_ids': completion_ids.tolist(),
      'completion_text': processor.tokenizer.decode(completion_ids.tolist()),
      'cases': {},
  }

  if not b4_only:
    for vision_mode in ('native_1024', 'forced_4096'):
      mode_report: dict[str, Any] = {}
      for case_name, (
          text_sample,
          image_sample,
          text_source,
          image_source,
      ) in cases.items():
        logger.info(
            '[input-ownership] proc=%d mode=%s case=%s text_source=%d '
            'image_source=%d',
            process_index,
            vision_mode,
            case_name,
            text_source,
            image_source,
        )
        case = _prepare_ownership_case(
            config,
            processor,
            model_config,
            text_sample=text_sample,
            image_sample=image_sample,
            completion_ids=completion_ids,
            case_name=case_name,
            vision_mode=vision_mode,
        )
        _, local_reference, local_metadata = _execute_teacher_path(
            rollout_model,
            case,
            mesh=rollout_mesh,
            local_phase_barrier=(
                config,
                f'input_ownership_local_{vision_mode}_{case_name}',
            ),
        )
        # The rollout model executes on a fully addressable per-host mesh.
        # Hosts finish that eager/local work at different times. Entering the
        # first global TPU collective while a peer is still launching its
        # local executable can make the multi-controller runtime observe two
        # different launch IDs (RuntimeUnexpectedCoreHalt). This is the same
        # local-to-global boundary protected by the production post-rollout
        # barrier; keep this host-side barrier before process_allgather.
        runtime_lib.host_barrier(
            config,
            f'input_ownership_post_local_{vision_mode}_{case_name}',
            timeout_ms=int(os.environ.get(
                'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
            )),
        )
        global_reference = _gather_process_rows(local_reference)
        source_order = _gather_process_rows(np.asarray(
            [[text_source, image_source]], dtype=np.int32
        ))

        _, direct, direct_metadata = _execute_teacher_path(
            model,
            case,
            mesh=actor_mesh,
            actor_mesh=actor_mesh,
            globalize_batch_major=False,
        )
        direct_reference, direct_scope = _choose_direct_reference(
            direct, local_reference, global_reference
        )
        direct_comparison = _batch_comparison(
            direct,
            direct_reference,
            completion_ids,
            name=f'{case_name}_{vision_mode}_direct',
            first_label='actor_direct',
            second_label='local_rollout_reference',
        )

        _, explicit, explicit_metadata = _execute_teacher_path(
            model,
            case,
            mesh=actor_mesh,
            actor_mesh=actor_mesh,
            globalize_batch_major=True,
        )
        explicit_repeat, repeat_metadata = _repeat_teacher_logits(
            model,
            case,
            mesh=actor_mesh,
            actor_mesh=actor_mesh,
            globalize_batch_major=True,
        )
        explicit_comparison = _batch_comparison(
            explicit,
            global_reference,
            completion_ids,
            name=f'{case_name}_{vision_mode}_explicit',
            first_label='actor_explicit',
            second_label='local_rollout_reference',
        )
        repeat_comparison = _batch_comparison(
            explicit,
            explicit_repeat,
            completion_ids,
            name=f'{case_name}_{vision_mode}_actor_self_repeat',
            first_label='first',
            second_label='second',
        )
        mode_report[case_name] = {
            'local_sources': {
                'text_dataset_index': text_source,
                'image_dataset_index': image_source,
                'question': text_sample['question'],
                'source_order_process_major': source_order.tolist(),
            },
            'local_rollout_reference': local_metadata,
            'actor_legacy_direct_local': {
                'execution': direct_metadata,
                'comparison_reference_scope': direct_scope,
                'comparison': direct_comparison,
            },
            'actor_production_globalized': {
                'execution': explicit_metadata,
                'comparison': explicit_comparison,
                'self_repeat_execution': repeat_metadata,
                'self_repeat': repeat_comparison,
            },
            'acceptance': {
                'legacy_direct_first_token_logprob_below_0_05': bool(
                    _first_token_max_abs_logprob(direct_comparison) < 0.05
                ),
                'production_first_token_logprob_below_0_05': bool(
                    _first_token_max_abs_logprob(explicit_comparison) < 0.05
                ),
                'actor_self_repeat_exact': bool(
                    repeat_comparison.get('exact_logits', False)
                ),
            },
        }
      process_report['cases'][vision_mode] = mode_report

  logger.info('[input-ownership] proc=%d repeated B4 control', process_index)
  process_report['repeated_b4_local_rollout'] = _run_repeated_b4_control(
      config,
      processor=processor,
      rollout_model=rollout_model,
      rollout_mesh=rollout_mesh,
      model_config=model_config,
      sample=samples[0],
      completion_ids=completion_ids,
  )
  fragment = output_dir / f'input_ownership_process_{process_index:05d}.json'
  fragment.write_text(
      json.dumps(process_report, indent=2, sort_keys=True) + '\n',
      encoding='utf-8',
  )
  runtime_lib.host_barrier(config, 'input_ownership_diagnostic_complete')
  if process_index != 0:
    logger.info(
        '[input-ownership] process %d complete fragment=%s',
        process_index,
        fragment,
    )
    return

  fragments = []
  for index in range(process_count):
    path = output_dir / f'input_ownership_process_{index:05d}.json'
    fragments.append(json.loads(path.read_text(encoding='utf-8')))
  report = {
      'status': 'complete',
      'parameters_updated': False,
      'baseline_production_model_unchanged': False,
      'batch_major_globalization': (
          'tokens, positions, padding mask, row IDs, pixels, and every '
          'VisionGridData field use '
          'the same jax.make_array_from_process_local_data primitive as the '
          'production actor and GRPO loss path'
      ),
      'vision_limitation_under_test': (
          'the legacy direct path remains flattened; the production path '
          'carries an explicit FSDP row-owner axis through vision encoding'
      ),
      'process_count': process_count,
      'b4_only': b4_only,
      'processes': fragments,
  }
  report_path = output_dir / 'input_ownership_report.json'
  report_path.write_text(
      json.dumps(report, indent=2, sort_keys=True) + '\n',
      encoding='utf-8',
  )
  logger.info(
      '[input-ownership] complete report=%s; no parameters updated',
      report_path,
  )


def _run_decoder_layer_diagnostic(
    config: config_lib.TrainerConfig,
    *,
    model: Any,
    processor: Any,
    rollout_model: Any,
    model_directory: str,
    model_config: Any,
    actor_mesh: Any,
) -> None:
  """Locate the first decoder layer where identical H0 rows diverge.

  Do not dispatch the production whole-forward helper from this diagnostic.
  On v5p it lowers the model's indexed vision injection to
  ``scatter_custom_fusion`` and reproducibly halts the TPU with a VMEM
  out-of-range error. Production-forward row divergence was already captured
  by the input-ownership baseline; this diagnostic intentionally isolates the
  scatter-free sequential path.
  """
  output_dir = Path(config.logprob_parity_dir)
  dataset = data_lib._load_hf_dataset(  # pylint: disable=protected-access
      config.dataset_id, config.dataset_split
  )
  sample = data_lib.PrepareChartQA(config.max_image_size).map(dataset[0])
  completion_ids = np.asarray(
      processor.tokenizer.encode(' Yes.', add_special_tokens=False)[:2],
      dtype=np.int32,
  )
  rollout_mesh = runtime_lib.make_local_rollout_mesh(config.rollout_fsdp)
  layer0_subtrace_only = (
      os.environ.get(
          'QWEN3VL_DECODER_LAYER0_SUBDIAGNOSTIC_ONLY', '0'
      ).strip()
      == '1'
  )
  if layer0_subtrace_only:
    tap_names = [
        'post_vision_injection',
        'layer0_input_norm',
        'layer0_attention_q_proj',
        'layer0_attention_k_proj',
        'layer0_attention_v_proj',
        'layer0_attention_q_norm',
        'layer0_attention_k_norm',
        'layer0_attention_q_rope',
        'layer0_attention_k_rope',
        'layer0_attention_qkv',
        'layer0_attention_qkv_f32',
        'layer0_attention_qkv_f32_to_bf16',
        'layer0_attention_qkv_row_map',
        'layer0_attention_qkv_manual_row_f32',
        'layer0_attention_o_replicated_d',
        'layer0_attention_o_act_btd',
        'layer0_attention_f32_o_replicated_d',
        'layer0_attention_f32_o_act_btd',
        'layer0_attention_row_map_o_replicated_d',
        'layer0_attention_row_map_o_act_btd',
        'layer0_attention_manual_row_f32_o_replicated_d',
        'layer0_attention_manual_row_f32_o_act_btd',
        'layer0_attention_output',
        'layer0_attention_residual',
        'layer0_post_attention_norm',
        'layer0_mlp_output_current',
        'layer0_mlp_gate_proj',
        'layer0_mlp_up_proj',
        'layer0_mlp_activated_gate',
        'layer0_mlp_product_before_constraint',
        'layer0_mlp_product_after_constraint',
        'layer0_mlp_down_before_output_constraint',
        'layer0_mlp_down_after_output_constraint',
        'layer0_mlp_canonical_gate_proj',
        'layer0_mlp_canonical_up_proj',
        'layer0_mlp_canonical_product',
        'layer0_mlp_canonical_down_replicated_d',
        'layer0_mlp_canonical_down_act_btd',
        'layer0_residual_before_deepstack',
        'layer0_after_deepstack',
    ]
  else:
    tap_names = (
        ['post_vision_injection']
        + [
            f'decoder_layer_{index:02d}'
            for index in range(model_config.num_layers)
        ]
        + ['final_norm']
    )
  report: dict[str, Any] = {
      'status': 'complete',
      'parameters_updated': False,
      'diagnostic': (
          'decoder_layer0_subtrace'
          if layer0_subtrace_only
          else 'decoder_layer_trace'
      ),
      'process_count': jax.process_count(),
      'actor_mesh_shape': {
          name: int(size) for name, size in actor_mesh.shape.items()
      },
      'rollout_mesh_shape': {
          name: int(size) for name, size in rollout_mesh.shape.items()
      },
      'tap_names': tap_names,
      'cases': {},
  }
  local_b8_control_enabled = os.environ.get(
      'QWEN3VL_DECODER_LOCAL_B8_CONTROL', '1'
  ).strip().lower() not in ('0', 'false', 'no', 'off')
  report['local_b8_control_enabled'] = local_b8_control_enabled
  local_tp_control_enabled = os.environ.get(
      'QWEN3VL_DECODER_LOCAL_TP_CONTROL', '0'
  ).strip().lower() not in ('0', 'false', 'no', 'off')
  report['local_tp_control_enabled'] = local_tp_control_enabled
  local_tp_mesh = None
  local_tp_model = None
  if local_tp_control_enabled:
    local_tp_mesh = runtime_lib.make_local_tensor_parallel_mesh()
    report['local_tp_mesh_shape'] = {
        name: int(size) for name, size in local_tp_mesh.shape.items()
    }
    runtime_lib.host_barrier(
        config, 'decoder_layer_before_local_tp_model_load'
    )
    logger.info(
        '[decoder-layer] proc=%d loading local TP control mesh=%s',
        jax.process_index(),
        report['local_tp_mesh_shape'],
    )
    local_tp_model = params_lib.create_model_from_safe_tensors(
        model_directory,
        model_config,
        mesh=local_tp_mesh,
        dtype=jnp.bfloat16,
    )
    runtime_lib.block_until_ready(nnx.state(local_tp_model, nnx.Param))
    runtime_lib.host_barrier(
        config, 'decoder_layer_after_local_tp_model_load'
    )

  for vision_mode in ('native_1024', 'forced_4096'):
    case = _prepare_ownership_case(
        config,
        processor,
        model_config,
        text_sample=sample,
        image_sample=sample,
        completion_ids=completion_ids,
        case_name='H0_same_text_same_image',
        vision_mode=vision_mode,
    )
    logger.info(
        '[decoder-layer] proc=%d mode=%s local reference',
        jax.process_index(),
        vision_mode,
    )
    with rollout_mesh:
      local_inputs, _ = _build_teacher_inputs(case)
      if layer0_subtrace_only:
        local_taps = _decoder_layer0_subtrace(
            rollout_model, local_inputs
        )
        local_logits = None
      else:
        local_taps, local_logits = _sequential_decoder_trace(
            rollout_model, local_inputs
        )
      if local_b8_control_enabled:
        local_b8_inputs = _repeat_local_text_batch(
            local_inputs, jax.process_count()
        )
        if layer0_subtrace_only:
          local_b8_taps = _decoder_layer0_subtrace(
              rollout_model, local_b8_inputs
          )
          local_b8_logits = None
        else:
          local_b8_taps, local_b8_logits = _sequential_decoder_trace(
              rollout_model, local_b8_inputs
          )
      else:
        logger.info(
            '[decoder-layer] proc=%d mode=%s skipping local B8 control',
            jax.process_index(),
            vision_mode,
        )
        local_b8_taps = local_taps
        local_b8_logits = local_logits
    if local_tp_control_enabled:
      logger.info(
          '[decoder-layer] proc=%d mode=%s local TP control',
          jax.process_index(),
          vision_mode,
      )
      with local_tp_mesh:
        local_tp_inputs, _ = _build_teacher_inputs(case)
        if layer0_subtrace_only:
          local_tp_taps = _decoder_layer0_subtrace(
              local_tp_model, local_tp_inputs
          )
          local_tp_logits = None
        else:
          local_tp_taps, local_tp_logits = _sequential_decoder_trace(
              local_tp_model, local_tp_inputs
          )
      runtime_lib.block_until_ready(
          local_tp_taps
          if local_tp_logits is None
          else (local_tp_taps, local_tp_logits)
      )
    runtime_lib.block_until_ready(
        (
            local_taps,
            local_b8_taps,
        )
        if local_logits is None
        else (
            local_taps,
            local_logits,
            local_b8_taps,
            local_b8_logits,
        )
    )
    if layer0_subtrace_only:
      local_taps_np = tuple(
          _full_array(tap).astype(np.float32) for tap in local_taps
      )
      local_b8_taps_np = tuple(
          _full_array(tap).astype(np.float32) for tap in local_b8_taps
      )
    else:
      local_taps_np = _full_array(local_taps).astype(np.float32)
      local_b8_taps_np = _full_array(local_b8_taps).astype(np.float32)
    local_logits_np = (
        None
        if local_logits is None
        else _full_array(local_logits).astype(np.float32)
    )
    local_b8_logits_np = (
        None
        if local_b8_logits is None
        else _full_array(local_b8_logits).astype(np.float32)
    )
    if local_tp_control_enabled:
      if layer0_subtrace_only:
        local_tp_taps_np = tuple(
            _full_array(tap).astype(np.float32) for tap in local_tp_taps
        )
      else:
        local_tp_taps_np = _full_array(local_tp_taps).astype(np.float32)
      local_tp_logits_np = (
          None
          if local_tp_logits is None
          else _full_array(local_tp_logits).astype(np.float32)
      )
    runtime_lib.host_barrier(
        config,
        f'decoder_layer_post_local_{vision_mode}',
        timeout_ms=int(os.environ.get(
            'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
        )),
    )
    if layer0_subtrace_only:
      global_reference_taps = tuple(
          _gather_process_rows(tap) for tap in local_taps_np
      )
      global_b8_reference_taps = tuple(
          _gather_process_rows(tap[0:1]) for tap in local_b8_taps_np
      )
    else:
      global_reference_taps = _gather_process_rows(local_taps_np)
      global_b8_reference_taps = _gather_process_rows(
          local_b8_taps_np[0:1]
      )
    if local_tp_control_enabled:
      if layer0_subtrace_only:
        global_tp_reference_taps = tuple(
            _gather_process_rows(tap) for tap in local_tp_taps_np
        )
      else:
        global_tp_reference_taps = _gather_process_rows(
            local_tp_taps_np
        )
    global_reference_logits = (
        None
        if local_logits_np is None
        else _gather_process_rows(local_logits_np)
    )
    global_b8_reference_logits = (
        None
        if local_b8_logits_np is None
        else _gather_process_rows(local_b8_logits_np[0:1])
    )
    if local_tp_control_enabled:
      global_tp_reference_logits = (
          None
          if local_tp_logits_np is None
          else _gather_process_rows(local_tp_logits_np)
      )

    logger.info(
        '[decoder-layer] proc=%d mode=%s global actor',
        jax.process_index(),
        vision_mode,
    )
    with actor_mesh:
      actor_inputs, _ = _build_teacher_inputs(
          case,
          actor_mesh=actor_mesh,
          globalize_batch_major=True,
      )
      if layer0_subtrace_only:
        actor_taps = _decoder_layer0_subtrace(model, actor_inputs)
        actor_logits = None
      else:
        actor_taps, actor_logits = _sequential_decoder_trace(
            model, actor_inputs
        )
    runtime_lib.block_until_ready(
        actor_taps if actor_logits is None else (actor_taps, actor_logits)
    )
    if layer0_subtrace_only:
      actor_taps_np = tuple(
          _full_array(tap).astype(np.float32) for tap in actor_taps
      )
    else:
      actor_taps_np = _full_array(actor_taps).astype(np.float32)
    actor_logits_np = (
        None
        if actor_logits is None
        else _full_array(actor_logits).astype(np.float32)
    )

    tap_rows = []
    for tap_index, tap_name in enumerate(tap_names):
      if layer0_subtrace_only:
        actor_tap = actor_taps_np[tap_index]
        reference_tap = global_reference_taps[tap_index]
        b8_reference_tap = global_b8_reference_taps[tap_index]
        local_b8_tap = local_b8_taps_np[tap_index]
      else:
        actor_tap = actor_taps_np[:, tap_index]
        reference_tap = global_reference_taps[:, tap_index]
        b8_reference_tap = global_b8_reference_taps[:, tap_index]
        local_b8_tap = local_b8_taps_np[:, tap_index]
      row_zero_difference = np.abs(actor_tap - actor_tap[0:1])
      reference_difference = np.abs(actor_tap - reference_tap)
      b8_reference_difference = np.abs(actor_tap - b8_reference_tap)
      b1_vs_b8_difference = np.abs(reference_tap - b8_reference_tap)
      local_b8_row_zero_difference = np.abs(
          local_b8_tap - local_b8_tap[0:1]
      )
      actor_hashes = [
          hashlib.sha256(row.tobytes(order='C')).hexdigest()
          for row in actor_tap
      ]
      local_b8_hashes = [
          hashlib.sha256(row.tobytes(order='C')).hexdigest()
          for row in local_b8_tap
      ]
      tap_rows.append({
          'tap_index': tap_index,
          'tap_name': tap_name,
          'actor_unique_row_hashes': len(set(actor_hashes)),
          'actor_vs_row_zero_max_abs': float(
              np.max(row_zero_difference)
          ),
          'actor_vs_row_zero_mean_abs': float(
              np.mean(row_zero_difference)
          ),
          'actor_vs_local_reference_max_abs': float(
              np.max(reference_difference)
          ),
          'actor_vs_local_reference_mean_abs': float(
              np.mean(reference_difference)
          ),
          'actor_vs_local_b8_reference_max_abs': float(
              np.max(b8_reference_difference)
          ),
          'actor_vs_local_b8_reference_mean_abs': float(
              np.mean(b8_reference_difference)
          ),
          'local_b1_vs_local_b8_max_abs': float(
              np.max(b1_vs_b8_difference)
          ),
          'local_b1_vs_local_b8_mean_abs': float(
              np.mean(b1_vs_b8_difference)
          ),
          'local_b8_unique_row_hashes': len(set(local_b8_hashes)),
          'local_b8_vs_row_zero_max_abs': float(
              np.max(local_b8_row_zero_difference)
          ),
          'local_b8_vs_row_zero_mean_abs': float(
              np.mean(local_b8_row_zero_difference)
          ),
          'per_row_actor_vs_row_zero_max_abs': [
              float(np.max(row)) for row in row_zero_difference
          ],
          'per_row_actor_vs_local_reference_max_abs': [
              float(np.max(row)) for row in reference_difference
          ],
          'per_row_actor_vs_local_b8_reference_max_abs': [
              float(np.max(row)) for row in b8_reference_difference
          ],
      })
      if local_tp_control_enabled:
        if layer0_subtrace_only:
          tp_reference_tap = global_tp_reference_taps[tap_index]
        else:
          tp_reference_tap = global_tp_reference_taps[:, tap_index]
        tp_reference_difference = np.abs(
            actor_tap - tp_reference_tap
        )
        tap_rows[-1].update({
            'actor_vs_local_tp_reference_max_abs': float(
                np.max(tp_reference_difference)
            ),
            'actor_vs_local_tp_reference_mean_abs': float(
                np.mean(tp_reference_difference)
            ),
            'per_row_actor_vs_local_tp_reference_max_abs': [
                float(np.max(row)) for row in tp_reference_difference
            ],
        })

    first_row_divergence = next(
        (
            row['tap_name'] for row in tap_rows
            if row['actor_vs_row_zero_max_abs'] != 0.0
        ),
        None,
    )
    report['cases'][vision_mode] = {
        'first_actor_row_divergence': first_row_divergence,
        'taps': tap_rows,
        'production_forward_comparison': {
            'status': 'omitted',
            'reason': (
                'the production whole-forward helper lowers indexed vision '
                'injection to scatter_custom_fusion on v5p and causes a '
                'diagnostic-only VMEM out-of-range core halt; production '
                'row divergence is already recorded by the input-ownership '
                'baseline'
            ),
        },
    }
    if actor_logits_np is not None and global_reference_logits is not None:
      report['cases'][vision_mode]['sequential_logits'] = _batch_comparison(
          actor_logits_np,
          global_reference_logits,
          completion_ids,
          name=f'decoder_layer_{vision_mode}_sequential_logits',
          first_label='actor_sequential',
          second_label='local_reference',
      )
      report['cases'][vision_mode]['sequential_logits_local_b8'] = (
          _batch_comparison(
              actor_logits_np,
              global_b8_reference_logits,
              completion_ids,
              name=f'decoder_layer_{vision_mode}_sequential_logits_local_b8',
              first_label='actor_sequential',
              second_label='local_b8_reference',
          )
      )
      if local_tp_control_enabled:
        report['cases'][vision_mode]['sequential_logits_local_tp'] = (
            _batch_comparison(
                actor_logits_np,
                global_tp_reference_logits,
                completion_ids,
                name=(
                    f'decoder_layer_{vision_mode}_'
                    'sequential_logits_local_tp'
                ),
                first_label='actor_sequential',
                second_label='local_tp_reference',
            )
        )

  complete_barrier = (
      'decoder_layer0_subdiagnostic_complete'
      if layer0_subtrace_only
      else 'decoder_layer_diagnostic_complete'
  )
  runtime_lib.host_barrier(config, complete_barrier)
  if jax.process_index() != 0:
    logger.info('[decoder-layer] process %d complete', jax.process_index())
    return
  output_dir.mkdir(parents=True, exist_ok=True)
  report_path = output_dir / (
      'decoder_layer0_subdiagnostic_report.json'
      if layer0_subtrace_only
      else 'decoder_layer_diagnostic_report.json'
  )
  report_path.write_text(
      json.dumps(report, indent=2, sort_keys=True) + '\n',
      encoding='utf-8',
  )
  logger.info(
      '[decoder-layer] complete report=%s; no parameters updated',
      report_path,
  )


def _numeric_tensor_comparison(
    actor: np.ndarray,
    reference: np.ndarray,
) -> dict[str, Any]:
  actor = np.asarray(actor)
  reference = np.asarray(reference)
  if actor.shape != reference.shape:
    return {
        'compatible': False,
        'actor_shape': list(actor.shape),
        'reference_shape': list(reference.shape),
    }
  difference = np.abs(
      actor.astype(np.float32) - reference.astype(np.float32)
  )
  nonzero = np.argwhere(difference != 0)
  return {
      'compatible': True,
      'exact': bool(np.array_equal(actor, reference)),
      'shape': list(actor.shape),
      'max_abs_difference': (
          float(np.max(difference)) if difference.size else 0.0
      ),
      'mean_abs_difference': (
          float(np.mean(difference)) if difference.size else 0.0
      ),
      'nonzero_fraction': (
          float(np.count_nonzero(difference) / difference.size)
          if difference.size else 0.0
      ),
      'first_difference_index': (
          None if nonzero.size == 0 else nonzero[0].tolist()
      ),
      'actor_sha256': hashlib.sha256(
          actor.tobytes(order='C')
      ).hexdigest(),
      'reference_sha256': hashlib.sha256(
          reference.tobytes(order='C')
      ).hexdigest(),
  }


def _run_vision_layer_diagnostic(
    config: config_lib.TrainerConfig,
    *,
    model: Any,
    processor: Any,
    rollout_model: Any,
    model_config: Any,
    actor_mesh: Any,
) -> None:
  """Locate the first actor/local divergence inside the vision tower."""
  output_dir = Path(config.logprob_parity_dir)
  dataset = data_lib._load_hf_dataset(  # pylint: disable=protected-access
      config.dataset_id, config.dataset_split
  )
  sample = data_lib.PrepareChartQA(config.max_image_size).map(dataset[0])
  completion_ids = np.asarray(
      processor.tokenizer.encode(' Yes.', add_special_tokens=False)[:2],
      dtype=np.int32,
  )
  rollout_mesh = runtime_lib.make_local_rollout_mesh(config.rollout_fsdp)
  checkpoint_indices = [
      index
      for index in range(model_config.vision_config.depth)
      if index in {
          0,
          1,
          2,
          *model_config.vision_config.deepstack_visual_indexes,
          model_config.vision_config.depth - 1,
      }
  ]
  tap_names = (
      ['patch_embed', 'position_add']
      + [f'vision_block_{index:02d}' for index in checkpoint_indices]
      + [
          f'deepstack_merger_{index}'
          for index in range(
              len(model_config.vision_config.deepstack_visual_indexes)
          )
      ]
      + ['final_merger']
  )
  report: dict[str, Any] = {
      'status': 'complete',
      'parameters_updated': False,
      'diagnostic': 'vision_layer_trace',
      'process_index_reported': jax.process_index(),
      'process_count': jax.process_count(),
      'actor_mesh_shape': {
          name: int(size) for name, size in actor_mesh.shape.items()
      },
      'rollout_mesh_shape': {
          name: int(size) for name, size in rollout_mesh.shape.items()
      },
      'tap_names': tap_names,
      'cases': {},
  }

  for vision_mode in ('native_1024', 'forced_4096'):
    case = _prepare_ownership_case(
        config,
        processor,
        model_config,
        text_sample=sample,
        image_sample=sample,
        completion_ids=completion_ids,
        case_name='H0_same_text_same_image',
        vision_mode=vision_mode,
    )
    logger.info(
        '[vision-layer] proc=%d mode=%s local reference',
        jax.process_index(),
        vision_mode,
    )
    with rollout_mesh:
      local_taps = _vision_layer_trace_step(
          rollout_model,
          jnp.asarray(case['pixel_values'], dtype=jnp.bfloat16),
          case['vision_grid'],
      )
    runtime_lib.block_until_ready(local_taps)
    local_taps_np = tuple(
        _materialize_process_local_array(tap) for tap in local_taps
    )
    runtime_lib.host_barrier(
        config,
        f'vision_layer_post_local_{vision_mode}',
        timeout_ms=int(os.environ.get(
            'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
        )),
    )

    logger.info(
        '[vision-layer] proc=%d mode=%s global actor',
        jax.process_index(),
        vision_mode,
    )
    with actor_mesh:
      actor_taps = _vision_layer_trace_step(
          model,
          jnp.asarray(case['pixel_values'], dtype=jnp.bfloat16),
          case['vision_grid'],
      )
    runtime_lib.block_until_ready(actor_taps)
    actor_taps_np = tuple(
        _materialize_process_local_array(tap) for tap in actor_taps
    )
    if len(actor_taps_np) != len(tap_names):
      raise RuntimeError(
          f'Vision trace returned {len(actor_taps_np)} taps, expected '
          f'{len(tap_names)}.'
      )

    valid_patch_count = 1024
    valid_token_count = int(
        np.asarray(case['vision_grid'].row_token_counts)[0]
    )
    tap_rows = []
    for tap_name, actor_tap, local_tap, actor_value, local_value in zip(
        tap_names,
        actor_taps_np,
        local_taps_np,
        actor_taps,
        local_taps,
        strict=True,
    ):
      valid_count = (
          valid_token_count
          if 'merger' in tap_name
          else valid_patch_count
      )
      tap_rows.append({
          'tap_name': tap_name,
          'actor_sharding': str(actor_value.sharding),
          'local_sharding': str(local_value.sharding),
          'full': _numeric_tensor_comparison(actor_tap, local_tap),
          'valid_prefix': _numeric_tensor_comparison(
              actor_tap[:valid_count], local_tap[:valid_count]
          ),
      })
    first_divergence = next(
        (
            row['tap_name'] for row in tap_rows
            if not row['valid_prefix'].get('exact', False)
        ),
        None,
    )
    report['cases'][vision_mode] = {
        'valid_patch_count': valid_patch_count,
        'valid_merged_token_count': valid_token_count,
        'first_valid_prefix_divergence': first_divergence,
        'taps': tap_rows,
    }

  runtime_lib.host_barrier(config, 'vision_layer_diagnostic_complete')
  if jax.process_index() != 0:
    logger.info('[vision-layer] process %d complete', jax.process_index())
    return
  output_dir.mkdir(parents=True, exist_ok=True)
  report_path = output_dir / 'vision_layer_diagnostic_report.json'
  report_path.write_text(
      json.dumps(report, indent=2, sort_keys=True) + '\n',
      encoding='utf-8',
  )
  logger.info(
      '[vision-layer] complete report=%s; no parameters updated',
      report_path,
  )


def _load_control_models(
    config: config_lib.TrainerConfig,
    *,
    model_directory: str,
    model_config: Any,
    actor_mesh: Any,
) -> dict[str, Any]:
  models: dict[str, Any] = {}
  specs = (
      ('actor_reload_bf16', actor_mesh, jnp.bfloat16),
      (
          'sampler_reload_bf16',
          runtime_lib.make_local_rollout_mesh(config.rollout_fsdp),
          jnp.bfloat16,
      ),
      ('actor_crossmesh_f32', actor_mesh, jnp.float32),
      (
          'sampler_crossmesh_f32',
          runtime_lib.make_local_rollout_mesh(config.rollout_fsdp),
          jnp.float32,
      ),
  )
  for name, mesh, dtype in specs:
    runtime_lib.host_barrier(config, f'text_logprob_before_{name}')
    logger.info('[text-parity] loading control model=%s dtype=%s', name, dtype)
    models[name] = params_lib.create_model_from_safe_tensors(
        model_directory, model_config, mesh=mesh, dtype=dtype
    )
    runtime_lib.block_until_ready(nnx.state(models[name], nnx.Param))
    runtime_lib.host_barrier(config, f'text_logprob_after_{name}')
  return models


def run(
    config: config_lib.TrainerConfig,
    *,
    model: Any,
    processor: Any,
    rollout: Any,
    rollout_model: Any,
    model_directory: str,
    model_config: Any,
    actor_mesh: Any,
) -> None:
  """Run deep text and vision parity controls without an optimizer update."""
  if rollout_model is None or not hasattr(rollout, '_sampler'):
    raise ValueError('Deep parity diagnostic requires the vanilla rollout.')
  if os.environ.get('QWEN3VL_VISION_LAYER_DIAGNOSTIC_ONLY', '0') == '1':
    _run_vision_layer_diagnostic(
        config,
        model=model,
        processor=processor,
        rollout_model=rollout_model,
        model_config=model_config,
        actor_mesh=actor_mesh,
    )
    return
  if os.environ.get('QWEN3VL_DECODER_LAYER_DIAGNOSTIC_ONLY', '0') == '1':
    _run_decoder_layer_diagnostic(
        config,
        model=model,
        processor=processor,
        rollout_model=rollout_model,
        model_directory=model_directory,
        model_config=model_config,
        actor_mesh=actor_mesh,
    )
    return
  if (
      os.environ.get(
          'QWEN3VL_INPUT_OWNERSHIP_DIAGNOSTIC_ONLY', '0'
      ) == '1'
  ):
    _run_input_ownership_diagnostic(
        config,
        model=model,
        processor=processor,
        rollout_model=rollout_model,
        model_config=model_config,
        actor_mesh=actor_mesh,
    )
    return
  if os.environ.get('QWEN3VL_VISION_BATCH_DIAGNOSTIC_ONLY', '0') == '1':
    _run_vision_batch_diagnostic(
        config,
        processor=processor,
        rollout=rollout,
        rollout_model=rollout_model,
        model_config=model_config,
    )
    return
  if os.environ.get('QWEN3VL_LONG_DECODE_DIAGNOSTIC_ONLY', '0') == '1':
    _run_long_decode_diagnostic(
        config,
        model=model,
        processor=processor,
        rollout=rollout,
        rollout_model=rollout_model,
        model_config=model_config,
        actor_mesh=actor_mesh,
    )
    return
  output_dir = Path(config.logprob_parity_dir)
  tokenizer = processor.tokenizer
  prompt = processor.apply_chat_template(
      [{'role': 'user', 'content': 'What is 2 + 2? Reply with only the answer.'}],
      tokenize=False,
      add_generation_prompt=True,
  )
  forced_ids = np.asarray(
      tokenizer.encode('4.', add_special_tokens=False), dtype=np.int32
  )
  forced_case = _text_case(
      tokenizer, prompt, forced_ids, name='text_forced_4_period'
  )
  greedy_ids, _ = _cached_sequence_logits(
      rollout._sampler,  # pylint: disable=protected-access
      prompt_tokens=forced_case['prompt_tokens'],
      prompt_positions=forced_case['prompt_positions'],
      prompt_mask=forced_case['prompt_mask'],
      pixel_values=None,
      vision_grid=None,
      completion_ids=None,
      count=2,
  )
  greedy_case = _text_case(
      tokenizer, prompt, greedy_ids, name='text_greedy_two_tokens'
  )
  vision_case, production_vision_logps = _vision_case(
      config, processor, rollout, model_config
  )
  cases = [forced_case, greedy_case, vision_case]

  logger.info('[text-parity] verifying every actor/sampler parameter value')
  parameter_verification = _full_parameter_verification(model, rollout_model)
  controls = _load_control_models(
      config,
      model_directory=model_directory,
      model_config=model_config,
      actor_mesh=actor_mesh,
  )

  report_cases: dict[str, Any] = {}
  csv_rows: list[dict[str, Any]] = []
  for case in cases:
    logger.info('[text-parity] running case=%s', case['name'])
    actor_first = _teacher_logits(model, case)
    actor_second = _teacher_logits(model, case)
    sampler_teacher = _teacher_logits(rollout_model, case)
    actor_reload = _teacher_logits(controls['actor_reload_bf16'], case)
    sampler_reload = _teacher_logits(controls['sampler_reload_bf16'], case)
    actor_f32 = _teacher_logits(controls['actor_crossmesh_f32'], case)
    sampler_f32 = _teacher_logits(controls['sampler_crossmesh_f32'], case)
    _, cached_logits = _cached_sequence_logits(
        rollout._sampler,  # pylint: disable=protected-access
        prompt_tokens=case['prompt_tokens'],
        prompt_positions=case['prompt_positions'],
        prompt_mask=case['prompt_mask'],
        pixel_values=case['prompt_pixel_values'],
        vision_grid=case['prompt_vision_grid'],
        completion_ids=case['completion_ids'],
        count=int(case['completion_ids'].size),
    )
    comparisons = (
        ('A_trainer_self', actor_first, actor_second, 'trainer_first', 'trainer_second'),
        ('B_sampler_teacher_vs_trainer', sampler_teacher, actor_first, 'sampler_teacher', 'trainer'),
        ('C_sampler_cached_vs_teacher', cached_logits, sampler_teacher, 'sampler_cached', 'sampler_teacher'),
        ('D_actor_reload_same_mesh', actor_reload, actor_first, 'actor_reload', 'actor'),
        ('E_sampler_reload_same_mesh', sampler_reload, sampler_teacher, 'sampler_reload', 'sampler'),
        ('F_cross_mesh_float32', sampler_f32, actor_f32, 'sampler_f32', 'actor_f32'),
    )
    case_tests: dict[str, Any] = {}
    for test_name, first, second, first_label, second_label in comparisons:
      rows = _comparison_rows(
          case['name'], test_name, case['completion_ids'], first, second,
          first_label=first_label, second_label=second_label,
      )
      csv_rows.extend(rows)
      case_tests[test_name] = _summarize_rows(rows)
    case_report = {
        'prompt': case['prompt'],
        'completion_token_ids': case['completion_ids'].tolist(),
        'completion_text': tokenizer.decode(case['completion_ids'].tolist()),
        'prediction_indices': case['prediction_indices'].tolist(),
        'tests': case_tests,
    }
    if case['name'] == 'vision_greedy_production':
      case_report.update({
          'question': case['question'],
          'label': case['label'],
          'production_rollout_raw_logprobs': production_vision_logps,
      })
    report_cases[case['name']] = case_report

  runtime_lib.host_barrier(config, 'text_logprob_diagnostic_complete')
  if jax.process_index() != 0:
    logger.info('[text-parity] process %d complete', jax.process_index())
    return

  output_dir.mkdir(parents=True, exist_ok=True)
  csv_path = output_dir / 'deep_parity_token_logits.csv'
  fieldnames = sorted({key for row in csv_rows for key in row})
  with csv_path.open('w', newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(csv_rows)
  report = {
      'status': 'complete',
      'parameters_updated': False,
      'parameter_verification': parameter_verification,
      'cases': report_cases,
      'csv': str(csv_path),
  }
  report_path = output_dir / 'deep_parity_report.json'
  report_path.write_text(
      json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8'
  )
  summary = {
      case_name: {
          test_name: {
              key: test[key]
              for key in ('exact_logits', 'max_abs_logit_difference',
                          'max_abs_logprob_difference')
          }
          for test_name, test in case['tests'].items()
      }
      for case_name, case in report_cases.items()
  }
  summary_path = output_dir / 'deep_parity_summary.json'
  summary_path.write_text(
      json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8'
  )
  logger.info(
      '[text-parity] deep diagnostic complete params_exact=%s report=%s; '
      'no parameters updated',
      parameter_verification['exact'], report_path,
  )
