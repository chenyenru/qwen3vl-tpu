# Copyright 2025 Google LLC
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

"""Qwen3-VL sampler with image support.

Supports greedy and top-p sampling for both text-only and vision-language
inputs using the Qwen3-VL JAX model.

Usage::

    # Text-only (greedy):
    python -m qwen3vl.sampler \\
        --model_id_or_dir Qwen/Qwen3-VL-4B-Instruct \\
        --prompt "<|im_start|>user\\nWhat is the capital of France?<|im_end|>\\n<|im_start|>assistant\\n"

    # With an image (top-p):
    python -m qwen3vl.sampler \\
        --model_id_or_dir Qwen/Qwen3-VL-4B-Instruct \\
        --prompt "<|im_start|>user\\nWhat is in the image?<|im_end|>\\n<|im_start|>assistant\\n" \\
        --image_url https://fastly.picsum.photos/id/125/200/300.jpg?hmac=yLvRBwUcr6LYWuGaGk05UjiU5vArBo3Idr3ap5tpSxU \\
        --top_p 0.9 --temperature 0.7
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import contextlib
import hashlib
import io
import logging
import os
import threading
import time
from typing import Optional

import flax
from flax import nnx
from flax.nnx import graph
from flax.nnx import statelib
import huggingface_hub
import jax
import jax.numpy as jnp
import numpy as np
from transformers import AutoProcessor
from qwen3vl import diagnostics
from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.utils import encode_batch
from qwen3vl.utils import load_processor
from qwen3vl.utils import normalize_image_rows
from qwen3vl.vision import pad_vision_inputs
from qwen3vl.vision import VisionGridData

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model ID / directory resolution
# ---------------------------------------------------------------------------


def resolve_model_dir(model_id_or_dir: str) -> str:
  """Return a local directory path for the given model ID or local path.

  If ``model_id_or_dir`` is an existing directory it is returned as-is.
  Otherwise it is treated as a HuggingFace Hub repo ID and the snapshot is
  downloaded (or retrieved from the local cache) via ``huggingface_hub``.
  """
  if os.path.isdir(model_id_or_dir):
    return model_id_or_dir
  print(f'Downloading snapshot for "{model_id_or_dir}" from HuggingFace Hub…')
  return huggingface_hub.snapshot_download(model_id_or_dir)


def _log_rollout_stage(stage: str, start: float | None = None, **fields) -> None:
  parts = [
      f'[rollout] proc={jax.process_index()}',
      f'stage={stage}',
  ]
  if start is not None:
    parts.append(f'elapsed_sec={time.perf_counter() - start:.2f}')
  for key, value in fields.items():
    parts.append(f'{key}={value}')
  logger.info(' '.join(parts))


def _block_until_ready(tree) -> None:
  for leaf in jax.tree.leaves(tree):
    block_until_ready = getattr(leaf, 'block_until_ready', None)
    if block_until_ready is not None:
      block_until_ready()
  jax.effects_barrier()


def _start_rollout_heartbeat(
    stage: str,
    start: float,
    *,
    interval_sec: float | None = None,
    **fields,
):
  """Log while a blocking rollout stage is still in progress."""
  if interval_sec is None:
    interval_sec = float(os.environ.get('QWEN3VL_ROLLOUT_HEARTBEAT_SEC', '30'))
  if interval_sec <= 0:
    return lambda: None

  done = threading.Event()

  def _beat() -> None:
    beat = 1
    while not done.wait(interval_sec):
      _log_rollout_stage(
          f'{stage}_heartbeat',
          start,
          beat=beat,
          **fields,
      )
      beat += 1

  threading.Thread(
      target=_beat,
      name=f'rollout-heartbeat-{stage}',
      daemon=True,
  ).start()
  return done.set


def _array_sha256(value) -> str | None:
  if value is None:
    return None
  arr = np.asarray(value)
  return hashlib.sha256(arr.tobytes()).hexdigest()


def _array_shape(value) -> tuple[int, ...] | None:
  if value is None:
    return None
  shape = getattr(value, 'shape', None)
  return tuple(shape) if shape is not None else None


def _tree_shape_summary(tree, *, limit: int = 8) -> str:
  leaves = jax.tree.leaves(tree)
  summaries = []
  for leaf in leaves[:limit]:
    summaries.append(
        f'{_array_shape(leaf)}:{getattr(leaf, "dtype", None)}'
    )
  suffix = '' if len(leaves) <= limit else f',...(+{len(leaves) - limit})'
  return f'leaves={len(leaves)} first=[{",".join(summaries)}{suffix}]'


def _local_device_ids() -> list[str]:
  return [
      str(getattr(device, 'id', getattr(device, 'device_kind', device)))
      for device in jax.local_devices()
  ]


def _named_mesh_from_tree(tree) -> jax.sharding.Mesh | None:
  """Return the parameter mesh, including a one-device rollout mesh."""
  single_device = None
  for leaf in jax.tree.leaves(tree):
    sharding = getattr(leaf, 'sharding', None)
    mesh = getattr(sharding, 'mesh', None)
    if mesh is not None and not mesh.empty:
      return mesh
    device_set = getattr(sharding, 'device_set', ())
    if len(device_set) == 1:
      device = next(iter(device_set))
      if single_device is None:
        single_device = device
      elif single_device != device:
        return None
  if single_device is None:
    return None
  # jax.set_mesh exposes this device to the nested vision/decoder Splash
  # shard_map calls. Without it a scalar lane on TPU 1/2/3 defaults those
  # kernels to TPU 0 and JIT rejects the mixed device sets.
  return jax.sharding.Mesh(
      np.asarray([single_device], dtype=object), ('rollout',)
  )


def _categorical_per_row(
    key: jax.Array, logits: jax.Array
) -> jax.Array:
  """Sample one categorical value from every row of ``logits``."""
  if key.ndim == 1:
    return jax.random.categorical(key, logits, axis=-1)
  if key.ndim == 2:
    return jax.vmap(
        lambda row_key, row_logits: jax.random.categorical(
            row_key, row_logits, axis=-1
        )
    )(key, logits)
  raise ValueError(f'key must have rank 1 or 2; got shape {key.shape}.')


def _fold_in_per_row(key: jax.Array, value: jax.Array) -> jax.Array:
  """Fold one scalar into a shared key or every key in a row-key batch."""
  if key.ndim == 1:
    return jax.random.fold_in(key, value)
  if key.ndim == 2:
    return jax.vmap(lambda row_key: jax.random.fold_in(row_key, value))(key)
  raise ValueError(f'key must have rank 1 or 2; got shape {key.shape}.')


def _in_stable_nucleus(
    probs: jax.Array, sampled_token: jax.Array, top_p: float
) -> jax.Array:
  """Return whether each sampled token belongs to the stable top-p set.

  ``jax.lax.top_k`` is stable by default: equal probabilities retain token-ID
  order.  The probability mass before a candidate in that same ordering is
  therefore the mass of strictly more-probable tokens plus equal-probability
  tokens with a lower ID.  Computing that mass directly avoids sorting the
  entire vocabulary.
  """
  sampled_prob = jnp.take_along_axis(
      probs, sampled_token[:, None], axis=-1
  )[:, 0]
  token_ids = jnp.arange(probs.shape[-1], dtype=sampled_token.dtype)[None, :]
  precedes = (probs > sampled_prob[:, None]) | (
      (probs == sampled_prob[:, None])
      & (token_ids < sampled_token[:, None])
  )
  mass_before = jnp.sum(jnp.where(precedes, probs, 0.0), axis=-1)
  return mass_before <= top_p


# First-token sampling runs eagerly once per rollout chunk.  Keep this helper
# jitted at module scope so the rejection loop is traced once per input
# signature.  ``top_p`` deliberately remains dynamic so this composes with
# the outer jitted decode loop.
@jax.jit
def _sample_unrestricted_top_p(
    scaled_logits: jax.Array,
    probs: jax.Array,
    top_p: float,
    key: jax.Array,
) -> jax.Array:
  """Sample exact top-p without a full-vocabulary ``lax.top_k``.

  A categorical draw from the original distribution, conditioned on lying in
  the nucleus, has exactly the normalized top-p distribution.  Rejection
  sampling implements that conditioning with no sort.  The nucleus contains
  at least ``top_p`` probability mass, so the expected draw count is at most
  ``1 / top_p`` (about 1.053 for the training value 0.95).
  """

  def draw(draw_key: jax.Array) -> tuple[jax.Array, jax.Array]:
    sampled = _categorical_per_row(draw_key, scaled_logits)
    return sampled, _in_stable_nucleus(probs, sampled, top_p)

  sampled, accepted = draw(key)

  def needs_retry(state) -> jax.Array:
    _, _, current_accepted = state
    return jnp.any(~current_accepted)

  def retry(state):
    attempt, current_sampled, current_accepted = state
    retry_key = _fold_in_per_row(key, attempt)
    retry_sampled, retry_accepted = draw(retry_key)
    replace = ~current_accepted & retry_accepted
    return (
        attempt + jnp.int32(1),
        jnp.where(replace, retry_sampled, current_sampled),
        current_accepted | retry_accepted,
    )

  _, sampled, _ = jax.lax.while_loop(
      needs_retry,
      retry,
      (jnp.int32(1), sampled, accepted),
  )
  return sampled


# ---------------------------------------------------------------------------
# Sampling state
# ---------------------------------------------------------------------------


@flax.struct.dataclass
class _SamplingState:
  """Internal state carried through the decode loop."""

  # Current decode step (counts up from 0 after prefill).
  decoding_step: jnp.int32

  # Token buffer: filled left-to-right, prompt first then generated tokens.
  token_buffer: jnp.ndarray  # [B, total_steps]

  # Structural validity of each token-buffer slot.  This must not be inferred
  # from token IDs: a model is allowed to emit the tokenizer's pad ID, and
  # Qwen commonly aliases special-token IDs in ways that make value-based
  # cache masking ambiguous.
  token_valid_mask: jnp.ndarray  # [B, total_steps]

  # 1-D position of the *next* token to generate (all three M-RoPE axes
  # receive the same value for a pure-text token).
  next_position: jnp.ndarray  # [B]

  # Per-layer KV cache.
  cache: dict

  # Whether each sequence has finished (hit EOS or step limit).
  done: jnp.ndarray  # [B]

  # Accumulated logits (None when not requested).
  logits_buffer: jnp.ndarray | None  # [B, total_steps, V]

  # Raw-model log-probability of each sampled token (None when not requested).
  # This deliberately precedes temperature/top-p/top-k sampling transforms so
  # it can be compared directly with a teacher-forced policy forward pass.
  sampled_logprobs_buffer: jnp.ndarray | None  # [B, total_steps]

  # Random key threaded through top-p sampling.
  seed: jax.Array

  # --- static (not traced by JAX) ---
  total_sampling_steps: int = flax.struct.field(pytree_node=False)
  num_input_tokens: int = flax.struct.field(pytree_node=False)
  sampling_mode: str = flax.struct.field(pytree_node=False)
  temperature: float = flax.struct.field(pytree_node=False)
  top_p: float = flax.struct.field(pytree_node=False)
  top_k: int | None = flax.struct.field(pytree_node=False)
  forbidden_token_ids: tuple[int, ...] | None = flax.struct.field(
      pytree_node=False
  )


def _trim_generated_row(
    generated_tokens: np.ndarray,
    generated_valid_mask: np.ndarray,
    eos_tokens: set[int],
) -> tuple[np.ndarray, bool, int]:
  """Trim structural buffer padding and the first stop token.

  Token values are never treated as padding here.  In particular, a pad-ID
  token generated before a stop token remains part of the completion.
  """
  generated_tokens = np.asarray(generated_tokens)
  generated_valid_mask = np.asarray(generated_valid_mask, dtype=bool)
  invalid = np.flatnonzero(~generated_valid_mask)
  cut = int(invalid[0]) if invalid.size else len(generated_tokens)
  terminated = False
  for index, token_id in enumerate(generated_tokens[:cut]):
    if int(token_id) in eos_tokens:
      cut = index
      terminated = True
      break
  return generated_tokens[:cut], terminated, cut


def _stop_token_mask(
    token_ids: jax.Array, eos_ids: jax.Array
) -> jax.Array:
  """Return the per-row stop state for the complete configured stop set."""
  return jnp.isin(token_ids, eos_ids)


def _resolve_sampling_mode(
    *,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
) -> tuple[str, float, int | None]:
  """Normalize common decoding controls and select greedy or sampling mode."""
  if temperature < 0:
    raise ValueError(f'temperature must be non-negative; got {temperature}.')
  if top_p is not None and not 0.0 <= top_p <= 1.0:
    raise ValueError(f'top_p must be in [0, 1]; got {top_p}.')
  if top_k is not None and top_k <= 0:
    top_k = None
  if temperature == 0.0:
    return 'greedy', 1.0, None
  if top_p is None and top_k is None:
    return 'greedy', 1.0, None
  return 'top_p', top_p if top_p is not None else 1.0, top_k


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------


class Qwen3VLSampler:
  """Autoregressive sampler for Qwen3-VL with optional image support.

  Differences from the generic Tunix ``Sampler``:

  * Model call takes ``(input_tokens, positions_3d, pixel_values,
    vision_precomputed, cache, attention_mask)`` — the 3D M-RoPE position
    tensor is computed here using ``get_rope_index``.
  * Vision tokens are injected during prefill; decode steps are text-only.
  """

  def __init__(
      self,
      model: model_lib.Qwen3VL,
      processor: AutoProcessor,
      cache_size: int,
  ):
    self._model_graphdef: graph.NodeDef = nnx.graphdef(model)
    self._model_state: statelib.State = nnx.variables(model)
    self._flattened_model_state = jax.tree.leaves(
        self._model_state, is_leaf=lambda x: isinstance(x, nnx.Variable)
    )
    self._prefill_mesh = _named_mesh_from_tree(self._flattened_model_state)
    self._cache_size = cache_size
    self._config: model_lib.ModelConfig = model.config
    self._processor = processor
    self._tokenizer = processor.tokenizer

    # Prefill used to execute the merged NNX model eagerly once per rollout
    # chunk.  That recreates thousands of JAX/Pallas trace scopes around the
    # vision and decoder Splash shard-maps, so a fixed-shape B=1 rollout paid
    # roughly a minute of tracing/lowering on every image.  Keep one stable
    # top-level JIT, just like decode, and pass parameters dynamically so
    # sync_from_actor() can update weights without rebuilding the callable.
    self._compiled_prefill_model_fn = jax.jit(self._prefill_model_fn)
    self._compiled_decode_fn = jax.jit(self._decode_fn)

  @property
  def _model(self) -> model_lib.Qwen3VL:
    return nnx.merge(self._model_graphdef, self._flattened_model_state)

  @property
  def _dtype(self) -> jnp.dtype:
    return self._flattened_model_state[0].dtype

  # ------------------------------------------------------------------
  # Prefill
  # ------------------------------------------------------------------

  def _prefill_model_fn(
      self,
      params: statelib.State,
      input_ids: jax.Array,
      positions_3d: jax.Array,
      pixel_values: jax.Array | None,
      vision_grid: VisionGridData | None,
      cache,
      attention_mask: jax.Array,
  ):
    """Run one model prefill behind a stable, reusable JIT boundary."""
    model = nnx.merge(self._model_graphdef, params)
    logits, new_cache = model(
        input_ids,
        positions_3d,
        pixel_values,
        vision_grid,
        cache,
        attention_mask,
    )
    # Rollout needs only the distribution following the final prompt token.
    # Keep the slice inside the compiled graph so the full [B, L, V] logits
    # tensor never crosses the JIT boundary and XLA can sink it toward the LM
    # head when profitable.
    return logits[:, -1:, :], new_cache

  def _run_compiled_prefill_model(self, *args):
    """Execute compiled prefill with the host-local rollout mesh active."""
    mesh_context = (
        jax.set_mesh(self._prefill_mesh)
        if self._prefill_mesh is not None
        else contextlib.nullcontext()
    )
    with mesh_context:
      return self._compiled_prefill_model_fn(*args)

  def _prefill(
      self,
      input_ids: np.ndarray,  # [B, L]
      attention_mask: np.ndarray,  # [B, L]
      positions_3d: jax.Array,  # [3, B, L]
      total_sampling_steps: int,
      vision_grid: VisionGridData | None,
      pixel_values: np.ndarray | None,
      sampling_mode: str,
      temperature: float,
      top_p: float,
      top_k: int | None,
      eos_ids: jax.Array,
      forbidden_token_ids: tuple[int, ...] | None,
      seed: jax.Array,
      include_logits: bool,
      include_sampled_logprobs: bool,
  ) -> _SamplingState:
    """Run the prefill pass and initialise the sampling state."""
    prefill_start = time.perf_counter()
    batch_size, seq_len = input_ids.shape
    debug_step = getattr(self, 'debug_step', None)
    debug_outer_chunk = getattr(self, 'debug_outer_chunk', None)
    inner_idx = 0
    num_inner_chunks = 1
    forced_prefill_chunk_size = os.environ.get('QWEN3VL_PREFILL_CHUNK_SIZE')
    chunked_prefill_disabled = (
        os.environ.get('QWEN3VL_DISABLE_CHUNKED_PREFILL', '0') == '1'
    )
    _log_rollout_stage(
        'prefill_start',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        batch=batch_size,
        seq_len=seq_len,
        has_pixels=pixel_values is not None,
        disable_chunked_prefill=chunked_prefill_disabled,
        forced_prefill_chunk_size=forced_prefill_chunk_size,
    )
    if batch_size <= 0:
      raise RuntimeError(f'prefill batch size must be positive, got {batch_size}')

    _log_rollout_stage('prefill_inputs_to_device_start', prefill_start)
    _log_rollout_stage(
        'vision_prefill_device_put_start',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        tokens=_array_shape(input_ids),
        pixels=_array_shape(pixel_values),
        devices=_local_device_ids(),
    )
    input_ids_jax = jnp.array(input_ids)
    attn_mask_jax = jnp.array(attention_mask)

    pixel_values_jax = None
    if pixel_values is not None and self._config.vision_config is not None:
      _log_rollout_stage(
          'vision_pixels_to_device_start',
          prefill_start,
          pixel_shape=getattr(pixel_values, 'shape', None),
      )
      pixel_values_jax = jnp.array(pixel_values).astype(self._dtype)
      _block_until_ready(pixel_values_jax)
      _log_rollout_stage('vision_pixels_to_device_done', prefill_start)
    _block_until_ready((input_ids_jax, attn_mask_jax, positions_3d))
    _log_rollout_stage('prefill_inputs_to_device_done', prefill_start)
    _log_rollout_stage(
        'vision_prefill_device_put_done',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        tokens=_array_shape(input_ids_jax),
        positions=_array_shape(positions_3d),
        pixels=_array_shape(pixel_values_jax),
    )

    pad_id = (
        self._tokenizer.pad_token_id
        if self._tokenizer.pad_token_id is not None
        else self._tokenizer.eos_token_id
    )
    token_buffer = np.full(
        (batch_size, total_sampling_steps), pad_id, dtype=np.int32
    )
    token_buffer[:, :seq_len] = input_ids
    token_buffer_jax = jnp.array(token_buffer)
    token_valid_mask = np.zeros(
        (batch_size, total_sampling_steps), dtype=bool
    )
    token_valid_mask[:, :seq_len] = np.asarray(attention_mask, dtype=bool)
    token_valid_mask_jax = jnp.asarray(token_valid_mask, dtype=jnp.bool_)

    _log_rollout_stage(
        'kv_cache_init_start',
        prefill_start,
        cache_size=self._cache_size,
        dtype=self._dtype,
    )
    cache = self._model.init_cache(batch_size, self._cache_size, self._dtype)
    _block_until_ready(cache)
    _log_rollout_stage('kv_cache_init_done', prefill_start)

    _log_rollout_stage(
        'vision_prefill_prepare_start',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        num_inner_chunks=num_inner_chunks,
        cache=_tree_shape_summary(cache),
        devices=_local_device_ids(),
    )
    grid_cu_seqlens = (
        np.asarray(vision_grid.cu_seqlens).tolist()
        if vision_grid is not None
        else None
    )
    _log_rollout_stage(
        'vision_prefill_prepare_done',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        tokens=_array_shape(input_ids_jax),
        positions=_array_shape(positions_3d),
        pixels=_array_shape(pixel_values_jax),
        grid_cu_seqlens=grid_cu_seqlens,
        cache=_tree_shape_summary(cache),
    )
    logger.info(
        '[rollout] proc=%d stage=vision_prefill_model_start '
        'step=%s outer=%s inner=%d/%d input_tokens=%s positions=%s pixel_values=%s '
        'vision_grid_cos=%s vision_grid_sin=%s '
        'vision_grid_cu_seqlens=%s '
        'vision_grid_pos_embed_idx=%s vision_grid_pos_embed_weights=%s '
        'vision_grid_pos_embed_gather=%s '
        'vision_grid_hashes={cos:%s,sin:%s,cu_seqlens:%s,'
        'pos_embed_idx:%s,pos_embed_weights:%s,pos_embed_gather:%s} '
        'padding_mask=%s cache=%s devices=%s elapsed_sec=%.2f',
        jax.process_index(),
        debug_step,
        debug_outer_chunk,
        inner_idx + 1,
        num_inner_chunks,
        _array_shape(input_ids_jax),
        _array_shape(positions_3d),
        _array_shape(pixel_values_jax),
        _array_shape(vision_grid.cos) if vision_grid is not None else None,
        _array_shape(vision_grid.sin) if vision_grid is not None else None,
        grid_cu_seqlens,
        _array_shape(vision_grid.pos_embed_idx)
        if vision_grid is not None
        else None,
        _array_shape(vision_grid.pos_embed_weights)
        if vision_grid is not None
        else None,
        _array_shape(vision_grid.pos_embed_gather)
        if vision_grid is not None
        else None,
        _array_sha256(vision_grid.cos) if vision_grid is not None else None,
        _array_sha256(vision_grid.sin) if vision_grid is not None else None,
        _array_sha256(vision_grid.cu_seqlens)
        if vision_grid is not None
        else None,
        _array_sha256(vision_grid.pos_embed_idx)
        if vision_grid is not None
        else None,
        _array_sha256(vision_grid.pos_embed_weights)
        if vision_grid is not None
        else None,
        _array_sha256(vision_grid.pos_embed_gather)
        if vision_grid is not None
        else None,
        _array_shape(attn_mask_jax),
        _tree_shape_summary(cache),
        _local_device_ids(),
        time.perf_counter() - prefill_start,
    )
    diagnostics.record_rollout_stage(
        'vision_prefill_model_start',
        elapsed_sec=time.perf_counter() - prefill_start,
        step=debug_step,
        outer_chunk=debug_outer_chunk,
        inner_chunk=f'{inner_idx + 1}/{num_inner_chunks}',
        prompts=batch_size,
        input_tokens_shape=_array_shape(input_ids_jax),
        positions_shape=_array_shape(positions_3d),
        pixel_values_shape=_array_shape(pixel_values_jax),
        vision_grid_cu_seqlens=grid_cu_seqlens,
        vision_grid_cos_shape=(
            _array_shape(vision_grid.cos) if vision_grid is not None else None
        ),
        vision_grid_sin_shape=(
            _array_shape(vision_grid.sin) if vision_grid is not None else None
        ),
        vision_grid_pos_embed_idx_shape=(
            _array_shape(vision_grid.pos_embed_idx)
            if vision_grid is not None else None
        ),
        vision_grid_pos_embed_weights_shape=(
            _array_shape(vision_grid.pos_embed_weights)
            if vision_grid is not None else None
        ),
        vision_grid_pos_embed_gather_shape=(
            _array_shape(vision_grid.pos_embed_gather)
            if vision_grid is not None else None
        ),
        vision_grid_hashes={
            'cos': _array_sha256(vision_grid.cos)
            if vision_grid is not None else None,
            'sin': _array_sha256(vision_grid.sin)
            if vision_grid is not None else None,
            'cu_seqlens': _array_sha256(vision_grid.cu_seqlens)
            if vision_grid is not None else None,
            'pos_embed_idx': _array_sha256(vision_grid.pos_embed_idx)
            if vision_grid is not None else None,
            'pos_embed_weights': _array_sha256(vision_grid.pos_embed_weights)
            if vision_grid is not None else None,
            'pos_embed_gather': _array_sha256(vision_grid.pos_embed_gather)
            if vision_grid is not None else None,
        },
    )
    _log_rollout_stage(
        'vision_prefill_model_dispatch_start',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        tokens=_array_shape(input_ids_jax),
        positions=_array_shape(positions_3d),
        pixels=_array_shape(pixel_values_jax),
    )
    stop_dispatch_heartbeat = _start_rollout_heartbeat(
        'vision_prefill_model_dispatch',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        tokens=_array_shape(input_ids_jax),
        pixels=_array_shape(pixel_values_jax),
    )
    try:
      logits, cache = self._run_compiled_prefill_model(
          self._flattened_model_state,
          input_ids_jax,
          positions_3d,
          pixel_values_jax,
          vision_grid,
          cache,
          attn_mask_jax.astype(jnp.bool_),
      )
    finally:
      stop_dispatch_heartbeat()
    _log_rollout_stage(
        'vision_prefill_model_dispatch_returned',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        logits=_array_shape(logits),
        cache=_tree_shape_summary(cache),
    )
    _log_rollout_stage(
        'vision_prefill_model_block_start',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
    )
    stop_block_heartbeat = _start_rollout_heartbeat(
        'vision_prefill_model_block',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
    )
    try:
      _block_until_ready((logits, cache))
    finally:
      stop_block_heartbeat()
    _log_rollout_stage(
        'vision_prefill_model_block_done',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
    )
    _log_rollout_stage(
        'vision_prefill_cache_update_start',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
        cache=_tree_shape_summary(cache),
    )
    _block_until_ready((logits, cache))
    _log_rollout_stage(
        'vision_prefill_cache_update_done',
        prefill_start,
        step=debug_step,
        outer=debug_outer_chunk,
        inner=f'{inner_idx + 1}/{num_inner_chunks}',
    )
    _log_rollout_stage('vision_prefill_model_done', prefill_start)

    _log_rollout_stage('first_token_sample_start', prefill_start)
    first_token, seed = self._sample_token(
        logits[:, -1:, :],
        sampling_mode,
        temperature,
        top_p,
        top_k,
        forbidden_token_ids,
        seed,
        step=0,
    )
    _block_until_ready(first_token)
    _log_rollout_stage('first_token_sample_done', prefill_start)
    token_buffer_jax = token_buffer_jax.at[:, seq_len].set(first_token)
    token_valid_mask_jax = token_valid_mask_jax.at[:, seq_len].set(True)

    if include_sampled_logprobs:
      first_raw_logps = jax.nn.log_softmax(
          logits[:, -1, :].astype(jnp.float32), axis=-1
      )
      first_sampled_logps = jnp.take_along_axis(
          first_raw_logps, first_token[:, None], axis=-1
      )[:, 0]
      sampled_logprobs_buffer = jnp.zeros(
          (batch_size, total_sampling_steps), dtype=jnp.float32
      )
      sampled_logprobs_buffer = sampled_logprobs_buffer.at[:, seq_len].set(
          first_sampled_logps
      )
    else:
      sampled_logprobs_buffer = None

    next_position = jnp.max(positions_3d[0], axis=-1) + 1  # [B]

    if include_logits:
      logits_buffer = jnp.zeros(
          (batch_size, total_sampling_steps, self._config.vocab_size),
          dtype=jnp.float32,
      )
      logits_buffer = logits_buffer.at[:, seq_len - 1].set(
          logits[:, -1, :].astype(jnp.float32)
      )
    else:
      logits_buffer = None

    done = _stop_token_mask(first_token, eos_ids)

    state = _SamplingState(
        decoding_step=jnp.int32(seq_len),
        token_buffer=token_buffer_jax,
        token_valid_mask=token_valid_mask_jax,
        next_position=next_position,
        cache=cache,
        done=done,
        logits_buffer=logits_buffer,
        sampled_logprobs_buffer=sampled_logprobs_buffer,
        seed=seed,
        total_sampling_steps=total_sampling_steps,
        num_input_tokens=seq_len,
        sampling_mode=sampling_mode,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        forbidden_token_ids=forbidden_token_ids,
    )
    _block_until_ready(state.token_buffer)
    _log_rollout_stage('prefill_done', prefill_start)
    return state

  # ------------------------------------------------------------------
  # Decode loop
  # ------------------------------------------------------------------

  def _decode_fn(
      self,
      params: statelib.State,
      state: _SamplingState,
      eos_ids: jax.Array,
  ) -> _SamplingState:
    """JIT-compiled decode loop (``jax.lax.while_loop``)."""

    def cond(s: _SamplingState) -> jnp.ndarray:
      return (s.decoding_step < s.total_sampling_steps - 1) & jnp.any(~s.done)

    def step(s: _SamplingState) -> _SamplingState:
      return self._decode_step(params, s, eos_ids)

    return jax.lax.while_loop(cond, step, state)

  def _decode_step(
      self,
      params: statelib.State,
      state: _SamplingState,
      eos_ids: jax.Array,
  ) -> _SamplingState:
    """Single autoregressive decode step."""
    batch_size = state.token_buffer.shape[0]
    step = state.decoding_step

    last_token = state.token_buffer[:, step].reshape(batch_size, 1)  # [B, 1]
    pos = state.next_position[:, None]  # [B, 1]
    positions_3d = jnp.stack([pos, pos, pos], axis=0)  # [3, B, 1]

    # KV-cache validity is structural, not a property of the token value.
    # This preserves a legitimately generated token even when its ID equals
    # the tokenizer's pad ID, while still excluding left padding and future
    # buffer slots.
    cache_padding_mask = state.token_valid_mask  # [B, buf]

    model = nnx.merge(self._model_graphdef, params)
    logits, new_cache = model(
        last_token,
        positions_3d,
        None,  # pixel_values
        None,  # vision_precomputed
        state.cache,
        cache_padding_mask,  # gate out left-pad slots in the KV cache
    )

    next_token, new_seed = self._sample_token(
        logits,
        state.sampling_mode,
        state.temperature,
        state.top_p,
        state.top_k,
        state.forbidden_token_ids,
        state.seed,
        step=step,
    )

    new_token_buffer = state.token_buffer.at[:, step + 1].set(next_token)
    new_token_valid_mask = state.token_valid_mask.at[:, step + 1].set(True)
    new_done = state.done | _stop_token_mask(next_token, eos_ids)

    new_logits_buffer = state.logits_buffer
    if state.logits_buffer is not None:
      new_logits_buffer = state.logits_buffer.at[:, step].set(
          logits[:, 0, :].astype(jnp.float32)
      )

    new_sampled_logprobs_buffer = state.sampled_logprobs_buffer
    if state.sampled_logprobs_buffer is not None:
      raw_logps = jax.nn.log_softmax(
          logits[:, 0, :].astype(jnp.float32), axis=-1
      )
      sampled_logps = jnp.take_along_axis(
          raw_logps, next_token[:, None], axis=-1
      )[:, 0]
      new_sampled_logprobs_buffer = (
          state.sampled_logprobs_buffer.at[:, step + 1].set(sampled_logps)
      )

    return _SamplingState(
        decoding_step=step + 1,
        token_buffer=new_token_buffer,
        token_valid_mask=new_token_valid_mask,
        next_position=state.next_position + 1,
        cache=new_cache,
        done=new_done,
        logits_buffer=new_logits_buffer,
        sampled_logprobs_buffer=new_sampled_logprobs_buffer,
        seed=new_seed,
        total_sampling_steps=state.total_sampling_steps,
        num_input_tokens=state.num_input_tokens,
        sampling_mode=state.sampling_mode,
        temperature=state.temperature,
        top_p=state.top_p,
        top_k=state.top_k,
        forbidden_token_ids=state.forbidden_token_ids,
    )

  # ------------------------------------------------------------------
  # Token sampling helpers
  # ------------------------------------------------------------------

  def _sample_token(
      self,
      logits: jnp.ndarray,  # [B, 1, V]
      mode: str,
      temperature: float,
      top_p: float,
      top_k: int | None,
      forbidden_token_ids: tuple[int, ...] | None,
      seed: jax.Array,
      step: int | jnp.ndarray,
  ) -> tuple[jnp.ndarray, jax.Array]:
    """Returns ``(next_token [B], new_seed)``."""
    logits_1d = logits[:, -1, :]  # [B, V]
    if forbidden_token_ids:
      logits_1d = logits_1d.at[:, list(forbidden_token_ids)].set(-jnp.inf)

    if mode == 'greedy':
      return jnp.argmax(logits_1d, axis=-1), seed

    # The normal training path supplies one PRNG key for the whole batch.
    # Standalone pass@k evaluation can instead supply one key per candidate so
    # batching does not change the stable (checkpoint, document, candidate)
    # seed contract.  Keep the scalar-key path unchanged for training.
    if seed.ndim == 1:
      key = jax.random.fold_in(seed, step)
      new_seed = jax.random.fold_in(seed, step + 1)
    elif seed.ndim == 2:
      key = jax.vmap(lambda row_key: jax.random.fold_in(row_key, step))(seed)
      new_seed = jax.vmap(
          lambda row_key: jax.random.fold_in(row_key, step + 1)
      )(seed)
    else:
      raise ValueError(f'seed must have rank 1 or 2; got shape {seed.shape}.')
    scaled_logits = logits_1d.astype(jnp.float32) / temperature
    probs = jax.nn.softmax(scaled_logits, axis=-1)
    if top_k is None or top_k == probs.shape[-1]:
      if top_p >= 1.0:
        return _categorical_per_row(key, scaled_logits), new_seed
      return (
          _sample_unrestricted_top_p(
              scaled_logits,
              probs,
              top_p,
              key,
          ),
          new_seed,
      )
    if top_k > probs.shape[-1]:
      raise ValueError(
          f'top_k ({top_k}) exceeds vocabulary size ({probs.shape[-1]}).'
      )
    k = top_k
    probs_sorted, indices = jax.lax.top_k(probs, k=k)
    cumsum = jnp.cumsum(probs_sorted, axis=-1)
    mask = cumsum - probs_sorted > top_p
    probs_sorted = jnp.where(mask, 0.0, probs_sorted)
    probs_sorted = probs_sorted / jnp.sum(probs_sorted, axis=-1, keepdims=True)
    log_probs = jnp.log(probs_sorted + 1e-10)
    if key.ndim == 1:
      sampled = jax.random.categorical(key, log_probs)
    else:
      sampled = jax.vmap(jax.random.categorical)(key, log_probs)
    next_token = jnp.take_along_axis(indices, sampled[:, None], axis=-1)[:, 0]
    return next_token, new_seed

  # ------------------------------------------------------------------
  # Public interface
  # ------------------------------------------------------------------

  def generate_with_tokens(
      self,
      prompts: str | Sequence[str],
      max_new_tokens: int = 100,
      images=None,
      temperature: float = 1.0,
      top_p: Optional[float] = None,
      top_k: Optional[int] = None,
      eos_tokens: Sequence[int] | None = None,
      forbidden_tokens: Sequence[int] | None = None,
      seed: int = 0,
      row_seeds: Sequence[int] | None = None,
      forced_prompt_length: int | None = None,
      forced_vision_length: int | None = None,
      forced_vision_windows: int | None = None,
      forced_vision_hw: int | None = None,
      return_logprobs: bool = False,
  ):
    """Generate and return both decoded strings and raw token arrays.

    Returns a dict with:
      texts: list[str]                — decoded completions, one per prompt
      prompt_tokens: np.ndarray [B, L_prompt] — left-padded prompt token ids
      completion_tokens: list[np.ndarray]    — per-sample completion tokens,
          trimmed at the first EOS and stripped of pad tokens
      completion_terminated: list[bool]      — whether EOS was observed
      completion_logprobs: list[np.ndarray] | None — raw-model sampled-token
          log-probabilities aligned one-for-one with completion_tokens
      token_buffer: np.ndarray [B, total_steps] — full buffer (prompt + gen)
      prompt_seq_len: int             — left-padded prompt length L_prompt

    If ``forced_prompt_length`` is set, every prompt is padded to exactly
    that length. This is required for multi-host SPMD: without it, each
    JAX process derives its own prompt length from its local data shard
    and compiles a different decode graph, producing "different launch id"
    silent deaths after ~1-10 min. Set to a value large enough to cover
    every prompt + image-pad token count in the batch.
    """
    generate_start = time.perf_counter()
    _log_rollout_stage(
        'generate_with_tokens_start',
        generate_start,
        prompts=1 if isinstance(prompts, str) else len(prompts),
        max_new_tokens=max_new_tokens,
        forced_prompt_length=forced_prompt_length,
    )
    if isinstance(prompts, str):
      prompts = [prompts]
    if not prompts:
      raise ValueError('prompts must contain at least one input.')
    if max_new_tokens < 1:
      raise ValueError(
          f'max_new_tokens must be at least 1; got {max_new_tokens}.'
      )
    if forced_prompt_length is not None and forced_prompt_length < 1:
      raise ValueError(
          'forced_prompt_length must be at least 1; got '
          f'{forced_prompt_length}.'
      )

    sampling_mode, effective_top_p, top_k = _resolve_sampling_mode(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    forbidden_token_ids = tuple(forbidden_tokens) if forbidden_tokens else None
    if row_seeds is None:
      rng = jax.random.PRNGKey(seed)
    else:
      seed_values = np.asarray(row_seeds, dtype=np.uint32)
      if seed_values.shape != (len(prompts),):
        raise ValueError(
            'row_seeds must contain exactly one seed per prompt; got '
            f'{seed_values.shape} for {len(prompts)} prompts.'
        )
      rng = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seed_values))

    eos_id = self._tokenizer.eos_token_id
    eos_ids = jnp.array(eos_tokens if eos_tokens else [eos_id])

    image_lists = normalize_image_rows(images, len(prompts))
    _log_rollout_stage(
        'preprocess_start',
        generate_start,
        prompts=len(prompts),
        has_images=images is not None,
    )
    encode_kwargs = dict(
        vcfg=self._config.vision_config,
        truncation=False,
        padding_side='left',
    )
    if forced_prompt_length is not None:
      # ``padding='max_length'`` plus ``pad_to_multiple_of=128`` rounds a
      # non-multiple forced length upward. That violates the public contract
      # and causes the rollout adapter to report one width while returning
      # another, so an explicitly forced length always wins exactly.
      batch = encode_batch(
          self._processor,
          list(prompts),
          image_lists,
          max_length=forced_prompt_length,
          padding='max_length',
          pad_to_multiple_of=None,
          **encode_kwargs,
      )
    else:
      batch = encode_batch(
          self._processor,
          list(prompts),
          image_lists,
          max_length=self._cache_size,
          pad_to_multiple_of=128,
          **encode_kwargs,
      )
    if (
        forced_prompt_length is not None
        and batch.input_tokens.shape[1] != forced_prompt_length
    ):
      non_padding_lengths = np.asarray(batch.input_mask, dtype=bool).sum(
          axis=1
      ).tolist()
      raise ValueError(
          'Encoded prompt exceeds forced_prompt_length: processor returned '
          f'width {batch.input_tokens.shape[1]} for configured width '
          f'{forced_prompt_length}; non-padding row lengths are '
          f'{non_padding_lengths}. Increase max_prompt_length instead of '
          'silently dropping prompt tokens.'
      )
    _log_rollout_stage(
        'preprocess_done',
        generate_start,
        input_shape=getattr(batch.input_tokens, 'shape', None),
        pixel_shape=getattr(batch.pixel_values, 'shape', None),
    )
    diagnostics.record_rollout_stage(
        'preprocess_done',
        elapsed_sec=time.perf_counter() - generate_start,
        step=getattr(self, 'debug_step', None),
        outer_chunk=getattr(self, 'debug_outer_chunk', None),
        prompts=len(prompts),
        input_tokens_shape=_array_shape(batch.input_tokens),
        pixel_values_shape=_array_shape(batch.pixel_values),
    )

    # Vision SPMD fix: pad the (ragged) vision inputs to fixed shapes so every
    # host compiles the identical vision graph. Without this, an FSDP-sharded
    # rollout deadlocks inside encode_vision -- the vision analogue of the
    # forced_prompt_length problem documented above. See
    # qwen3vl.vision.pad_vision_inputs. Default (None) keeps today's behavior.
    pixel_values_in = batch.pixel_values
    vision_grid_in = batch.vision_grid
    if forced_vision_length is not None and pixel_values_in is not None:
      if forced_vision_windows is None or forced_vision_hw is None:
        raise ValueError(
            'forced_vision_length requires forced_vision_windows and '
            'forced_vision_hw (all three caps must be set together).'
        )
      _log_rollout_stage(
          'vision_pad_start',
          generate_start,
          target_patches=forced_vision_length,
          target_windows=forced_vision_windows,
          target_hw=forced_vision_hw,
      )
      pixel_values_in, vision_grid_in = pad_vision_inputs(
          pixel_values_in,
          vision_grid_in,
          target_patches=forced_vision_length,
          target_windows=forced_vision_windows,
          target_hw=forced_vision_hw,
      )
      _log_rollout_stage(
          'vision_pad_done',
          generate_start,
          pixel_shape=getattr(pixel_values_in, 'shape', None),
      )

    seq_len = batch.input_tokens.shape[1]
    total_sampling_steps = seq_len + max_new_tokens
    if total_sampling_steps > self._cache_size:
      raise ValueError(
          f'seq_len ({seq_len}) + max_new_tokens ({max_new_tokens}) = '
          f'{total_sampling_steps} exceeds cache_size {self._cache_size}.'
      )

    _log_rollout_stage(
        'prefill_call_start',
        generate_start,
        seq_len=seq_len,
        total_sampling_steps=total_sampling_steps,
    )
    state = self._prefill(
        input_ids=batch.input_tokens,
        attention_mask=batch.input_mask,
        positions_3d=jnp.array(batch.positions),
        total_sampling_steps=total_sampling_steps,
        vision_grid=vision_grid_in,
        pixel_values=pixel_values_in,
        sampling_mode=sampling_mode,
        temperature=temperature,
        top_p=effective_top_p,
        top_k=top_k,
        eos_ids=eos_ids,
        forbidden_token_ids=forbidden_token_ids,
        seed=rng,
        include_logits=False,
        include_sampled_logprobs=return_logprobs,
    )
    _log_rollout_stage('prefill_call_done', generate_start)

    _log_rollout_stage('decode_jit_execute_start', generate_start)
    stop_decode_heartbeat = _start_rollout_heartbeat(
        'decode_jit_execute',
        generate_start,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        total_sampling_steps=total_sampling_steps,
    )
    try:
      state = self._compiled_decode_fn(
          self._flattened_model_state, state, eos_ids
      )
      _block_until_ready(state.token_buffer)
    finally:
      stop_decode_heartbeat()
    _log_rollout_stage('decode_jit_execute_done', generate_start)

    pad_id = (
        self._tokenizer.pad_token_id
        if self._tokenizer.pad_token_id is not None
        else eos_id
    )
    _log_rollout_stage('host_transfer_start', generate_start)
    stop_transfer_heartbeat = _start_rollout_heartbeat(
        'host_transfer',
        generate_start,
        token_shape=getattr(state.token_buffer, 'shape', None),
    )
    try:
      token_buffer_np = np.array(state.token_buffer)
      sampled_logprobs_buffer_np = (
          np.array(state.sampled_logprobs_buffer)
          if state.sampled_logprobs_buffer is not None
          else None
      )
      token_valid_mask_np = np.array(state.token_valid_mask, dtype=bool)
    finally:
      stop_transfer_heartbeat()
    _log_rollout_stage(
        'host_transfer_done',
        generate_start,
        token_shape=token_buffer_np.shape,
    )
    eos_set = set(np.array(eos_ids).tolist())

    _log_rollout_stage('text_decode_start', generate_start)
    texts: list[str] = []
    completion_tokens: list[np.ndarray] = []
    completion_logprobs: list[np.ndarray] = []
    completion_terminated: list[bool] = []
    for row, tb in enumerate(token_buffer_np):
      gen = tb[seq_len:]
      gen_valid = token_valid_mask_np[row, seq_len:]
      comp, terminated, cut = _trim_generated_row(
          gen, gen_valid, eos_set
      )
      completion_tokens.append(comp.astype(np.int32))
      if sampled_logprobs_buffer_np is not None:
        completion_logprobs.append(
            sampled_logprobs_buffer_np[row, seq_len:seq_len + cut].astype(
                np.float32
            )
        )
      completion_terminated.append(terminated)
      texts.append(
          self._tokenizer.decode(comp.tolist(), skip_special_tokens=True)
      )
    _log_rollout_stage('text_decode_done', generate_start)

    result = {
        'texts': texts,
        'prompt_tokens': batch.input_tokens.astype(np.int32),
        'completion_tokens': completion_tokens,
        'completion_terminated': completion_terminated,
        'completion_logprobs': (
            completion_logprobs
            if sampled_logprobs_buffer_np is not None
            else None
        ),
        'token_buffer': token_buffer_np.astype(np.int32),
        'prompt_seq_len': int(seq_len),
    }
    _log_rollout_stage('generate_with_tokens_done', generate_start)
    return result

  def __call__(
      self,
      prompts: str | Sequence[str],
      max_new_tokens: int = 100,
      images=None,
      temperature: float = 1.0,
      top_p: Optional[float] = None,
      top_k: Optional[int] = None,
      eos_tokens: Sequence[int] | None = None,
      forbidden_tokens: Sequence[int] | None = None,
      seed: int = 0,
      echo: bool = False,
  ) -> list[str]:
    """Generate decoded strings through the token-preserving implementation."""
    result = self.generate_with_tokens(
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        images=images,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        eos_tokens=eos_tokens,
        forbidden_tokens=forbidden_tokens,
        seed=seed,
    )
    if not echo:
      return result['texts']

    pad_id = (
        self._tokenizer.pad_token_id
        if self._tokenizer.pad_token_id is not None
        else self._tokenizer.eos_token_id
    )
    outputs = []
    for prompt_tokens, completion_tokens in zip(
        result['prompt_tokens'], result['completion_tokens']
    ):
      prompt_tokens = np.asarray(prompt_tokens)
      prompt_tokens = prompt_tokens[prompt_tokens != pad_id]
      echoed = np.concatenate((prompt_tokens, completion_tokens))
      outputs.append(
          self._tokenizer.decode(echoed.tolist(), skip_special_tokens=True)
      )
    return outputs

# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------


def load_sampler(
    model_id_or_dir: str,
    cache_size: int = 512,
    dtype: str = 'bfloat16',
) -> Qwen3VLSampler:
  """Load a Qwen3-VL model and return a ready-to-use ``Qwen3VLSampler``.

  Args:
    model_id_or_dir: HuggingFace repo ID or local checkpoint directory.
    cache_size: KV-cache capacity in tokens.
    dtype: Compute dtype, ``'bfloat16'`` or ``'float32'``.

  Returns:
    A ``Qwen3VLSampler`` instance.
  """
  jax_dtype = jnp.bfloat16 if dtype == 'bfloat16' else jnp.float32
  model_dir = resolve_model_dir(model_id_or_dir)
  config = model_lib.ModelConfig.qwen3vl_4b()

  with jax.default_device(jax.devices()[0]):
    model = params_lib.create_model_from_safe_tensors(
        model_dir, config, mesh=None, dtype=jax_dtype
    )

  processor = load_processor(model_dir)
  return Qwen3VLSampler(model, processor, cache_size=cache_size)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main(
    model_id_or_dir: str = 'Qwen/Qwen3-VL-4B-Instruct',
    prompt: str = '<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n',
    image_url: str | None = None,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_p: float | None = None,
    cache_size: int = 512,
    dtype: str = 'bfloat16',
) -> str:
  """Run the sampler and return the generated text.

  Can be called directly from a Python console::

      from qwen3vl.sampler import main, load_sampler

      # One-shot (reloads model each call):
      print(main('Qwen/Qwen3-VL-4B-Instruct', 'Hello, my name is'))

      # Efficient (reuse loaded sampler):
      sampler = load_sampler('Qwen/Qwen3-VL-4B-Instruct')
      print(sampler(['Hello!', 'Tell me a joke.'], max_new_tokens=80))
  """
  image = None
  if image_url is not None:
    from PIL import Image as PILImage
    import requests

    if os.path.isfile(image_url):
      image = PILImage.open(image_url).convert('RGB')
    else:
      image = PILImage.open(
          io.BytesIO(requests.get(image_url, timeout=30).content)
      ).convert('RGB')

  sampler = load_sampler(model_id_or_dir, cache_size=cache_size, dtype=dtype)
  results = sampler(
      [prompt],
      max_new_tokens=max_new_tokens,
      images=[image] if image is not None else None,
      temperature=temperature,
      top_p=top_p,
  )
  print(f'Prompt : {prompt}')
  print(f'Output : {results[0]}')
  return results[0]


if __name__ == '__main__' and '__file__' in globals():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--model_id_or_dir',
      default='Qwen/Qwen3-VL-4B-Instruct',
      help='HuggingFace repo ID or local checkpoint directory.',
  )
  parser.add_argument(
      '--prompt',
      default=(
          '<|im_start|>user\nWhat is the capital of'
          ' France?<|im_end|>\n<|im_start|>assistant\n'
      ),
      help='Text prompt.',
  )
  parser.add_argument(
      '--image_url',
      default=None,
      help='Path or URL to an image (enables vision-language mode).',
  )
  parser.add_argument(
      '--max_new_tokens',
      type=int,
      default=50,
      help='Maximum tokens to generate.',
  )
  parser.add_argument(
      '--temperature',
      type=float,
      default=1.0,
      help='Sampling temperature (only used with --top_p).',
  )
  parser.add_argument(
      '--top_p',
      type=float,
      default=None,
      help='Top-p threshold.  Omit for greedy decoding.',
  )
  parser.add_argument(
      '--cache_size',
      type=int,
      default=512,
      help='KV-cache size in tokens.',
  )
  parser.add_argument(
      '--dtype',
      choices=['bfloat16', 'float32'],
      default='bfloat16',
      help='Compute dtype.',
  )
  _args = parser.parse_args()
  main(
      model_id_or_dir=_args.model_id_or_dir,
      prompt=_args.prompt,
      image_url=_args.image_url,
      max_new_tokens=_args.max_new_tokens,
      temperature=_args.temperature,
      top_p=_args.top_p,
      cache_size=_args.cache_size,
      dtype=_args.dtype,
  )
