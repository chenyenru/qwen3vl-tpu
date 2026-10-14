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
import io
import logging
import os
import threading
import time
from typing import Any, Optional

import flax
from flax import nnx
from flax.nnx import graph
from flax.nnx import statelib
import jax
import jax.numpy as jnp
import numpy as np
from transformers import AutoProcessor
from qwen3vl import model as model_lib
from qwen3vl import paged_decode
from qwen3vl import params as params_lib
from qwen3vl.utils import encode_batch
from qwen3vl.utils import load_processor
from qwen3vl.utils import normalize_image_rows
from qwen3vl.utils import resolve_model_dir
from qwen3vl.vision import pad_vision_inputs
from qwen3vl.vision import VisionGridData

logger = logging.getLogger(__name__)

# QWEN3VL_PREFILL_ONCE=1: rows of one batch with the same prompt text and the
# same image objects (the generations of a GRPO prompt) are encoded and
# prefilled once; the logits and KV cache are copied to each of them before
# the first token is sampled, so per-row seeds still give distinct samples.
PREFILL_ONCE = os.environ.get('QWEN3VL_PREFILL_ONCE', '0') == '1'


def _shared_prompt_rows(
    prompts: Sequence[str], image_lists: Sequence[Sequence[Any]]
) -> tuple[np.ndarray, np.ndarray] | None:
  """Find rows that repeat one prompt and image objects equally often.

  Returns ``(unique_rows, inverse)``: the first row of each distinct input
  and, for every row, the position of its input in ``unique_rows``. Returns
  None when every row is distinct, or when inputs repeat unequally (then a
  scaled vision target would not bound the distinct images).
  """
  first: dict[tuple[Any, ...], int] = {}
  unique_rows, inverse = [], []
  for row, (prompt, images) in enumerate(zip(prompts, image_lists)):
    key = (prompt, tuple(id(image) for image in images))
    if key not in first:
      first[key] = len(unique_rows)
      unique_rows.append(row)
    inverse.append(first[key])
  if len(unique_rows) == len(inverse):
    return None
  counts = np.bincount(np.asarray(inverse))
  if np.any(counts != counts[0]):
    return None
  return np.asarray(unique_rows, np.int32), np.asarray(inverse, np.int32)


def _scale_vision_target(
    target: tuple[int, int, int], unique: int, rows: int, merge_unit: int = 4
) -> tuple[int, int, int] | None:
  """Shrink a ``rows``-row vision target to ``unique`` equally repeated rows.

  Returns None (no sharing) unless every dimension scales exactly and the
  patch target stays a multiple of the spatial-merge unit (2 x 2 patches).
  """
  patches, windows, hw = target
  if (patches * unique) % rows or (hw * unique) % rows or (
      (windows - 1) * unique) % rows:
    return None
  scaled = (patches * unique // rows, (windows - 1) * unique // rows + 1,
            hw * unique // rows)
  if scaled[0] % merge_unit:
    return None
  return scaled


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


def _host_buffers(state: _SamplingState):
  """(token_buffer, token_valid_mask, sampled_logprobs_buffer|None) on host."""
  return (
      np.array(state.token_buffer),
      np.array(state.token_valid_mask, dtype=bool),
      (
          np.array(state.sampled_logprobs_buffer)
          if state.sampled_logprobs_buffer is not None
          else None
      ),
  )


def _stop_token_mask(
    token_ids: jax.Array, eos_ids: jax.Array
) -> jax.Array:
  """Return the per-row stop state for the complete configured stop set."""
  return jnp.isin(token_ids, eos_ids)


def _ring_compact_size(
    size: int, live: int, min_slots: int, devices: int
) -> int:
  """Smallest halving of ``size`` that holds ``live`` rows, stays >=
  ``min_slots`` and still splits evenly over ``devices`` local chips."""
  while (size % 2 == 0 and size // 2 >= min_slots and live <= size // 2
         and (size // 2) % devices == 0):
    size //= 2
  return size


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
    self._compiled_expand_rows = jax.jit(
        lambda logits, cache, index: (
            logits[index], jax.tree.map(lambda x: x[index], cache)))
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
        last_token_logits_only=True,
    )
    # Rollout needs only the distribution following the final prompt token.
    # Qwen3VL slices the hidden states before its vocabulary projection, so
    # prefill never constructs the full [B, L, V] logits tensor.
    return logits, new_cache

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
      cache_size: int | None = None,
      shared_rows: tuple[np.ndarray, np.ndarray] | None = None,
  ) -> _SamplingState:
    """Run the prefill pass and initialise the sampling state.

    ``cache_size`` overrides the sampler's KV cache length for this batch
    (continuous batching sizes its ring to prompt + max_new_tokens).
    ``shared_rows`` = (unique_rows, inverse) from ``_shared_prompt_rows``:
    the model runs on ``unique_rows`` only (``pixel_values``/``vision_grid``
    hold just their images) and its logits and cache are copied to every row.
    """
    prefill_start = time.perf_counter()
    batch_size, seq_len = input_ids.shape
    if batch_size <= 0:
      raise RuntimeError(f'prefill batch size must be positive, got {batch_size}')

    input_ids_jax = jnp.array(input_ids)
    attn_mask_jax = jnp.array(attention_mask)

    pixel_values_jax = None
    if pixel_values is not None and self._config.vision_config is not None:
      pixel_values_jax = jnp.array(pixel_values).astype(self._dtype)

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

    model_ids, model_mask, model_positions = (
        input_ids_jax, attn_mask_jax, positions_3d)
    if shared_rows is not None:
      unique_rows = jnp.asarray(shared_rows[0])
      model_ids = input_ids_jax[unique_rows]
      model_mask = attn_mask_jax[unique_rows]
      model_positions = positions_3d[:, unique_rows]
    cache = self._model.init_cache(
        int(model_ids.shape[0]), cache_size or self._cache_size, self._dtype)

    stop_prefill_heartbeat = _start_rollout_heartbeat(
        'prefill_jit_execute',
        prefill_start,
        batch=batch_size,
        seq_len=seq_len,
        has_pixels=pixel_values_jax is not None,
    )
    try:
      logits, cache = self._run_compiled_prefill_model(
          self._flattened_model_state,
          model_ids,
          model_positions,
          pixel_values_jax,
          vision_grid,
          cache,
          model_mask.astype(jnp.bool_),
      )
      if shared_rows is not None:
        logits, cache = self._compiled_expand_rows(
            logits, cache, jnp.asarray(shared_rows[1]))
      _block_until_ready((logits, cache))
    finally:
      stop_prefill_heartbeat()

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
    _log_rollout_stage(
        'prefill_done', prefill_start, batch=batch_size, seq_len=seq_len
    )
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
      # ``step`` is a scalar, or one step per row (continuous batching: each
      # row counts its own steps so its key chain does not depend on when it
      # was admitted).
      row_step = jnp.broadcast_to(jnp.asarray(step), seed.shape[:1])
      key = jax.vmap(jax.random.fold_in)(seed, row_step)
      new_seed = jax.vmap(jax.random.fold_in)(seed, row_step + 1)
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
    pending = self._start_generation(
        prompts=prompts, max_new_tokens=max_new_tokens, images=images,
        temperature=temperature, top_p=top_p, top_k=top_k,
        eos_tokens=eos_tokens, forbidden_tokens=forbidden_tokens, seed=seed,
        row_seeds=row_seeds, forced_prompt_length=forced_prompt_length,
        forced_vision_length=forced_vision_length,
        forced_vision_windows=forced_vision_windows,
        forced_vision_hw=forced_vision_hw, return_logprobs=return_logprobs,
    )
    state = self._decode_to_end(pending)
    return self._finish_generation(pending, *_host_buffers(state))

  def _start_generation(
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
      cache_size: int | None = None,
  ) -> dict[str, Any]:
    """Encode, pad and prefill one batch; returns the pending generation."""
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
    shared_rows = (
        _shared_prompt_rows(prompts, image_lists)
        if PREFILL_ONCE and not paged_decode.ENABLED else None
    )
    if shared_rows is not None and forced_vision_length is not None and any(
        image_lists):
      scaled = _scale_vision_target(
          (forced_vision_length, forced_vision_windows, forced_vision_hw),
          len(shared_rows[0]), len(prompts),
          merge_unit=self._config.vision_config.spatial_merge_size ** 2)
      if scaled is None:
        shared_rows = None
      else:
        forced_vision_length, forced_vision_windows, forced_vision_hw = scaled
    all_prompts = prompts
    if shared_rows is not None:
      prompts = [prompts[row] for row in shared_rows[0]]
      image_lists = [image_lists[row] for row in shared_rows[0]]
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
      pixel_values_in, vision_grid_in = pad_vision_inputs(
          pixel_values_in,
          vision_grid_in,
          target_patches=forced_vision_length,
          target_windows=forced_vision_windows,
          target_hw=forced_vision_hw,
      )

    if shared_rows is not None:
      # Every row's tokens, mask and positions; the model sees unique rows.
      inverse = shared_rows[1]
      batch = batch.replace(
          input_tokens=np.asarray(batch.input_tokens)[inverse],
          input_mask=np.asarray(batch.input_mask)[inverse],
          completion_mask=np.asarray(batch.completion_mask)[inverse],
          positions=np.asarray(batch.positions)[:, inverse],
      )
      prompts = all_prompts
    seq_len = batch.input_tokens.shape[1]
    total_sampling_steps = seq_len + max_new_tokens
    cache_size = cache_size or self._cache_size
    if total_sampling_steps > cache_size:
      raise ValueError(
          f'seq_len ({seq_len}) + max_new_tokens ({max_new_tokens}) = '
          f'{total_sampling_steps} exceeds cache_size {cache_size}.'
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
        cache_size=cache_size,
        shared_rows=shared_rows,
    )

    return dict(
        batch=batch, state=state, eos_ids=eos_ids, seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        total_sampling_steps=total_sampling_steps,
        generate_start=generate_start,
    )

  def _decode_to_end(self, pending: dict[str, Any]) -> _SamplingState:
    """Run the compiled decode loop of one pending generation to the end."""
    state = pending['state']
    eos_ids = pending['eos_ids']
    seq_len = pending['seq_len']
    max_new_tokens = pending['max_new_tokens']
    total_sampling_steps = pending['total_sampling_steps']
    generate_start = pending['generate_start']
    stop_decode_heartbeat = _start_rollout_heartbeat(
        'decode_jit_execute',
        generate_start,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        total_sampling_steps=total_sampling_steps,
    )
    # The paged decode kernel runs under shard_map, which needs the host-local
    # rollout mesh (as prefill does); the dense path keeps its original
    # mesh-free compilation.
    decode_mesh_context = (
        jax.set_mesh(self._prefill_mesh)
        if paged_decode.ENABLED and self._prefill_mesh is not None
        else contextlib.nullcontext()
    )
    try:
      with decode_mesh_context:
        state = self._compiled_decode_fn(
            self._flattened_model_state, state, eos_ids
        )
      _block_until_ready(state.token_buffer)
    finally:
      stop_decode_heartbeat()
    _log_rollout_stage(
        'decode_done',
        generate_start,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
    )

    return state

  def _finish_generation(
      self,
      pending: dict[str, Any],
      token_buffer_np: np.ndarray,
      token_valid_mask_np: np.ndarray,
      sampled_logprobs_buffer_np: np.ndarray | None,
  ) -> dict[str, Any]:
    """Trim every row at its stop token and decode the completion texts."""
    batch = pending['batch']
    eos_ids = pending['eos_ids']
    seq_len = pending['seq_len']
    generate_start = pending['generate_start']
    eos_set = set(np.array(eos_ids).tolist())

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

  # ------------------------------------------------------------------
  # Grouped decode: survivors of several batches share one batch
  # ------------------------------------------------------------------

  def _decode_until_fn(
      self,
      params: statelib.State,
      state: _SamplingState,
      eos_ids: jax.Array,
      bound: jax.Array,
  ) -> _SamplingState:
    """The decode loop, stopped at decoding_step == bound (a traced scalar)."""

    def cond(s: _SamplingState) -> jnp.ndarray:
      return (
          (s.decoding_step < s.total_sampling_steps - 1)
          & jnp.any(~s.done)
          & (s.decoding_step < bound)
      )

    def step(s: _SamplingState) -> _SamplingState:
      return self._decode_step(params, s, eos_ids)

    return jax.lax.while_loop(cond, step, state)

  def _merge_states(
      self,
      into: _SamplingState,
      other: _SamplingState,
      take: np.ndarray,
      src: np.ndarray,
  ) -> _SamplingState:
    """``into`` with row i replaced by row src[i] of ``other`` where take[i].

    One small program per array (each KV-cache layer separately): the arrays
    are batch-sharded over the local chips, so a row gather all-gathers its
    operand, which for the whole cache tree at once needs ~68 GB per chip.
    Each output keeps its input's sharding and reuses its (donated) buffer.
    """
    take = jnp.asarray(take)
    src = jnp.asarray(src, jnp.int32)
    cache = self.__dict__.setdefault('_merge_pick_fns', {})

    def pick(a, b):
      if a is None:
        return None
      key = (a.sharding, a.ndim)
      if key not in cache:
        def fn(a, b, take, src):
          mask = take.reshape((-1,) + (1,) * (a.ndim - 1))
          return jnp.where(mask, jnp.take(b, src, axis=0), a)
        cache[key] = jax.jit(fn, donate_argnums=(0,), out_shardings=a.sharding)
      return cache[key](a, b, take, src)

    return into.replace(
        token_buffer=pick(into.token_buffer, other.token_buffer),
        token_valid_mask=pick(into.token_valid_mask, other.token_valid_mask),
        next_position=pick(into.next_position, other.next_position),
        cache=jax.tree.map(pick, into.cache, other.cache),
        done=pick(into.done, other.done),
        sampled_logprobs_buffer=pick(
            into.sampled_logprobs_buffer, other.sampled_logprobs_buffer
        ),
        seed=pick(into.seed, other.seed),
    )

  def _decode_group(
      self,
      states: list[_SamplingState],
      eos_ids: jax.Array,
      segment_steps: int = 256,
  ) -> tuple[dict[tuple[int, int], tuple[Any, ...]], int, int]:
    """Decode equal-shape states jointly; returns per-(state, row) host buffers.

    The result maps (state index, row) to that row's (token_buffer,
    token_valid_mask, sampled_logprobs|None) host rows, plus the merge count
    and the last decode step.
    """
    batch_size = states[0].token_buffer.shape[0]
    total = states[0].total_sampling_steps
    if any(s.seed.ndim != 2 for s in states):
      raise ValueError('Grouped decode needs per-row sampling keys.')
    if paged_decode.ENABLED:
      raise ValueError(
          'Grouped decode supports the dense KV cache only (paged decode needs '
          'its shard_map mesh and has a different cache layout).'
      )
    if not hasattr(self, '_compiled_decode_until_fn'):
      self._compiled_decode_until_fn = jax.jit(self._decode_until_fn)
    # live: [state, owners]; owners[row] = (state index, row) or None (filler).
    live = [
        [state, [(g, row) for row in range(batch_size)]]
        for g, state in enumerate(states)
    ]
    states.clear()  # live owns the device states (and their KV caches) now
    final: dict[tuple[int, int], tuple[Any, ...]] = {}
    merges = 0

    def harvest(state, owners, rows):
      buffers = _host_buffers(state)
      for row in rows:
        if owners[row] is not None:
          final[owners[row]] = tuple(
              None if b is None else b[row] for b in buffers
          )

    step = int(live[0][0].decoding_step)
    while live:
      bound = jnp.int32(min(step + segment_steps, total - 1))
      for entry in live:
        entry[0] = self._compiled_decode_until_fn(
            self._flattened_model_state, entry[0], eos_ids, bound
        )
      step = int(bound)
      still = []
      for state, owners in live:
        done = np.asarray(state.done)
        if done.all() or int(state.decoding_step) >= total - 1:
          harvest(state, owners, range(batch_size))
        else:
          still.append([state, owners])
      # Rebind without keeping aliases: `still` and the loop variables would
      # otherwise hold a merged-away batch (its whole KV cache) through the
      # next segment.
      live, still = still, None
      state = owners = done = None
      while len(live) >= 2:
        live.sort(key=lambda entry: int(np.sum(~np.asarray(entry[0].done))))
        (a, a_owners), (b, b_owners) = live[0], live[1]
        a_done, b_done = np.asarray(a.done), np.asarray(b.done)
        free = [i for i in range(batch_size) if a_done[i]]
        moving = [i for i in range(batch_size) if not b_done[i]]
        if len(moving) > len(free):
          break
        # a's finished slots receive b's unfinished rows.
        take = np.zeros(batch_size, bool)
        src = np.zeros(batch_size, np.int32)
        merged_owners = [
            None if a_done[i] else a_owners[i] for i in range(batch_size)
        ]
        for slot, row in zip(free, moving):
          take[slot], src[slot] = True, row
          merged_owners[slot] = b_owners[row]
        harvest(a, a_owners, free)
        harvest(b, b_owners, [i for i in range(batch_size) if b_done[i]])
        merged = self._merge_states(a, b, take, src)
        del a, b
        live = [[merged, merged_owners]] + live[2:]
        merges += 1
    return final, merges, step

  def generate_group_with_tokens(
      self,
      requests: Sequence[dict[str, Any]],
      segment_steps: int = 256,
  ) -> list[dict[str, Any]]:
    """generate_with_tokens for several equal-shape batches, decoded jointly.

    Every batch is prefilled, then all batches decode in lockstep segments of
    ``segment_steps``. Whenever two live batches together hold at most one
    batch of unfinished rows, those rows continue as one batch (they share
    the cache cursor, so the shared KV write still applies) and the other
    batch's decode work disappears. Each request needs ``row_seeds``: with
    per-row keys a row's samples do not depend on which rows share its batch,
    so the result equals generating each request alone with the same seeds.
    """
    if not requests:
      return []
    if any(r.get('row_seeds') is None for r in requests):
      raise ValueError('Grouped decode needs row_seeds for every request.')
    group_start = time.perf_counter()
    pendings = [self._start_generation(**r) for r in requests]
    first = pendings[0]
    batch_size = first['state'].token_buffer.shape[0]
    statics = lambda st: (st.sampling_mode, st.temperature, st.top_p,
                          st.top_k, st.forbidden_token_ids)
    for p in pendings[1:]:
      if (p['state'].token_buffer.shape != first['state'].token_buffer.shape
          or p['seq_len'] != first['seq_len']
          or p['state'].logits_buffer is not None):
        raise ValueError('Grouped decode needs equal-shape batches.')
      # Merged rows decode with one stop set and one sampling policy.
      if (statics(p['state']) != statics(first['state'])
          or not np.array_equal(np.asarray(p['eos_ids']),
                                np.asarray(first['eos_ids']))):
        raise ValueError(
            'Grouped decode needs identical stop tokens and sampling settings.'
        )
    eos_ids = first['eos_ids']
    states = [p.pop('state') for p in pendings]
    stop_heartbeat = _start_rollout_heartbeat(
        'group_decode_jit_execute', group_start, batches=len(requests),
        seq_len=first['seq_len'], max_new_tokens=first['max_new_tokens'],
    )
    try:
      final, merges, step = self._decode_group(states, eos_ids, segment_steps)
    finally:
      stop_heartbeat()
    _log_rollout_stage(
        'group_decode_done', group_start, batches=len(requests),
        merges=merges, last_step=step,
    )
    results = []
    for g, p in enumerate(pendings):
      rows = [final[(g, row)] for row in range(batch_size)]
      results.append(self._finish_generation(
          p,
          np.stack([r[0] for r in rows]),
          np.stack([r[1] for r in rows]),
          None if rows[0][2] is None else np.stack([r[2] for r in rows]),
      ))
    return results

  # ------------------------------------------------------------------
  # Continuous batching: a pool of slots over a ring KV cache
  # ------------------------------------------------------------------
  #
  # Every slot row of the pool shares one write cursor, so the single-slice
  # shared KV write still applies: the cursor is the absolute decode step t
  # modulo the cache length C, and slot row r holds its token with local index
  # i at ring slot (offset[r] + i) mod C. A row needs at most C slots
  # (prompt + max_new_tokens <= cache size), so it never overwrites itself.
  # Attention ignores slot order; the validity mask alone selects the row's
  # tokens (decode_validity_mask_only). Rows are admitted in groups after a
  # normal prefill whose slot axis is rotated into place; finished rows are
  # frozen, harvested at segment ends and their slot rows reused.

  _RING_SLOT_FIELDS = ('token_buffer', 'token_valid_mask',
                       'sampled_logprobs_buffer')

  def _ring_decode_step(
      self,
      params: statelib.State,
      state: _SamplingState,
      eos_ids: jax.Array,
      row_offset: jax.Array,
  ) -> _SamplingState:
    """One decode step of every slot row at ring cursor decoding_step % C."""
    batch_size, ring = state.token_buffer.shape
    t = state.decoding_step
    slot = t % ring
    next_slot = (t + 1) % ring
    last_token = jax.lax.dynamic_slice_in_dim(
        state.token_buffer, slot, 1, axis=1)  # [B, 1]
    pos = state.next_position[:, None]
    positions_3d = jnp.stack([pos, pos, pos], axis=0)
    cursor = jnp.full((batch_size,), slot, jnp.int32)
    cache = {name: dict(layer, end_index=cursor)
             for name, layer in state.cache.items()}
    model = nnx.merge(self._model_graphdef, params)
    logits, new_cache = model(
        last_token, positions_3d, None, None, cache, state.token_valid_mask,
        decode_validity_mask_only=True,
    )
    live = ~state.done
    # Free and finished slot rows compute garbage; keep it finite.
    logits = jnp.where(live[:, None, None], logits, 0.0)
    # Local index of the token being consumed: the same step value the row
    # would see if it were decoded alone (prefill leaves decoding_step at the
    # prompt length), so its per-row key chain is unchanged.
    local_step = t - row_offset
    next_token, new_seed = self._sample_token(
        logits, state.sampling_mode, state.temperature, state.top_p,
        state.top_k, state.forbidden_token_ids, state.seed, step=local_step,
    )

    def put(buf, value):
      old = jax.lax.dynamic_slice_in_dim(buf, next_slot, 1, axis=1)[:, 0]
      new = jnp.where(live, value.astype(buf.dtype), old)
      return jax.lax.dynamic_update_slice_in_dim(
          buf, new[:, None], next_slot, axis=1)

    sampled_logprobs_buffer = state.sampled_logprobs_buffer
    if sampled_logprobs_buffer is not None:
      raw_logps = jax.nn.log_softmax(logits[:, 0, :].astype(jnp.float32), -1)
      sampled_logprobs_buffer = put(
          sampled_logprobs_buffer,
          jnp.take_along_axis(raw_logps, next_token[:, None], axis=-1)[:, 0])
    # The token just sampled has local index local_step + 1; a row stops after
    # its stop token or after local index total_sampling_steps - 1, exactly
    # where the batch decode loop stops.
    new_done = state.done | (live & (
        _stop_token_mask(next_token, eos_ids)
        | (local_step + 1 >= state.total_sampling_steps - 1)))
    return state.replace(
        decoding_step=t + 1,
        token_buffer=put(state.token_buffer, next_token),
        token_valid_mask=put(state.token_valid_mask, jnp.ones_like(live)),
        next_position=state.next_position + 1,
        cache=new_cache,
        done=new_done,
        sampled_logprobs_buffer=sampled_logprobs_buffer,
        seed=new_seed,
    )

  def _ring_decode_until_fn(
      self,
      params: statelib.State,
      state: _SamplingState,
      eos_ids: jax.Array,
      row_offset: jax.Array,
      bound: jax.Array,
  ) -> _SamplingState:
    """Ring decode loop until absolute step ``bound`` or no live row."""

    def cond(s: _SamplingState) -> jnp.ndarray:
      return (s.decoding_step < bound) & jnp.any(~s.done)

    def step(s: _SamplingState) -> _SamplingState:
      return self._ring_decode_step(params, s, eos_ids, row_offset)

    return jax.lax.while_loop(cond, step, state)

  def _ring_array_fn(self, key, build):
    fns = self.__dict__.setdefault('_ring_array_fns', {})
    if key not in fns:
      fns[key] = build()
    return fns[key]

  @staticmethod
  def _ring_out_sharding(x: jax.Array):
    """Pin multi-device layouts (the KV cache, and every array once a decode
    has run); leave single-device (uncommitted) arrays to the next jit, as a
    fresh prefill state does. Committing the small per-row arrays replicated
    instead cost ~28 ms per decode step on v5p (analysis/cb-bench try1)."""
    return x.sharding if len(x.sharding.device_set) > 1 else None

  @staticmethod
  def _ring_length(state: _SamplingState) -> int:
    """KV cache (ring) length of a dense sampling state."""
    return int(next(iter(state.cache.values()))['k'].shape[1])

  def _ring_empty_pool(
      self, template: _SamplingState, slots: int
  ) -> _SamplingState:
    """An all-free pool of ``slots`` rows shaped and laid out like template."""
    ring = self._ring_length(template)

    def empty(x, slot_axis):
      if x is None:
        return None
      shape = (slots, ring) + x.shape[2:] if slot_axis else (slots,) + x.shape[1:]
      sharding = self._ring_out_sharding(x)
      if sharding is None:
        return jnp.zeros(shape, x.dtype)
      fn = self._ring_array_fn(
          ('empty', shape, x.dtype, sharding),
          lambda: jax.jit(lambda: jnp.zeros(shape, x.dtype),
                          out_shardings=sharding))
      return fn()

    return template.replace(
        decoding_step=jnp.int32(0),
        token_buffer=empty(template.token_buffer, True),
        token_valid_mask=empty(template.token_valid_mask, True),
        next_position=empty(template.next_position, False),
        cache=jax.tree.map(lambda x: empty(x, x.ndim >= 2), template.cache),
        done=jnp.ones((slots,), jnp.bool_),
        sampled_logprobs_buffer=empty(template.sampled_logprobs_buffer, True),
        seed=empty(template.seed, False),
    )

  def _ring_admit(
      self,
      pool: _SamplingState,
      new: _SamplingState,
      take: np.ndarray,
      src: np.ndarray,
      shift: int,
  ) -> _SamplingState:
    """``pool`` with slot row i := row src[i] of ``new`` (rotated) where take[i].

    ``new`` is a fresh prefill state (local index == slot index); rotating its
    slot axis by ``shift`` puts local index i at ring slot (i + shift) mod C.
    One small program per array, like _merge_states (the pool is batch-sharded
    over the local chips, so whole-tree gathers would not fit).
    """
    ring = self._ring_length(pool)
    take = jnp.asarray(take)
    src = jnp.asarray(src, jnp.int32)
    shift = jnp.int32(shift)

    def admit(a, b, slot_axis):
      if a is None:
        return None
      out_sharding = self._ring_out_sharding(a)
      key = ('admit', a.shape, a.dtype, out_sharding, b.shape, slot_axis)

      def build():
        def fn(a, b, take, src, shift):
          if slot_axis:
            if b.shape[1] < ring:
              b = jnp.pad(b, [(0, 0), (0, ring - b.shape[1])]
                          + [(0, 0)] * (b.ndim - 2))
            b = jnp.roll(b, shift, axis=1)
          mask = take.reshape((-1,) + (1,) * (a.ndim - 1))
          return jnp.where(mask, jnp.take(b, src, axis=0).astype(a.dtype), a)
        return jax.jit(fn, donate_argnums=(0,), out_shardings=out_sharding)

      return self._ring_array_fn(key, build)(a, b, take, src, shift)

    cache = {
        name: {
            'k': admit(layer['k'], new.cache[name]['k'], True),
            'v': admit(layer['v'], new.cache[name]['v'], True),
            'end_index': layer['end_index'],
        }
        for name, layer in pool.cache.items()
    }
    return pool.replace(
        token_buffer=admit(pool.token_buffer, new.token_buffer, True),
        token_valid_mask=admit(pool.token_valid_mask, new.token_valid_mask,
                               True),
        next_position=admit(pool.next_position, new.next_position, False),
        cache=cache,
        done=admit(pool.done, new.done, False),
        sampled_logprobs_buffer=admit(pool.sampled_logprobs_buffer,
                                      new.sampled_logprobs_buffer, True),
        seed=admit(pool.seed, new.seed, False),
    )

  def _ring_compact(
      self, pool: _SamplingState, index: np.ndarray
  ) -> _SamplingState:
    """A smaller pool holding slot rows ``index`` of ``pool``, in that order."""
    index = jnp.asarray(index, jnp.int32)
    rows = int(index.shape[0])

    def pick(a):
      if a is None:
        return None
      sharding = self._ring_out_sharding(a)
      key = ('compact', a.shape, a.dtype, sharding, rows)
      fn = self._ring_array_fn(key, lambda: jax.jit(
          lambda a, i: jnp.take(a, i, axis=0), out_shardings=sharding))
      return fn(a, index)

    cache = {
        name: {'k': pick(layer['k']), 'v': pick(layer['v']),
               'end_index': layer['end_index'][:rows]}
        for name, layer in pool.cache.items()
    }
    return pool.replace(
        token_buffer=pick(pool.token_buffer),
        token_valid_mask=pick(pool.token_valid_mask),
        next_position=pick(pool.next_position),
        cache=cache,
        done=pick(pool.done),
        sampled_logprobs_buffer=pick(pool.sampled_logprobs_buffer),
        seed=pick(pool.seed),
    )

  def _decode_continuous(
      self,
      start_group,
      num_groups: int,
      slots: int,
      segment_steps: int = 32,
      min_slots: int | None = None,
  ) -> tuple[dict[tuple[int, int], tuple[Any, ...]], dict[int, dict], dict]:
    """Continuously batched decode of ``num_groups`` admission groups.

    ``start_group(g)`` encodes and prefills group g (a _start_generation
    result). Returns per-(group, row) host buffers in local layout (length
    total_sampling_steps, as the batch decode returns them), the pending
    dicts (without states) and counters.
    """
    if paged_decode.ENABLED:
      raise ValueError('Continuous batching supports the dense KV cache only.')
    if not hasattr(self, '_compiled_ring_decode_until_fn'):
      self._compiled_ring_decode_until_fn = jax.jit(self._ring_decode_until_fn)
    ring = None
    min_slots = slots if min_slots is None else min_slots
    if segment_steps < 1 or slots < 1 or not 0 < min_slots <= slots:
      raise ValueError(
          f'Need segment_steps >= 1 and 0 < min_slots <= slots; got '
          f'segment_steps={segment_steps}, slots={slots}, '
          f'min_slots={min_slots}.')
    queue = list(range(num_groups))
    pendings: dict[int, dict] = {}
    final: dict[tuple[int, int], tuple[Any, ...]] = {}
    pool = None
    owners: list[tuple[int, int] | None] = []
    offsets = np.zeros(0, np.int64)
    first = None
    stats = dict(admissions=0, compactions=0, segments=0, steps=0,
                 prefill_sec=0.0, decode_sec=0.0,
                 # Diagnostics of the tail: decode step of each admission and
                 # [steps, seconds] spent at each pool size.
                 admit_steps=[], by_pool={})

    def statics(p, st):
      return (st.sampling_mode, st.temperature, st.top_p, st.top_k,
              st.forbidden_token_ids, p['seq_len'], st.total_sampling_steps,
              st.logits_buffer is None, st.sampled_logprobs_buffer is None,
              tuple(np.asarray(p['eos_ids']).tolist()))

    def harvest(rows):
      buffers = _host_buffers(pool)
      for i in rows:
        g, row = owners[i]
        shift = int(offsets[i] % ring)
        total = pendings[g]['total_sampling_steps']
        final[(g, row)] = tuple(
            None if b is None else np.roll(b[i], -shift, axis=0)[:total]
            for b in buffers)
        owners[i] = None

    while True:
      # Admit whole groups while they fit.
      while queue:
        free = [i for i in range(len(owners)) if owners[i] is None]
        if pool is not None and len(free) < first['rows']:
          break
        g = queue.pop(0)
        started = time.perf_counter()
        pending = start_group(g)
        new = pending.pop('state')
        if new.seed.ndim != 2:
          raise ValueError('Continuous batching needs per-row sampling keys.')
        if ring is None:
          ring = self._ring_length(new)
        if (self._ring_length(new) != ring
            or pending['total_sampling_steps'] > ring):
          raise ValueError(
              'Every group needs the same ring length, holding all of its '
              'rows\' slots.')
        if first is None:
          rows = new.token_buffer.shape[0]
          # Pool sizes (slots, every halving down to min_slots) are batch
          # dimensions of arrays sharded like the prefill cache over the
          # local chips; they must split evenly across them.
          devices = len(new.cache[next(iter(new.cache))]['k'].sharding.device_set)
          if slots % rows:
            raise ValueError('slots must be a multiple of the admission size.')
          if slots % devices or min_slots % devices:
            raise ValueError(
                f'slots ({slots}) and min_slots ({min_slots}) must be '
                f'multiples of the {devices} local devices.')
          # Keep only what later groups are checked against (not this
          # group's arrays: its whole KV cache would stay alive).
          first = dict(rows=rows, devices=devices, eos_ids=pending['eos_ids'],
                       key=(statics(pending, new), new.token_buffer.shape))
          pool = self._ring_empty_pool(new, slots)
          owners = [None] * slots
          offsets = np.zeros(slots, np.int64)
          free = list(range(slots))
        elif (statics(pending, new), new.token_buffer.shape) != first['key']:
          raise ValueError(
              'Continuous batching needs equal-shape groups with identical '
              'stop tokens and sampling settings.')
        rows = new.token_buffer.shape[0]
        t = int(pool.decoding_step)
        seq_len = pending['seq_len']
        if seq_len >= pending['total_sampling_steps'] - 1:
          # max_new_tokens == 1: the prefill token is the whole completion.
          new = new.replace(done=jnp.ones_like(new.done))
        take = np.zeros(len(owners), bool)
        src = np.zeros(len(owners), np.int32)
        for row, slot in enumerate(free[:rows]):
          take[slot], src[slot] = True, row
          owners[slot] = (g, row)
          # Local index seq_len (the first sampled token) sits at slot t % C,
          # which the next decode step consumes.
          offsets[slot] = t - seq_len
        pool = self._ring_admit(pool, new, take, src, (t - seq_len) % ring)
        stats['admit_steps'].append(t)
        del new
        pendings[g] = pending
        stats['admissions'] += 1
        _block_until_ready(pool.done)
        stats['prefill_sec'] += time.perf_counter() - started
      if pool is None or all(o is None for o in owners):
        break
      started = time.perf_counter()
      t = int(pool.decoding_step)
      pool = self._compiled_ring_decode_until_fn(
          self._flattened_model_state, pool, first['eos_ids'],
          jnp.asarray(offsets, jnp.int32), jnp.int32(t + segment_steps))
      done = np.asarray(pool.done)
      elapsed = time.perf_counter() - started
      stats['decode_sec'] += elapsed
      stats['segments'] += 1
      stats['steps'] += int(pool.decoding_step) - t
      at_size = stats['by_pool'].setdefault(len(owners), [0, 0.0])
      at_size[0] += int(pool.decoding_step) - t
      at_size[1] = round(at_size[1] + elapsed, 2)
      finished = [i for i, o in enumerate(owners) if o is not None and done[i]]
      if finished:
        harvest(finished)
      # Once nothing waits for admission, shrink the pool to the live rows.
      if not queue:
        live = [i for i, o in enumerate(owners) if o is not None]
        size = len(owners)
        size = _ring_compact_size(size, len(live), min_slots, first['devices'])
        if live and size < len(owners):
          spare = [i for i, o in enumerate(owners) if o is None]
          index = np.asarray(live + spare[:size - len(live)], np.int32)
          pool = self._ring_compact(pool, index)
          owners = [owners[i] for i in index]
          offsets = offsets[index]
          stats['compactions'] += 1
    return final, pendings, stats

  def generate_continuous_with_tokens(
      self,
      groups: Sequence[dict[str, Any]],
      slots: int,
      segment_steps: int = 32,
      min_slots: int | None = None,
  ) -> list[dict[str, Any]]:
    """generate_with_tokens for equal-shape groups, continuously batched.

    Each group (generate_with_tokens kwargs with ``row_seeds``) is prefilled
    when ``slots`` has room for all its rows; rows decode in a pool of
    ``slots`` slot rows and leave it when they finish, so later groups start
    while long rows continue. With per-row keys and per-row step counts a
    row's samples do not depend on which rows share the pool. Results are in
    group order, one generate_with_tokens-style dict per group.
    """
    if not groups:
      return []
    if any(g.get('row_seeds') is None for g in groups):
      raise ValueError('Continuous batching needs row_seeds for every group.')
    started = time.perf_counter()
    stop_heartbeat = _start_rollout_heartbeat(
        'continuous_decode_jit_execute', started, groups=len(groups),
        slots=slots,
    )
    try:
      final, pendings, stats = self._decode_continuous(
          lambda g: self._start_generation(**groups[g]), len(groups), slots,
          segment_steps, min_slots)
    finally:
      stop_heartbeat()
    _log_rollout_stage(
        'continuous_decode_done', started, groups=len(groups), slots=slots,
        **{k: round(v, 2) if isinstance(v, float) else v
           for k, v in stats.items()},
    )
    results = []
    for g in range(len(groups)):
      p = pendings[g]
      rows = [final[(g, row)] for row in range(len(groups[g]['prompts']))]
      results.append(self._finish_generation(
          p,
          np.stack([r[0] for r in rows]),
          np.stack([r[1] for r in rows]),
          None if rows[0][2] is None else np.stack([r[2] for r in rows]),
      ))
    return results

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
