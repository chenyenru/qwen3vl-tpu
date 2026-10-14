"""Vanilla rollout for Qwen3-VL using ``Qwen3VLSampler`` from PR #1177.

This wraps the existing single-host Qwen3-VL sampler in the
``BaseRollout`` interface so the GRPO learner can drive multimodal
rollouts without reaching into the sampler internals.

The wrapper accepts a per-batch image list via two channels:

  * The ``images`` kwarg on ``generate(...)``.
  * A ``set_pending_images(images)`` setter that the launcher / dataset
    pipe calls before invoking ``rl_cluster.generate()`` — needed because
    ``rl_cluster.generate`` itself only forwards ``prompts`` and not
    arbitrary kwargs through to the rollout.

For the smoke we run GRPO with ``num_iterations=1`` and ``beta=0`` so
``get_per_token_logps`` (which would need a multimodal forward pass) is
never called on this rollout; it raises ``NotImplementedError`` for now.
"""

from __future__ import annotations

import functools
import dataclasses
import gc
import hashlib
import logging
import operator
import time
from typing import Any, Optional, Sequence, Tuple

from flax import nnx
import jax
from jax.experimental import multihost_utils
import jaxtyping
import numpy as np
from qwen3vl import model as model_lib
from qwen3vl import sampler as qwen3vl_sampler_lib
from qwen3vl import vision as vision_lib
from tunix.rl import reshard
from tunix.rl import utils
from tunix.rl.rollout import base_rollout

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Qwen3VLRolloutOutput(base_rollout.RolloutOutput):
  """Rollout output with exact EOS termination metadata."""

  terminated: list[bool] | None = None


def _gather_non_addressable_leaf(value: Any) -> Any:
  """Fully replicate a global jax.Array before local rollout resharding."""
  if isinstance(value, jax.Array) and not value.is_fully_addressable:
    return multihost_utils.process_allgather(value, tiled=True)
  return value


def _gather_non_addressable_params(params: jaxtyping.PyTree) -> jaxtyping.PyTree:
  return jax.tree.map(_gather_non_addressable_leaf, params)


class Qwen3VLVanillaRollout(base_rollout.BaseRollout):
  """Vanilla rollout worker for Qwen3-VL.

  Wraps ``Qwen3VLSampler`` (PR #1177) and exposes the ``BaseRollout`` API.
  """

  def __init__(
      self,
      model: nnx.Module,
      processor: Any,
      cache_config_or_size: base_rollout.CacheConfig | int,
      forced_vision_length: int | None = None,
      forced_vision_windows: int | None = None,
      forced_vision_hw: int | None = None,
  ):
    cache_size = (
        cache_config_or_size.cache_size
        if isinstance(cache_config_or_size, base_rollout.CacheConfig)
        else int(cache_config_or_size)
    )
    self._sampler = qwen3vl_sampler_lib.Qwen3VLSampler(
        model, processor, cache_size=cache_size
    )
    self._parameters_released = False
    self._processor = processor
    self._pending_images: Sequence[Any] | None = None
    self.seed_is_process_local = False
    vision_caps = (
        forced_vision_length, forced_vision_windows, forced_vision_hw
    )
    if any(value is not None for value in vision_caps) and not all(
        value is not None for value in vision_caps
    ):
      raise ValueError(
          'forced_vision_length, forced_vision_windows, and forced_vision_hw '
          'must be set together.'
      )
    self._forced_vision_length = forced_vision_length
    self._forced_vision_windows = forced_vision_windows
    self._forced_vision_hw = forced_vision_hw
    self._active_vision_padding_target: tuple[int, int, int] | None = None

  @property
  def vision_hard_caps(self) -> tuple[int, int, int] | None:
    if self._forced_vision_length is None:
      return None
    return (
        self._forced_vision_length,
        self._forced_vision_windows,
        self._forced_vision_hw,
    )

  def measure_vision_shape(
      self, images: Sequence[Any]
  ) -> tuple[int, int, int]:
    """Return exact processor patch/window/HW widths without model dispatch."""
    flat_images = []
    for image_or_row in images:
      if isinstance(image_or_row, (list, tuple)):
        flat_images.extend(image_or_row)
      elif image_or_row is not None:
        flat_images.append(image_or_row)
    if not flat_images:
      raise ValueError('Vision shape measurement requires at least one image.')
    # GRPO repeats each prompt's image object once per generation; process
    # each distinct object once and count it as often as it appears.
    distinct = {}
    for image in flat_images:
      distinct.setdefault(id(image), image)
    inputs = self._processor.image_processor(
        images=list(distinct.values()), return_tensors=None
    )
    position = {key: index for index, key in enumerate(distinct)}
    grid = np.asarray(inputs['image_grid_thw'], dtype=np.int64)[
        [position[id(image)] for image in flat_images]
    ]
    if grid.ndim != 2 or grid.shape[1] != 3 or np.any(grid < 1):
      raise ValueError(
          f'Processor returned invalid image_grid_thw {grid.tolist()}.'
      )
    window = vision_lib.VISION_WINDOW_MAX
    if window and int(np.max(grid[:, 1] * grid[:, 2])) > window:
      # Raised inside the coordinated measurement (generate_in_chunks sends an
      # invalid sentinel), so every host rejects the chunk together.
      raise ValueError(
          f'Vision frame of {int(np.max(grid[:, 1] * grid[:, 2]))} patches exceeds '
          f'QWEN3VL_VISION_WINDOW_MAX={window}.'
      )
    patches = int(np.sum(np.prod(grid, axis=1, dtype=np.int64)))
    windows = int(np.sum(grid[:, 0])) + 1
    hw = int(np.sum(grid[:, 1] * grid[:, 2], dtype=np.int64))
    return patches, windows, hw

  def set_vision_padding_target(
      self, target: tuple[int, int, int] | None
  ) -> None:
    """Set the synchronized bucket for the next local rollout call."""
    if target is None:
      self._active_vision_padding_target = None
      return
    caps = self.vision_hard_caps
    if caps is None:
      raise ValueError('Cannot set a vision target without hard caps.')
    if len(target) != 3 or any(value < 1 for value in target):
      raise ValueError(f'Invalid rollout vision padding target {target}.')
    if any(value > cap for value, cap in zip(target, caps)):
      raise ValueError(
          f'Rollout vision padding target {target} exceeds hard caps {caps}.'
      )
    self._active_vision_padding_target = tuple(int(v) for v in target)

  # ------------------------------------------------------------------
  # Image staging (called by the launcher before rl_cluster.generate)
  # ------------------------------------------------------------------

  def set_pending_images(self, images: Sequence[Any] | None) -> None:
    """Stage the per-prompt image list for the next generate() call.

    Args:
      images: A list of PIL images, one per prompt in the upcoming batch,
        or ``None`` for a text-only batch.
    """
    self._pending_images = images

  def consume_pending_images(self) -> Sequence[Any] | None:
    images = self._pending_images
    self._pending_images = None
    return images

  # ------------------------------------------------------------------
  # BaseRollout interface
  # ------------------------------------------------------------------

  def generate(
      self,
      prompts: list[str],
      rollout_config: base_rollout.RolloutConfig,
      **kwargs,
  ) -> base_rollout.RolloutOutput:
    """Generate completions for ``prompts``, optionally with images."""
    if self._parameters_released:
      raise RuntimeError(
          'Vanilla rollout parameters were released for actor training. '
          'Call sync_from_actor() before the next generation.'
      )
    rollout_start = time.perf_counter()
    logger.info(
        '[rollout] proc=%d stage=generate_start prompts=%d max_tokens=%d',
        jax.process_index(),
        len(prompts),
        rollout_config.max_tokens_to_generate,
    )
    images = kwargs.get('images')
    row_seeds = kwargs.get('row_seeds')
    if images is None:
      images = self.consume_pending_images()
    if images is not None and len(images) != len(prompts):
      raise ValueError(
          f'Number of images ({len(images)}) must match number of prompts'
          f' ({len(prompts)}).'
      )
    if row_seeds is not None and len(row_seeds) != len(prompts):
      raise ValueError(
          f'Number of row seeds ({len(row_seeds)}) must match number of '
          f'prompts ({len(prompts)}).'
      )

    logger.info(
        '[rollout] proc=%d stage=sampler_generate_start images=%s '
        'elapsed_sec=%.2f',
        jax.process_index(),
        images is not None,
        time.perf_counter() - rollout_start,
    )
    out = self._sampler.generate_with_tokens(**self._sampler_kwargs(
        prompts, rollout_config, images, row_seeds,
        self._active_vision_padding_target,
    ))
    logger.info(
        '[rollout] proc=%d stage=sampler_generate_done elapsed_sec=%.2f',
        jax.process_index(),
        time.perf_counter() - rollout_start,
    )

    return self._to_output(out, rollout_config, rollout_start)

  def _sampler_kwargs(
      self,
      prompts: list[str],
      rollout_config: base_rollout.RolloutConfig,
      images: Sequence[Any] | None,
      row_seeds: Sequence[int] | None,
      vision_target: tuple[int, int, int] | None,
  ) -> dict[str, Any]:
    """Keyword arguments of Qwen3VLSampler.generate_with_tokens for one batch."""
    top_p = rollout_config.top_p
    top_k = rollout_config.top_k
    # Match common inference APIs: top_k <= 0 means unrestricted sampling.
    # JAX's lax.top_k rejects negative k, so normalize the user-facing -1
    # sentinel before it reaches Qwen3VLSampler.
    if top_k is not None and top_k <= 0:
      top_k = None
    temperature = rollout_config.temperature
    if temperature == 0.0:
      top_p = None
      top_k = None

    seed_int = self.effective_seed(rollout_config.seed)
    if vision_target is None:
      vision_target = self.vision_hard_caps
    return dict(
        prompts=prompts,
        max_new_tokens=rollout_config.max_tokens_to_generate,
        images=list(images) if images is not None else None,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        eos_tokens=rollout_config.eos_tokens,
        seed=seed_int,
        row_seeds=row_seeds,
        return_logprobs=rollout_config.return_logprobs,
        # Multi-host SPMD requires every process to compile the same decode
        # graph; passing a forced length pads every local prompt batch to the
        # exact same configured width regardless of its local data shard.
        forced_prompt_length=rollout_config.max_prompt_length,
        # Fix every ragged vision dimension cluster-wide. The sampler requires
        # all three caps together before it activates pad_vision_inputs().
        forced_vision_length=(
            vision_target[0] if vision_target is not None else None
        ),
        forced_vision_windows=(
            vision_target[1] if vision_target is not None else None
        ),
        forced_vision_hw=(
            vision_target[2] if vision_target is not None else None
        ),
    )

  def _to_output(
      self,
      out: dict[str, Any],
      rollout_config: base_rollout.RolloutConfig,
      rollout_start: float,
  ) -> 'Qwen3VLRolloutOutput':
    """Sampler result -> RolloutOutput with prompts left-padded to max length."""
    target_prompt_len = rollout_config.max_prompt_length
    prompt_tokens = out['prompt_tokens']
    logger.info(
        '[rollout] proc=%d stage=prompt_token_pad_start prompt_shape=%s target=%d elapsed_sec=%.2f',
        jax.process_index(),
        getattr(prompt_tokens, 'shape', None),
        target_prompt_len,
        time.perf_counter() - rollout_start,
    )
    if target_prompt_len > prompt_tokens.shape[1]:
      pad_value = self.pad_id()
      pad_width = target_prompt_len - prompt_tokens.shape[1]
      prompt_tokens = np.pad(
          prompt_tokens,
          ((0, 0), (pad_width, 0)),
          constant_values=pad_value,
      )
    elif target_prompt_len < prompt_tokens.shape[1]:
      raise ValueError(
          'Sampler returned a prompt wider than max_prompt_length: '
          f'{prompt_tokens.shape[1]} versus {target_prompt_len}. Refusing to '
          'drop real prompt tokens after generation.'
      )

    logger.info(
        '[rollout] proc=%d stage=generate_done prompt_shape=%s elapsed_sec=%.2f',
        jax.process_index(),
        getattr(prompt_tokens, 'shape', None),
        time.perf_counter() - rollout_start,
    )
    return Qwen3VLRolloutOutput(
        text=out['texts'],
        logits=None,
        tokens=out['completion_tokens'],
        left_padded_prompt_tokens=prompt_tokens,
        logprobs=out['completion_logprobs'],
        prompt_seq_len=int(prompt_tokens.shape[1]),
        terminated=list(out['completion_terminated']),
    )

  def generate_group(
      self,
      requests: Sequence[dict[str, Any]],
  ) -> list['Qwen3VLRolloutOutput']:
    """Generate several equal-shape batches with one grouped decode.

    Each request: prompts, rollout_config, images, row_seeds (required) and
    vision_target. See Qwen3VLSampler.generate_group_with_tokens.
    """
    if self._parameters_released:
      raise RuntimeError(
          'Vanilla rollout parameters were released for actor training. '
          'Call sync_from_actor() before the next generation.'
      )
    rollout_start = time.perf_counter()
    for r in requests:
      if r.get('row_seeds') is None or len(r['row_seeds']) != len(r['prompts']):
        raise ValueError('Grouped generation needs one row seed per prompt.')
      if r.get('images') is not None and len(r['images']) != len(r['prompts']):
        raise ValueError('Number of images must match number of prompts.')
    outs = self._sampler.generate_group_with_tokens([
        self._sampler_kwargs(
            r['prompts'], r['rollout_config'], r.get('images'),
            r['row_seeds'], r.get('vision_target'),
        )
        for r in requests
    ])
    return [
        self._to_output(out, r['rollout_config'], rollout_start)
        for out, r in zip(outs, requests)
    ]

  def generate_continuous(
      self,
      requests: Sequence[dict[str, Any]],
      admit_rows: int,
      slots: int,
      segment_steps: int = 32,
      min_slots: int | None = None,
  ) -> list['Qwen3VLRolloutOutput']:
    """generate_group with continuous batching across all requests' rows.

    Rows of every request (same shape and sampling settings, each with its
    row_seeds) are prefilled in admission groups of ``admit_rows`` and decoded
    in a pool of ``slots`` slot rows (Qwen3VLSampler.
    generate_continuous_with_tokens). Each group's vision inputs are padded to
    the per-row share of the hard caps, so every group prefill has one shape.
    Returns one output per request, rows in request order.
    """
    if self._parameters_released:
      raise RuntimeError(
          'Vanilla rollout parameters were released for actor training. '
          'Call sync_from_actor() before the next generation.'
      )
    if not requests:
      return []
    rollout_start = time.perf_counter()
    rows_per_request = len(requests[0]['prompts'])
    for r in requests:
      if r.get('row_seeds') is None or len(r['row_seeds']) != len(r['prompts']):
        raise ValueError('Continuous generation needs one row seed per prompt.')
      if len(r['prompts']) != rows_per_request:
        raise ValueError('Continuous generation needs equal-size requests.')
      if r.get('images') is not None and len(r['images']) != len(r['prompts']):
        raise ValueError('Number of images must match number of prompts.')
    if (rows_per_request * len(requests)) % admit_rows:
      raise ValueError(
          f'{rows_per_request * len(requests)} rows are not divisible into '
          f'admission groups of {admit_rows}.')
    configs = [r['rollout_config'] for r in requests]
    statics = lambda c: (c.max_tokens_to_generate, c.max_prompt_length,
                         c.temperature, c.top_p, c.top_k,
                         tuple(c.eos_tokens or ()), c.return_logprobs)
    if any(statics(c) != statics(configs[0]) for c in configs[1:]):
      raise ValueError(
          'Continuous generation needs identical sampling settings; only the '
          'row seeds may differ.')
    caps = self.vision_hard_caps
    vision_target = None
    if caps is not None:
      if (caps[0] * admit_rows) % rows_per_request or (
          caps[2] * admit_rows) % rows_per_request or (
              (caps[1] - 1) * admit_rows) % rows_per_request:
        raise ValueError(
            f'Vision hard caps {caps} do not split into groups of '
            f'{admit_rows} rows.')
      vision_target = (
          caps[0] * admit_rows // rows_per_request,
          (caps[1] - 1) * admit_rows // rows_per_request + 1,
          caps[2] * admit_rows // rows_per_request,
      )
    prompts = [p for r in requests for p in r['prompts']]
    has_images = {r.get('images') is not None for r in requests}
    if len(has_images) != 1:
      raise ValueError('Either every request or no request must have images.')
    images = (
        [i for r in requests for i in r['images']] if has_images.pop()
        else None)
    seeds = [s for r in requests for s in r['row_seeds']]
    # The ring holds exactly one row: prompt width + max_new_tokens slots
    # (the sampler's own cache stays sized for every other caller).
    ring = configs[0].max_prompt_length + configs[0].max_tokens_to_generate
    groups = []
    for lo in range(0, len(prompts), admit_rows):
      hi = lo + admit_rows
      groups.append(dict(self._sampler_kwargs(
          prompts[lo:hi], configs[0],
          None if images is None else images[lo:hi], seeds[lo:hi],
          vision_target,
      ), cache_size=ring))
    outs = self._sampler.generate_continuous_with_tokens(
        groups, slots=slots, segment_steps=segment_steps, min_slots=min_slots)
    merged = {
        key: [v for out in outs for v in out[key]]
        if outs[0][key] is not None else None
        for key in ('texts', 'completion_tokens', 'completion_terminated',
                    'completion_logprobs')
    }
    prompt_tokens = np.concatenate([out['prompt_tokens'] for out in outs])
    results = []
    for index, r in enumerate(requests):
      lo, hi = index * rows_per_request, (index + 1) * rows_per_request
      out = {
          key: (None if value is None else value[lo:hi])
          for key, value in merged.items()
      }
      out['prompt_tokens'] = prompt_tokens[lo:hi]
      out['prompt_seq_len'] = outs[0]['prompt_seq_len']
      results.append(self._to_output(out, r['rollout_config'], rollout_start))
    return results

  def row_seeds(self, seed: Any, count: int) -> list[int]:
    """Distinct per-row sampler seeds derived from this process's chunk seed."""
    base = self.effective_seed(seed)
    return [
        int.from_bytes(
            hashlib.sha256(f'qwen3vl-row:{base}:{row}'.encode('utf-8')).digest()[:4],
            byteorder='little',
            signed=False,
        )
        for row in range(count)
    ]

  def effective_seed(self, seed: Any) -> int:
    """Return the exact process-local integer seed used by the sampler."""
    if seed is None:
      seed_int = 0
    elif isinstance(seed, int):
      seed_int = seed
    else:
      seed_int = int(np.asarray(
          jax.random.bits(seed, shape=(), dtype=jax.numpy.uint32)
      ))
    if self.seed_is_process_local or jax.process_count() == 1:
      return seed_int
    digest = hashlib.sha256(
        f'qwen3vl-rollout:{seed_int}:{jax.process_index()}'.encode('utf-8')
    ).digest()
    return int.from_bytes(
        digest[:4],
        byteorder='little',
        signed=False,
    )

  def get_per_token_logps(
      self,
      prompt_tokens: jax.Array,
      completion_tokens: jax.Array,
      completion_mask: jax.Array | None = None,
  ) -> jax.Array:
    raise NotImplementedError(
        'Qwen3VLVanillaRollout.get_per_token_logps is not implemented for'
        ' the smoke configuration. Run GRPO with num_iterations=1 and'
        ' beta=0 so this path is never exercised, or implement a'
        ' multimodal forward here.'
    )

  def update_params(
      self,
      params: jaxtyping.PyTree,
      filter_types: Optional[Tuple[Any, ...]] = None,
  ) -> None:
    if filter_types is not None:
      dst_params = nnx.state(self.model(), filter_types)
      dst_shardings = jax.tree.map(
          lambda value: value.sharding,
          dst_params,
      )
      gathered_params = _gather_non_addressable_params(params)
      resharded_params = reshard.reshard_pytree(
          gathered_params, dst_shardings
      )
    else:
      resharded_params = params
    flat_new_params, _ = utils.to_flat_dict(resharded_params)
    new_params_precision = jax.tree.leaves(flat_new_params)[0].dtype
    rollout_precision = jax.tree.leaves(
        self._sampler._flattened_model_state  # pylint: disable=protected-access
    )[0].dtype
    if new_params_precision != rollout_precision:
      flat_new_params = jax.tree.map(
          lambda x: x.astype(rollout_precision), flat_new_params
      )
    flat_old_params, tree_def = utils.to_flat_dict(
        self._sampler._model_state  # pylint: disable=protected-access
    )
    merged_params = functools.reduce(
        operator.ior, [flat_old_params, flat_new_params], {}
    )
    merged_params = jax.tree.unflatten(tree_def, merged_params.values())
    new_model = nnx.merge(
        self._sampler._model_graphdef,  # pylint: disable=protected-access
        merged_params,
    )
    self._sampler._model_state = nnx.variables(  # pylint: disable=protected-access
        new_model, nnx.Param
    )
    self._sampler._flattened_model_state = jax.tree.leaves(  # pylint: disable=protected-access
        self._sampler._model_state,  # pylint: disable=protected-access
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

  def sync_from_actor(self, actor_params: jaxtyping.PyTree) -> None:
    self.update_params(actor_params, filter_types=nnx.Param)
    self._parameters_released = False

  @property
  def parameters_released(self) -> bool:
    return self._parameters_released

  def release_parameter_buffers(self) -> int:
    """Replace rollout device buffers with sharding-preserving abstracts.

    Vanilla generation and actor training are sequential. Once generation is
    fully drained, the old rollout weights are not used again: the next
    rollout must receive the newly updated actor weights. Keeping those old
    BF16 buffers resident during the long-sequence backward wastes several
    GiB per TPU. ShapeDtypeStruct retains the exact destination sharding that
    ``sync_from_actor`` needs without retaining any device allocation.

    Returns:
      The total bytes released across addressable parameter shards.
    """
    if self._parameters_released:
      raise RuntimeError('Vanilla rollout parameters are already released.')
    parameter_state = self._sampler._model_state  # pylint: disable=protected-access
    parameter_arrays = [
        value for value in jax.tree.leaves(parameter_state)
        if isinstance(value, jax.Array)
    ]
    addressable_bytes = sum(
        shard.data.nbytes
        for value in parameter_arrays
        for shard in value.addressable_shards
    )

    def _abstract(value: Any) -> Any:
      if not isinstance(value, jax.Array):
        return value
      return jax.ShapeDtypeStruct(
          value.shape,
          value.dtype,
          sharding=value.sharding,
      )

    abstract_state = jax.tree.map(_abstract, parameter_state)
    self._sampler._model_state = abstract_state  # pylint: disable=protected-access
    self._sampler._flattened_model_state = jax.tree.leaves(  # pylint: disable=protected-access
        abstract_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
    self._parameters_released = True
    del parameter_arrays
    del parameter_state
    gc.collect()
    return addressable_bytes

  @property
  def model_config(self) -> model_lib.ModelConfig:
    """Return rollout configuration without materializing a model owner."""
    return self._sampler._config  # pylint: disable=protected-access

  def parameter_state(self) -> jaxtyping.PyTree:
    """Return the sampler-owned parameter state for readiness checks.

    Holding ``model()`` across ``sync_from_actor`` retains its old Variables
    after the sampler replaces its state, leaving a complete stale rollout
    copy resident on TPU. Callers that only need to drain the current weights
    must use this accessor instead of keeping a merged model alive.
    """
    return self._sampler._model_state  # pylint: disable=protected-access

  def pad_id(self) -> int:
    tok = self._processor.tokenizer
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

  def eos_id(self) -> int:
    return self._processor.tokenizer.eos_token_id

  def model(self) -> nnx.Module:
    return self._sampler._model  # pylint: disable=protected-access
