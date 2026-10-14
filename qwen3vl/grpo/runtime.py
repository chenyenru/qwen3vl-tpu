"""TPU runtime, rollout generation, and host coordination helpers."""

from __future__ import annotations

import dataclasses
import json
import logging
import copy
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from typing import Any, Callable

from flax import nnx
import jax
import jax.numpy as jnp
from jax._src import distributed as jax_distributed
from jax.experimental import multihost_utils
import numpy as np
from tunix.rl.rollout import base_rollout
from tunix.sft.utils import show_hbm_usage

from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl import vision as vision_lib
from qwen3vl.grpo.config import TrainerConfig
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.runtime import initialize_jax_distributed
from qwen3vl.utils import load_processor


logger = logging.getLogger(__name__)

_QWEN_STOP_TOKEN_IDS = (151643, 151645)
# QWEN3VL_DECODE_GROUP=<n> (unset/1 = off): decode the rollout chunks in groups
# of n with one grouped decode (Qwen3VLSampler.generate_group_with_tokens):
# once two chunks' unfinished rows fit in one batch they continue together.
# Rows then use per-row sampling keys (rollout.row_seeds), so a row's samples
# do not depend on which rows share its batch; this changes the random stream
# relative to the per-chunk shared key, not the sampling distribution.
DECODE_GROUP = int(os.environ.get('QWEN3VL_DECODE_GROUP', '1') or 1)
# Continuous batching of training rollouts (sampler.generate_continuous_with_
# tokens): QWEN3VL_DECODE_CB_SLOTS slot rows (0 = off), rows admitted in groups
# of QWEN3VL_DECODE_CB_ADMIT after a prefill, decode segments of
# QWEN3VL_DECODE_CB_SEGMENT steps between admissions, and the pool shrinks
# down to QWEN3VL_DECODE_CB_MIN_SLOTS once every row has been admitted.
DECODE_CB_SLOTS = int(os.environ.get('QWEN3VL_DECODE_CB_SLOTS', '0') or 0)
DECODE_CB_ADMIT = int(os.environ.get('QWEN3VL_DECODE_CB_ADMIT', '16') or 16)
DECODE_CB_SEGMENT = int(os.environ.get('QWEN3VL_DECODE_CB_SEGMENT', '32') or 32)
DECODE_CB_MIN_SLOTS = int(
    os.environ.get('QWEN3VL_DECODE_CB_MIN_SLOTS', '16') or 16)
ACTOR_VISION_PADDING_SEMANTICS = (
    'per-rollout-global-max-power-of-two-buckets-v1'
)
ACTOR_VISION_PATCH_BUCKETS = (
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    # Native-resolution rollout chunks: 8 rows x 39,204 patches at ~10M px.
    # Buckets above a config's hard caps are never used.
    131072,
    262144,
    524288,
)
# QWEN3VL_ACTOR_VISION_MIN_PATCHES=<n>: drop patch/hw buckets below n. Each new
# (sequence bucket x vision bucket) pair costs a ~110 s XLA compile per
# process; Geo3K images are <= 1024 patches and only ~2% need 512, so one
# 1024 bucket avoids those compiles. Pad patches sit in their own window.
ACTOR_VISION_MIN_PATCHES = int(
    os.environ.get('QWEN3VL_ACTOR_VISION_MIN_PATCHES', '0') or 0
)


def qwen_stop_token_ids(processor: Any) -> list[int]:
  """Return both Qwen end-of-text and end-of-message stop tokens."""
  tokenizer_eos = getattr(processor.tokenizer, 'eos_token_id', None)
  candidates = (tokenizer_eos, *_QWEN_STOP_TOKEN_IDS)
  return list(dict.fromkeys(
      int(token_id) for token_id in candidates if token_id is not None
  ))


def validate_compilation_cache_safety(
    *,
    rollout_engine: str,
    process_count: int,
    compilation_cache_enabled: bool,
    process_index: int = 0,
    cache_dir: str = '',
    process_isolated: bool = False,
) -> None:
  """Reject unsafe persistent-cache reads on host-local TPU rollout meshes.

  A warm persistent executable can carry device coordinates from process 0's
  local TPU subset and crash when a later process loads it onto a non-zero-base
  subset. This is the failure mode tracked by JAX issue #38004.
  """
  if rollout_engine != 'vanilla':
    raise ValueError(f'Unknown rollout engine: {rollout_engine!r}.')
  if process_count < 1:
    raise ValueError(f'process_count must be positive; got {process_count}.')
  if not 0 <= process_index < process_count:
    raise ValueError(
        f'process_index must be in [0, {process_count}); got {process_index}.'
    )
  if (
      process_count > 1
      and compilation_cache_enabled
  ):
    expected_component = f'process-{process_index:02d}'
    if process_isolated and Path(cache_dir).name == expected_component:
      return
    raise RuntimeError(
        'Multi-host vanilla rollout cannot safely use the JAX persistent '
        'compilation cache: warm executables may contain incompatible TPU '
        'device coordinates on non-zero-base host-local meshes, causing '
        '"Invalid logical z: enhanced-barrier-parent-phase-1" (JAX issue '
        '#38004). Use a verified process-isolated cache whose path ends in '
        f'{expected_component!r}, or set JAX_ENABLE_COMPILATION_CACHE=false '
        'before starting Python.'
    )


def initialize_jax(*, rollout_engine: str) -> None:
  """Initialize distributed JAX and configure the compilation-cache path."""
  initialize_jax_distributed()
  jax.config.update(
      'jax_compilation_cache_dir',
      os.environ.get('JAX_COMPILATION_CACHE_DIR', '/tmp/jax_cache'),
  )
  per_rank_root = os.environ.get('QWEN3VL_COMPILATION_CACHE_PER_RANK_ROOT', '')
  if per_rank_root:
    # JAX #38004: executables must never be shared across processes. Name the
    # cache by the JAX rank assigned at start-up (physical worker order can
    # differ), keep it on this host's disk, and enable it only after
    # distributed initialization so the safety check below sees the final path.
    rank_dir = Path(per_rank_root) / f'process-{jax.process_index():02d}'
    rank_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update('jax_compilation_cache_dir', str(rank_dir))
    jax.config.update('jax_enable_compilation_cache', True)
    os.environ['QWEN3VL_COMPILATION_CACHE_PROCESS_ISOLATED'] = '1'
  jax.config.update('jax_explain_cache_misses', True)
  logger.info(
      '[jax-cache] enabled=%s dir=%s',
      jax.config.jax_enable_compilation_cache,
      jax.config.jax_compilation_cache_dir,
  )
  validate_compilation_cache_safety(
      rollout_engine=rollout_engine,
      process_count=jax.process_count(),
      process_index=jax.process_index(),
      cache_dir=jax.config.jax_compilation_cache_dir,
      process_isolated=(
          os.environ.get(
              'QWEN3VL_COMPILATION_CACHE_PROCESS_ISOLATED', '0'
          ).strip().lower()
          in ('1', 'true', 'yes', 'on')
      ),
      compilation_cache_enabled=(
          jax.config.jax_enable_compilation_cache
      ),
  )
  logger.info('[identity] %s', runtime_identity())


def block_until_ready(tree: Any) -> None:
  """Drain array and side-effectful JAX work represented by a pytree."""
  for leaf in jax.tree.leaves(tree):
    wait = getattr(leaf, 'block_until_ready', None)
    if wait is not None:
      wait()
  jax.effects_barrier()


def select_sequence_length_bucket(
    required_length: int, buckets: tuple[int, ...]
) -> int:
  """Return the smallest configured actor-training shape that fits."""
  if required_length < 1:
    raise ValueError(
        f'Required sequence length must be positive; got {required_length}.'
    )
  for bucket in buckets:
    if required_length <= bucket:
      return bucket
  raise ValueError(
      f'Required sequence length {required_length} exceeds the largest '
      f'training sequence bucket {buckets[-1] if buckets else None}.'
  )


def resolve_global_sequence_length_buckets(
    local_required_lengths: tuple[int, ...],
    buckets: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
  """Coordinate identical per-microbatch sequence shapes across TPU hosts.

  Global FSDP construction requires every process-local input to have the
  same non-batch dimensions. One all-gather finds the maximum required length
  for each aligned completion micro-batch before any actor collective runs.

  Returns:
    ``(global_required_lengths, selected_bucket_lengths)``.
  """
  local = np.asarray(local_required_lengths, dtype=np.int32)
  if local.ndim != 1 or not local.size:
    raise ValueError('At least one local required sequence length is needed.')
  if jax.process_count() == 1:
    global_required = local
  else:
    gathered = np.asarray(
        multihost_utils.process_allgather(local, tiled=False)
    )
    expected = jax.process_count() * local.size
    if gathered.size != expected:
      raise RuntimeError(
          'Sequence-bucket all-gather returned an unexpected shape: '
          f'{gathered.shape}; expected {jax.process_count()} hosts x '
          f'{local.size} micro-batches.'
      )
    global_required = gathered.reshape(jax.process_count(), local.size).max(
        axis=0
    )
  global_tuple = tuple(int(value) for value in global_required)
  selected = tuple(
      select_sequence_length_bucket(required, buckets)
      for required in global_tuple
  )
  return global_tuple, selected


def validate_vanilla_actor_topology(
    mesh_shape: tuple[int, ...],
    *,
    process_count: int,
    local_device_count: int,
    device_count: int,
) -> None:
  """Enforce the supported process-FSDP and local-TP topology."""
  expected = (process_count, local_device_count)
  if tuple(mesh_shape) != expected:
    raise RuntimeError(
        'Vanilla multihost actor topology requires '
        'mesh=(fsdp=process_count,tp=local_device_count); '
        f'expected {expected}, got {tuple(mesh_shape)}.'
    )
  if device_count != process_count * local_device_count:
    raise RuntimeError(
        'JAX device topology is inconsistent: '
        f'device_count={device_count}, process_count={process_count}, '
        f'local_device_count={local_device_count}.'
    )


def global_completion_microbatch_loss_scales(
    completion_masks: list[np.ndarray | jax.Array],
    loss_agg_mode: str,
) -> list[float]:
  """Normalize micro-batch losses using counts from every process."""
  if not completion_masks:
    raise ValueError('At least one completion mask is required.')
  arrays = [np.asarray(mask) for mask in completion_masks]
  if any(mask.ndim != 2 for mask in arrays):
    raise ValueError('Every completion mask must have shape [batch, length].')
  if loss_agg_mode == 'token-mean':
    local_weights = np.asarray(
        [mask.sum() for mask in arrays], dtype=np.float32
    )
  elif loss_agg_mode == 'sequence-mean-token-mean':
    local_weights = np.asarray(
        [mask.shape[0] for mask in arrays], dtype=np.float32
    )
  else:
    raise ValueError(f'Unsupported loss aggregation mode: {loss_agg_mode!r}.')
  if jax.process_count() == 1:
    global_weights = local_weights
  else:
    gathered = np.asarray(
        multihost_utils.process_allgather(local_weights, tiled=False),
        dtype=np.float32,
    )
    expected = jax.process_count() * local_weights.size
    if gathered.size != expected:
      raise RuntimeError(
          'Micro-batch weight all-gather returned an unexpected shape: '
          f'{gathered.shape}; expected {jax.process_count()} hosts x '
          f'{local_weights.size} micro-batches.'
      )
    global_weights = gathered.reshape(
        jax.process_count(), local_weights.size
    ).sum(axis=0)
  total = float(global_weights.sum())
  if total <= 0:
    if loss_agg_mode == 'token-mean':
      raise RuntimeError(
          'The global logical batch contains no completion tokens.'
      )
    raise RuntimeError('The global logical batch contains no completions.')
  return (global_weights / total).tolist()


def make_actor_mesh(mesh_shape: tuple[int, ...]) -> jax.sharding.Mesh:
  """Create the global FSDP/TP actor mesh."""
  if jax.process_count() > 1 or any(size > 1 for size in mesh_shape):
    devices = np.asarray(jax.devices(), dtype=object).reshape(mesh_shape)
    return jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  return jax.make_mesh(mesh_shape, ('fsdp', 'tp'))


def make_process_global_array(
    mesh: jax.sharding.Mesh,
    process_local_value: Any,
    *,
    batch_axis: int,
    dtype: Any | None = None,
) -> jax.Array:
  """Construct an FSDP batch from process-major process-local data.

  A plain ``jnp.asarray`` gives each process an unrelated fully addressable
  array. Passing those arrays to a model whose activations are globally
  sharded over ``fsdp`` leaves their row ownership implicit and can associate
  a process's text/masks with another process's actor row. This constructor
  makes that ownership explicit. JAX concatenates the process-local slices in
  process order along ``batch_axis`` and places the resulting global batch on
  the FSDP mesh.

  This helper is only for tensors with a real batch/row axis. Use
  ``make_process_global_vision_inputs`` to add that axis to flattened vision
  inputs before global construction.
  """
  local = np.asarray(process_local_value, dtype=dtype)
  if local.ndim == 0:
    raise ValueError('A process-global batch array must have rank at least 1.')
  if not -local.ndim <= batch_axis < local.ndim:
    raise ValueError(
        f'batch_axis={batch_axis} is invalid for shape {local.shape}.'
    )
  normalized_axis = batch_axis % local.ndim
  if 'fsdp' not in mesh.axis_names:
    raise ValueError(
        f'Actor mesh must contain an fsdp axis; got {mesh.axis_names}.'
    )
  partition = [None] * local.ndim
  partition[normalized_axis] = 'fsdp'
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(*partition)
  )
  return jax.make_array_from_process_local_data(sharding, local)


def make_process_global_vision_inputs(
    mesh: jax.sharding.Mesh,
    pixel_values: Any,
    vision_grid: vision_lib.VisionGridData,
    *,
    spatial_merge_size: int,
    dtype: Any | None = None,
    owned: bool = False,
) -> tuple[jax.Array, vision_lib.VisionGridData]:
  """Construct process-global row-owned pixels and vision-grid metadata.

  ``owned=True`` takes inputs that already carry the leading owner axis
  (``vision.pad_vision_rows``) instead of flat ones.
  """
  if owned:
    owned_pixels, owned_grid = pixel_values, vision_grid
  else:
    owned_pixels, owned_grid = vision_lib.with_row_owner_axis(
        pixel_values,
        vision_grid,
        spatial_merge_size=spatial_merge_size,
    )
  return (
      make_process_global_array(
          mesh,
          owned_pixels,
          batch_axis=0,
          dtype=(
              np.asarray(pixel_values).dtype
              if dtype is None else dtype
          ),
      ),
      vision_lib.VisionGridData(
          cos=make_process_global_array(
              mesh, owned_grid.cos, batch_axis=0
          ),
          sin=make_process_global_array(
              mesh, owned_grid.sin, batch_axis=0
          ),
          cu_seqlens=make_process_global_array(
              mesh, owned_grid.cu_seqlens, batch_axis=0
          ),
          pos_embed_idx=make_process_global_array(
              mesh, owned_grid.pos_embed_idx, batch_axis=0
          ),
          pos_embed_weights=make_process_global_array(
              mesh, owned_grid.pos_embed_weights, batch_axis=0
          ),
          pos_embed_gather=make_process_global_array(
              mesh, owned_grid.pos_embed_gather, batch_axis=0
          ),
          row_token_counts=make_process_global_array(
              mesh, owned_grid.row_token_counts, batch_axis=0
          ),
          # Static; only the rollout's windowed attention reads it.
          structural_padding=owned_grid.structural_padding,
      ),
  )


def resolve_actor_vision_padding_targets(
    gathered_shapes: Any,
    *,
    max_patches: int,
    max_windows: int,
    max_hw: int,
    patch_buckets: tuple[int, ...] = ACTOR_VISION_PATCH_BUCKETS,
) -> tuple[tuple[int, int, int], ...]:
  """Resolve one bounded vision shape per micro-batch across all hosts.

  ``gathered_shapes`` is ``[process, micro_batch, 3]`` and stores raw patch,
  ``cu_seqlens``, and positional-HW widths. Patch/HW values are rounded up to
  a small immutable bucket set so variable-size images do not compile a new
  actor graph for every exact resolution. Window widths are already tiny for
  one-image rows and use the exact cross-host maximum.
  """
  shapes = np.asarray(gathered_shapes, dtype=np.int64)
  if shapes.ndim != 3 or shapes.shape[-1] != 3 or shapes.shape[1] < 1:
    raise ValueError(
        'Gathered actor vision shapes must have shape [process, micro, 3]; '
        f'got {shapes.shape}.'
    )
  if np.any(shapes < 1):
    raise ValueError(
        f'Actor vision shapes must be positive; got {shapes.tolist()}.'
    )
  if not patch_buckets or any(value < 1 for value in patch_buckets):
    raise ValueError('Actor vision patch buckets must be positive.')
  buckets = tuple(sorted(
      set(int(value) for value in patch_buckets
          if int(value) >= ACTOR_VISION_MIN_PATCHES)
  ))
  maxima = shapes.max(axis=0)
  hard_caps = np.asarray(
      [max_patches, max_windows, max_hw], dtype=np.int64
  )
  if np.any(maxima > hard_caps[None, :]):
    raise ValueError(
        'Actor vision input exceeds the configured hard caps: maxima='
        f'{maxima.tolist()} caps={hard_caps.tolist()}.'
    )

  def _bucket(value: int, cap: int) -> int:
    # Include a non-power-of-two hard cap so custom configurations remain
    # usable without silently exceeding their declared bound.
    for candidate in (*tuple(v for v in buckets if v <= cap), cap):
      if candidate >= value:
        return candidate
    raise AssertionError(f'No actor vision bucket covers {value}/{cap}.')

  return tuple(
      (
          _bucket(int(patches), max_patches),
          int(windows),
          _bucket(int(hw), max_hw),
      )
      for patches, windows, hw in maxima.tolist()
  )


def resolve_process_actor_vision_targets(
    encoded_batches: list[Any],
    *,
    config: TrainerConfig,
    phase: str,
    max_patches: int,
    max_windows: int,
    max_hw: int,
    spatial_merge_size: int,
    patch_buckets: tuple[int, ...] = ACTOR_VISION_PATCH_BUCKETS,
) -> tuple[tuple[int, int, int], ...]:
  """Resolve synchronized, bucketed host shapes for actor batches.

  One shape all-gather covers every encoded micro-batch in the rollout. This
  must run before any globally sharded actor call: non-FSDP dimensions passed
  to ``jax.make_array_from_process_local_data`` must match on all processes.
  """
  if not encoded_batches:
    raise ValueError('Actor vision alignment requires at least one batch.')
  local_shapes = []
  unit = int(spatial_merge_size) ** 2
  for index, encoded in enumerate(encoded_batches):
    if encoded.pixel_values is None or encoded.vision_grid is None:
      raise ValueError(
          f'Actor micro-batch {index} is missing vision inputs.'
      )
    pixels = np.asarray(encoded.pixel_values)
    grid = encoded.vision_grid
    counts = np.asarray(grid.row_token_counts, dtype=np.int64)
    if pixels.ndim != 2 or counts.ndim != 1 or counts.size < 1:
      raise ValueError(
          'Actor vision alignment requires one or more image-owning '
          f'rows per micro-batch; pixels={pixels.shape} owners={counts.shape}.'
      )
    owner_token_count = int(counts.sum())
    if owner_token_count * unit != int(pixels.shape[0]):
      raise ValueError(
          'Actor row token counts do not match their raw patches: '
          f'{owner_token_count}*{unit} != {pixels.shape[0]}.'
      )
    if counts.size > 1:
      # Multi-row micro-batches are padded per row (vision.pad_vision_rows),
      # so their target is the largest single row's shape. Every host has the
      # same micro-batch sizes, so the gathered entries mean the same thing.
      local_shapes.append(vision_lib.row_vision_shapes(
          pixels, grid, spatial_merge_size=spatial_merge_size
      ))
      continue
    local_shapes.append((
        int(pixels.shape[0]),
        int(np.asarray(grid.cu_seqlens).shape[0]),
        int(np.asarray(grid.pos_embed_idx).shape[1]),
    ))
  local_shapes_array = np.asarray(local_shapes, dtype=np.int32)
  gathered_shapes = gather_host_int_array(
      config, phase, local_shapes_array
  )
  expected_shape = (
      jax.process_count(), len(encoded_batches), 3
  )
  if gathered_shapes.shape != expected_shape:
    raise RuntimeError(
        'Actor vision shape all-gather returned an unexpected shape: '
        f'{gathered_shapes.shape}; expected {expected_shape}.'
    )
  return resolve_actor_vision_padding_targets(
      gathered_shapes,
      max_patches=max_patches,
      max_windows=max_windows,
      max_hw=max_hw,
      patch_buckets=patch_buckets,
  )


def make_local_rollout_mesh(use_fsdp: bool) -> jax.sharding.Mesh:
  """Create a fully addressable per-host rollout mesh."""
  devices = jax.local_devices() if use_fsdp else [jax.local_devices()[0]]
  return jax.sharding.Mesh(
      np.asarray(devices, dtype=object).reshape((len(devices), 1)),
      ('fsdp', 'tp'),
  )


def make_local_tensor_parallel_mesh() -> jax.sharding.Mesh:
  """Create a fully addressable per-host mesh with all devices on TP.

  The production vanilla rollout mesh is intentionally either TP1 or local
  FSDP.  Parity diagnostics also need a same-TP-layout control: it separates
  process/FSDP ownership bugs from the expected numerical effects of comparing
  a distributed TP actor against a TP1 rollout model.
  """
  devices = np.asarray(jax.local_devices(), dtype=object)
  return jax.sharding.Mesh(
      devices.reshape((1, devices.size)),
      ('fsdp', 'tp'),
  )


def rollout_param_view(actor_params: Any) -> Any:
  """Cast fp32 master parameters to bfloat16 before the rollout sync.

  The rollout sampler is bf16; casting the sharded actor state first halves
  the cross-host gather that sync_from_actor performs.
  """
  return jax.tree.map(
      lambda leaf: leaf.astype(jnp.bfloat16)
      if getattr(leaf, 'dtype', None) == jnp.float32 else leaf,
      actor_params,
  )


def load_model_stack(
    config: TrainerConfig,
    *,
    model_directory: str,
    model_config: Any,
    actor_mesh: jax.sharding.Mesh,
) -> tuple[Any, Any | None, Any]:
  """Load the actor, optional frozen KL reference, and processor."""
  actor_pyspy_done = start_pyspy_timeout(
      config,
      'actor_load',
      int(os.environ.get('QWEN3VL_ACTOR_LOAD_PYSPY_TIMEOUT_SEC', '1200')),
  )
  try:
    host_barrier(config, 'model_load_02_before_actor')
    actor_dtype = (
        jnp.float32
        if config.master_weights_dtype == 'float32'
        else jnp.bfloat16
    )
    model = params_lib.create_model_from_safe_tensors(
        model_directory,
        model_config,
        mesh=actor_mesh,
        dtype=actor_dtype,
    )
    block_until_ready(nnx.state(model, nnx.Param))
    logger.info(
        '[model] actor loaded proc=%d master_weights_dtype=%s',
        jax.process_index(), jnp.dtype(actor_dtype).name,
    )
    host_barrier(config, 'model_load_03_after_actor')
  finally:
    actor_pyspy_done()
  show_hbm_usage()

  reference_model = None
  if config.kl_coeff > 0:
    logger.info(
        '[kl] loading frozen reference model (kl_coeff=%.4g)',
        config.kl_coeff,
    )
    host_barrier(config, 'model_load_04_before_reference')
    reference_model = params_lib.create_model_from_safe_tensors(
        model_directory,
        model_config,
        mesh=actor_mesh,
        dtype=jnp.bfloat16,
    )
    block_until_ready(nnx.state(reference_model, nnx.Param))
    logger.info('[model] reference loaded proc=%d', jax.process_index())
    host_barrier(config, 'model_load_05_after_reference')
    show_hbm_usage()
  processor = load_processor(model_directory)
  set_max_image_pixels(processor, config.max_image_pixels)
  logger.info(
      '[processor] image_size=%s max_image_pixels=%d dataset_task=%s',
      processor.image_processor.size,
      config.max_image_pixels,
      config.dataset_task,
  )
  return model, reference_model, processor


def set_max_image_pixels(processor: Any, max_pixels: int) -> None:
  """Cap the processor's per-image area (vision.max_image_pixels)."""
  image_size = getattr(processor.image_processor, 'size', None)
  if not isinstance(image_size, dict):
    raise RuntimeError(
        'Qwen image processor must expose a mutable size mapping.'
    )
  image_size['longest_edge'] = max_pixels
  processor.image_processor.max_pixels = max_pixels


def build_rollout_engine(
    config: TrainerConfig,
    *,
    model: Any,
    model_config: Any,
    model_directory: str,
    actor_mesh: jax.sharding.Mesh,
    processor: Any,
) -> tuple[Any, Any | None, base_rollout.RolloutConfig]:
  """Construct the vanilla rollout engine."""
  rollout_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=config.max_new_tokens,
      max_prompt_length=config.rollout_prompt_len,
      temperature=config.temperature,
      top_p=config.top_p,
      top_k=config.top_k,
      eos_tokens=qwen_stop_token_ids(processor),
      return_logprobs=True,
  )
  rollout_mesh = make_local_rollout_mesh(config.rollout_fsdp)
  logger.info(
      'Loading local replicated rollout copy on %s (proc %d)',
      jax.local_devices()[0],
      jax.process_index(),
  )
  host_barrier(config, 'model_load_06_before_vanilla_rollout')
  rollout_model_config = dataclasses.replace(
      model_config, remat_config=model_lib.RematConfig.NONE
  )
  logger.info(
      '[model] vanilla rollout remat=%s actor_remat=%s',
      rollout_model_config.remat_config.name,
      model_config.remat_config.name,
  )
  rollout_model = params_lib.create_model_from_safe_tensors(
      model_directory,
      rollout_model_config,
      mesh=rollout_mesh,
      dtype=jnp.bfloat16,
  )
  block_until_ready(nnx.state(rollout_model, nnx.Param))
  logger.info(
      '[model] vanilla rollout copy loaded proc=%d', jax.process_index()
  )
  host_barrier(config, 'model_load_07_after_vanilla_rollout')
  rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
      model=rollout_model,
      processor=processor,
      cache_config_or_size=config.rollout_cache_size,
      forced_vision_length=config.forced_vision_length,
      forced_vision_windows=config.forced_vision_windows,
      forced_vision_hw=config.forced_vision_hw,
  )
  logger.info(
      '[rollout] forced_vision_padding length=%s windows=%s hw=%s',
      config.forced_vision_length,
      config.forced_vision_windows,
      config.forced_vision_hw,
  )
  return rollout, rollout_model, rollout_config


def rollout_splits(local_batch_size: int, rollout_batch_size: int | None) -> int:
  """Resolve memory-only local rollout chunking."""
  if rollout_batch_size is None:
    return 1
  if rollout_batch_size < 1 or local_batch_size % rollout_batch_size:
    raise ValueError(
        f'local batch {local_batch_size} must be divisible by '
        f'QWEN3VL_ROLLOUT_BATCH_SIZE={rollout_batch_size}'
    )
  return local_batch_size // rollout_batch_size


def generate_in_chunks(
    rollout: Any,
    prompt_texts: list[str],
    images: list[Any],
    rollout_config: base_rollout.RolloutConfig,
    num_splits: int,
    step: int,
    host_config: TrainerConfig | None = None,
    progress_callback: Callable[[int, int, float], None] | None = None,
    continuous: bool = False,
) -> base_rollout.RolloutOutput:
  """Generate local rollout chunks and restore original batch ordering.

  ``continuous`` lets QWEN3VL_DECODE_CB_SLOTS > 0 decode every chunk in one
  continuously batched pool (same per-chunk seeds and row seeds as grouped
  decode). Callers that must keep per-chunk decoding (held-out evaluation)
  leave it False.
  """
  if num_splits < 1 or len(prompt_texts) % num_splits:
    raise ValueError(
        f'Prompt batch {len(prompt_texts)} is not divisible by {num_splits}.'
    )
  chunk_size = len(prompt_texts) // num_splits
  vision_targets = None
  measure_vision_shape = getattr(rollout, 'measure_vision_shape', None)
  set_vision_padding_target = getattr(
      rollout, 'set_vision_padding_target', None
  )
  vision_hard_caps = getattr(rollout, 'vision_hard_caps', None)
  if (
      callable(measure_vision_shape)
      and callable(set_vision_padding_target)
      and vision_hard_caps is not None
      and images
  ):
    # Measure only unique image-object groups. GRPO repeats each prompt image
    # G times, so this preprocesses 16 rather than 128 images per host. One
    # all-gather then resolves every chunk's cross-host bucket up front.
    shape_cache: dict[tuple[int, ...], tuple[int, int, int]] = {}
    local_shapes = []
    try:
      for index in range(num_splits):
        lo, hi = index * chunk_size, (index + 1) * chunk_size
        image_group = images[lo:hi]
        cache_key = tuple(id(image) for image in image_group)
        if cache_key not in shape_cache:
          shape_cache[cache_key] = measure_vision_shape(image_group)
        local_shapes.append(shape_cache[cache_key])
    except Exception:  # pylint: disable=broad-except
      # Still join the shape gather below with an invalid sentinel so every
      # host fails together at the shape check instead of waiting on a
      # barrier this host never reaches.
      logger.exception('[step %d] vision shape measurement failed', step)
      local_shapes = [(-1, -1, -1)] * num_splits
    local_shapes_array = np.asarray(local_shapes, dtype=np.int32)
    if jax.process_count() > 1 and host_config is None:
      raise RuntimeError(
          'Dynamic multi-host rollout vision bucketing requires host_config.'
      )
    gathered_shapes = (
        local_shapes_array[None, ...]
        if host_config is None
        else gather_host_int_array(
            host_config,
            f'rollout_vision_shapes_{step}',
            local_shapes_array,
        )
    )
    expected_shape = (jax.process_count(), num_splits, 3)
    if gathered_shapes.shape != expected_shape:
      raise RuntimeError(
          'Rollout vision shape all-gather returned an unexpected shape: '
          f'{gathered_shapes.shape}; expected {expected_shape}.'
      )
    vision_targets = resolve_actor_vision_padding_targets(
        gathered_shapes,
        max_patches=vision_hard_caps[0],
        max_windows=vision_hard_caps[1],
        max_hw=vision_hard_caps[2],
    )
    target_counts = {
        target: vision_targets.count(target)
        for target in sorted(set(vision_targets))
    }
    logger.info(
        '[step %d] rollout_vision_buckets counts=%s proc=%d/%d',
        step,
        target_counts,
        jax.process_index(),
        jax.process_count(),
    )
  use_continuous = (
      continuous and DECODE_CB_SLOTS > 0
      and hasattr(rollout, 'generate_continuous')
  )
  if num_splits == 1 and not use_continuous:
    started = time.perf_counter()
    logger.info(
        '[step %d] rollout chunk 1/1 start proc=%d prompts=%d seed=%s',
        step, jax.process_index(), len(prompt_texts), rollout_config.seed,
    )
    if vision_targets is not None:
      set_vision_padding_target(vision_targets[0])
    output = rollout.generate(
        prompts=prompt_texts, rollout_config=rollout_config, images=images
    )
    elapsed_sec = time.perf_counter() - started
    logger.info(
        '[step %d] rollout chunk 1/1 done proc=%d elapsed_sec=%.2f '
        'prompt_seq_len=%s completions=%d',
        step,
        jax.process_index(),
        elapsed_sec,
        getattr(output, 'prompt_seq_len', None),
        len(getattr(output, 'text', ()) or ()),
    )
    if progress_callback is not None:
      progress_callback(1, 1, elapsed_sec)
    return output

  base_seed = rollout_config.seed
  texts: list[str] = []
  tokens: list[np.ndarray] = []
  prompt_token_chunks: list[np.ndarray] = []
  logprobs: list[np.ndarray] = []
  terminated: list[bool] = []
  has_logprobs = True
  has_terminated = True
  prompt_seq_len = None
  group = DECODE_GROUP if (
      DECODE_GROUP > 1
      and num_splits % DECODE_GROUP == 0
      and hasattr(rollout, 'generate_group')
  ) else 1
  if use_continuous:
    group = num_splits
  if DECODE_GROUP > 1 and group == 1:
    # Not silent: the ungrouped path samples with one shared key per chunk, so
    # the random stream (not the distribution) differs from grouped decode.
    logger.warning(
        '[step %d] QWEN3VL_DECODE_GROUP=%d not applied (num_splits=%d, '
        'generate_group=%s); decoding chunks one by one',
        step, DECODE_GROUP, num_splits, hasattr(rollout, 'generate_group'),
    )
  try:
    for first_index in range(0, num_splits, group):
      indices = range(first_index, first_index + group)
      started = time.perf_counter()
      for index in indices:
        lo, hi = index * chunk_size, (index + 1) * chunk_size
        logger.info(
            '[step %d] rollout chunk %d/%d start proc=%d range=[%d,%d\) '
            'prompts=%d seed=%s',
            step, index + 1, num_splits, jax.process_index(), lo, hi, hi - lo,
            base_seed * 1000 + index,
        )
      if group == 1 and not use_continuous:
        index = first_index
        lo, hi = index * chunk_size, (index + 1) * chunk_size
        rollout_config.seed = base_seed * 1000 + index
        if vision_targets is not None:
          set_vision_padding_target(vision_targets[index])
        outputs = [rollout.generate(
            prompts=prompt_texts[lo:hi],
            rollout_config=rollout_config,
            images=images[lo:hi],
        )]
      else:
        requests = []
        for index in indices:
          lo, hi = index * chunk_size, (index + 1) * chunk_size
          chunk_config = copy.copy(rollout_config)
          chunk_config.seed = base_seed * 1000 + index
          requests.append(dict(
              prompts=prompt_texts[lo:hi],
              rollout_config=chunk_config,
              images=images[lo:hi],
              row_seeds=rollout.row_seeds(chunk_config.seed, hi - lo),
              vision_target=(
                  vision_targets[index] if vision_targets is not None else None
              ),
          ))
        if use_continuous:
          outputs = rollout.generate_continuous(
              requests, admit_rows=DECODE_CB_ADMIT, slots=DECODE_CB_SLOTS,
              segment_steps=DECODE_CB_SEGMENT, min_slots=DECODE_CB_MIN_SLOTS,
          )
        else:
          outputs = rollout.generate_group(requests)
      elapsed_sec = time.perf_counter() - started
      for index, output in zip(indices, outputs):
        lo, hi = index * chunk_size, (index + 1) * chunk_size
        logger.info(
            '[step %d] rollout chunk %d/%d done proc=%d range=[%d,%d\) '
            'elapsed_sec=%.2f prompt_seq_len=%s completions=%d',
            step, index + 1, num_splits, jax.process_index(), lo, hi,
            elapsed_sec,
            getattr(output, 'prompt_seq_len', None),
            len(getattr(output, 'text', ()) or ()),
        )
        if progress_callback is not None:
          progress_callback(index + 1, num_splits, elapsed_sec / group)
        texts.extend(output.text)
        tokens.extend(output.tokens)
        if output.logprobs is None:
          has_logprobs = False
        else:
          logprobs.extend(output.logprobs)
        output_terminated = getattr(output, 'terminated', None)
        if output_terminated is None:
          has_terminated = False
        else:
          terminated.extend(output_terminated)
        prompt_token_chunks.append(output.left_padded_prompt_tokens)
        if prompt_seq_len is None:
          prompt_seq_len = output.prompt_seq_len
        elif prompt_seq_len != output.prompt_seq_len:
          raise RuntimeError(
              'rollout sub-batch prompt_seq_len mismatch: '
              f'{prompt_seq_len} versus {output.prompt_seq_len}.'
          )
  finally:
    rollout_config.seed = base_seed
  return qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput(
      text=texts,
      logits=None,
      tokens=tokens,
      left_padded_prompt_tokens=np.concatenate(prompt_token_chunks, axis=0),
      logprobs=logprobs if has_logprobs else None,
      prompt_seq_len=prompt_seq_len,
      terminated=terminated if has_terminated else None,
  )


def runtime_identity() -> str:
  """Return process and environment identity for barrier diagnostics."""
  keys = (
      'TPU_WORKER_ID', 'TPU_WORKER_HOSTNAMES',
      'MEGASCALE_COORDINATOR_ADDRESS', 'JAX_COORDINATOR_ADDRESS',
      'JAX_PROCESS_ID', 'JAX_PROCESS_COUNT', 'QWEN3VL_RUN_ID', 'RUN_NAME',
  )
  env = ' '.join(f'{key}={os.environ.get(key)!r}' for key in keys)
  return (
      f'host={socket.gethostname()} '
      f'jax_proc={jax.process_index()}/{jax.process_count()} '
      f'local_devices={jax.local_device_count()} devices={jax.device_count()} '
      f'{env}'
  )


def host_barrier(
    config: TrainerConfig,
    name: str,
    *,
    timeout_ms: int | None = None,
) -> None:
  """Synchronize host phases through the coordination service."""
  if jax.process_count() == 1:
    return
  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        f'Multi-host run has no distributed client before barrier {name!r}.'
    )
  barrier_name = f'{config.run_id}_{name}'
  logger.info(
      '[model-load barrier] entering %s proc=%d/%d identity=%s',
      barrier_name, jax.process_index(), jax.process_count(), runtime_identity(),
  )
  started = time.perf_counter()
  if timeout_ms is None:
    timeout_ms = int(
        os.environ.get('QWEN3VL_MODEL_LOAD_BARRIER_TIMEOUT_MS', '180000')
    )
  client.wait_at_barrier(barrier_name, timeout_ms)
  logger.info(
      '[model-load barrier] exited %s proc=%d elapsed_sec=%.2f identity=%s',
      barrier_name, jax.process_index(), time.perf_counter() - started,
      runtime_identity(),
  )


def gather_host_int_array(
    config: TrainerConfig,
    phase: str,
    local_value: Any,
    *,
    timeout_ms: int | None = None,
) -> np.ndarray:
  """Gather a small integer array through coordination KV, never the TPU."""
  local = np.asarray(local_value, dtype=np.int32)
  if local.size < 1:
    raise ValueError('Host integer gather requires a non-empty array.')
  if jax.process_count() == 1:
    return local[None, ...]
  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        f'Multi-host integer gather has no client during {phase!r}.'
    )
  if timeout_ms is None:
    timeout_ms = int(os.environ.get(
        'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
    ))
  prefix = f'{config.run_id}_{phase}'
  payload = {
      'shape': list(local.shape),
      'values': local.reshape(-1).tolist(),
  }
  client.key_value_set(
      f'{prefix}_{jax.process_index()}',
      json.dumps(payload, separators=(',', ':')),
  )
  client.wait_at_barrier(f'{prefix}_ready', timeout_ms)
  arrays = []
  for process in range(jax.process_count()):
    record = json.loads(client.blocking_key_value_get(
        f'{prefix}_{process}', timeout_ms
    ))
    shape = tuple(int(value) for value in record['shape'])
    if shape != local.shape:
      raise RuntimeError(
          f'Host integer gather shape mismatch during {phase!r}: process '
          f'{process} has {shape}, local process has {local.shape}.'
      )
    values = np.asarray(record['values'], dtype=np.int32)
    if values.size != local.size:
      raise RuntimeError(
          f'Host integer gather payload size mismatch during {phase!r}.'
      )
    arrays.append(values.reshape(shape))
  return np.stack(arrays, axis=0)


def coordinate_primary_initialization(
    config: TrainerConfig,
    phase: str,
    primary_error: BaseException | None,
) -> None:
  """Publish a process-0 initialization outcome before any host proceeds."""
  process_index = jax.process_index()
  if process_index != 0 and primary_error is not None:
    raise ValueError('Only process 0 may publish an initialization error.')
  if jax.process_count() == 1:
    if primary_error is not None:
      raise RuntimeError(
          f'Primary initialization phase {phase!r} failed: '
          f'{type(primary_error).__name__}: {primary_error}'
      ) from primary_error
    return

  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        f'Multi-host run has no distributed client during {phase!r}.'
    )
  timeout_ms = int(
      os.environ.get('QWEN3VL_MODEL_LOAD_BARRIER_TIMEOUT_MS', '180000')
  )
  prefix = f'{config.run_id}_{phase}'
  status_key = f'{prefix}_primary_status'
  if process_index == 0:
    payload = {
        'ok': primary_error is None,
        'error': (
            None if primary_error is None
            else f'{type(primary_error).__name__}: {primary_error}'
        ),
    }
    client.key_value_set(status_key, json.dumps(payload))
  client.wait_at_barrier(f'{prefix}_status_ready', timeout_ms)
  raw_status = client.blocking_key_value_get(status_key, timeout_ms)
  status = json.loads(raw_status)
  if not status.get('ok'):
    raise RuntimeError(
        f'Primary initialization phase {phase!r} failed: '
        f'{status.get("error") or "unknown error"}.'
    ) from primary_error


def require_finite_update(
    config: TrainerConfig,
    *,
    rollout_step: int,
    optimizer_step: int,
    values: dict[str, float],
) -> None:
  """Fail every host before optimizer mutation when an update is non-finite."""
  normalized = {name: float(value) for name, value in values.items()}
  payload = {
      'process_index': jax.process_index(),
      'values': normalized,
      'finite': all(np.isfinite(value) for value in normalized.values()),
  }
  if jax.process_count() == 1:
    records = [payload]
  else:
    client = jax_distributed.global_state.client
    if client is None:
      raise RuntimeError(
          'Multi-host finite-update gate has no distributed client.'
      )
    timeout_ms = int(os.environ.get(
        'QWEN3VL_FINITE_GATE_TIMEOUT_MS', '180000'
    ))
    prefix = (
        f'{config.run_id}_finite_rollout_{rollout_step}_'
        f'optimizer_{optimizer_step}'
    )
    client.key_value_set(
        f'{prefix}_{jax.process_index()}',
        json.dumps(payload, sort_keys=True, allow_nan=True),
    )
    client.wait_at_barrier(f'{prefix}_ready', timeout_ms)
    records = [
        json.loads(client.blocking_key_value_get(
            f'{prefix}_{process}', timeout_ms
        ))
        for process in range(jax.process_count())
    ]
  invalid = [record for record in records if not record['finite']]
  if invalid:
    raise FloatingPointError(
        'Refusing optimizer mutation because the coordinated finite gate '
        f'failed before optimizer step {optimizer_step}: '
        f'{json.dumps(invalid, sort_keys=True, allow_nan=True)}'
    )


def post_rollout_barrier(config: TrainerConfig, step: int) -> float:
  """Mandatory host barrier between eager rollout and global collectives."""
  if jax.process_count() == 1:
    return 0.0
  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        'Multi-host run has no JAX distributed coordination client.'
    )
  timeout_ms = int(os.environ.get(
      'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
  ))
  barrier_name = f'{config.run_id}_post_rollout_{step}'
  proc = jax.process_index()
  arrival = {'identity': runtime_identity()}
  try:
    client.key_value_set(
        f'{barrier_name}_arrival_{proc}', json.dumps(arrival)
    )
  except Exception:
    logger.exception(
        '[step %d] failed to write post-rollout arrival metadata proc=%d',
        step, proc,
    )
  logger.info(
      '[step %d] BARRIER ARRIVAL name=%s proc=%d/%d identity=%s',
      step, barrier_name, proc, jax.process_count(), runtime_identity(),
  )
  started = time.perf_counter()
  try:
    client.wait_at_barrier(barrier_name, timeout_ms)
  except Exception:
    arrivals = {}
    missing = []
    for candidate in range(jax.process_count()):
      try:
        raw = client.blocking_key_value_get(
            f'{barrier_name}_arrival_{candidate}', 100
        )
        arrivals[str(candidate)] = json.loads(raw)
      except Exception:
        missing.append(candidate)
    logger.exception(
        '[step %d] BARRIER FAILED name=%s proc=%d/%d elapsed_sec=%.2f '
        'identity=%s missing_procs=%s arrivals=%s',
        step, barrier_name, proc, jax.process_count(),
        time.perf_counter() - started, runtime_identity(), missing,
        json.dumps(arrivals, sort_keys=True),
    )
    raise
  elapsed = time.perf_counter() - started
  logger.info(
      '[step %d] BARRIER EXIT name=%s proc=%d/%d elapsed_sec=%.2f '
      'identity=%s',
      step, barrier_name, proc, jax.process_count(), elapsed,
      runtime_identity(),
  )
  return elapsed


def gather_post_sync_timings(
    config: TrainerConfig, step: int, timings: dict[str, float]
) -> list[dict[str, float]] | None:
  """Gather host timings through coordination-service KV, not TPU."""
  if jax.process_count() == 1:
    return [timings]
  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError('Multi-host timing gather has no distributed client.')
  timeout_ms = int(os.environ.get(
      'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
  ))
  prefix = f'{config.run_id}_timings_{step}'
  client.key_value_set(
      f'{prefix}_{jax.process_index()}', json.dumps(timings)
  )
  client.wait_at_barrier(f'{prefix}_ready', timeout_ms)
  if jax.process_index() != 0:
    return None
  return [
      json.loads(client.blocking_key_value_get(f'{prefix}_{proc}', timeout_ms))
      for proc in range(jax.process_count())
  ]


def gather_wandb_metrics(
    config: TrainerConfig, step: int, payload: dict[str, Any]
) -> dict[str, np.ndarray] | None:
  """Gather process-local logging data without a TPU collective.

  The payload is used only for W&B aggregation.  Sending it through a device
  ``process_allgather`` can wedge behind asynchronous model collectives after
  an optimizer update.  Materialize it locally, then use the coordination
  service so logging never enters the TPU program's collective stream.
  """
  block_until_ready(payload)
  local = {name: np.asarray(value) for name, value in payload.items()}
  if jax.process_count() == 1:
    return {
        name: np.expand_dims(value, axis=0) for name, value in local.items()
    }

  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError('Multi-host W&B gather has no distributed client.')
  timeout_ms = int(os.environ.get(
      'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
  ))
  prefix = f'{config.run_id}_wandb_metrics_{step}'
  encoded = {
      name: {'shape': list(value.shape), 'values': value.tolist()}
      for name, value in local.items()
  }
  client.key_value_set(
      f'{prefix}_{jax.process_index()}',
      json.dumps(encoded, separators=(',', ':'), allow_nan=True),
  )
  logger.info(
      '[step %d] W&B host gather arrival proc=%d/%d',
      step, jax.process_index(), jax.process_count(),
  )
  client.wait_at_barrier(f'{prefix}_ready', timeout_ms)
  if jax.process_index() != 0:
    return None

  keys = [f'{prefix}_{proc}' for proc in range(jax.process_count())]
  try:
    records = [
        json.loads(client.blocking_key_value_get(key, timeout_ms))
        for key in keys
    ]
    expected_names = set(local)
    gathered: dict[str, np.ndarray] = {}
    for proc, record in enumerate(records):
      if set(record) != expected_names:
        raise RuntimeError(
            f'W&B metric keys differ on process {proc}: '
            f'{sorted(record)} != {sorted(expected_names)}.'
        )
    for name, expected in local.items():
      values = []
      for proc, record in enumerate(records):
        shape = tuple(record[name]['shape'])
        if shape != expected.shape:
          raise RuntimeError(
              f'W&B metric {name!r} shape differs on process {proc}: '
              f'{shape} != {expected.shape}.'
          )
        values.append(np.asarray(record[name]['values']))
      gathered[name] = np.stack(values, axis=0)
    logger.info('[step %d] W&B host gather complete', step)
    return gathered
  finally:
    # The coordination service retains KV entries until explicitly deleted.
    # Remove this rollout's payloads after process 0 has fetched them so a
    # long run does not accumulate hundreds of megabytes of logging data.
    for key in keys:
      client.key_value_delete(key)


def start_rollout_heartbeat(step: int):
  interval = int(os.environ.get('QWEN3VL_ROLLOUT_HEARTBEAT_SEC', '0'))
  if interval <= 0:
    return lambda: None
  done = threading.Event()
  started = time.perf_counter()

  def beat() -> None:
    while not done.wait(interval):
      logger.info(
          '[step %d] rollout heartbeat proc=%d/%d elapsed_sec=%.1f',
          step, jax.process_index(), jax.process_count(),
          time.perf_counter() - started,
      )

  threading.Thread(
      target=beat, name=f'rollout-heartbeat-step-{step}', daemon=True
  ).start()
  return done.set


def start_pyspy_timeout(config: TrainerConfig, stage: str, timeout_sec: int):
  """Dump the local process when a model-loading stage exceeds its limit."""
  if os.environ.get('QWEN3VL_MODEL_LOAD_PYSPY', '1') != '1' or timeout_sec <= 0:
    return lambda: None
  done = threading.Event()
  pid = os.getpid()
  proc = jax.process_index()
  worker_id = os.environ.get('JAX_PROCESS_ID', 'unknown')
  pyspy = os.environ.get(
      'PYSPY', 'py-spy'
  )
  output_path = (
      f'/tmp/qwen3vl_pyspy_{config.run_id}_{stage}_'
      f'jaxproc{proc}_worker{worker_id}_pid{pid}.txt'
  )

  def dump_if_waiting() -> None:
    if done.wait(timeout_sec):
      return
    logger.error(
        '[pyspy timeout] stage=%s marker not reached after %ds; '
        'dumping pid=%d to %s identity=%s',
        stage, timeout_sec, pid, output_path, runtime_identity(),
    )
    try:
      with open(output_path, 'w', encoding='utf-8') as file:
        file.write(
            f'stage={stage} pid={pid} proc={proc} worker={worker_id} '
            f'identity={runtime_identity()}\n'
        )
        file.flush()
        subprocess.run(
            ['sudo', pyspy, 'dump', '--pid', str(pid), '--native'],
            stdout=file,
            stderr=subprocess.STDOUT,
            timeout=int(os.environ.get('QWEN3VL_PYSPY_TIMEOUT_SEC', '180')),
            check=False,
        )
    except Exception:
      logger.exception(
          '[pyspy timeout] failed to dump stage=%s pid=%d to %s',
          stage, pid, output_path,
      )

  threading.Thread(
      target=dump_if_waiting, name=f'pyspy-timeout-{stage}', daemon=True
  ).start()
  return done.set
