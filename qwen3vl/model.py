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

"""Qwen3-VL model."""

import dataclasses
import os
import enum
from typing import Tuple

import flax
from flax import nnx
import jax
from jax import numpy as jnp
from jax.interpreters import pxla
import jax.sharding as shd
import jaxtyping
import numpy as np
from tunix.generate.mappings import BackendMappingMixin
from qwen3vl import decoder_attention
from qwen3vl import paged_decode

# Decoder causal-mask rule. 'index' (default): token i attends to tokens
# j <= i by sequence index, as HF Qwen3-VL (create_causal_mask) and MaxText do.
# 'position' (legacy): j <= i by the M-RoPE temporal position, which lets the
# tokens of one image (they share a temporal position) attend to each other in
# both directions. Measured against HF on Geo3K prompts (8B, fp32): mean KL
# 0.12 / 93.7% top-1 agreement for 'position' vs 0.017 / 98.4% for 'index'
# (the remainder is the bf16 vision tower).
CAUSAL_MASK_MODE = os.environ.get('QWEN3VL_CAUSAL_MASK', 'index')
if CAUSAL_MASK_MODE not in ('index', 'position'):
  raise ValueError(f'QWEN3VL_CAUSAL_MASK must be index or position; got {CAUSAL_MASK_MODE!r}')

# Dense KV-cache write strategy (see Attention.attend_projected).
# QWEN3VL_LOGITS_F32=1: LM-head einsum emits float32 logits. With bf16 output
# the logits are rounded to bf16 (step 0.125 at |logit| 16-32) unless XLA
# happens to fuse the contraction with the later f32 log-softmax: it does for
# completion micro-batch 1 but not for 2, where per-token logps then differ
# from an fp32 forward by ~0.06 on average (2026-10-12, analysis/mb2-check).
LOGITS_F32 = os.environ.get('QWEN3VL_LOGITS_F32') == '1'

# QWEN3VL_REMAT=block|dots|none: what the decoder's BLOCK rematerialization
# recomputes in the backward pass. 'block' (default) recomputes the attention
# and MLP sub-blocks entirely; 'dots' saves the outputs of non-batched matmuls
# (the projections) and recomputes the rest (attention scores, norms,
# activations); 'none' saves everything. Same arithmetic, different memory.
REMAT_MODE = os.environ.get('QWEN3VL_REMAT', 'block')
if REMAT_MODE not in ('block', 'dots', 'none'):
  raise ValueError(f'QWEN3VL_REMAT must be block, dots or none; got {REMAT_MODE!r}')


def _remat(fn):
  if REMAT_MODE == 'none':
    return fn
  if REMAT_MODE == 'dots':
    return nnx.remat(
        fn, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable
    )
  return nnx.remat(fn)

KV_WRITE_MODE = os.environ.get('QWEN3VL_KV_WRITE', 'per_row')
if KV_WRITE_MODE not in ('per_row', 'shared', 'shared_cond'):
  raise ValueError(f'QWEN3VL_KV_WRITE must be per_row, shared or shared_cond; got {KV_WRITE_MODE!r}')
from qwen3vl.vision import VisionEmbeddings
from qwen3vl.vision import VisionGridData
from qwen3vl.vision import VisionModel
from qwen3vl.vision import VisionModelConfig
from tunix.utils import compat
from tunix.utils import env_utils

env_utils.setup_sharding_environment()


LayerCache = dict[str, jaxtyping.Array]
Cache = dict[str, LayerCache]


class RematConfig(enum.Enum):
  NONE = enum.auto()  # No remat, all activations will be stored in HBM.
  BLOCK = enum.auto()  # Remat the attention and feed-forward sub-blocks.


@dataclasses.dataclass(slots=True, frozen=True)
class ShardingConfig:
  """Sharding configuration for Qwen3 model."""

  emb_vd: Tuple[str | None, ...]
  emb_dv: Tuple[str | None, ...]
  q_weight_dnh: Tuple[str | None, ...]
  kv_weight_dnh: Tuple[str | None, ...]
  o_weight_nhd: Tuple[str | None, ...]
  ffw_weight_df: Tuple[str | None, ...]
  ffw_weight_fd: Tuple[str | None, ...]
  rms_norm_weight: Tuple[str | None, ...]
  act_btd: Tuple[str | None, ...]
  act_btf: Tuple[str | None, ...]
  act_btnh: Tuple[str | None, ...]
  exp_weight_cdf: Tuple[str | None, ...]
  exp_weight_cfd: Tuple[str | None, ...]

  @staticmethod
  def get_default_sharding(is_sampling: bool = False):
    fsdp = 'fsdp' if not is_sampling else None

    return ShardingConfig(
        emb_vd=('tp', fsdp),
        emb_dv=(fsdp, 'tp'),
        q_weight_dnh=(fsdp, 'tp', None),
        kv_weight_dnh=(fsdp, 'tp', None),
        o_weight_nhd=('tp', None, fsdp),
        ffw_weight_df=(fsdp, 'tp'),
        ffw_weight_fd=('tp', fsdp),
        rms_norm_weight=('tp',),
        act_btd=('fsdp', None, None if is_sampling else 'tp'),
        act_btf=('fsdp', None, 'tp'),
        act_btnh=('fsdp', None, 'tp', None),
        exp_weight_cdf=('fsdp', None, 'tp'),
        exp_weight_cfd=('fsdp', 'tp', None),
    )


@dataclasses.dataclass(slots=True)
class ModelConfig:
  """Configuration for the Qwen3 model."""

  num_layers: int
  vocab_size: int
  embed_dim: int
  hidden_dim: int
  num_heads: int
  head_dim: int
  num_kv_heads: int
  rope_theta: int
  norm_eps: float
  use_tied_embedding: bool = False
  num_experts: int | None = None
  num_experts_per_tok: int | None = None
  shd_config: ShardingConfig = ShardingConfig.get_default_sharding()
  remat_config: RematConfig = RematConfig.NONE
  param_dtype: jnp.dtype = jnp.bfloat16
  decoder_attention_backend: str = (
      decoder_attention.DECODER_ATTENTION_BACKEND_XLA
  )
  vision_config: VisionModelConfig | None = None

  @classmethod
  def qwen3vl_2b(cls):
    return cls(
        num_layers=28,
        vocab_size=151936,
        embed_dim=2048,
        hidden_dim=6144,
        num_heads=16,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=5_000_000,
        use_tied_embedding=True,
        vision_config=VisionModelConfig(
            hidden_size=1024,
            out_hidden_size=2048,
            depth=24,
            num_heads=16,
            intermediate_size=4096,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            window_size=32,
            in_channels=3,
            num_position_embeddings=2304,
            deepstack_visual_indexes=(5, 11, 17),
            mrope_section=(24, 20, 20),
            image_pad_id=151655,
        ),
    )

  @classmethod
  def qwen3vl_4b(cls):
    return cls(
        num_layers=36,
        vocab_size=151936,
        embed_dim=2560,
        hidden_dim=9728,
        num_heads=32,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=5_000_000,
        use_tied_embedding=True,
        vision_config=VisionModelConfig(
            hidden_size=1024,
            out_hidden_size=2560,
            depth=24,
            num_heads=16,
            intermediate_size=4096,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            window_size=32,
            in_channels=3,
            num_position_embeddings=2304,
            deepstack_visual_indexes=(5, 11, 17),
            mrope_section=(24, 20, 20),
            image_pad_id=151655,
        ),
    )

  @classmethod
  def qwen3vl_8b(cls):
    return cls(
        num_layers=36,
        vocab_size=151936,
        embed_dim=4096,
        hidden_dim=12288,
        num_heads=32,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=5_000_000,
        use_tied_embedding=False,
        vision_config=VisionModelConfig(
            hidden_size=1152,
            out_hidden_size=4096,
            depth=27,
            num_heads=16,
            intermediate_size=4304,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            window_size=32,
            in_channels=3,
            num_position_embeddings=2304,
            deepstack_visual_indexes=(8, 16, 24),
            mrope_section=(24, 20, 20),
            image_pad_id=151655,
        ),
    )

  @classmethod
  def qwen3vl_32b(cls):
    return cls(
        num_layers=64,
        vocab_size=151936,
        embed_dim=5120,
        hidden_dim=25600,
        num_heads=64,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=5_000_000,
        use_tied_embedding=False,
        vision_config=VisionModelConfig(
            hidden_size=1152,
            out_hidden_size=5120,
            depth=27,
            num_heads=16,
            intermediate_size=4304,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            window_size=32,
            in_channels=3,
            num_position_embeddings=2304,
            deepstack_visual_indexes=(8, 16, 24),
            mrope_section=(24, 20, 20),
            image_pad_id=151655,
        ),
    )


def shard(x: jnp.ndarray, s: Tuple[str, ...]):
  if jax.devices()[0].platform == 'cpu':
    return x
  # Rollout enters jax.set_mesh, whereas actor training still uses the
  # legacy ``with mesh`` context. These are separate contexts in JAX 0.9.2.
  # Prefer the modern context, as the nested Splash boundaries do, and use
  # a PartitionSpec so JAX resolves its concrete devices outside tracing.
  if not shd.get_abstract_mesh().empty:
    return jax.lax.with_sharding_constraint(x, shd.PartitionSpec(*s))
  mesh = pxla.thread_resources.env.physical_mesh
  if mesh.empty:
    return x
  return jax.lax.with_sharding_constraint(
      x, shd.NamedSharding(mesh, shd.PartitionSpec(*s))
  )


class Einsum(nnx.Module):
  """Einsum is a convenience module for parameterized tensor multiplication."""

  def __init__(
      self,
      einsum_str: str,
      shape: flax.typing.Shape,
      *,
      rngs: nnx.Rngs,
      sharding: Tuple[str | None, ...],
      param_dtype: jnp.dtype = jnp.bfloat16,
  ):
    self.einsum_str = einsum_str
    self.shape = shape
    self.w = nnx.Param(
        nnx.initializers.normal(dtype=param_dtype)(rngs.params(), shape),
        sharding=sharding,
    )

  @jax.named_scope('einsum')
  def __call__(
      self,
      x: jaxtyping.ArrayLike,
      *,
      weight_sharding: Tuple[str | None, ...] | None = None,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      output_dtype: jnp.dtype | None = None,
  ) -> jaxtyping.Array:
    """Apply the projection while keeping the contraction Qwix-visible."""
    weight = (
        self.w if weight_sharding is None else shard(self.w, weight_sharding)
    )
    output = jnp.einsum(
        self.einsum_str,
        x,
        weight,
        precision=precision,
        preferred_element_type=preferred_element_type,
    )
    if output_dtype is not None:
      output = output.astype(output_dtype)
    return output


class CanonicalLinear(nnx.Linear):
  """NNX linear layer with an explicitly constrained projection path."""

  @jax.named_scope('linear')
  def project(
      self,
      x: jaxtyping.ArrayLike,
      *,
      einsum_str: str,
      weight_sharding: Tuple[str | None, ...],
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      output_dtype: jnp.dtype | None = None,
  ) -> jaxtyping.Array:
    """Project through ``kernel`` so Qwix can attach LoRA to this module."""
    weight = shard(self.kernel, weight_sharding)
    output = jnp.einsum(
        einsum_str,
        x,
        weight,
        precision=precision,
        preferred_element_type=preferred_element_type,
    )
    if self.bias is not None:
      output = output + self.bias
    if output_dtype is not None:
      output = output.astype(output_dtype)
    return output


class Embedder(nnx.Module):
  """Embedder module."""

  def __init__(
      self,
      vocab_size: int,
      embed_dim: int,
      *,
      rngs: nnx.Rngs,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
      param_dtype: jnp.dtype = jnp.bfloat16,
  ):
    self.input_embedding = nnx.Param(
        nnx.initializers.normal(dtype=param_dtype)(
            rngs.params(), (vocab_size, embed_dim)
        ),
        sharding=shd_config.emb_vd,
    )
    self.shd_config = shd_config

  @jax.named_scope('embedder_encode')
  def encode(self, x: jaxtyping.ArrayLike) -> jaxtyping.Array:
    x = self.input_embedding[(x,)]
    x = shard(x, self.shd_config.act_btd)
    return x

  @jax.named_scope('embedder_decode')
  def decode(self, x: jaxtyping.ArrayLike) -> jaxtyping.Array:
    """Project with tied embeddings without production resharding.

    Production model calls must use ``Qwen3VL.decode_logits`` so the
    contracted embedding dimension has the canonical sharding.  This helper
    remains useful for small, unsharded diagnostics.
    """
    return jnp.dot(x, self.input_embedding.T)


def get_rope_index(
    input_ids: jax.Array,  # [B, L]
    image_grid_thw: jax.Array | None,  # [N_images, 3]
    video_grid_thw: jax.Array | None,  # [N_videos, 3]
    attention_mask: jax.Array | None,  # [B, L]
    spatial_merge_size: int,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
) -> tuple[jax.Array, jax.Array]:
  """
  Computes 3D M-RoPE position ids for Qwen3-VL.

  Returns:
      position_ids: [3, B, L]  (t, h, w axes)
      mrope_position_deltas: [B, 1]
  """
  # Video frames are treated individually with timestamps —
  # expand each video entry into t separate single-frame entries.
  if video_grid_thw is not None:
    video_grid_thw = np.repeat(
        np.array(video_grid_thw),
        np.array(video_grid_thw)[:, 0],
        axis=0,
    )
    video_grid_thw[:, 0] = 1

  input_ids_np = np.array(input_ids)
  attn_mask_np = (
      np.ones_like(input_ids_np)
      if attention_mask is None
      else np.array(attention_mask)
  )

  image_grid_np = (
      np.array(image_grid_thw) if image_grid_thw is not None else None
  )
  video_grid_np = (
      np.array(video_grid_thw) if video_grid_thw is not None else None
  )

  B, L = input_ids_np.shape
  position_ids = np.zeros((3, B, L), dtype=np.int32)
  mrope_position_deltas = []

  image_index, video_index = 0, 0

  for i in range(B):
    tokens = input_ids_np[i][attn_mask_np[i] == 1]  # [L_i]
    input_tokens = tokens.tolist()

    # Count images and videos in this sequence
    vision_start_indices = np.where(tokens == vision_start_token_id)[0]
    vision_tokens = tokens[vision_start_indices + 1]
    image_nums = int((vision_tokens == image_token_id).sum())
    video_nums = int((vision_tokens == video_token_id).sum())

    llm_pos_ids_list = []
    st = 0
    remain_images, remain_videos = image_nums, video_nums

    for _ in range(image_nums + video_nums):
      # Find next image token position
      try:
        ed_image = (
            input_tokens.index(image_token_id, st)
            if remain_images > 0
            else len(input_tokens) + 1
        )
      except ValueError:
        ed_image = len(input_tokens) + 1
      # Find next video token position
      try:
        ed_video = (
            input_tokens.index(video_token_id, st)
            if remain_videos > 0
            else len(input_tokens) + 1
        )
      except ValueError:
        ed_video = len(input_tokens) + 1

      if ed_image < ed_video:
        t, h, w = image_grid_np[image_index]
        image_index += 1
        remain_images -= 1
        ed = ed_image
      else:
        t, h, w = video_grid_np[video_index]
        video_index += 1
        remain_videos -= 1
        ed = ed_video

      llm_grid_t = int(t)
      llm_grid_h = int(h) // spatial_merge_size
      llm_grid_w = int(w) // spatial_merge_size

      # Text segment before this vision block
      text_len = ed - st
      st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0

      # Text positions: all 3 axes identical (degenerates to 1D RoPE)
      text_pos = np.arange(text_len)[np.newaxis, :] + st_idx  # [1, text_len]
      text_pos = np.broadcast_to(text_pos, (3, text_len))  # [3, text_len]
      llm_pos_ids_list.append(text_pos)

      # Vision positions: 3D meshgrid over (t, h, w)
      t_index = np.tile(
          np.arange(llm_grid_t)[:, np.newaxis], (1, llm_grid_h * llm_grid_w)
      ).flatten()
      h_index = np.tile(
          np.arange(llm_grid_h)[np.newaxis, :, np.newaxis],
          (llm_grid_t, 1, llm_grid_w),
      ).flatten()
      w_index = np.tile(
          np.arange(llm_grid_w)[np.newaxis, np.newaxis, :],
          (llm_grid_t, llm_grid_h, 1),
      ).flatten()

      vis_pos = (
          np.stack([t_index, h_index, w_index]) + text_len + st_idx
      )  # [3, t*h*w]
      llm_pos_ids_list.append(vis_pos)

      st = ed + llm_grid_t * llm_grid_h * llm_grid_w

    # Trailing text after last vision block
    if st < len(input_tokens):
      st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
      text_len = len(input_tokens) - st
      text_pos = np.arange(text_len)[np.newaxis, :] + st_idx
      text_pos = np.broadcast_to(text_pos, (3, text_len))
      llm_pos_ids_list.append(text_pos)

    # Concatenate all segments: [3, L_i]
    llm_positions = np.concatenate(llm_pos_ids_list, axis=1)

    # Write into output, respecting the attention mask
    valid_positions = np.where(attn_mask_np[i] == 1)[0]
    position_ids[:, i, valid_positions] = llm_positions

    mrope_position_deltas.append(int(llm_positions.max()) + 1 - L)

  position_ids_jax = jnp.array(position_ids, dtype=jnp.int32)
  mrope_deltas_jax = jnp.array(mrope_position_deltas, dtype=jnp.int32)[
      :, np.newaxis
  ]

  return position_ids_jax, mrope_deltas_jax


def apply_rope(
    inputs: jaxtyping.Array,  # [B, L, N, H]
    positions: jaxtyping.Array,  # [3, B, L]
    head_dim: int,
    rope_theta: int,
    mrope_section: tuple[int, ...] | None = (24, 20, 20),
) -> jaxtyping.Array:
  # Text-only configs have no spatial M-RoPE sections.
  # Keep every rotary frequency on the temporal/text position row.
  if mrope_section is None:
    mrope_section = (head_dim // 2, 0, 0)

  fraction = 2 * jnp.arange(0, head_dim // 2, dtype=jnp.float32) / head_dim
  timescale = rope_theta**fraction  # [H/2]

  # [3, B, L, H/2]
  sinusoid_inp = (
      positions[:, :, :, jnp.newaxis].astype(jnp.float32)
      / timescale[jnp.newaxis, jnp.newaxis, jnp.newaxis, :]
  )

  # Interleaved mRoPE (matches HF apply_interleaved_mrope):
  # T-axis is the base; H and W overwrite their interleaved slots.
  # With mrope_section=(24,20,20) and H/2=64:
  #   H occupies [1,4,...,58], W occupies [2,5,...,59], T keeps the rest.
  freq = sinusoid_inp[0]  # [B, L, H/2] — T axis as base
  h_idx = jnp.arange(1, mrope_section[1] * 3, 3)  # [1, 4, ..., 3*s_h-2]
  w_idx = jnp.arange(2, mrope_section[2] * 3, 3)  # [2, 5, ..., 3*s_w-1]
  freq = freq.at[..., h_idx].set(sinusoid_inp[1][..., h_idx])
  freq = freq.at[..., w_idx].set(sinusoid_inp[2][..., w_idx])

  # [B, L, H/2] -> [B, L, 1, H/2]
  freq = freq[:, :, jnp.newaxis, :]
  sin = jnp.sin(freq)
  cos = jnp.cos(freq)

  first_half, second_half = jnp.split(inputs, 2, axis=-1)
  out = jnp.concatenate(
      [
          first_half * cos - second_half * sin,
          second_half * cos + first_half * sin,
      ],
      axis=-1,
  )
  return out.astype(inputs.dtype)


def make_causal_mask_from_positions(
    text_positions: jax.Array,  # [B, L]
    padding_mask: jax.Array | None = None,  # [B, L] - 1=real token, 0=padding
) -> jax.Array:
  """Creates a position-based causal attention mask for Qwen3-VL.

  Token i can attend to token j iff text_positions[b, j] <= text_positions[b, i].

  For pure text tokens (monotonically increasing positions) this is identical to
  the standard lower-triangular causal mask.  For vision tokens, which all share
  the same T-axis position id P, P <= P is always True, giving bidirectional
  attention within the image. That does NOT match HF create_causal_mask, which
  is causal by sequence index; Qwen3VL.__call__ therefore passes token indices
  here unless CAUSAL_MASK_MODE == 'position'.

  Args:
    text_positions: Text/temporal axis of the 3D M-RoPE position ids, i.e.
      positions[0] from get_rope_index.  Shape [B, L].
    padding_mask: Optional 2D padding mask (1 = real token, 0 = padding).
      When supplied, padded key positions are blocked from being attended to.

  Returns:
    Boolean mask of shape [B, L, L].  True means the query can attend to the
    key; False means the key is masked out.
  """
  # [B, L, 1] and [B, 1, L] broadcast to [B, L, L]
  query_pos = text_positions[:, :, None]  # [B, L, 1]
  key_pos = text_positions[:, None, :]  # [B, 1, L]
  mask = key_pos <= query_pos  # [B, L, L]
  if padding_mask is not None:
    mask = mask & padding_mask[:, None, :].astype(jnp.bool_)
  return mask


class RMSNorm(nnx.Module):
  """RMSNorm layer."""

  def __init__(
      self,
      dim: int,
      *,
      norm_eps: float = 1e-06,
      rngs: nnx.Rngs,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
      param_dtype: jnp.dtype = jnp.bfloat16,
  ):
    self.w = nnx.Param(
        nnx.initializers.ones_init()(rngs.params(), dim).astype(param_dtype),
        sharding=shd_config.rms_norm_weight,
    )
    self.norm_eps = norm_eps
    self.shd_config = shd_config

  @jax.named_scope('rms_norm')
  def __call__(self, x: jaxtyping.Array) -> jaxtyping.Array:
    # The actor shards D over TP while the rollout model replicates it.
    # Canonicalize D before the reduction so both paths use the same local
    # FP32 summation tree.
    batch_axis = self.shd_config.act_btd[0]
    x = shard(x, (batch_axis, None, None))
    dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    # Use rsqrt (single hardware op) to match PyTorch's
    #   hidden *= torch.rsqrt(variance + eps)
    # Using sqrt+divide gives IEEE-754 exact results but can differ from
    # rsqrt by 1 ULP in float32.
    rms_inv = jax.lax.rsqrt(
        jnp.mean(x_f32**2, axis=-1, keepdims=True) + self.norm_eps
    )
    weight = shard(self.w, (None,))
    return weight * (x_f32 * rms_inv).astype(dtype)


class Attention(nnx.Module):
  """Attention module."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      param_dtype: jnp.dtype = jnp.bfloat16,
  ):
    self.config = config
    self.shd_config = config.shd_config
    # These Einsum modules preserve checkpoint-compatible parameter names and
    # shapes. Their call paths reshard ``.w`` into the canonical layouts while
    # keeping each contraction visible to Qwix for LoRA injection.
    self.q_proj = Einsum(
        einsum_str='BTD,DNH->BTNH',
        shape=(config.embed_dim, config.num_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.q_weight_dnh,
        param_dtype=param_dtype,
    )
    self.k_proj = Einsum(
        einsum_str='BSD,DKH->BSKH',
        shape=(config.embed_dim, config.num_kv_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.kv_weight_dnh,
        param_dtype=param_dtype,
    )
    self.v_proj = Einsum(
        einsum_str='BSD,DKH->BSKH',
        shape=(config.embed_dim, config.num_kv_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.kv_weight_dnh,
        param_dtype=param_dtype,
    )
    self.o_proj = Einsum(
        einsum_str='BTNH,NHD->BTD',
        shape=(config.num_heads, config.head_dim, config.embed_dim),
        rngs=rngs,
        sharding=self.shd_config.o_weight_nhd,
        param_dtype=param_dtype,
    )
    self.q_norm = RMSNorm(
        config.head_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=self.shd_config,
        param_dtype=param_dtype,
    )
    self.k_norm = RMSNorm(
        config.head_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=self.shd_config,
        param_dtype=param_dtype,
    )
    self.n_rep = config.num_heads // config.num_kv_heads
    self.scale = self.head_dim**-0.5

  def block(
      self,
      x: jaxtyping.Array,
      positions: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: (
          jaxtyping.Array
          | decoder_attention.DecoderAttentionMask
          | None
      ),
  ) -> tuple[LayerCache | None, jaxtyping.Array]:
    query_proj, key_proj, value_proj = self.project_qkv(x, positions)
    return self.attend_projected(
        query_proj,
        key_proj,
        value_proj,
        cache,
        attn_mask,
    )

  def project_qkv(
      self,
      x: jaxtyping.Array,
      positions: jaxtyping.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project, normalize, and rotate Q/K/V without invoking attention."""
    # As in the MLP, the contracted D axis must be replicated across TP.
    # Keeping x on act_btd while q/k/v weights shard D over FSDP makes XLA
    # reshard the same contraction over two unrelated mesh axes.  Besides
    # being needlessly expensive, that layout produced different BF16 results
    # for identical FSDP rows and for the actor versus local rollout meshes.
    batch_axis = self.shd_config.act_btd[0]
    x = shard(x, (batch_axis, None, None))
    query_proj = self.q_proj(
        x,
        weight_sharding=(None, self.shd_config.q_weight_dnh[1], None),
    )
    key_proj = self.k_proj(
        x,
        weight_sharding=(None, self.shd_config.kv_weight_dnh[1], None),
    )
    value_proj = self.v_proj(
        x,
        weight_sharding=(None, self.shd_config.kv_weight_dnh[1], None),
    )

    def _head_norm(
        inputs: jax.Array, norm: RMSNorm
    ) -> jax.Array:
      dtype = inputs.dtype
      inputs_f32 = inputs.astype(jnp.float32)
      rms_inv = jax.lax.rsqrt(
          jnp.mean(inputs_f32**2, axis=-1, keepdims=True)
          + norm.norm_eps
      )
      # N/K is TP-sharded and the per-head H axis is replicated, so the
      # q/k normalization weight must be replicated across TP as well.
      weight = shard(norm.w, (None,))
      return weight * (inputs_f32 * rms_inv).astype(dtype)

    query_proj = _head_norm(query_proj, self.q_norm)
    key_proj = _head_norm(key_proj, self.k_norm)

    query_proj = shard(query_proj, self.shd_config.act_btnh)
    key_proj = shard(key_proj, self.shd_config.act_btnh)
    value_proj = shard(value_proj, self.shd_config.act_btnh)

    mrope_section = None
    if self.config.vision_config is not None:
      mrope_section = self.config.vision_config.mrope_section
    query_proj = apply_rope(
        query_proj,
        positions,
        head_dim=self.head_dim,
        rope_theta=self.config.rope_theta,
        mrope_section=mrope_section,
    )
    key_proj = apply_rope(
        key_proj,
        positions,
        head_dim=self.head_dim,
        rope_theta=self.config.rope_theta,
        mrope_section=mrope_section,
    )

    return query_proj, key_proj, value_proj

  def _attend_paged(
      self,
      query_proj: jax.Array,
      key_proj: jax.Array,
      value_proj: jax.Array,
      cache: LayerCache,
      attn_mask: jaxtyping.Array | None,
  ) -> tuple[LayerCache, jaxtyping.Array]:
    """Paged KV cache path (QWEN3VL_PAGED_DECODE=1); see paged_decode."""
    seq_len = query_proj.shape[1]
    batch_axis = self.shd_config.act_btd[0]
    end_index = cache['end_index']
    if seq_len > 1:
      # Prefill: attend among the prompt's own K/V with the unchanged causal +
      # padding mask (identical to attending over a cache holding only these
      # tokens), then store the real tokens at slots [0, real_len).
      if attn_mask is None or isinstance(
          attn_mask, decoder_attention.DecoderAttentionMask
      ):
        raise TypeError(
            'Paged decode prefill needs the dense [B, T, keys] mask.'
        )
      prompt_mask = attn_mask[..., :seq_len]
      qkv = jax.nn.dot_product_attention(
          query_proj,
          key_proj,
          value_proj,
          mask=jnp.expand_dims(prompt_mask, -3),
          scale=self.scale,
      )
      real_len = paged_decode.prefill_real_lengths(attn_mask, seq_len)
      new_k = paged_decode.write_prefill(cache['k'], key_proj, real_len)
      new_v = paged_decode.write_prefill(cache['v'], value_proj, real_len)
      new_end = end_index + real_len
    else:
      new_k = paged_decode.write_decode(cache['k'], key_proj, end_index)
      new_v = paged_decode.write_decode(cache['v'], value_proj, end_index)
      qkv = paged_decode.decode_attention(
          query_proj,
          new_k,
          new_v,
          end_index + 1,
          scale=self.scale,
          batch_axis=self.shd_config.act_btnh[0],
          head_axis=self.shd_config.act_btnh[2],
      )
      new_end = end_index + 1
    outputs = self.o_proj(
        qkv,
        weight_sharding=(
            self.shd_config.o_weight_nhd[0],
            None,
            None,
        ),
    )
    outputs = shard(outputs, (batch_axis, None, None))
    outputs = shard(outputs, self.shd_config.act_btd)
    return {'k': new_k, 'v': new_v, 'end_index': new_end}, outputs

  def attend_projected(
      self,
      query_proj: jax.Array,
      key_proj: jax.Array,
      value_proj: jax.Array,
      cache: LayerCache | None,
      attn_mask: (
          jaxtyping.Array
          | decoder_attention.DecoderAttentionMask
          | None
      ),
  ) -> tuple[LayerCache | None, jaxtyping.Array]:
    """Apply attention and the output projection to prepared Q/K/V."""
    seq_len = query_proj.shape[1]
    batch_axis = self.shd_config.act_btd[0]

    if cache is not None and paged_decode.ENABLED:
      return self._attend_paged(
          query_proj, key_proj, value_proj, cache, attn_mask
      )

    if cache is not None:
      end_index = cache['end_index']

      def _update_cache_row(
          cache_row: jax.Array,
          update_row: jax.Array,
          row_end_index: jax.Array,
      ) -> jax.Array:
        return jax.lax.dynamic_update_slice(
            cache_row,
            update_row,
            (row_end_index, 0, 0),
        )

      # Each row owns its cache cursor.  Using end_index[0] silently writes
      # every row at row 0's position when callers decode ragged/chunked
      # sequences. This is a fixed-capacity buffer, not a ring: callers must
      # provision enough space for prefill plus every generated token.
      #
      # vmap over per-row cursors becomes a 16-index scatter that XLA expands
      # into a loop over the rows (~7.5 ms of a ~20 ms TPU decode step). When
      # every row shares one cursor (the sampler's case: one padded prefill,
      # then +1 per step for every row) a single dynamic_update_slice does the
      # same write. KV_WRITE_MODE: 'per_row' (vmap), 'shared' (one slice at
      # end_index[0]; only valid when all cursors match), 'shared_cond'
      # (checks equality at run time and falls back to per_row).
      def _write_cache(cache_arr, update):
        def per_row(_):
          return jax.vmap(_update_cache_row)(cache_arr, update, end_index)

        def shared(_):
          return jax.lax.dynamic_update_slice(
              cache_arr, update.astype(cache_arr.dtype),
              (0, end_index[0], 0, 0),
          )

        if KV_WRITE_MODE == 'shared':
          return shared(None)
        if KV_WRITE_MODE == 'shared_cond':
          return jax.lax.cond(
              jnp.all(end_index == end_index[0]), shared, per_row, None
          )
        return per_row(None)

      value_proj = _write_cache(cache['v'], value_proj)
      key_proj = _write_cache(cache['k'], key_proj)

    # GQA attention: query [B,T,N,H], key/value [B,S,K,H]. The Splash backend
    # consumes compact temporal positions and key validity so its mask remains
    # O(B * sequence); XLA retains the materialized dense oracle.
    if (
        self.config.decoder_attention_backend
        == decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
        and seq_len > 1
    ):
      if not isinstance(attn_mask, decoder_attention.DecoderAttentionMask):
        raise TypeError(
            'Decoder Splash attention requires DecoderAttentionMask; got '
            f'{type(attn_mask).__name__}.'
        )
      qkv = decoder_attention.splash_decoder_attention(
          query_proj,
          key_proj,
          value_proj,
          attn_mask,
          scale=self.scale,
          batch_axis=self.shd_config.act_btnh[0],
          head_axis=self.shd_config.act_btnh[2],
          interpret=jax.default_backend() != 'tpu',
      )
    elif self.config.decoder_attention_backend not in (
        decoder_attention.DECODER_ATTENTION_BACKEND_XLA,
        decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH,
    ):
      raise ValueError(
          'Unsupported decoder attention backend: '
          f'{self.config.decoder_attention_backend!r}.'
      )
    elif isinstance(attn_mask, decoder_attention.DecoderAttentionMask):
      qkv = decoder_attention.dense_decoder_attention(
          query_proj,
          key_proj,
          value_proj,
          attn_mask,
          scale=self.scale,
      )
    else:
      mask = (
          jnp.expand_dims(attn_mask, -3)
          if attn_mask is not None
          else None
      )
      qkv = jax.nn.dot_product_attention(
          query_proj, key_proj, value_proj, mask=mask, scale=self.scale
      )

    outputs = self.o_proj(
        qkv,
        weight_sharding=(
            self.shd_config.o_weight_nhd[0],
            None,
            None,
        ),
    )
    outputs = shard(outputs, (batch_axis, None, None))
    outputs = shard(outputs, self.shd_config.act_btd)

    if cache is not None:
      new_cache = {
          'v': value_proj,
          'k': key_proj,
          'end_index': cache['end_index'] + seq_len,
      }
    else:
      new_cache = None

    return new_cache, outputs

  @jax.named_scope('attention')
  def __call__(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None,
  ) -> tuple[LayerCache | None, jaxtyping.Array]:
    if (
        self.config.remat_config == RematConfig.BLOCK
        and self.config.decoder_attention_backend
        != decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
    ):
      # nnx.remat needs to be applied to the unbound function and take self
      # as the first argument.
      return _remat(self.block.__func__)(
          self, x, segment_pos, cache, attn_mask
      )
    # When Splash is selected, JAX 0.9.2 cannot lower shard_map nested inside
    # remat: eager execution asserts on a manual HLO sharding and outer
    # nnx.jit leaks a ShardMapTracer. Splash already supplies its own
    # memory-bounded custom VJP, so keep the surrounding attention projections
    # outside remat while retaining BLOCK remat for every MLP. The production
    # completion-gradient memory probe validates the resulting footprint.
    return self.block(x, segment_pos, cache, attn_mask)

  @property
  def head_dim(self):
    return self.o_proj.shape[1]

  @property
  def num_heads(self):
    return self.q_proj.shape[1]

  @property
  def num_kv_heads(self):
    return self.k_proj.shape[1]


class MLP(nnx.Module):
  """MLP module."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      param_dtype: jnp.dtype = jnp.bfloat16,
  ):
    self.config = config
    self.shd_config = config.shd_config
    kernel_init_fn = nnx.initializers.zeros_init()
    self.gate_proj = CanonicalLinear(
        in_features=config.embed_dim,
        out_features=config.hidden_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            kernel_init_fn, self.shd_config.ffw_weight_df
        ),
        param_dtype=param_dtype,
    )
    self.up_proj = CanonicalLinear(
        in_features=config.embed_dim,
        out_features=config.hidden_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            kernel_init_fn, self.shd_config.ffw_weight_df
        ),
        param_dtype=param_dtype,
    )
    self.down_proj = CanonicalLinear(
        in_features=config.hidden_dim,
        out_features=config.embed_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            kernel_init_fn, self.shd_config.ffw_weight_fd
        ),
        param_dtype=param_dtype,
    )

  def block(self, x: jaxtyping.ArrayLike) -> jaxtyping.Array:
    # Column-parallel gate/up projections require the contracted model
    # dimension to be replicated across TP.  Leaving ``x`` on ``act_btd``
    # shards D over TP while the checkpoint weights shard D over FSDP; that
    # two-axis reshard produced process/row-slot-dependent BF16 results on a
    # multi-host v5p mesh.  Keep the parameters FSDP-sharded at rest, but
    # gather their contracted/output dimensions only for the projection.
    batch_axis = self.shd_config.act_btd[0]
    x = shard(x, (batch_axis, None, None))
    gate = self.gate_proj.project(
        x,
        einsum_str='BTD,DF->BTF',
        weight_sharding=(None, self.shd_config.ffw_weight_df[1]),
    )
    up = self.up_proj.project(
        x,
        einsum_str='BTD,DF->BTF',
        weight_sharding=(None, self.shd_config.ffw_weight_df[1]),
    )
    activations = nnx.silu(gate) * up
    activations = shard(activations, self.shd_config.act_btf)
    outputs = self.down_proj.project(
        activations,
        einsum_str='BTF,FD->BTD',
        weight_sharding=(self.shd_config.ffw_weight_fd[0], None),
    )
    outputs = shard(outputs, (batch_axis, None, None))
    return shard(outputs, self.shd_config.act_btd)

  @jax.named_scope('feed_forward')
  def __call__(self, x: jaxtyping.ArrayLike) -> jaxtyping.Array:
    # Match Tunix's Qwen3 memory policy: BLOCK rematerializes both major
    # decoder sub-blocks. Attention already follows this policy above; without
    # the corresponding MLP wrapper, long-sequence GRPO backward programs
    # retain every feed-forward activation across all decoder layers.
    if self.config.remat_config == RematConfig.BLOCK:
      return _remat(self.block.__func__)(self, x)
    return self.block(x)


class DecoderLayer(nnx.Module):
  """DecoderLayer."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
  ):
    self.input_layernorm = RMSNorm(
        config.embed_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=shd_config,
        param_dtype=config.param_dtype,
    )
    self.attn = Attention(
        config=config,
        rngs=rngs,
        param_dtype=config.param_dtype,
    )
    self.post_attention_layernorm = RMSNorm(
        config.embed_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=shd_config,
        param_dtype=config.param_dtype,
    )
    if config.num_experts is not None:
      raise ValueError('MoE layers are not yet implemented for Qwen3-VL')

    self.mlp = MLP(
        config=config,
        rngs=rngs,
        param_dtype=config.param_dtype,
    )

  def norm_mlp_block(self, x: jaxtyping.Array) -> jaxtyping.Array:
    """Pure post-attention sub-block that is safe to rematerialize."""
    return self.mlp.block(self.post_attention_layernorm(x))

  def norm_attention_inputs_block(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure pre-attention projection prefix, excluding Splash itself."""
    return self.attn.project_qkv(self.input_layernorm(x), segment_pos)

  def __call__(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array,
  ) -> tuple[LayerCache | None, jaxtyping.Array]:
    if (
        self.mlp.config.remat_config == RematConfig.BLOCK
        and self.attn.config.decoder_attention_backend
        == decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
    ):
      # Checkpoint only the pure normalization/projection/RoPE prefix. Its
      # Q/K/V outputs remain the inputs to Splash's custom VJP, while the
      # normalized [B, T, D] input no longer stays resident for every decoder
      # layer. Splash shard_map itself deliberately remains outside remat.
      query, key, value = _remat(
          self.norm_attention_inputs_block.__func__
      )(self, x, segment_pos)
      cache, attn_output = self.attn.attend_projected(
          query,
          key,
          value,
          cache,
          attn_mask,
      )
    else:
      inputs_normalized = self.input_layernorm(x)
      cache, attn_output = self.attn(
          inputs_normalized,
          segment_pos,
          cache,
          attn_mask,
      )
    attn_output += x
    residual = attn_output
    if self.mlp.config.remat_config == RematConfig.BLOCK:
      # Keep the post-attention RMSNorm inside the MLP checkpoint. Starting
      # rematerialization after the norm retains one more [B, T, D] activation
      # per decoder layer, which is enough to prevent a second long-sequence
      # gradient from loading beside the donated accumulator. This block is
      # pure dense math and never nests decoder Splash shard_map under remat.
      outputs = _remat(self.norm_mlp_block.__func__)(self, attn_output)
    else:
      outputs = self.norm_mlp_block(attn_output)
    outputs = residual + outputs
    return cache, shard(outputs, self.mlp.shd_config.act_btd)


class Qwen3VL(BackendMappingMixin, nnx.Module):
  """Qwen3-VL model."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
  ):
    self.config = config
    self.embedder = Embedder(
        vocab_size=config.vocab_size,
        embed_dim=config.embed_dim,
        rngs=rngs,
        shd_config=shd_config,
        param_dtype=config.param_dtype,
    )
    self.layers = compat.ModuleList([
        DecoderLayer(config=config, rngs=rngs, shd_config=shd_config)
        for _ in range(config.num_layers)
    ])
    self.final_norm = RMSNorm(
        config.embed_dim,
        rngs=rngs,
        norm_eps=config.norm_eps,
        shd_config=shd_config,
        param_dtype=config.param_dtype,
    )
    if not config.use_tied_embedding:
      self.lm_head = Einsum(
          einsum_str='BTD,DV->BTV',
          shape=(config.embed_dim, config.vocab_size),
          rngs=rngs,
          sharding=shd_config.emb_dv,
          param_dtype=config.param_dtype,
      )
    self.visual = (
        VisionModel(self.config.vision_config, rngs=rngs)
        if self.config.vision_config
        else None
    )

  def init_cache(
      self, batch_size: int, cache_size: int, dtype: jnp.dtype
  ) -> Cache:
    """Initializes the cache for the model."""
    config = self.config
    shape = (batch_size, cache_size, config.num_kv_heads, config.head_dim)
    if paged_decode.ENABLED:
      shape = paged_decode.cache_shape(
          batch_size, cache_size, config.num_kv_heads, config.head_dim
      )
    k = jnp.zeros(shape, dtype=dtype)
    v = jnp.zeros(shape, dtype=dtype)
    end_index = jnp.zeros((batch_size,), dtype=jnp.int32)
    # Jax array is immutable, so updates to each layer creates new arrays.
    return {
        f'layer_{i}': {'k': k, 'v': v, 'end_index': end_index}
        for i in range(config.num_layers)
    }

  def decode_logits(self, x: jax.Array) -> jax.Array:
    """Project hidden states to vocabulary logits with one TP contraction.

    ``act_btd`` shards the hidden ``D`` dimension over TP, while the
    checkpoint LM-head layout shards that same ``D`` dimension over FSDP.
    Contracting those layouts directly makes XLA reshard the reduction over
    two unrelated mesh axes.  On a multi-host v5p mesh that produced
    row-slot-dependent BF16 logits even when every input row was bit-exact.

    Replicate the contracted ``D`` dimension and retain only vocabulary
    sharding over TP.  This is the same canonical contraction used by the
    attention and MLP projections.
    """
    batch_axis = self.config.shd_config.act_btd[0]
    x = shard(x, (batch_axis, None, None))
    if self.config.use_tied_embedding:
      vocab_axis = self.config.shd_config.emb_vd[0]
      embedding = shard(
          self.embedder.input_embedding, (vocab_axis, None)
      )
      logits = jnp.einsum(
          'BTD,VD->BTV', x, embedding,
          preferred_element_type=jnp.float32 if LOGITS_F32 else None,
      )
    else:
      vocab_axis = self.config.shd_config.emb_dv[1]
      lm_head_weight = shard(self.lm_head.w, (None, vocab_axis))
      logits = jnp.einsum(
          'BTD,DV->BTV', x, lm_head_weight,
          preferred_element_type=jnp.float32 if LOGITS_F32 else None,
      )
    return shard(logits, (batch_axis, None, vocab_axis))

  def __call__(
      self,
      input_tokens: jaxtyping.Array,  # [B, L]
      positions: jaxtyping.Array,  # [3, B, L] - 3D M-RoPE position ids from get_rope_index
      pixel_values: jaxtyping.Array | None,
      # Local rollout: [N_tokens, patch_volume].
      # Distributed actor: [B, N_tokens, patch_volume], with B on FSDP.
      vision_precomputed: VisionGridData | None,
      cache: Cache | None,  # (sequence length L')
      padding_mask: jaxtyping.Array | None,  # [B, L]
      output_hidden_states: bool = False,
      last_token_logits_only: bool = False,
      decode_validity_mask_only: bool = False,
  ) -> tuple[jaxtyping.Array, Cache | None]:
    """Qwen3-VL model.

    Args:
      input_tokens: input sequence of tokens.
      positions: 3D M-RoPE position ids, shape [3, B, L].  Row 0 is the
        text/temporal axis used for causal masking; rows 1-2 are the spatial
        H/W axes used only for RoPE.  Obtained from get_rope_index().
      cache: Attention KV cache or None.
      padding_mask: Optional 2D padding mask of shape [B, L], where 1
        indicates a real token and 0 indicates padding.  A position-based
        causal mask is built internally from positions[0] and this mask.
      output_hidden_states: whether to output the hidden states.
      last_token_logits_only: project only the final hidden state through the
        vocabulary head. Autoregressive prefill needs only this distribution;
        slicing before the projection avoids materializing ``[B, L, V]``.
      decode_validity_mask_only: decode steps attend to exactly the cache
        slots that padding_mask marks valid, without the ``slot <= end_index``
        causal bound. The ring KV cache of continuous batching
        (Qwen3VLSampler.generate_continuous_with_tokens) needs this: a row's
        slots wrap around the cache, and its validity mask alone excludes
        padding, other occupants' stale slots and not-yet-generated slots.

    Returns:
      predicted_logits, new_cache

      predicted_logits: output logits predicted by the model
      new_cache: updated cache if the input cache is not None, None elsewhere.
    """
    new_cache = None if cache is None else {}
    x = self.embedder.encode(input_tokens)
    bsz = x.shape[0]

    # Build the decoder mask from the text/temporal axis of M-RoPE positions.
    # Splash keeps this representation compact; the legacy XLA path
    # materializes the identical boolean matrix.
    text_positions = positions[0]  # [B, L]
    seq_len_q = text_positions.shape[1]
    # Positions that define causality (see CAUSAL_MASK_MODE): token indices by
    # default, or the legacy M-RoPE temporal positions.
    if CAUSAL_MASK_MODE == 'index':
      mask_positions = jnp.broadcast_to(
          jnp.arange(seq_len_q, dtype=text_positions.dtype)[None, :],
          text_positions.shape,
      )
    else:
      mask_positions = text_positions
    use_compact_splash_mask = (
        self.config.decoder_attention_backend
        == decoder_attention.DECODER_ATTENTION_BACKEND_SPLASH
        and seq_len_q > 1
    )
    if use_compact_splash_mask:
      key_positions = mask_positions
      key_valid = (
          padding_mask.astype(jnp.bool_)
          if padding_mask is not None
          else jnp.ones_like(text_positions, dtype=jnp.bool_)
      )
      if cache is not None:
        first_layer_cache = next(iter(cache.values()))
        cache_size = first_layer_cache['k'].shape[2 if paged_decode.ENABLED else 1]
        pad_len = cache_size - key_positions.shape[-1]
        if pad_len < 0:
          raise ValueError(
              f'Prefill length {key_positions.shape[-1]} exceeds cache '
              f'length {cache_size}.'
          )
        if pad_len:
          key_positions = jnp.pad(
              key_positions, [(0, 0), (0, pad_len)]
          )
          key_valid = jnp.pad(
              key_valid,
              [(0, 0), (0, pad_len)],
              constant_values=False,
          )
      causal_mask = decoder_attention.DecoderAttentionMask(
          query_positions=mask_positions,
          key_positions=key_positions,
          key_valid=key_valid,
      )
    else:
      causal_mask = make_causal_mask_from_positions(
          mask_positions, padding_mask
      )

      # When a KV cache is provided the stored keys/values span the full cache
      # size, so the key axis of the attention score matrix is [B, heads, L,
      # cache_size] rather than [B, heads, L, L].  Extend the causal mask to
      # cover the cache key dimension.
      if cache is not None:
        first_layer_cache = next(iter(cache.values()))
        cache_size = first_layer_cache['k'].shape[2 if paged_decode.ENABLED else 1]
        if seq_len_q == 1:
          # Decode step: attend to all filled cache slots (0..end_index
          # inclusive, since Attention.block writes the new token before
          # computing attention).
          end_index = first_layer_cache['end_index']  # [B]
          cache_pos = jnp.arange(cache_size)  # [cache_size]
          if decode_validity_mask_only:
            if padding_mask is None:
              raise ValueError(
                  'decode_validity_mask_only needs the [B, cache] validity '
                  'mask.'
              )
            causal_mask = jnp.ones((bsz, 1, cache_size), jnp.bool_)
          else:
            causal_mask = (
                cache_pos[None, None, :] <= end_index[:, None, None]
            ).astype(jnp.bool_)
          # Gate out KV slots holding pad / not-yet-generated tokens. Without
          # this, left-padded prompts leave hundreds of pad-token K/V entries
          # in the cache that the decode token would attend to, producing
          # incoherent output. padding_mask is [B, buffer_len]; align it to
          # the cache key axis (pad with False, truncate if longer).
          if padding_mask is not None:
            key_mask = padding_mask.astype(jnp.bool_)
            pad_len = cache_size - key_mask.shape[-1]
            if pad_len > 0:
              key_mask = jnp.pad(key_mask, [(0, 0), (0, pad_len)])
            elif pad_len < 0:
              key_mask = key_mask[:, :cache_size]
            causal_mask = causal_mask & key_mask[:, None, :]
        else:
          # Prefill: standard causal mask padded to cache_size with False so
          # that empty slots beyond the prompt length are blocked.
          pad_len = cache_size - causal_mask.shape[-1]
          if pad_len > 0:
            causal_mask = jnp.pad(
                causal_mask, [(0, 0), (0, 0), (0, pad_len)]
            )

    vision_embeds = None
    visual_mask = None
    if self.config.vision_config and pixel_values is not None:
      image_pad_id = self.config.vision_config.image_pad_id
      vision_embeds = self.encode_vision(pixel_values, vision_precomputed)
      vision_embeds = vision_embeds.cast(
          self.config.param_dtype
      ).with_batch_dim(
          bsz,
          row_token_counts=vision_precomputed.row_token_counts,
          max_row_tokens=input_tokens.shape[1],
      )
      # Inject vision tokens at <|image_pad|> positions
      visual_mask = input_tokens == jnp.int32(image_pad_id)
      x = self._inject_vision(x, visual_mask, vision_embeds.tokens)
      x = shard(x, self.config.shd_config.act_btd)

    deepstack = vision_embeds.deepstack if vision_embeds else ()
    # `deepstack_visual_indexes` ([8,16,24]) are the VISION-encoder layers the
    # features are extracted from — NOT text-decoder layers. HF injects the
    # resulting feature list into the FIRST text decoder layers (0,1,2,...) by
    # list position: vision extraction at deepstack_visual_indexes
    # (transformers qwen3_vl modeling_qwen3_vl.py:745), text injection at
    # `layer_idx in range(len(deepstack_visual_embeds))` (line 862). Keying the
    # map by [8,16,24] lands the chart features at text layers the model never
    # reads → image-blind generation.
    deepstack_map = dict(enumerate(deepstack))
    for i, layer in enumerate(self.layers):
      layer_name = f'layer_{i}'
      layer_cache = cache[layer_name] if cache else None
      layer_cache, x = layer(
          x,
          positions,
          layer_cache,
          causal_mask,
      )
      if cache is not None:
        new_cache[layer_name] = layer_cache  # pytype: disable=container-type-mismatch
      if i in deepstack_map and visual_mask is not None:
        x = self._apply_deepstack(x, visual_mask, deepstack_map[i])
        x = shard(x, self.config.shd_config.act_btd)

    x = self.final_norm(x)
    if output_hidden_states:
      self.sow(nnx.Intermediate, 'all_hidden_states', x)
    if last_token_logits_only:
      x = x[:, -1:, :]
    logits = self.decode_logits(x)

    return logits, new_cache  # pytype: disable=bad-return-type

  def encode_vision(
      self, pixel_values: jax.Array, precomputed: VisionGridData
  ) -> VisionEmbeddings:
    if self.visual is None:
      raise ValueError('Vision backbone not configured')
    if pixel_values.ndim == 2:
      tokens, deepstack = self.visual(pixel_values, precomputed)
    elif pixel_values.ndim == 3:
      tokens, deepstack = self.visual(
          pixel_values, precomputed, data_axis='fsdp'
      )
      # Vision is data-parallel by text-row owner. Keep its hidden dimension
      # replicated across TP so the tower has the same arithmetic as the local
      # rollout; reshard only when injecting into TP-sharded text activations.
      tokens = shard(tokens, ('fsdp', None, None))
      deepstack = tuple(
          shard(feature, ('fsdp', None, None))
          for feature in deepstack
      )
    else:
      raise ValueError(
          'pixel_values must be rank 2 (local) or rank 3 (row-owned actor), '
          f'got {pixel_values.shape}.'
      )
    return VisionEmbeddings(tokens=tokens, deepstack=tuple(deepstack))

  @staticmethod
  def _apply_deepstack(
      hidden: jax.Array, visual_mask: jax.Array | None, features: jax.Array
  ) -> jax.Array:
    """Add deepstack vision features to hidden states at vision token positions"""
    if visual_mask is None or features.size == 0:
      return hidden

    aligned = Qwen3VL._align_owned_vision_features(visual_mask, features)
    return hidden + jnp.where(
        visual_mask[..., None],
        aligned.astype(hidden.dtype),
        jnp.zeros_like(hidden),
    )

  @staticmethod
  def _inject_vision(
      hidden: jax.Array, visual_mask: jax.Array, features: jax.Array
  ) -> jax.Array:
    """Replace image-token states with their row-owned vision features."""
    if features.size == 0:
      return hidden
    aligned = Qwen3VL._align_owned_vision_features(visual_mask, features)
    return jnp.where(
        visual_mask[..., None], aligned.astype(hidden.dtype), hidden
    )

  @staticmethod
  def _align_owned_vision_features(
      visual_mask: jax.Array, features: jax.Array
  ) -> jax.Array:
    """Align packed row-owned features to their text-token positions.

    This dense gather/where formulation avoids the TPU
    ``scatter_custom_fusion`` generated by indexed ``.at[].set/add`` while
    preserving the explicit batch owner of every vision token.
    """
    feature_indices = jnp.maximum(
        jnp.cumsum(visual_mask, axis=1, dtype=jnp.int32) - 1,
        jnp.int32(0),
    )
    feature_indices = jnp.minimum(
        feature_indices, jnp.int32(features.shape[1] - 1)
    )
    batch_indices = jnp.arange(
        visual_mask.shape[0], dtype=jnp.int32
    )[:, None]
    return features[batch_indices, feature_indices]

  def get_model_input(self):
    """Returns a dummy model input for the transformer.

    This dummy input has a batch size compatible with FSDP sharding on a
    2-device axis.
    """
    dummy_batch_size = 2
    dummy_seq_len = 1
    return {
        'input_tokens': jnp.ones(
            (dummy_batch_size, dummy_seq_len), dtype=jnp.int32
        ),
        'positions': jnp.ones(
            (3, dummy_batch_size, dummy_seq_len), dtype=jnp.int32
        ),
        'pixel_values': None,
        'vision_precomputed': None,
        'cache': None,
        'padding_mask': jnp.ones(
            (dummy_batch_size, dummy_seq_len), dtype=jnp.bool
        ),
    }
