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

"""Encoding utilities for Qwen3-VL: batch and conversation encoders."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Sequence

from flax import struct
import huggingface_hub
import jax.numpy as jnp
import numpy as np
from transformers import AutoProcessor
from qwen3vl import model as model_lib
from qwen3vl.model import get_rope_index
from qwen3vl.vision import compute_grid_data
from qwen3vl.vision import VisionGridData

# Special token IDs (constant for all Qwen3-VL checkpoints).
_VIDEO_TOKEN_ID = 151656
_VISION_START_TOKEN_ID = 151652


def resolve_model_dir(model_id_or_dir: str) -> str:
  """Return a local model directory, downloading a Hub snapshot if needed."""
  if os.path.isdir(model_id_or_dir):
    return model_id_or_dir
  logging.getLogger(__name__).info(
      'Downloading snapshot for "%s" from Hugging Face Hub.', model_id_or_dir
  )
  return huggingface_hub.snapshot_download(model_id_or_dir)


def _restore_image_pixel_limits(image_processor, image_config: dict) -> None:
  """Preserve checkpoint limits across fast-to-slow processor conversion.

  Transformers 4.57.1's slow Qwen2VLImageProcessor constructor overwrites a
  valid ``size`` with its defaults. Restoring after construction also avoids
  from_dict/from_pretrained kwargs updating legacy attributes but not size.
  Non-null legacy min/max_pixels take precedence, matching HF's documented
  backward-compatibility behavior; null values must not mask saved size keys.
  """
  saved_size = image_config.get('size') or {}
  limits = {}
  for attribute, size_key in (
      ('min_pixels', 'shortest_edge'), ('max_pixels', 'longest_edge')
  ):
    value = image_config.get(attribute)
    if value is None:
      value = saved_size.get(size_key, image_processor.size[size_key])
    if type(value) is not int or value <= 0:
      raise ValueError(f'image processor {attribute} must be a positive integer.')
    limits[attribute] = value
  if limits['min_pixels'] > limits['max_pixels']:
    raise ValueError('image processor min_pixels exceeds max_pixels.')
  image_processor.size = {
      **image_processor.size,
      'shortest_edge': limits['min_pixels'],
      'longest_edge': limits['max_pixels'],
  }
  image_processor.min_pixels = limits['min_pixels']
  image_processor.max_pixels = limits['max_pixels']


def load_processor(model_dir: str) -> AutoProcessor:
  """Load a Qwen3-VL processor without requiring PyTorch / torchvision.

  ``AutoProcessor.from_pretrained`` for Qwen3-VL normally also instantiates
  an ``AutoVideoProcessor``, which has a hard PyTorch dependency.  Tunix
  only processes images (not video), so the video processor is not needed.

  This function assembles the processor from its two torch-free components:

  * ``Qwen2VLImageProcessor`` — the *slow* image processor (PIL + NumPy only).
  * ``AutoTokenizer`` — the standard HuggingFace tokenizer.

  The two are wrapped in ``Qwen2VLProcessor`` with ``video_processor=None``.
  To satisfy the base-class type check for optional processors, we apply a
  one-time patch that allows ``None`` values for optional processor slots.

  Args:
    model_dir: Local directory of a Qwen3-VL checkpoint.

  Returns:
    A ``Qwen2VLProcessor`` instance that is API-compatible with the full
    ``AutoProcessor`` for all image + text use cases.
  """
  # One-time patch: allow None for optional processor arguments in the base
  # class validator.  This is safe — None simply means "not used".
  import transformers.processing_utils as _pu  # local to keep top-level imports clean

  if not getattr(
      _pu.ProcessorMixin.check_argument_for_proper_class, '_none_patched', False
  ):
    _orig = _pu.ProcessorMixin.check_argument_for_proper_class

    def _patched(self, argument_name, argument):
      if argument is None:
        return None
      return _orig(self, argument_name, argument)

    _patched._none_patched = True
    _pu.ProcessorMixin.check_argument_for_proper_class = _patched

  from transformers import AutoTokenizer
  from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
  from transformers.models.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor

  tok = AutoTokenizer.from_pretrained(model_dir)
  image_config, _ = Qwen2VLImageProcessor.get_image_processor_dict(model_dir)
  img_proc = Qwen2VLImageProcessor.from_dict(image_config)
  _restore_image_pixel_limits(img_proc, image_config)
  logging.getLogger(__name__).info(
      'Loaded image processor: min_pixels=%d max_pixels=%d patch_size=%d '
      'merge_size=%d',
      img_proc.min_pixels, img_proc.max_pixels,
      img_proc.patch_size, img_proc.merge_size,
  )

  # The chat template lives in tokenizer_config.json; pass it explicitly so
  # that processor.apply_chat_template works correctly.
  tok_cfg_path = os.path.join(model_dir, 'tokenizer_config.json')
  chat_template = None
  if os.path.exists(tok_cfg_path):
    with open(tok_cfg_path) as f:
      chat_template = json.load(f).get('chat_template')
  # Newer Hugging Face checkpoints may store the template in the standard
  # sibling ``chat_template.jinja`` file. AutoTokenizer resolves that file,
  # so use its value when tokenizer_config.json does not embed one.
  if chat_template is None:
    chat_template = getattr(tok, 'chat_template', None)

  return Qwen2VLProcessor(
      image_processor=img_proc,
      tokenizer=tok,
      video_processor=None,
      chat_template=chat_template,
  )


@struct.dataclass
class EncodedBatch:
  """Output of encode_batch / encode_messages.

  B = batch size, L = max sequence length,
  P = total patch tokens across all images in the batch, C = patch channels.

  Attributes:
    input_tokens:    [B, L]    int32      — token ids (right-padded)
    input_mask:      [B, L]    bool       — True at non-padding positions
    completion_mask: [B, L]    bool       — True at tokens to include in loss
    positions:       [3, B, L] int32      — 3-D M-RoPE positions
    pixel_values:    [P, C]    float32    — patch tokens, all images concatenated
                               (None if batch contains no images)
    vision_grid:     VisionGridData       — pre-computed positional data for the
                               visual encoder (None if no images)
  """

  input_tokens: np.ndarray  # [B, L]
  input_mask: np.ndarray  # [B, L]
  completion_mask: np.ndarray  # [B, L]
  positions: np.ndarray  # [3, B, L]
  pixel_values: np.ndarray | None  # [P, C]
  vision_grid: VisionGridData | None


def normalize_image_rows(
    images: Sequence[Any] | Any | None,
    batch_size: int,
) -> list[list[Any]]:
  """Normalize optional single- or multi-image inputs to one list per row."""
  if batch_size < 1:
    raise ValueError(f'batch_size must be positive; got {batch_size}.')
  if images is None:
    return [[] for _ in range(batch_size)]

  # A single prompt accepts either one image, a flat list of images, or one
  # explicitly nested image row. For a batch, each outer item owns one row and
  # may itself be a single image or a list of images.
  if batch_size == 1:
    if not isinstance(images, (list, tuple)):
      return [[images]]
    if len(images) == 1 and images[0] is None:
      return [[]]
    if len(images) == 1 and isinstance(images[0], (list, tuple)):
      return [list(images[0])]
    return [list(images)]

  if not isinstance(images, (list, tuple)) or len(images) != batch_size:
    try:
      image_count = len(images)
    except TypeError:
      image_count = 1
    raise ValueError(
        f'Number of image rows ({image_count}) must match batch size '
        f'({batch_size}).'
    )

  rows = []
  for image_or_row in images:
    if image_or_row is None:
      rows.append([])
    elif isinstance(image_or_row, (list, tuple)):
      rows.append(list(image_or_row))
    else:
      rows.append([image_or_row])
  return rows


def encode_batch(
    processor: AutoProcessor,
    texts: list[str],
    images: list[list[Any]],
    *,
    vcfg: model_lib.VisionModelConfig,
    max_length: int,
    padding: bool | str = True,
    truncation: bool | str = True,
    pad_to_multiple_of: int | None = None,
    padding_side: str | None = None,
) -> EncodedBatch:
  """Encode a batch of pre-formatted texts with corresponding image lists.

  Each ``texts[i]`` is a fully-formatted prompt string (e.g. the output of
  ``processor.apply_chat_template``).  ``images[i]`` is the list of PIL images
  for that item.  If an item has no images pass an empty list.

  Args:
    processor: HuggingFace AutoProcessor for Qwen3-VL.
    texts: List of B formatted prompt strings.
    images: List of B image lists (each inner list may be empty).
    vcfg: VisionModelConfig for the model (used to compute M-RoPE positions and
      VisionGridData — no learned weights needed).
    max_length: Maximum sequence length; longer sequences are truncated.
    padding: Passed to the processor (e.g. True, "max_length").
    truncation: Passed to the processor.
    pad_to_multiple_of: If set, pad sequence length to the next multiple.
    padding_side: If set, temporarily overrides the tokenizer's padding_side
      ("left" or "right"). Useful for inference (left) vs training (right).

  Returns:
    EncodedBatch
  """
  flat_images = [img for imgs in images for img in imgs]
  tok = processor.tokenizer
  _orig_padding_side = tok.padding_side
  if padding_side is not None:
    tok.padding_side = padding_side
  try:
    inputs = processor(
        text=texts,
        images=flat_images if flat_images else None,
        max_length=max_length,
        padding=padding,
        truncation=truncation,
        pad_to_multiple_of=pad_to_multiple_of,
        return_tensors=None,
    )
  finally:
    tok.padding_side = _orig_padding_side

  raw_input_ids = inputs['input_ids']
  row_lengths = [len(row) for row in raw_input_ids]
  if len(set(row_lengths)) > 1:
    raise ValueError(
        'Processor returned ragged token rows with lengths '
        f'{row_lengths}. max_length={max_length} is not an enforced limit '
        'when truncation=False; increase the configured prompt length or '
        'enable truncation explicitly.'
    )

  input_ids = np.array(raw_input_ids, dtype=np.int32)  # [B, L]
  input_mask = np.array(inputs['attention_mask'], dtype=np.int32)  # [B, L]

  if flat_images:
    pixel_values = np.array(inputs['pixel_values'], dtype=np.float32)
    image_grid_thw = np.array(inputs['image_grid_thw'], dtype=np.int32)
    vision_grid = compute_grid_data(
        image_grid_thw,
        vcfg,
        row_image_counts=[len(row_images) for row_images in images],
    )
  else:
    pixel_values = None
    image_grid_thw = None
    vision_grid = None

  positions, _ = get_rope_index(
      input_ids=jnp.array(input_ids),
      image_grid_thw=jnp.array(image_grid_thw)
      if image_grid_thw is not None
      else None,
      video_grid_thw=None,
      attention_mask=jnp.array(input_mask),
      spatial_merge_size=vcfg.spatial_merge_size,
      image_token_id=vcfg.image_pad_id,
      video_token_id=_VIDEO_TOKEN_ID,
      vision_start_token_id=_VISION_START_TOKEN_ID,
  )  # [3, B, L]

  return EncodedBatch(
      input_tokens=input_ids,
      input_mask=input_mask,
      completion_mask=np.zeros(input_ids.shape, dtype=bool),
      positions=np.array(positions),
      pixel_values=pixel_values,
      vision_grid=vision_grid,
  )


def encode_messages(
    processor: AutoProcessor,
    conversations: list[list[dict[str, Any]]],
    loss_roles: set[str],
    *,
    vcfg: model_lib.VisionModelConfig,
    max_seq_len: int,
    padding: bool | str = True,
    truncation: bool | str = True,
    pad_to_multiple_of: int | None = None,
) -> EncodedBatch:
  """Encode OpenAI-format conversations with per-role loss masking.

  Args:
    processor: HuggingFace AutoProcessor for Qwen3-VL.
    conversations: List of B conversations, each a list of message dicts with
      keys ``role`` (str) and ``content`` (str or list of content blocks).
    loss_roles: Set of role names whose tokens are included in the loss (e.g.
      ``{"assistant"}``).  Tokens from all other roles are masked out.
    vcfg: VisionModelConfig for the model.
    max_seq_len: Maximum sequence length; longer sequences are truncated.
    padding: Passed to the processor.
    truncation: Passed to the processor.
    pad_to_multiple_of: If set, pad sequence length to the next multiple.

  Returns:
    EncodedBatch
  """
  texts: list[str] = []
  all_images: list[list[Any]] = []

  for conv in conversations:
    images: list[Any] = []
    for msg in conv:
      content = msg.get('content', '')
      if isinstance(content, list):
        for block in content:
          if isinstance(block, dict) and block.get('type') == 'image':
            img = block.get('image')
            if img is not None:
              images.append(img)
    texts.append(
        processor.apply_chat_template(
            conv, tokenize=False, add_generation_prompt=False
        )
    )
    all_images.append(images)

  batch = encode_batch(
      processor,
      texts,
      all_images,
      vcfg=vcfg,
      max_length=max_seq_len,
      padding=padding,
      truncation=truncation,
      pad_to_multiple_of=pad_to_multiple_of,
  )

  # Build the completion mask by scanning the already-expanded input_ids for
  # turn boundaries.  apply_chat_template(tokenize=False) inserts only a
  # single <|image_pad|> placeholder per image, while the full processor
  # expands it to hundreds of tokens.  Computing the mask from
  # tokenizer.encode() would therefore mis-align it; scanning the final
  # input_ids is the only reliable approach.
  im_start = processor.tokenizer.convert_tokens_to_ids('<|im_start|>')
  im_end = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')

  # Map the first sub-token of each role name to its role string.
  role_first_token: dict[int, str] = {}
  for role in ['user', 'system', 'assistant', 'tool']:
    toks = processor.tokenizer.encode(role, add_special_tokens=False)
    if toks:
      role_first_token[toks[0]] = role

  B, L = batch.input_tokens.shape
  comp_masks = np.zeros((B, L), dtype=bool)
  for b in range(B):
    ids = batch.input_tokens[b]
    i = 0
    while i < L:
      if ids[i] == im_start and i + 1 < L:
        role = role_first_token.get(int(ids[i + 1]))
        # Scan forward to find the closing <|im_end|>.
        j = i + 1
        while j < L and ids[j] != im_end:
          j += 1
        # ids[i:j+1] covers <|im_start|>role\ncontent<|im_end|>.
        if role in loss_roles:
          comp_masks[b, i : j + 1] = True
        i = j + 1
      else:
        i += 1

  return EncodedBatch(
      input_tokens=batch.input_tokens,
      input_mask=batch.input_mask,
      completion_mask=comp_masks,
      positions=batch.positions,
      pixel_values=batch.pixel_values,
      vision_grid=batch.vision_grid,
  )
