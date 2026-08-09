#!/usr/bin/env python3
"""Prove every selected VERO Chart/OCR prompt fits the rollout allocation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any

from PIL import Image
import pyarrow.parquet as pq
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    smart_resize,
)

from qwen3vl.grpo import data as data_lib
from qwen3vl.utils import load_processor


_IMAGE_MARKER_RE = re.compile(r'^\s*<image>\s*', flags=re.IGNORECASE)
_SEMANTICS = 'exact-tokenizer-plus-smart-resize-image-expansion-v1'


def _image(value: Any, shard: Path) -> Image.Image:
  if isinstance(value, dict):
    if value.get('bytes') is not None:
      return Image.open(BytesIO(value['bytes']))
    if value.get('path'):
      path = Path(value['path'])
      if not path.is_absolute():
        path = shard.parent / path
      return Image.open(path)
  if isinstance(value, (bytes, bytearray, memoryview)):
    return Image.open(BytesIO(bytes(value)))
  raise TypeError(f'Unsupported Parquet image value {type(value)!r}.')


def _question(prompt: Any) -> str:
  if not isinstance(prompt, dict):
    raise ValueError('VERO prompt must be a mapping.')
  roles = prompt.get('role')
  contents = prompt.get('content')
  if not isinstance(roles, list) or not isinstance(contents, list):
    raise ValueError('VERO prompt role/content must be lists.')
  if len(roles) != len(contents):
    raise ValueError('VERO prompt role/content lengths do not match.')
  users = [
      content
      for role, content in zip(roles, contents, strict=True)
      if role == 'user'
  ]
  if len(users) != 1:
    raise ValueError('VERO prompt must contain exactly one user message.')
  result = _IMAGE_MARKER_RE.sub('', str(users[0]), count=1).strip()
  if not result:
    raise ValueError('VERO question is empty after removing <image>.')
  return result


def _file_fingerprint(files: list[str]) -> str:
  digest = hashlib.sha256()
  for filename in files:
    path = Path(filename)
    stat = path.stat()
    digest.update(str(path.relative_to(path.parents[1])).encode())
    digest.update(b'\0')
    digest.update(str(stat.st_size).encode())
    digest.update(b'\0')
  return digest.hexdigest()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--dataset-dir', required=True)
  parser.add_argument('--model-dir', required=True)
  parser.add_argument('--system-prompt-file', required=True)
  parser.add_argument('--max-prompt-length', type=int, required=True)
  parser.add_argument('--max-image-pixels', type=int, required=True)
  args = parser.parse_args()

  files = data_lib.discover_vero_chart_ocr_files(args.dataset_dir, 'train')
  # Use the exact slow processor constructor used by the trainer, rather than
  # AutoProcessor's fast implementation.
  processor = load_processor(args.model_dir)
  processor.image_processor.size['longest_edge'] = args.max_image_pixels
  processor.image_processor.max_pixels = args.max_image_pixels
  image_processor = processor.image_processor
  patch_size = int(image_processor.patch_size)
  merge_size = int(image_processor.merge_size)
  factor = patch_size * merge_size
  min_pixels = int(image_processor.size['shortest_edge'])
  # The launcher loads this file through Bash command substitution, which
  # strips trailing newlines. Audit the exact runtime string.
  system_prompt = Path(args.system_prompt_file).read_text().rstrip('\n')
  image_pad_id = int(processor.tokenizer.convert_tokens_to_ids(
      '<|image_pad|>'
  ))

  reward_types: Counter[str] = Counter()
  selected_rows = 0
  overflow_ids = []
  aspect_error_ids = []
  overflow_count = 0
  aspect_error_count = 0
  max_total = (-1, None)
  max_text = (-1, None)
  max_vision = (-1, None)
  calibration_done = False

  for filename in files:
    shard = Path(filename)
    parquet = pq.ParquetFile(shard)
    for batch in parquet.iter_batches(
        batch_size=128,
        columns=['id', 'prompt', 'extra_info', 'image'],
    ):
      for row in batch.to_pylist():
        reward_type = str(
            row['extra_info'].get('reward_type', '')
        ).strip().lower()
        reward_types[reward_type] += 1
        if reward_type not in data_lib.VERO_FREE_RESPONSE_REWARD_TYPES:
          continue
        selected_rows += 1
        sample_id = str(row['id'])
        question = _question(row['prompt'])
        prompt_text = data_lib.apply_chat_template(
            processor, question, system_prompt
        )
        token_ids = processor.tokenizer.encode(
            prompt_text, add_special_tokens=False
        )
        marker_count = token_ids.count(image_pad_id)
        if marker_count != 1:
          raise ValueError(
              f'Expected one image marker for {sample_id}, got {marker_count}.'
          )
        with _image(row['image'], shard) as image:
          width, height = image.size
          try:
            resized_height, resized_width = smart_resize(
                height,
                width,
                factor=factor,
                min_pixels=min_pixels,
                max_pixels=args.max_image_pixels,
            )
          except ValueError:
            aspect_error_count += 1
            if len(aspect_error_ids) < 20:
              aspect_error_ids.append(sample_id)
            continue
          raw_patches = (
              resized_height // patch_size
          ) * (resized_width // patch_size)
          vision_tokens = raw_patches // (merge_size * merge_size)
          total_tokens = len(token_ids) - 1 + vision_tokens
          if not calibration_done:
            actual = processor(
                text=[prompt_text],
                images=[image.convert('RGB')],
                padding=False,
                truncation=False,
                return_tensors=None,
            )
            actual_tokens = len(actual['input_ids'][0])
            actual_grid = actual['image_grid_thw'][0]
            actual_vision_tokens = (
                int(actual_grid[0])
                * int(actual_grid[1])
                * int(actual_grid[2])
                // (merge_size * merge_size)
            )
            if actual_tokens != total_tokens or actual_vision_tokens != vision_tokens:
              raise RuntimeError(
                  'Prompt-length formula does not match the exact processor: '
                  f'formula={total_tokens}/{vision_tokens} '
                  f'processor={actual_tokens}/{actual_vision_tokens}.'
              )
            calibration_done = True
        if total_tokens > args.max_prompt_length:
          overflow_count += 1
          if len(overflow_ids) < 20:
            overflow_ids.append(sample_id)
        max_total = max(max_total, (total_tokens, sample_id))
        max_text = max(max_text, (len(token_ids) - 1, sample_id))
        max_vision = max(max_vision, (vision_tokens, sample_id))

  result = {
      'semantics': _SEMANTICS,
      'dataset_file_fingerprint': _file_fingerprint(files),
      'dataset_shards': len(files),
      'selected_rows': selected_rows,
      'reward_type_counts': dict(sorted(reward_types.items())),
      'max_prompt_length': args.max_prompt_length,
      'max_image_pixels': args.max_image_pixels,
      'max_total_tokens': max_total[0],
      'max_total_tokens_id': max_total[1],
      'max_text_tokens_excluding_image_marker': max_text[0],
      'max_text_tokens_id': max_text[1],
      'max_vision_tokens': max_vision[0],
      'max_vision_tokens_id': max_vision[1],
      'overflow_count': overflow_count,
      'overflow_ids': overflow_ids,
      'aspect_error_count': aspect_error_count,
      'aspect_error_ids': aspect_error_ids,
      'system_prompt_sha256': hashlib.sha256(
          system_prompt.encode()
      ).hexdigest(),
  }
  if selected_rows != data_lib.VERO_CHART_OCR_FREE_RESPONSE_ROWS:
    raise RuntimeError(
        f'Expected {data_lib.VERO_CHART_OCR_FREE_RESPONSE_ROWS} selected rows, '
        f'found {selected_rows}.'
    )
  if dict(reward_types) != data_lib.VERO_CHART_OCR_REWARD_TYPE_COUNTS:
    raise RuntimeError(f'Unexpected reward counts: {dict(reward_types)}.')
  if aspect_error_count:
    raise RuntimeError(
        f'Images violate processor aspect-ratio bounds: {aspect_error_ids}.'
    )
  if overflow_count:
    raise RuntimeError(
        f'Selected prompts exceed {args.max_prompt_length}: {overflow_ids}.'
    )
  encoded = json.dumps(result, sort_keys=True, separators=(',', ':'))
  audit_sha256 = hashlib.sha256(encoded.encode()).hexdigest()
  print('VERO_PROMPT_AUDIT=' + encoded)
  print('VERO_PROMPT_AUDIT_SHA256=' + audit_sha256)
  print('VERO_PROMPT_AUDIT_MAX_TOKENS=' + str(result['max_total_tokens']))
  print('VERO_PROMPT_AUDIT_SELECTED_ROWS=' + str(selected_rows))


if __name__ == '__main__':
  main()
