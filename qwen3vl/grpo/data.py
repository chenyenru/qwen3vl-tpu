"""ChartQA input, prompt, reward, and exact trajectory helpers."""

from __future__ import annotations

from collections import Counter
import glob
import hashlib
import importlib.metadata
from io import BytesIO
import json
import logging
import math
import os
import re
from typing import Any, Sequence

import datasets
from grain import python as grain
import jax
import numpy as np
from PIL import Image
from transformers import AutoProcessor

from qwen3vl import model as model_lib
from qwen3vl.grpo.config import TrainerConfig
from qwen3vl.reward_fn import chartqa as chartqa_reward
from qwen3vl.reward_fn import vero as vero_reward
from qwen3vl.utils import EncodedBatch, encode_batch
from qwen3vl.utils import normalize_image_rows


logger = logging.getLogger(__name__)

DATASET_SAMPLING_SEMANTICS = 'grain-shard-then-epoch-shuffle-v1'
DATASET_NUM_EPOCHS = 1000
GRAIN_VERSION = importlib.metadata.version('grain')

# This closure is deliberately exact. The VERO experiment is defined over
# these local Parquet shards, rather than whatever a mutable Hub revision may
# happen to expose when a worker starts.
VERO_CHART_OCR_SHARDS_BY_SOURCE = {
    'CoSyn_400k_chart': 6,
    'CoSyn_400k_diagram': 4,
    'CoSyn_400k_table': 5,
    'arxivqa_formatted': 21,
    'chartqa_difficulty': 2,
    'ecd_vqa': 2,
    'evochart': 3,
    'infographic_vqa': 28,
    'reachqa': 11,
}
VERO_CHART_OCR_SOURCES = frozenset(VERO_CHART_OCR_SHARDS_BY_SOURCE)
VERO_CHART_OCR_TRAIN_SHARDS = sum(
    VERO_CHART_OCR_SHARDS_BY_SOURCE.values()
)
VERO_CHART_OCR_TRAIN_ROWS = 100_000
VERO_CHART_OCR_REWARD_TYPE_COUNTS = {
    'multiple_choice': 12_330,
    'numeric': 65_444,
    'string_match': 22_226,
}
VERO_FREE_RESPONSE_REWARD_TYPES = frozenset({'numeric', 'string_match'})
VERO_CHART_OCR_FREE_RESPONSE_ROWS = 87_670
VERO_REQUIRED_COLUMNS = frozenset({
    'id',
    'data_source',
    'prompt',
    'ability',
    'reward_model',
    'extra_info',
    'image',
})
VERO_SELECTION_SEMANTICS = (
    'reward_type-in-numeric|string_match-before-process-scheduling-v1'
)
VERO_SAMPLING_SEMANTICS = (
    'rollout-major-global-epoch-shuffle-final-batch-padding-v1'
)
VERO_SCORER_SEMANTICS = 'vero-free-response-typed-answer-v1'
VERO_IMAGE_SEMANTICS = 'preserve-aspect-ratio-processor-max-area-v1'
_IMAGE_MARKER_RE = re.compile(r'^\s*<image>\s*', flags=re.IGNORECASE)

DATASET_RESUME_FIELDS = (
    'dataset_id',
    'dataset_split',
    'dataset_task',
    'prompt_dataset_selection',
    'prompt_dataset_source_rows',
    'prompt_dataset_selected_rows',
    'prompt_dataset_reward_types',
    'prompt_dataset_scorer_semantics',
    'prompt_dataset_image_semantics',
    'prompt_dataset_max_image_pixels',
    'prompt_dataset_prompt_audit_sha256',
    'prompt_dataset_prompt_audit_max_tokens',
    'prompt_dataset_prompt_audit_selected_rows',
    'prompt_dataset_target_train_epochs',
    'prompt_dataset_target_real_samples',
    'prompt_dataset_target_global_batch',
    'prompt_dataset_target_rollouts',
    'prompt_dataset_target_padding_samples',
    'prompt_dataset_padding',
    'prompt_dataset_sampling',
    'prompt_dataset_num_epochs',
    'prompt_dataset_shuffle',
    'prompt_dataset_shuffle_seed',
    'prompt_dataset_sharding',
    'prompt_dataset_process_count',
    'prompt_dataset_local_prompts_per_rollout',
    'prompt_dataset_replicate_prompts',
    'prompt_dataset_overfit',
    'prompt_dataset_consumption',
    'prompt_dataset_grain_version',
)


class PrepareChartQA(grain.MapTransform):
  """Convert one ChartQA row to a normalized image/question/label record."""

  def __init__(self, image_size: int):
    self._image_size = image_size

  def map(self, element: dict[str, Any]) -> dict[str, Any]:
    image = element['image'].convert('RGB')
    image = image.resize((self._image_size, self._image_size))
    label = element['label']
    if isinstance(label, str):
      label = [label]
    return {
        'image': image,
        'question': str(element['query']),
        'label': list(label),
    }


def _decode_image(value: Any) -> Image.Image:
  """Decode a Dataset image cell without relying on one storage encoding."""
  if isinstance(value, Image.Image):
    return value.convert('RGB')
  if isinstance(value, (bytes, bytearray, memoryview)):
    return Image.open(BytesIO(bytes(value))).convert('RGB')
  if isinstance(value, dict) and value.get('bytes') is not None:
    return Image.open(BytesIO(bytes(value['bytes']))).convert('RGB')
  raise TypeError(f'Unsupported image value: {type(value)!r}.')


class PrepareVeroChartOCR(grain.MapTransform):
  """Normalize one audited VERO free-response chart/OCR record.

  Unlike the legacy ChartQA transform, this deliberately does not resize the
  image. Qwen's processor performs its aspect-ratio-preserving smart resize,
  with ``TrainerConfig.max_image_pixels`` acting as the area cap.
  """

  def map(self, element: dict[str, Any]) -> dict[str, Any]:
    missing = sorted(VERO_REQUIRED_COLUMNS.difference(element))
    if missing:
      raise ValueError(f'VERO chart/OCR row is missing columns: {missing}')
    if element['ability'] != 'chart_ocr':
      raise ValueError(
          'Expected VERO ability="chart_ocr"; received '
          f'{element["ability"]!r}.'
      )
    source = str(element['data_source'])
    if source not in VERO_CHART_OCR_SOURCES:
      raise ValueError(f'Unexpected VERO chart/OCR source {source!r}.')

    extra_info = element['extra_info']
    if not isinstance(extra_info, dict):
      raise ValueError('VERO extra_info must be a mapping.')
    if extra_info.get('split') != 'train':
      raise ValueError(
          'Expected VERO training metadata; received split '
          f'{extra_info.get("split")!r}.'
      )
    reward_type = str(extra_info.get('reward_type', '')).strip().lower()
    if reward_type not in VERO_FREE_RESPONSE_REWARD_TYPES:
      raise ValueError(
          'VERO free-response rows require reward_type numeric or '
          f'string_match; received {reward_type!r}.'
      )
    tolerance = extra_info.get('tolerance')
    if tolerance is not None:
      tolerance = float(tolerance)
      if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            'VERO numeric tolerance must be finite and non-negative.'
        )

    prompt = element['prompt']
    if not isinstance(prompt, dict):
      raise ValueError('VERO prompt must be a mapping.')
    roles = prompt.get('role')
    contents = prompt.get('content')
    if not isinstance(roles, list) or not isinstance(contents, list):
      raise ValueError('VERO prompt role/content must be lists.')
    if len(roles) != len(contents):
      raise ValueError('VERO prompt role/content lengths do not match.')
    user_contents = [
        content
        for role, content in zip(roles, contents, strict=True)
        if role == 'user'
    ]
    if len(user_contents) != 1:
      raise ValueError(
          'VERO chart/OCR rows must contain exactly one user message.'
      )
    question = _IMAGE_MARKER_RE.sub(
        '', str(user_contents[0]), count=1
    ).strip()
    if not question:
      raise ValueError('VERO question is empty after removing <image>.')

    reward_model = element['reward_model']
    if not isinstance(reward_model, dict):
      raise ValueError('VERO reward_model must be a mapping.')
    ground_truth = reward_model.get('ground_truth')
    if ground_truth is None or not str(ground_truth).strip():
      raise ValueError('VERO reward_model.ground_truth must be non-empty.')
    sample_id = str(element['id']).strip()
    if not sample_id:
      raise ValueError('VERO id must be non-empty.')

    prepared = {
        'image': _decode_image(element['image']),
        'question': question,
        'label': [str(ground_truth)],
        'reward_type': reward_type,
        'tolerance': tolerance,
        'source': source,
        'id': sample_id,
    }
    # The exact-epoch data source injects these fields before this transform.
    # Keeping the copy explicit prevents a future schema cleanup from silently
    # dropping the padding mask required by the loss/reward path.
    for key in ('sample_weight', 'source_index', 'epoch'):
      if key in element:
        prepared[key] = element[key]
    return prepared


def _chart_image_hash(value: Any) -> str:
  """Return a storage-independent identity for chart-group splitting."""
  image = _decode_image(value)
  digest = hashlib.sha256()
  digest.update(f'{image.mode}:{image.width}x{image.height}'.encode())
  digest.update(b'\0')
  digest.update(image.tobytes())
  return digest.hexdigest()


def chartqapro_partition_indices(
    dataset: Sequence[dict[str, Any]],
    *,
    train_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
  """Create deterministic chart-disjoint train and held-out row indices."""
  if not 0 < train_fraction < 1:
    raise ValueError('train_fraction must be strictly between 0 and 1.')
  groups: dict[str, list[int]] = {}
  for index in range(len(dataset)):
    chart_hash = _chart_image_hash(dataset[index]['image'])
    groups.setdefault(chart_hash, []).append(index)
  if len(groups) < 2:
    raise ValueError('ChartQAPro split requires at least two distinct charts.')

  ordered = sorted(
      groups,
      key=lambda chart_hash: hashlib.sha256(
          f'{seed}:{chart_hash}'.encode()
      ).digest(),
  )
  heldout_target = round((1.0 - train_fraction) * len(dataset))
  cumulative = 0
  best_group_count = 1
  best_distance = len(dataset)
  for group_count, chart_hash in enumerate(ordered[:-1], start=1):
    cumulative += len(groups[chart_hash])
    distance = abs(cumulative - heldout_target)
    if distance < best_distance:
      best_distance = distance
      best_group_count = group_count
  heldout_hashes = set(ordered[:best_group_count])
  heldout = sorted(
      index
      for chart_hash in heldout_hashes
      for index in groups[chart_hash]
  )
  heldout_set = set(heldout)
  train = [index for index in range(len(dataset)) if index not in heldout_set]
  return train, heldout


class PrepareChartQAPro(grain.MapTransform):
  """Convert one official ChartQAPro row to the shared GRPO record."""

  def __init__(self, image_size: int):
    self._image_size = image_size

  def map(self, element: dict[str, Any]) -> dict[str, Any]:
    from lmms_eval.tasks.chartqa_pro import utils as chartqapro_utils

    image = _decode_image(element['image'])
    image = image.resize((self._image_size, self._image_size))
    answers = element['Answer']
    if not isinstance(answers, list):
      answers = [answers]
    reward_document = {
        'Question': element['Question'],
        'Answer': list(answers),
        'Question Type': str(element['Question Type']),
        'Year': element.get('Year', []),
    }
    question = chartqapro_utils.chartqa_pro_doc_to_text_alt(
        reward_document, {'pre_prompt': '', 'post_prompt': ''}
    )
    return {
        'image': image,
        'question': question,
        'label': list(answers),
        'reward_document': reward_document,
    }


def discover_vero_chart_ocr_files(
    dataset_id: str, split: str
) -> list[str]:
  """Return the exact canonical local VERO chart/OCR shard closure."""
  if split != 'train':
    raise ValueError(
        'The VERO chart/OCR GRPO mixture supports only split="train".'
    )
  pattern = os.path.join(dataset_id, 'chart_ocr-*', 'train-*.parquet')
  files = sorted(glob.glob(pattern))
  if not files:
    return []

  by_source: dict[str, list[str]] = {}
  for path in files:
    directory = os.path.basename(os.path.dirname(path))
    if not directory.startswith('chart_ocr-'):
      raise ValueError(f'Unexpected VERO shard directory {directory!r}.')
    source = directory.removeprefix('chart_ocr-')
    by_source.setdefault(source, []).append(path)
  if set(by_source) != VERO_CHART_OCR_SOURCES:
    raise ValueError(
        'Unexpected VERO chart/OCR sources: '
        f'expected={sorted(VERO_CHART_OCR_SOURCES)} '
        f'got={sorted(by_source)}.'
    )

  for source, expected_count in VERO_CHART_OCR_SHARDS_BY_SOURCE.items():
    expected_names = {
        f'train-{index:05d}-of-{expected_count:05d}.parquet'
        for index in range(expected_count)
    }
    actual_names = {os.path.basename(path) for path in by_source[source]}
    if actual_names != expected_names:
      raise ValueError(
          f'Unexpected VERO chart/OCR shard closure for {source!r}: '
          f'expected={sorted(expected_names)} got={sorted(actual_names)}.'
      )
  if len(files) != VERO_CHART_OCR_TRAIN_SHARDS:
    raise ValueError(
        'Unexpected VERO chart/OCR shard count: '
        f'expected={VERO_CHART_OCR_TRAIN_SHARDS} got={len(files)}.'
    )
  return files


def _nested_struct_field_values(
    hf_ds: datasets.Dataset, column: str, field: str
) -> list[Any]:
  """Read one Arrow struct field without decoding unrelated image cells."""
  try:
    struct_array = hf_ds.data.column(column).combine_chunks()
    return struct_array.field(field).to_pylist()
  except (KeyError, TypeError, ValueError) as error:
    raise ValueError(
        f'VERO chart/OCR dataset is missing nested field {column}.{field}.'
    ) from error


def _validate_vero_chart_ocr_dataset(hf_ds: datasets.Dataset) -> None:
  """Fail closed if the loaded 100k-row source differs from the audit."""
  if len(hf_ds) != VERO_CHART_OCR_TRAIN_ROWS:
    raise ValueError(
        'Unexpected VERO chart/OCR row count: '
        f'expected={VERO_CHART_OCR_TRAIN_ROWS} got={len(hf_ds)}.'
    )
  missing = sorted(VERO_REQUIRED_COLUMNS.difference(hf_ds.column_names))
  if missing:
    raise ValueError(f'VERO chart/OCR dataset is missing columns: {missing}')

  abilities = set(hf_ds.unique('ability'))
  if abilities != {'chart_ocr'}:
    raise ValueError(
        f'Unexpected VERO abilities: expected chart_ocr, got {abilities}.'
    )
  sources = set(hf_ds.unique('data_source'))
  if sources != VERO_CHART_OCR_SOURCES:
    raise ValueError(
        'Unexpected VERO data sources: '
        f'expected={sorted(VERO_CHART_OCR_SOURCES)} got={sorted(sources)}.'
    )

  splits = set(_nested_struct_field_values(hf_ds, 'extra_info', 'split'))
  if splits != {'train'}:
    raise ValueError(
        f'Unexpected VERO split metadata: expected train, got {splits}.'
    )
  reward_types = Counter(str(value).strip().lower() for value in (
      _nested_struct_field_values(hf_ds, 'extra_info', 'reward_type')
  ))
  if reward_types != Counter(VERO_CHART_OCR_REWARD_TYPE_COUNTS):
    raise ValueError(
        'Unexpected VERO reward-type distribution: '
        f'expected={VERO_CHART_OCR_REWARD_TYPE_COUNTS} '
        f'got={dict(sorted(reward_types.items()))}.'
    )
  ground_truths = _nested_struct_field_values(
      hf_ds, 'reward_model', 'ground_truth'
  )
  empty_ground_truths = sum(
      value is None or not str(value).strip() for value in ground_truths
  )
  if empty_ground_truths:
    raise ValueError(
        f'VERO chart/OCR has {empty_ground_truths} empty ground truths.'
    )


def _select_vero_free_response(
    hf_ds: datasets.Dataset,
) -> datasets.Dataset:
  """Select numeric/string-match rows before any process scheduling."""
  reward_types = _nested_struct_field_values(
      hf_ds, 'extra_info', 'reward_type'
  )
  selected_indices = [
      index
      for index, reward_type in enumerate(reward_types)
      if str(reward_type).strip().lower() in VERO_FREE_RESPONSE_REWARD_TYPES
  ]
  if len(selected_indices) != VERO_CHART_OCR_FREE_RESPONSE_ROWS:
    raise ValueError(
        'Unexpected VERO free-response row count: '
        f'expected={VERO_CHART_OCR_FREE_RESPONSE_ROWS} '
        f'got={len(selected_indices)}.'
    )
  return hf_ds.select(selected_indices)


def _load_vero_chart_ocr_dataset(
    dataset_id: str, split: str
) -> datasets.Dataset:
  """Load, audit, and filter the canonical local VERO Parquet mixture."""
  files = discover_vero_chart_ocr_files(dataset_id, split)
  if not files:
    raise FileNotFoundError(
        'QWEN3VL_DATASET_TASK=vero_chart_ocr requires a local directory '
        'containing the canonical chart_ocr-*/train-*.parquet closure; '
        f'none was found under {dataset_id!r}.'
    )
  hf_ds = datasets.load_dataset(
      'parquet', data_files={split: files}, split=split
  )
  _validate_vero_chart_ocr_dataset(hf_ds)
  selected = _select_vero_free_response(hf_ds)
  logger.info(
      '[data] VERO source_rows=%d selected_rows=%d selection=%s',
      len(hf_ds),
      len(selected),
      VERO_SELECTION_SEMANTICS,
  )
  return selected


def load_vero_chart_ocr_example_by_id(
    dataset_id: str, split: str, sample_id: str
) -> dict[str, Any]:
  """Load one uniquely identified example from the audited VERO selection."""
  sample_id = sample_id.strip()
  if not sample_id:
    raise ValueError('VERO probe example id must be non-empty.')
  selected = _load_vero_chart_ocr_dataset(dataset_id, split)
  matching_indices = [
      index
      for index, value in enumerate(selected['id'])
      if str(value).strip() == sample_id
  ]
  if len(matching_indices) != 1:
    raise ValueError(
        'VERO probe example id must match exactly one selected row: '
        f'id={sample_id!r} matches={len(matching_indices)}.'
    )
  return PrepareVeroChartOCR().map(dict(selected[matching_indices[0]]))


def _load_hf_dataset(dataset_id: str, split: str) -> datasets.Dataset:
  """Load either a Hub dataset or a local ``save_to_disk`` artifact."""
  is_saved_to_disk = os.path.isdir(dataset_id) and any(
      os.path.isfile(os.path.join(dataset_id, marker))
      for marker in ('state.json', 'dataset_dict.json')
  )
  if not is_saved_to_disk:
    return datasets.load_dataset(dataset_id, split=split)

  saved = datasets.load_from_disk(dataset_id)
  if isinstance(saved, datasets.DatasetDict):
    if split not in saved:
      raise ValueError(
          f'Saved dataset {dataset_id!r} does not contain split {split!r}; '
          f'available splits: {sorted(saved)}'
      )
    return saved[split]
  return saved


def vero_epoch_schedule_counts(
    *,
    num_records: int,
    train_epochs: int,
    local_num_prompts: int,
    process_count: int,
    replicated: bool = False,
) -> dict[str, int]:
  """Return exact real/padded counts for the rollout-major VERO stream."""
  if min(num_records, train_epochs, local_num_prompts, process_count) < 1:
    raise ValueError('VERO epoch schedule dimensions must all be positive.')
  effective_process_count = 1 if replicated else process_count
  global_batch = local_num_prompts * effective_process_count
  real_samples = num_records * train_epochs
  rollouts = (real_samples + global_batch - 1) // global_batch
  padded_samples = rollouts * global_batch - real_samples
  return {
      'real_samples': real_samples,
      'global_batch': global_batch,
      'rollouts': rollouts,
      'padded_samples': padded_samples,
      'local_slots': rollouts * local_num_prompts,
  }


class VeroEpochDataSource(Sequence[dict[str, Any]]):
  """A finite, exact-epoch, rollout-major process-local VERO schedule.

  Each real selected row occurs once per epoch globally. Only the final
  distributed prompt batch is padded. Padding rows are deterministic copies
  marked with ``sample_weight=0`` so downstream reward/loss code can mask
  them. Epoch permutations come from Grain's versioned ``IndexSampler``.
  """

  def __init__(
      self,
      dataset: Sequence[dict[str, Any]],
      *,
      train_epochs: int,
      local_num_prompts: int,
      process_count: int,
      process_index: int,
      shuffle_seed: int | None,
      replicated: bool = False,
  ):
    if len(dataset) < 1:
      raise ValueError('VERO epoch source requires at least one record.')
    if process_index < 0 or process_index >= process_count:
      raise ValueError(
          f'Invalid process index {process_index} for {process_count} hosts.'
      )
    self._dataset = dataset
    self._num_records = len(dataset)
    self._train_epochs = train_epochs
    self._local_num_prompts = local_num_prompts
    self._process_count = 1 if replicated else process_count
    self._process_index = 0 if replicated else process_index
    self._counts = vero_epoch_schedule_counts(
        num_records=self._num_records,
        train_epochs=train_epochs,
        local_num_prompts=local_num_prompts,
        process_count=process_count,
        replicated=replicated,
    )
    self._epoch_order = grain.IndexSampler(
        num_records=self._num_records,
        num_epochs=train_epochs,
        shard_options=grain.NoSharding(),
        shuffle=shuffle_seed is not None,
        seed=shuffle_seed,
    )

  def __len__(self) -> int:
    return self._counts['local_slots']

  def __getitem__(self, local_index: int) -> dict[str, Any]:
    local_index = int(local_index)
    if local_index < 0 or local_index >= len(self):
      raise IndexError(local_index)
    rollout, local_offset = divmod(local_index, self._local_num_prompts)
    global_slot = (
        rollout * self._counts['global_batch']
        + self._process_index * self._local_num_prompts
        + local_offset
    )
    is_real = global_slot < self._counts['real_samples']
    if is_real:
      order_position = global_slot
      epoch = global_slot // self._num_records
    else:
      # Reuse deterministic rows from epoch zero for shape-valid padding.
      order_position = (
          global_slot - self._counts['real_samples']
      ) % self._num_records
      epoch = -1
    source_index = int(self._epoch_order[order_position].record_key)
    element = dict(self._dataset[source_index])
    element.update({
        'sample_weight': 1.0 if is_real else 0.0,
        'source_index': source_index,
        'epoch': epoch,
    })
    return element


def create_dataset_sampler(
    *,
    num_records: int,
    shard_options: grain.ShardOptions,
    shuffle_seed: int | None,
) -> grain.IndexSampler:
  """Create the deterministic sampler shared by fresh and resumed runs.

  Every JAX process receives the same root seed. ``shard_options`` first
  selects a disjoint process-local range; Grain then permutes that range with
  a different deterministic permutation each epoch. Per-process seeds are
  neither required nor desirable for exact replay after worker replacement.
  """
  return grain.IndexSampler(
      num_records=num_records,
      num_epochs=DATASET_NUM_EPOCHS,
      shard_options=shard_options,
      shuffle=shuffle_seed is not None,
      seed=shuffle_seed,
  )


def dataset_sampling_manifest(
    config: TrainerConfig, *, process_count: int
) -> dict[str, Any]:
  """Return all fields required to reproduce prompt order after resume."""
  replicated = config.overfit or config.replicate_prompts or process_count == 1
  if config.dataset_task == 'vero_chart_ocr':
    counts = vero_epoch_schedule_counts(
        num_records=VERO_CHART_OCR_FREE_RESPONSE_ROWS,
        train_epochs=config.train_epochs,
        local_num_prompts=config.num_prompts,
        process_count=process_count,
        replicated=replicated,
    )
    selection = VERO_SELECTION_SEMANTICS
    source_rows = VERO_CHART_OCR_TRAIN_ROWS
    selected_rows = VERO_CHART_OCR_FREE_RESPONSE_ROWS
    reward_types = '|'.join(sorted(VERO_FREE_RESPONSE_REWARD_TYPES))
    scorer_semantics = VERO_SCORER_SEMANTICS
    image_semantics = VERO_IMAGE_SEMANTICS
    target_real_samples = counts['real_samples']
    target_global_batch = counts['global_batch']
    target_rollouts = counts['rollouts']
    target_padding_samples = counts['padded_samples']
    padding = 'final-global-prompt-batch-zero-weight-v1'
    sampling = VERO_SAMPLING_SEMANTICS
    sampler_num_epochs = config.train_epochs
    sharding = (
        'replicated-rollout-major'
        if replicated
        else 'explicit-rollout-major-process-slice'
    )
  else:
    counts = None
    selection = (
        f'chartqapro-partition:{config.chartqapro_partition}'
        if config.dataset_task == 'chartqapro'
        else 'all'
    )
    source_rows = None
    selected_rows = None
    reward_types = None
    scorer_semantics = (
        'chartqapro-lmms-eval-v1'
        if config.dataset_task == 'chartqapro'
        else 'chartqa-relaxed-correctness-v1'
    )
    image_semantics = 'square-resize-side-v1'
    target_real_samples = None
    target_global_batch = None
    target_rollouts = None
    target_padding_samples = None
    padding = 'grain-process-shard-drop-remainder-v1'
    sampling = DATASET_SAMPLING_SEMANTICS
    sampler_num_epochs = DATASET_NUM_EPOCHS
    sharding = (
        'replicated' if replicated else 'jax-process-drop-remainder'
    )
  return {
      'dataset_id': config.dataset_id,
      'dataset_split': config.dataset_split,
      'dataset_task': config.dataset_task,
      'prompt_dataset_selection': selection,
      'prompt_dataset_source_rows': source_rows,
      'prompt_dataset_selected_rows': selected_rows,
      'prompt_dataset_reward_types': reward_types,
      'prompt_dataset_scorer_semantics': scorer_semantics,
      'prompt_dataset_image_semantics': image_semantics,
      'prompt_dataset_max_image_pixels': config.max_image_pixels,
      'prompt_dataset_prompt_audit_sha256': (
          config.vero_prompt_audit_sha256
          if config.dataset_task == 'vero_chart_ocr' else None
      ),
      'prompt_dataset_prompt_audit_max_tokens': (
          config.vero_prompt_audit_max_tokens
          if config.dataset_task == 'vero_chart_ocr' else None
      ),
      'prompt_dataset_prompt_audit_selected_rows': (
          config.vero_prompt_audit_selected_rows
          if config.dataset_task == 'vero_chart_ocr' else None
      ),
      'prompt_dataset_target_train_epochs': config.train_epochs,
      'prompt_dataset_target_real_samples': target_real_samples,
      'prompt_dataset_target_global_batch': target_global_batch,
      'prompt_dataset_target_rollouts': target_rollouts,
      'prompt_dataset_target_padding_samples': target_padding_samples,
      'prompt_dataset_padding': padding,
      'prompt_dataset_sampling': sampling,
      'prompt_dataset_num_epochs': sampler_num_epochs,
      'prompt_dataset_shuffle': config.data_shuffle_seed is not None,
      'prompt_dataset_shuffle_seed': config.data_shuffle_seed,
      'prompt_dataset_sharding': sharding,
      'prompt_dataset_process_count': process_count,
      'prompt_dataset_local_prompts_per_rollout': config.num_prompts,
      'prompt_dataset_replicate_prompts': config.replicate_prompts,
      'prompt_dataset_overfit': config.overfit,
      'prompt_dataset_consumption': (
          'fixed-first-batch' if config.overfit else 'stream'
      ),
      'prompt_dataset_grain_version': GRAIN_VERSION,
  }


def create_dataset(config: TrainerConfig) -> grain.DataLoader:
  """Create a process-sharded, deterministic ChartQA/ChartQAPro stream."""
  if config.dataset_task == 'vero_chart_ocr':
    hf_ds = _load_vero_chart_ocr_dataset(
        config.dataset_id, config.dataset_split
    )
    replicated = (
        config.overfit or config.replicate_prompts or jax.process_count() == 1
    )
    data_source = VeroEpochDataSource(
        hf_ds,
        train_epochs=config.train_epochs,
        local_num_prompts=config.num_prompts,
        process_count=jax.process_count(),
        process_index=jax.process_index(),
        shuffle_seed=config.data_shuffle_seed,
        replicated=replicated,
    )
    counts = vero_epoch_schedule_counts(
        num_records=len(hf_ds),
        train_epochs=config.train_epochs,
        local_num_prompts=config.num_prompts,
        process_count=jax.process_count(),
        replicated=replicated,
    )
    logger.info(
        '[data] records=%d epochs=%d real_samples=%d global_batch=%d '
        'rollouts=%d padding=%d sampler=%s shuffle=%s seed=%s '
        'process=%d/%d replicated=%s',
        len(hf_ds),
        config.train_epochs,
        counts['real_samples'],
        counts['global_batch'],
        counts['rollouts'],
        counts['padded_samples'],
        VERO_SAMPLING_SEMANTICS,
        config.data_shuffle_seed is not None,
        config.data_shuffle_seed,
        jax.process_index(),
        jax.process_count(),
        replicated,
    )
    return grain.DataLoader(
        data_source=data_source,
        sampler=grain.IndexSampler(
            num_records=len(data_source),
            num_epochs=1,
            shard_options=grain.NoSharding(),
            shuffle=False,
        ),
        operations=[PrepareVeroChartOCR()],
        worker_count=0,
    )

  hf_ds = _load_hf_dataset(config.dataset_id, config.dataset_split)
  if config.dataset_task == 'chartqapro':
    train_indices, heldout_indices = chartqapro_partition_indices(
        hf_ds,
        train_fraction=config.chartqapro_train_fraction,
        seed=config.chartqapro_split_seed,
    )
    if config.chartqapro_partition == 'train':
      hf_ds = hf_ds.select(train_indices)
    elif config.chartqapro_partition == 'heldout':
      hf_ds = hf_ds.select(heldout_indices)
    prepare = PrepareChartQAPro(config.max_image_size)
  else:
    prepare = PrepareChartQA(config.max_image_size)
  if config.overfit or config.replicate_prompts or jax.process_count() == 1:
    shard_options = grain.NoSharding()
  else:
    shard_options = grain.ShardByJaxProcess(drop_remainder=True)
  logger.info(
      '[data] records=%d sampler=%s shuffle=%s seed=%s shard=%r',
      len(hf_ds),
      DATASET_SAMPLING_SEMANTICS,
      config.data_shuffle_seed is not None,
      config.data_shuffle_seed,
      shard_options,
  )
  return grain.DataLoader(
      data_source=hf_ds,
      sampler=create_dataset_sampler(
          num_records=len(hf_ds),
          shard_options=shard_options,
          shuffle_seed=config.data_shuffle_seed,
      ),
      operations=[prepare],
      worker_count=0,
  )


def build_prompt_conversation(
    question: str, image: Any, system_prompt: str
) -> list[dict[str, Any]]:
  """Build a multimodal conversation through the user turn."""
  return [
      {'role': 'system', 'content': system_prompt},
      {
          'role': 'user',
          'content': [
              {'type': 'image', 'image': image},
              {'type': 'text', 'text': question},
          ],
      },
  ]


def apply_chat_template(
    processor: AutoProcessor, question: str, system_prompt: str
) -> str:
  """Render a generation prompt with the Qwen3-VL image placeholder."""
  return processor.apply_chat_template(
      [
          {'role': 'system', 'content': system_prompt},
          {
              'role': 'user',
              'content': [
                  {'type': 'image'},
                  {'type': 'text', 'text': question},
              ],
          },
      ],
      tokenize=False,
      add_generation_prompt=True,
  )


def score_completions(
    questions: Sequence[str],
    completions: Sequence[str],
    labels: Sequence[Sequence[str]],
    reward_alpha: float,
    *,
    dataset_task: str = 'chartqa',
    reward_documents: Sequence[dict[str, Any]] | None = None,
    reward_types: Sequence[str] | None = None,
    tolerances: Sequence[float | None] | None = None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
  """Return raw/weighted answer, raw/weighted format, and total rewards."""
  if dataset_task == 'vero_chart_ocr':
    if reward_types is None or len(reward_types) != len(completions):
      raise ValueError(
          'VERO scoring requires one reward type per completion.'
      )
    if tolerances is None or len(tolerances) != len(completions):
      raise ValueError(
          'VERO scoring requires one tolerance value per completion.'
      )
    raw_accuracy, raw_format = vero_reward.score(
        completions, labels, reward_types, tolerances
    )
    raw_answer_rewards = np.asarray(raw_accuracy, dtype=np.float32)
    raw_format_rewards = np.asarray(raw_format, dtype=np.float32)
  elif dataset_task == 'chartqapro':
    if reward_documents is None or len(reward_documents) != len(completions):
      raise ValueError(
          'ChartQAPro scoring requires one reward document per completion.'
      )
    from lmms_eval.tasks._task_utils.answer_extraction import (
        extract_final_answer,
    )
    from lmms_eval.tasks.chartqa_pro import utils as chartqapro_utils

    raw_answer_rewards = np.asarray([
        chartqapro_utils.relaxed_correctness(
            extract_final_answer(completion), document['Answer'], doc=document
        )
        for completion, document in zip(completions, reward_documents)
    ], dtype=np.float32)
    raw_format_rewards = np.asarray([
        float(_has_balanced_boxed_answer(completion))
        for completion in completions
    ], dtype=np.float32)
  elif dataset_task == 'chartqa':
    raw_answer_rewards = np.asarray(
        chartqa_reward.check_answer(
            prompts=questions, completions=completions, label=labels, r=1.0
        ),
        dtype=np.float32,
    )
    raw_format_rewards = np.asarray(
        chartqa_reward.check_format(
            prompts=questions, completions=completions, r=1.0
        ),
        dtype=np.float32,
    )
  else:
    raise ValueError(f'Unsupported dataset task: {dataset_task!r}.')
  answer_rewards = (1.0 - reward_alpha) * raw_answer_rewards
  format_rewards = reward_alpha * raw_format_rewards
  return (
      raw_answer_rewards,
      answer_rewards,
      raw_format_rewards,
      format_rewards,
      answer_rewards + format_rewards,
  )


def _has_balanced_boxed_answer(text: str) -> bool:
  r"""Return whether ``text`` contains a complete ``\boxed{...}``."""
  start = 0
  found = False
  while True:
    boxed = text.find('\\boxed{', start)
    if boxed < 0:
      return found
    depth = 1
    position = boxed + len('\\boxed{')
    while position < len(text) and depth:
      if text[position] == '{':
        depth += 1
      elif text[position] == '}':
        depth -= 1
      position += 1
    if depth:
      return found
    found = True
    start = position


def dapo_overlong_rewards(
    completion_token_counts: Sequence[int],
    *,
    buffer_length: int,
    buffer_penalty: float,
    max_response_length: int,
) -> np.ndarray:
  """Return DAPO soft-overlong rewards from exact generated-token counts."""
  counts = np.asarray(completion_token_counts)
  if counts.ndim != 1:
    raise ValueError(
        'completion_token_counts must be rank 1; '
        f'received shape {counts.shape}.'
    )
  if not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
    raise ValueError(
        'completion_token_counts must contain non-negative integers.'
    )
  if buffer_length < 0 or buffer_length > max_response_length:
    raise ValueError(
        'buffer_length must be between 0 and max_response_length.'
    )
  if buffer_penalty < 0 or max_response_length < 1:
    raise ValueError(
        'buffer_penalty must be non-negative and max_response_length positive.'
    )
  if buffer_length == 0:
    return np.zeros(counts.shape, dtype=np.float32)
  expected_response_length = max_response_length - buffer_length
  exceed_length = counts.astype(np.float32) - expected_response_length
  return np.minimum(
      -exceed_length / buffer_length * buffer_penalty,
      0.0,
  ).astype(np.float32)


def apply_prompt_sample_weights(
    advantages: Sequence[float],
    prompt_weights: Sequence[float],
    global_prompt_weights: np.ndarray,
    *,
    num_generations: int,
    local_prompts_per_logical_batch: int,
) -> tuple[np.ndarray, tuple[int, ...], tuple[float, ...]]:
  """Mask padded prompts and preserve the real-example mean per update.

  The fixed-shape multi-host loop pads only the last VERO prompt batch. A
  zero advantage makes a padded completion gradient-free. Rescaling the real
  advantages by ``global slots / global real prompts`` makes the objective
  equal to an average over the real prompts instead of diluting the final
  update with padding.
  """
  advantage_array = np.asarray(advantages, dtype=np.float32)
  local_weights = np.asarray(prompt_weights, dtype=np.float32)
  gathered_weights = np.asarray(global_prompt_weights, dtype=np.float32)
  if local_weights.ndim != 1 or gathered_weights.ndim != 2:
    raise ValueError('Prompt weights must have local rank 1 and global rank 2.')
  if gathered_weights.shape[1] != local_weights.size:
    raise ValueError(
        'Global prompt weights must have the same local width as prompt '
        f'weights; got {gathered_weights.shape} and {local_weights.shape}.'
    )
  if advantage_array.shape != (local_weights.size * num_generations,):
    raise ValueError(
        'Advantages must contain num_generations values per prompt; got '
        f'{advantage_array.shape}, prompts={local_weights.size}, '
        f'generations={num_generations}.'
    )
  if (
      num_generations < 1
      or local_prompts_per_logical_batch < 1
      or local_weights.size % local_prompts_per_logical_batch
  ):
    raise ValueError('Invalid prompt/generation logical-batch dimensions.')
  if not (
      np.isin(local_weights, (0.0, 1.0)).all()
      and np.isin(gathered_weights, (0.0, 1.0)).all()
  ):
    raise ValueError('Prompt sample weights must be binary zero/one values.')

  weighted = advantage_array.copy()
  real_counts = []
  scales = []
  for prompt_lo in range(
      0, local_weights.size, local_prompts_per_logical_batch
  ):
    prompt_hi = prompt_lo + local_prompts_per_logical_batch
    global_chunk = gathered_weights[:, prompt_lo:prompt_hi]
    global_slots = int(global_chunk.size)
    global_real = int(global_chunk.sum())
    if global_real < 1:
      raise ValueError(
          'A logical prompt batch contains no real samples; refusing an '
          'AdamW padding-only update.'
      )
    scale = global_slots / global_real
    completion_lo = prompt_lo * num_generations
    completion_hi = prompt_hi * num_generations
    completion_weights = np.repeat(
        local_weights[prompt_lo:prompt_hi], num_generations
    )
    weighted[completion_lo:completion_hi] *= completion_weights * scale
    real_counts.append(global_real)
    scales.append(scale)
  return weighted, tuple(real_counts), tuple(scales)


def dump_step_samples(
    config: TrainerConfig,
    step: int,
    batch: list[dict[str, Any]],
    prompt_texts: list[str],
    completions: list[str],
    raw_answer_rewards: np.ndarray,
    answer_rewards: np.ndarray,
    raw_format_rewards: np.ndarray,
    format_rewards: np.ndarray,
    dapo_overlong_rewards: np.ndarray,
    completion_token_counts: np.ndarray,
    rewards: np.ndarray,
) -> None:
  """Append grouped rollout samples for offline analysis."""
  if not config.sample_dump_enabled:
    return
  assert config.sample_dump_dir is not None
  os.makedirs(config.sample_dump_dir, exist_ok=True)
  path = os.path.join(
      config.sample_dump_dir, f'process_{jax.process_index():05d}.jsonl'
  )
  with open(path, 'a', encoding='utf-8') as file:
    for prompt_index, item in enumerate(batch):
      lo = prompt_index * config.num_generations
      hi = lo + config.num_generations
      responses = [
          {
              'generation_index': generation_index,
              'text': completions[index],
              'answer_reward_raw': float(raw_answer_rewards[index]),
              'answer_reward': float(answer_rewards[index]),
              'format_reward_raw': float(raw_format_rewards[index]),
              'format_reward': float(format_rewards[index]),
              'dapo_overlong_reward': float(
                  dapo_overlong_rewards[index]
              ),
              'completion_token_count': int(completion_token_counts[index]),
              'reward': float(rewards[index]),
          }
          for generation_index, index in enumerate(range(lo, hi))
      ]
      file.write(json.dumps({
          'run_id': config.run_id,
          'step': step,
          'process_index': jax.process_index(),
          'process_count': jax.process_count(),
          'prompt_index': prompt_index,
          'num_generations': config.num_generations,
          'question': item['question'],
          'label': item['label'],
          'reward_type': item.get('reward_type'),
          'tolerance': item.get('tolerance'),
          'source': item.get('source'),
          'sample_id': item.get('id'),
          'source_index': item.get('source_index'),
          'epoch': item.get('epoch'),
          'sample_weight': float(item.get('sample_weight', 1.0)),
          'prompt': prompt_texts[lo],
          'responses': responses,
      }, ensure_ascii=False) + '\n')


def align_completion_logps(
    completion_logps: Sequence[np.ndarray | Sequence[float]],
    completion_mask: np.ndarray | jax.Array,
) -> np.ndarray:
  """Place sampled completion log-probs into shifted-token coordinates."""
  mask = np.asarray(completion_mask, dtype=bool)

  # shape check
  if mask.ndim != 2:
    raise ValueError('completion_mask must have shape [batch, full_length].')
  if len(completion_logps) != mask.shape[0]:
    raise ValueError(
        f'Expected {mask.shape[0]} completion log-prob rows; received '
        f'{len(completion_logps)}.'
    )

  shifted_mask = mask[:, 1:]
  aligned = np.zeros(shifted_mask.shape, dtype=np.float32)
  for row, values in enumerate(completion_logps):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    positions = np.flatnonzero(shifted_mask[row])
    if values.size != positions.size:
      raise ValueError(
          f'Completion log-prob row {row} has {values.size} values but the '
          f'trajectory mask contains {positions.size} generated tokens.'
      )
    aligned[row, positions] = values
  return aligned


def validate_and_align_behavior_logps(
    completion_tokens: Sequence[np.ndarray | Sequence[int]],
    completion_logps: Sequence[np.ndarray | Sequence[float]] | None,
    completion_mask: np.ndarray | jax.Array,
) -> np.ndarray:
  """Validate sampled behavior log-probs and place them in loss coordinates."""
  if completion_logps is None:
    raise RuntimeError(
        'Vanilla rollout did not return sampled behavior log-probabilities.'
    )
  if len(completion_tokens) != len(completion_logps):
    raise RuntimeError(
        'Vanilla rollout returned different token and log-probability row '
        f'counts: {len(completion_tokens)} versus {len(completion_logps)}.'
    )
  for row, (tokens, values) in enumerate(
      zip(completion_tokens, completion_logps)
  ):
    token_values = np.asarray(tokens)
    logp_values = np.asarray(values, dtype=np.float32)
    if token_values.ndim != 1 or logp_values.ndim != 1:
      raise RuntimeError(
          'Vanilla behavior rows must be rank 1; '
          f'row {row} has token shape {token_values.shape} and '
          f'log-probability shape {logp_values.shape}.'
      )
    if token_values.size != logp_values.size:
      raise RuntimeError(
          f'Vanilla behavior row {row} has {token_values.size} sampled '
          f'tokens but {logp_values.size} log-probabilities.'
      )
    if not np.isfinite(logp_values).all():
      bad = np.flatnonzero(~np.isfinite(logp_values))
      raise RuntimeError(
          f'Vanilla behavior row {row} contains non-finite sampled '
          f'log-probabilities at positions {bad[:10].tolist()}.'
      )
  try:
    aligned = align_completion_logps(completion_logps, completion_mask)
  except ValueError as error:
    raise RuntimeError(
        f'Vanilla behavior log-probability alignment failed: {error}'
    ) from error
  if not np.isfinite(aligned).all():
    raise RuntimeError(
        'Aligned vanilla behavior log-probabilities contain non-finite values.'
    )
  aligned.setflags(write=False)
  return aligned


def build_exact_trajectory(
    processor: AutoProcessor,
    prompt_texts: Sequence[str],
    images: Sequence[Any] | Any | None,
    rollout_prompt_tokens: np.ndarray,
    completion_tokens: Sequence[np.ndarray | Sequence[int]],
    *,
    vcfg: model_lib.VisionModelConfig,
    max_seq_len: int,
) -> EncodedBatch:
  """Build multimodal teacher-forcing inputs from exact rollout token IDs."""
  batch_size = len(prompt_texts)
  if len(completion_tokens) != batch_size:
    raise ValueError(
        'prompt_texts and completion_tokens must have equal lengths. '
        f'Received {batch_size} and {len(completion_tokens)}.'
    )
  image_rows = normalize_image_rows(images, batch_size)
  rollout_prompt_tokens = np.asarray(rollout_prompt_tokens, dtype=np.int32)
  if rollout_prompt_tokens.ndim != 2:
    raise ValueError(
        'rollout_prompt_tokens must have shape [batch, prompt_length]. '
        f'Received: {rollout_prompt_tokens.shape}'
    )
  if rollout_prompt_tokens.shape[0] != batch_size:
    raise ValueError(
        'rollout prompt row count does not match prompt_texts. Received '
        f'{rollout_prompt_tokens.shape[0]} versus {batch_size}.'
    )
  prompt_length = rollout_prompt_tokens.shape[1]
  if max_seq_len < prompt_length:
    raise ValueError(
        f'max_seq_len={max_seq_len} is shorter than rollout prompt length '
        f'{prompt_length}.'
    )

  prompt_batch = encode_batch(
      processor,
      list(prompt_texts),
      image_rows,
      vcfg=vcfg,
      max_length=prompt_length,
      padding='max_length',
      truncation=False,
      pad_to_multiple_of=128,
      padding_side='left',
  )
  reconstructed = np.asarray(prompt_batch.input_tokens, dtype=np.int32)
  if reconstructed.shape != rollout_prompt_tokens.shape:
    raise RuntimeError(
        'Reconstructed prompt shape differs from rollout prompt shape: '
        f'{reconstructed.shape} versus {rollout_prompt_tokens.shape}.'
    )
  mismatch = np.argwhere(reconstructed != rollout_prompt_tokens)
  if mismatch.size:
    row, column = (int(value) for value in mismatch[0])
    raise RuntimeError(
        'Reconstructed prompt tokens differ from the rollout tokens at '
        f'row={row}, column={column}: reconstructed={reconstructed[row, column]}, '
        f'rollout={rollout_prompt_tokens[row, column]}.'
    )

  tokenizer = processor.tokenizer
  pad_id = (
      tokenizer.pad_token_id
      if tokenizer.pad_token_id is not None
      else tokenizer.eos_token_id
  )
  if pad_id is None:
    raise ValueError('The processor tokenizer has neither a pad nor EOS token.')

  input_tokens = np.full(
      (batch_size, max_seq_len), int(pad_id), dtype=np.int32
  )
  input_mask = np.zeros((batch_size, max_seq_len), dtype=bool)
  completion_mask = np.zeros((batch_size, max_seq_len), dtype=bool)
  positions = np.zeros((3, batch_size, max_seq_len), dtype=np.int32)
  input_tokens[:, :prompt_length] = rollout_prompt_tokens
  input_mask[:, :prompt_length] = np.asarray(
      prompt_batch.input_mask, dtype=bool
  )
  positions[:, :, :prompt_length] = np.asarray(
      prompt_batch.positions, dtype=np.int32
  )

  available_completion_length = max_seq_len - prompt_length
  for row, raw_completion in enumerate(completion_tokens):
    completion = np.asarray(raw_completion, dtype=np.int32)
    if completion.ndim != 1:
      raise ValueError(
          f'completion_tokens[{row}] must be rank 1. Received: '
          f'{completion.shape}'
      )
    if completion.size > available_completion_length:
      raise ValueError(
          f'completion_tokens[{row}] has length {completion.size}, exceeding '
          f'the available {available_completion_length} tokens in '
          f'max_seq_len={max_seq_len}.'
      )
    end = prompt_length + completion.size
    input_tokens[row, prompt_length:end] = completion
    input_mask[row, prompt_length:end] = True
    completion_mask[row, prompt_length:end] = True
    next_position = int(positions[0, row, :prompt_length].max()) + 1
    continuation = np.arange(
        next_position, next_position + completion.size, dtype=np.int32
    )
    positions[:, row, prompt_length:end] = continuation[None, :]

  if np.any(completion_mask & ~input_mask):
    raise AssertionError('Completion mask contains padded positions.')
  if np.any(completion_mask[:, :prompt_length]):
    raise AssertionError('Completion mask includes prompt positions.')
  return EncodedBatch(
      input_tokens=input_tokens,
      input_mask=input_mask,
      completion_mask=completion_mask,
      positions=positions,
      pixel_values=prompt_batch.pixel_values,
      vision_grid=prompt_batch.vision_grid,
  )
