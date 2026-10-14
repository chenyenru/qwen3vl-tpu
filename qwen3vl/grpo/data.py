"""Dataset loading, prompt, reward and epoch-schedule helpers for GRPO."""

from __future__ import annotations

import hashlib
import importlib.metadata
from io import BytesIO
import json
import logging
import os
from pathlib import Path, PurePosixPath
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
from qwen3vl.reward_fn import geo3k as geo3k_reward
from qwen3vl.reward_fn import visualprobe as visualprobe_reward
from qwen3vl.utils import EncodedBatch, encode_batch
from qwen3vl.utils import normalize_image_rows


logger = logging.getLogger(__name__)
GRAIN_VERSION = importlib.metadata.version('grain')

DATASET_SAMPLING_SEMANTICS = 'grain-shard-then-epoch-shuffle-v1'
DATASET_NUM_EPOCHS = 1000
EPOCH_SAMPLING_SEMANTICS = (
    'rollout-major-global-epoch-shuffle-final-batch-padding-v1'
)
_IMAGE_MARKER_RE = re.compile(r'^\s*<image>\s*', flags=re.IGNORECASE)
# Tasks scheduled as exact epochs of one-image rows (EpochDataSource).
EPOCH_TASKS = ('geo3k', 'visualprobe')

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


class PrepareGeo3K(grain.MapTransform):
  """Read raw hiyouga/geometry3k without mixing train and test splits."""

  def map(self, element: dict[str, Any]) -> dict[str, Any]:
    images = element['images']
    if len(images) != 1:
      raise ValueError('Geo3K trainer currently requires one image per problem')
    prepared = {
        'image': _decode_image(images[0]),
        'question': (
            _IMAGE_MARKER_RE.sub('', str(element['problem']), count=1).strip()
            + ' ' + geo3k_reward.INSTRUCTION
        ),
        'label': [str(element['answer'])],
    }
    for key in ('sample_weight', 'source_index', 'epoch'):
      if key in element:
        prepared[key] = element[key]
    return prepared


class PrepareVisualProbe(grain.MapTransform):
  """Decode one VisualProbe row at its stored resolution.

  The image is not resized here: the Qwen processor scales it under
  ``vision.max_image_pixels`` (aspect ratio kept, sides multiples of 32).
  """

  def map(self, element: dict[str, Any]) -> dict[str, Any]:
    with Image.open(element['image_path']) as image:
      decoded = image.convert('RGB')
    prepared = {
        'image': decoded,
        'question': (
            _IMAGE_MARKER_RE.sub('', str(element['problem']), count=1).strip()
            + ' ' + visualprobe_reward.INSTRUCTION
        ),
        'label': [str(element['solution'])],
        'id': element.get('doc_id'),
    }
    for key in ('sample_weight', 'source_index', 'epoch'):
      if key in element:
        prepared[key] = element[key]
    return prepared


def load_visualprobe_rows(
    dataset_dir: str, split: str
) -> tuple[list[dict[str, Any]], str]:
  """Read ``<dataset_dir>/<split>.json`` from a local VisualProbe download.

  Each Mini-o3/VisualProbe_* repository stores ``<split>.json`` beside a
  ``data/`` image folder, and records image paths as
  ``<repository>/data/<file>``; the first component is replaced by
  ``dataset_dir``, so the download directory may have any name. Images are
  opened lazily. Returns the rows and a ``json-sha256:`` selection label.
  """
  root = Path(dataset_dir)
  if not root.is_dir():
    raise ValueError(
        f'VisualProbe data.id must be a local directory; got {dataset_dir!r}. '
        'Download it with huggingface-cli download Mini-o3/VisualProbe_train '
        '--repo-type dataset --local-dir <dir>.'
    )
  path = root / f'{split}.json'
  payload = path.read_bytes()
  rows = []
  for index, record in enumerate(json.loads(payload)):
    images = record['images']
    if len(images) != 1:
      raise ValueError(
          f'{path} row {index} has {len(images)} images; VisualProbe '
          'training requires one image per problem'
      )
    relative = PurePosixPath(images[0])
    if relative.is_absolute() or len(relative.parts) < 2:
      raise ValueError(f'{path} row {index} has image path {images[0]!r}')
    rows.append({
        'image_path': str(root.joinpath(*relative.parts[1:])),
        'problem': str(record['problem']),
        'solution': str(record['solution']),
        'doc_id': record.get('doc_id'),
    })
  digest = hashlib.sha256(payload).hexdigest()
  return rows, f'json-sha256:{digest}'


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


def load_excluded_indices(path: str) -> list[int]:
  """Read a JSON list of row indices (or a mapping with an ``excluded`` list)."""
  with open(path, encoding='utf-8') as handle:
    payload = json.load(handle)
  excluded = payload['excluded'] if isinstance(payload, dict) else payload
  return sorted({int(index) for index in excluded})


def load_geo3k_train_rows(
    config: TrainerConfig,
) -> tuple[datasets.Dataset, int, str]:
  """Load the Geo3K split and drop ``data.exclude_indices_file`` rows.

  Returns the kept rows, the source row count and the selection label
  recorded in the sampling manifest.
  """
  hf_ds = _load_hf_dataset(config.dataset_id, config.dataset_split)
  path = config.data_exclude_indices_file
  if not path:
    return hf_ds, len(hf_ds), 'all'
  excluded = load_excluded_indices(path)
  out_of_range = [index for index in excluded if not 0 <= index < len(hf_ds)]
  if out_of_range:
    raise ValueError(
        f'{path} lists indices outside the {len(hf_ds)}-row split: '
        f'{out_of_range[:5]}'
    )
  excluded_set = set(excluded)
  kept = [index for index in range(len(hf_ds)) if index not in excluded_set]
  with open(path, 'rb') as handle:
    digest = hashlib.sha256(handle.read()).hexdigest()
  logger.info(
      '[data] excluded %d of %d rows listed in %s (sha256 %s)',
      len(excluded), len(hf_ds), path, digest[:16],
  )
  return hf_ds.select(kept), len(hf_ds), f'exclude-indices-sha256:{digest}'


def load_epoch_rows(config: TrainerConfig) -> tuple[Any, int, str]:
  """Load the training rows of an epoch-scheduled task (EPOCH_TASKS)."""
  if config.dataset_task == 'visualprobe':
    rows, selection = load_visualprobe_rows(
        config.dataset_id, config.dataset_split
    )
    return rows, len(rows), selection
  return load_geo3k_train_rows(config)


def prepare_epoch_row(task: str) -> grain.MapTransform:
  return PrepareVisualProbe() if task == 'visualprobe' else PrepareGeo3K()


def epoch_scorer_semantics(task: str) -> tuple[str, str]:
  """Return the manifest's (reward types, scorer semantics) for a task."""
  if task == 'visualprobe':
    return 'normalized-exact-boxed', visualprobe_reward.SCORER_SEMANTICS
  return 'mathruler-boxed', 'verl-geo3k-mathruler-boxed-format-v1'


def epoch_schedule_counts(
    *,
    num_records: int,
    train_epochs: int,
    local_num_prompts: int,
    process_count: int,
    replicated: bool = False,
) -> dict[str, int]:
  """Return exact real/padded counts for the rollout-major epoch stream."""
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


class EpochDataSource(Sequence[dict[str, Any]]):
  """A finite, exact-epoch, rollout-major process-local prompt schedule.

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
    self._dataset = dataset
    self._num_records = len(dataset)
    self._train_epochs = train_epochs
    self._local_num_prompts = local_num_prompts
    self._process_count = 1 if replicated else process_count
    self._process_index = 0 if replicated else process_index
    self._counts = epoch_schedule_counts(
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
  if config.dataset_task in EPOCH_TASKS:
    rows, source_rows, selection = load_epoch_rows(config)
    num_records = len(rows)
    counts = epoch_schedule_counts(
        num_records=num_records,
        train_epochs=config.train_epochs,
        local_num_prompts=config.num_prompts,
        process_count=process_count,
        replicated=replicated,
    )
    selected_rows = num_records
    reward_types, scorer_semantics = epoch_scorer_semantics(
        config.dataset_task
    )
    image_semantics = 'processor-aspect-ratio-area-cap-v1'
    target_real_samples = counts['real_samples']
    target_global_batch = counts['global_batch']
    target_rollouts = counts['rollouts']
    target_padding_samples = counts['padded_samples']
    padding = 'final-global-prompt-batch-zero-weight-v1'
    sampling = EPOCH_SAMPLING_SEMANTICS
    sampler_num_epochs = config.train_epochs
    sharding = (
        'replicated-rollout-major'
        if replicated
        else 'explicit-rollout-major-process-slice'
    )
  else:
    counts = None
    selection = 'all'
    source_rows = None
    selected_rows = None
    reward_types = None
    scorer_semantics = 'chartqa-relaxed-correctness-v1'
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
  """Create a deterministic prompt stream for the selected dataset task."""
  if config.dataset_task in EPOCH_TASKS:
    hf_ds, _, _ = load_epoch_rows(config)
    replicated = (
        config.overfit or config.replicate_prompts or jax.process_count() == 1
    )
    data_source = EpochDataSource(
        hf_ds,
        train_epochs=config.train_epochs,
        local_num_prompts=config.num_prompts,
        process_count=jax.process_count(),
        process_index=jax.process_index(),
        shuffle_seed=config.data_shuffle_seed,
        replicated=replicated,
    )
    counts = epoch_schedule_counts(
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
        EPOCH_SAMPLING_SEMANTICS,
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
        operations=[prepare_epoch_row(config.dataset_task)],
        worker_count=0,
    )

  hf_ds = _load_hf_dataset(config.dataset_id, config.dataset_split)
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
    geo3k_single_boxed: bool = False,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
  if dataset_task == 'geo3k':
    raw_accuracy, raw_format = geo3k_reward.score(
        completions, labels, single_boxed=geo3k_single_boxed
    )
    raw_answer_rewards = np.asarray(raw_accuracy, dtype=np.float32)
    raw_format_rewards = np.asarray(raw_format, dtype=np.float32)
  elif dataset_task == 'visualprobe':
    raw_accuracy, raw_format = visualprobe_reward.score(completions, labels)
    raw_answer_rewards = np.asarray(raw_accuracy, dtype=np.float32)
    raw_format_rewards = np.asarray(raw_format, dtype=np.float32)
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


def dapo_overlong_rewards(
    completion_token_counts: Sequence[int],
    *,
    buffer_length: int,
    buffer_penalty: float,
    max_response_length: int,
) -> np.ndarray:
  """Return DAPO soft-overlong rewards from exact generated-token counts."""
  counts = np.asarray(completion_token_counts)
  if buffer_length == 0:
    return np.zeros(counts.shape, dtype=np.float32)
  expected_response_length = max_response_length - buffer_length
  exceed_length = counts.astype(np.float32) - expected_response_length
  return np.minimum(
      -exceed_length / buffer_length * buffer_penalty,
      0.0,
  ).astype(np.float32)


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
  """Dump group rollout for offline debugging."""
  if not config.sample_dump_enabled:
    return
  assert config.sample_dump_dir is not None
  os.makedirs(config.sample_dump_dir, exist_ok=True)
  path = os.path.join(config.sample_dump_dir, f'process_{jax.process_index():05d}.jsonl')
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

  shifted_mask = mask[:, 1:]
  aligned = np.zeros(shifted_mask.shape, dtype=np.float32)
  for row, values in enumerate(completion_logps):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    positions = np.flatnonzero(shifted_mask[row])
    aligned[row, positions] = values
  return aligned


def validate_and_align_behavior_logps(
    completion_tokens: Sequence[np.ndarray | Sequence[int]],
    completion_logps: Sequence[np.ndarray | Sequence[float]] | None,
    completion_mask: np.ndarray | jax.Array,
) -> np.ndarray:
  """Validate sampled behavior log-probs and place them in loss coordinates."""
  if completion_logps is None:
    raise RuntimeError('Vanilla rollout did not return sampled log-probabilities.')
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
