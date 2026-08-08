"""ChartQA input, prompt, reward, and exact trajectory helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
from io import BytesIO
import json
import logging
import os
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
from qwen3vl.utils import EncodedBatch, encode_batch
from qwen3vl.utils import normalize_image_rows


logger = logging.getLogger(__name__)

DATASET_SAMPLING_SEMANTICS = 'grain-shard-then-epoch-shuffle-v1'
DATASET_NUM_EPOCHS = 1000
GRAIN_VERSION = importlib.metadata.version('grain')

DATASET_RESUME_FIELDS = (
    'dataset_id',
    'dataset_split',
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
  raise TypeError(f'Unsupported ChartQAPro image value: {type(value)!r}.')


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
  return {
      'dataset_id': config.dataset_id,
      'dataset_split': config.dataset_split,
      'prompt_dataset_sampling': DATASET_SAMPLING_SEMANTICS,
      'prompt_dataset_num_epochs': DATASET_NUM_EPOCHS,
      'prompt_dataset_shuffle': config.data_shuffle_seed is not None,
      'prompt_dataset_shuffle_seed': config.data_shuffle_seed,
      'prompt_dataset_sharding': (
          'replicated' if replicated else 'jax-process-drop-remainder'
      ),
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
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
  """Return raw/weighted answer, raw/weighted format, and total rewards."""
  if dataset_task == 'chartqapro':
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
