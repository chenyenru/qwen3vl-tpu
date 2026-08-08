"""Import and audit exact ChartQAPro evaluation trajectories."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import glob
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from qwen3vl import chartqapro_passk
from qwen3vl import model as model_lib
from qwen3vl.grpo import data as data_lib


EXPECTED_HELDOUT_ROWS = 389
EXPECTED_SOURCE_ID_HASH = (
    '3feaefd1437454c381630f6d98928c58cc8cd4703455efb75742de19cc1d7ebb'
)
TRAJECTORY_SCHEMA_VERSION = 1


def canonical_json(value: Any) -> str:
  return json.dumps(
      value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
      allow_nan=False
  )


def sha256_bytes(value: bytes) -> str:
  return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
      digest.update(chunk)
  return digest.hexdigest()


def source_ids_hash(values: Sequence[int | str]) -> str:
  return sha256_bytes(','.join(str(value) for value in values).encode('ascii'))


def expand_result_paths(patterns: Sequence[str]) -> list[Path]:
  paths: list[Path] = []
  for pattern in patterns:
    matches = [Path(value) for value in sorted(glob.glob(pattern))]
    if not matches and Path(pattern).is_file():
      matches = [Path(pattern)]
    if not matches:
      raise FileNotFoundError(f'trajectory input matched no files: {pattern}')
    paths.extend(matches)
  unique = sorted(set(path.resolve() for path in paths))
  if not unique:
    raise ValueError('at least one trajectory input is required.')
  return unique


def load_result_documents(paths: Sequence[Path]) -> list[dict[str, Any]]:
  documents: list[dict[str, Any]] = []
  for path in paths:
    with path.open(encoding='utf-8') as stream:
      for line_number, line in enumerate(stream, start=1):
        if not line.strip():
          continue
        try:
          document = json.loads(line)
        except json.JSONDecodeError as error:
          raise ValueError(f'invalid JSON at {path}:{line_number}.') from error
        if not isinstance(document, Mapping):
          raise ValueError(f'non-object JSON at {path}:{line_number}.')
        documents.append(dict(document))
  return sorted(documents, key=lambda document: int(document['doc_id']))


def _prepare_image(value: Any, image_size: int):
  return data_lib._decode_image(value).resize((image_size, image_size))


def _decode_completion(processor, token_ids: Sequence[int]) -> str:
  return processor.tokenizer.decode(
      list(map(int, token_ids)),
      skip_special_tokens=True,
      clean_up_tokenization_spaces=False,
  )


def _encode_prompt_token_ids(
    processor,
    prompt: str,
    image: Any,
    *,
    prompt_length: int,
) -> np.ndarray:
  """Reproduce the stored left-padded IDs without initializing JAX/TPU.

  ``qwen3vl.utils.encode_batch`` also computes multimodal RoPE positions with
  JAX.  Import is deliberately a worker-0-only, CPU audit; invoking that helper
  on a TPU pod would try to create the multi-host PJRT client and wait forever
  for workers 1..N.  The token IDs themselves come directly from the processor,
  so reproduce exactly that portion here.  The sharded scoring phase still
  uses ``encode_batch`` and checks the full multimodal prefix on every worker.
  """
  tokenizer = processor.tokenizer
  original_padding_side = tokenizer.padding_side
  tokenizer.padding_side = 'left'
  try:
    encoded = processor(
        text=[prompt],
        images=[image],
        max_length=prompt_length,
        padding='max_length',
        truncation=False,
        return_tensors=None,
    )
  finally:
    tokenizer.padding_side = original_padding_side
  token_ids = np.asarray(encoded['input_ids'][0], dtype=np.int32)
  if token_ids.shape != (prompt_length,):
    raise ValueError(
        'processor did not return the required fixed prompt length: '
        f'{token_ids.shape} != ({prompt_length},).'
    )
  return token_ids


def _require_document_shape(
    document: Mapping[str, Any], *, checkpoint_step: int
) -> Mapping[str, Any]:
  doc_id = int(document.get('doc_id', -1))
  if document.get('task') != 'chartqapro':
    raise ValueError(f'document {doc_id} is not a ChartQAPro trajectory.')
  if int(document.get('checkpoint_step', -1)) != checkpoint_step:
    raise ValueError(
        f'document {doc_id} checkpoint={document.get("checkpoint_step")}, '
        f'expected {checkpoint_step}.'
    )
  candidates = document.get('candidates')
  if not isinstance(candidates, list) or len(candidates) != 1:
    raise ValueError(f'document {doc_id} must contain exactly one candidate.')
  candidate = candidates[0]
  required = {
      'text', 'completion_token_ids', 'token_count', 'relaxed_score', 'correct'
  }
  missing = sorted(required - set(candidate))
  if missing:
    raise ValueError(f'document {doc_id} candidate is missing {missing}.')
  tokens = candidate['completion_token_ids']
  if not isinstance(tokens, list) or len(tokens) != int(candidate['token_count']):
    raise ValueError(f'document {doc_id} has inconsistent completion tokens.')
  prompt_ids = document.get('left_padded_prompt_token_ids')
  if not isinstance(prompt_ids, list):
    raise ValueError(f'document {doc_id} has no stored prompt token IDs.')
  return candidate


def audit_chart_disjoint_split(
    source_dataset: Sequence[dict[str, Any]],
    heldout_dataset: Sequence[dict[str, Any]],
    *,
    train_fraction: float = 0.8,
    split_seed: int = 42,
) -> dict[str, Any]:
  train, heldout = data_lib.chartqapro_partition_indices(
      source_dataset, train_fraction=train_fraction, seed=split_seed
  )
  observed_ids = [int(heldout_dataset[index]['id']) for index in range(len(heldout_dataset))]
  if heldout != observed_ids:
    raise ValueError('materialized held-out source IDs differ from recomputation.')
  train_hashes = {
      data_lib._chart_image_hash(source_dataset[index]['image']) for index in train
  }
  heldout_hashes = {
      data_lib._chart_image_hash(source_dataset[index]['image']) for index in heldout
  }
  overlap = train_hashes & heldout_hashes
  if overlap:
    raise ValueError(f'ChartQAPro train/held-out chart overlap: {len(overlap)}.')
  return {
      'source_rows': len(source_dataset),
      'train_rows': len(train),
      'heldout_rows': len(heldout),
      'train_chart_count': len(train_hashes),
      'heldout_chart_count': len(heldout_hashes),
      'chart_overlap_count': 0,
      'heldout_source_ids_sha256': source_ids_hash(heldout),
  }


def import_trajectories(
    documents: Sequence[Mapping[str, Any]],
    heldout_dataset: Sequence[dict[str, Any]],
    processor,
    model_config: model_lib.ModelConfig,
    *,
    checkpoint_step: int,
    prompt_length: int = 768,
    image_size: int = 512,
    expected_rows: int = EXPECTED_HELDOUT_ROWS,
    expected_source_id_hash: str = EXPECTED_SOURCE_ID_HASH,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  """Verify stored text/tokens/scores and build immutable normalized rows."""
  if len(documents) != expected_rows or len(heldout_dataset) != expected_rows:
    raise ValueError(
        f'expected {expected_rows} documents and held-out rows; got '
        f'{len(documents)} and {len(heldout_dataset)}.'
    )
  doc_ids = [int(document['doc_id']) for document in documents]
  if doc_ids != list(range(expected_rows)):
    raise ValueError('trajectory document IDs must cover 0..388 exactly once.')
  source_ids = [int(heldout_dataset[index]['id']) for index in range(expected_rows)]
  observed_source_hash = source_ids_hash(source_ids)
  if observed_source_hash != expected_source_id_hash:
    raise ValueError(
        f'held-out source-ID hash {observed_source_hash} != '
        f'{expected_source_id_hash}.'
    )

  normalized: list[dict[str, Any]] = []
  prompt_image_hashes: set[str] = set()
  total_tokens = 0
  for doc_id, (stored, task_document) in enumerate(
      zip(documents, heldout_dataset)
  ):
    candidate = _require_document_shape(stored, checkpoint_step=checkpoint_step)
    if str(stored.get('question_id')) != str(task_document['id']):
      raise ValueError(f'document {doc_id} source question ID changed.')
    question = chartqapro_passk.render_question(task_document)
    prompt = chartqapro_passk.render_prompt(processor, question)
    if stored['question'] != question or stored['prompt'] != prompt:
      raise ValueError(f'document {doc_id} stored prompt text changed.')
    image = _prepare_image(task_document['image'], image_size)
    prompt_ids = _encode_prompt_token_ids(
        processor,
        prompt,
        image,
        prompt_length=prompt_length,
    )
    stored_prompt_ids = np.asarray(
        stored['left_padded_prompt_token_ids'], dtype=np.int32
    )
    if prompt_ids.shape != (prompt_length,) or not np.array_equal(
        prompt_ids, stored_prompt_ids
    ):
      raise ValueError(f'document {doc_id} prompt token IDs do not reproduce.')
    completion_ids = [int(value) for value in candidate['completion_token_ids']]
    decoded = _decode_completion(processor, completion_ids)
    if decoded != candidate['text']:
      raise ValueError(f'document {doc_id} completion token IDs do not reproduce text.')
    parsed_answer, relaxed_score = chartqapro_passk.score_completion(
        decoded, task_document
    )
    correct = bool(np.isclose(relaxed_score, 1.0, rtol=1e-9, atol=1e-9))
    if (
        parsed_answer != candidate.get('parsed_answer')
        or not np.isclose(
            relaxed_score, float(candidate['relaxed_score']), rtol=1e-9, atol=1e-9
        )
        or correct != bool(candidate['correct'])
    ):
      raise ValueError(f'document {doc_id} stored score does not reproduce.')
    image_hash = data_lib._chart_image_hash(task_document['image'])
    prompt_image_hash = sha256_bytes(
        canonical_json({
            'prompt_token_ids': prompt_ids.tolist(),
            'image_sha256': image_hash,
        }).encode('utf-8')
    )
    prompt_image_hashes.add(prompt_image_hash)
    total_tokens += len(completion_ids)
    normalized.append({
        'trajectory_schema_version': TRAJECTORY_SCHEMA_VERSION,
        'doc_id': doc_id,
        'source_id': str(task_document['id']),
        'trajectory_id': str(candidate.get('trajectory_id', f'{doc_id}_0')),
        'checkpoint_step': checkpoint_step,
        'question': question,
        'question_type': str(task_document.get('Question Type', 'unknown')),
        'answers': list(stored['answers']),
        'prompt': prompt,
        'prompt_token_ids': prompt_ids.tolist(),
        'completion_token_ids': completion_ids,
        'completion_text': decoded,
        'completion_length': len(completion_ids),
        'terminated': bool(candidate.get('terminated', False)),
        'truncated': bool(candidate.get('truncated', False)),
        'parsed_answer': parsed_answer,
        'relaxed_score': float(relaxed_score),
        'full_correct': correct,
        'image_sha256': image_hash,
        'prompt_image_sha256': prompt_image_hash,
    })

  manifest = {
      'trajectory_schema_version': TRAJECTORY_SCHEMA_VERSION,
      'task': 'chartqapro',
      'conditioning_policy': 'lr3e5_checkpoint_40_greedy',
      'checkpoint_step': checkpoint_step,
      'num_documents': len(normalized),
      'num_tokens': total_tokens,
      'source_ids_sha256': observed_source_hash,
      'unique_prompt_image_hashes': len(prompt_image_hashes),
      'relaxed_score_mean': float(np.mean([
          row['relaxed_score'] for row in normalized
      ])),
      'full_correct_count': sum(row['full_correct'] for row in normalized),
      'trajectory_content_sha256': sha256_bytes(
          '\n'.join(canonical_json(row) for row in normalized).encode('utf-8')
      ),
  }
  return normalized, manifest


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(path.suffix + '.tmp')
  with temporary.open('w', encoding='utf-8') as stream:
    for row in rows:
      stream.write(canonical_json(dict(row)) + '\n')
  temporary.replace(path)


def write_json(path: Path, value: Mapping[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(path.suffix + '.tmp')
  with temporary.open('w', encoding='utf-8') as stream:
    json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
    stream.write('\n')
  temporary.replace(path)
