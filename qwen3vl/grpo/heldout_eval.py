"""Held-out evaluation during GRPO training (task scorer, greedy decoding).

Enabled by ``evaluation.every_n_updates > 0``. Each evaluation:

* splits the held-out examples into equal per-host shards (the last shard is
  padded with repeated rows that are not scored), so it works on any number
  of hosts;
* generates greedily with the training rollout model, isolated from the
  training data iterator and RNG;
* scores with the task's held-out rule: Geo3K's mathruler last-``\\boxed``
  grade, or VisualProbe's normalized exact match of the last ``\\boxed``;
* writes each host's scored generations to
  ``<output_dir>/update-<optimizer step>/rank-<i>.jsonl`` (local path or
  ``gs://``), exchanges per-host counts through the JAX coordination service,
  and has rank 0 write ``summary.json`` and log ``heldout/*`` to W&B.

An existing ``summary.json`` is replayed into W&B instead of regenerating, so
the trainer can call this at the restored step every time it starts.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Rows per generation chunk. Small chunks keep the evaluation shapes fixed and
# independent of the training rollout batch.
EVAL_CHUNK_ROWS = 4
# Per-host counters exchanged after scoring.
_COUNT_FIELDS = ('rows', 'correct', 'format', 'truncated', 'extraction_failed')
_wandb_axis_defined = False


def is_due(
    every_n_updates: int,
    optimizer_step: int,
    *,
    previous_step: int | None,
    max_steps: int,
) -> bool:
  """Whether an evaluation runs at ``optimizer_step``.

  ``previous_step`` is the optimizer step before the latest rollout's updates
  (``None`` on a fresh start). An evaluation runs at step 0, whenever training
  crosses a multiple of ``every_n_updates``, and at the final step. On resume
  the trainer passes the step before the restored rollout, so an evaluation
  interrupted after its checkpoint was saved runs again.
  """
  if every_n_updates <= 0:
    return False
  if optimizer_step >= max_steps:
    return True
  if previous_step is None:
    return optimizer_step % every_n_updates == 0
  return optimizer_step // every_n_updates > previous_step // every_n_updates


def host_shard(
    total: int,
    process_count: int,
    process_index: int,
    chunk_rows: int = EVAL_CHUNK_ROWS,
) -> list[int]:
  """Return this host's example positions; positions >= ``total`` are padding."""
  if total < 1 or process_count < 1 or not 0 <= process_index < process_count:
    raise ValueError('invalid evaluation shard request')
  per_host = -(-total // process_count)
  per_host = -(-per_host // chunk_rows) * chunk_rows
  start = process_index * per_host
  return list(range(start, start + per_host))


def summarize_counts(counts: np.ndarray) -> dict[str, Any]:
  """Combine the gathered ``[hosts, len(_COUNT_FIELDS)]`` counters."""
  totals = dict(zip(_COUNT_FIELDS, np.asarray(counts).sum(axis=0).tolist()))
  rows = int(totals['rows'])
  if rows < 1:
    raise ValueError('held-out evaluation scored no rows')
  return {
      'correct': int(totals['correct']),
      'total': rows,
      'accuracy': totals['correct'] / rows,
      'format_accuracy': totals['format'] / rows,
      'truncated': int(totals['truncated']),
      'extraction_failures': int(totals['extraction_failed']),
  }


def _output_root(config: Any) -> str:
  evaluation = config.evaluation
  if evaluation.output_dir:
    return evaluation.output_dir.rstrip('/')
  checkpoints = config.ckpt_dir.rstrip('/')
  parent = os.path.dirname(checkpoints)
  if not parent or parent.endswith(':') or parent.endswith(':/'):
    parent = checkpoints  # checkpoints at a bucket root: nest under it
  return os.path.join(parent, 'heldout')


def _log_wandb(wandb: Any, summary: dict[str, Any]) -> None:
  """Stage held-out metrics on history step ``optimizer_step + 1``.

  They are uncommitted; the next training record (or the run finish) commits
  them, so training steps stay monotonic.
  """
  global _wandb_axis_defined
  if wandb is None:
    return
  if not _wandb_axis_defined:
    wandb.define_metric('heldout/optimizer_step')
    wandb.define_metric('heldout/*', step_metric='heldout/optimizer_step')
    _wandb_axis_defined = True
  step = int(summary['optimizer_step'])
  payload = {
      'heldout/' + name: value
      for name, value in summary.items()
      if isinstance(value, (int, float)) and not isinstance(value, bool)
  }
  payload['heldout/optimizer_step'] = step
  wandb.log(payload, step=step + 1, commit=False)


def evaluate(
    config: Any,
    rollout: Any,
    rollout_config: Any,
    processor: Any,
    wandb: Any,
    *,
    rollout_step: int,
    optimizer_step: int,
    previous_step: int | None,
    max_steps: int,
) -> dict[str, Any] | None:
  """Run one held-out evaluation if it is due; return rank 0's summary."""
  evaluation = config.evaluation
  if not is_due(
      evaluation.every_n_updates,
      optimizer_step,
      previous_step=previous_step,
      max_steps=max_steps,
  ):
    return None

  import jax
  from etils import epath
  from mathruler.grader import extract_boxed_content

  from qwen3vl.grpo import data
  from qwen3vl.grpo import runtime
  from qwen3vl.reward_fn import geo3k
  from qwen3vl.reward_fn import visualprobe

  rank = jax.process_index()
  hosts = jax.process_count()
  primary = rank == 0
  root = epath.Path(_output_root(config)) / f'update-{optimizer_step:06d}'
  dataset_id = evaluation.dataset_id or config.dataset_id
  is_visualprobe = config.dataset_task == 'visualprobe'
  sequence = [0]

  def gather(label: str, values: Any) -> np.ndarray:
    sequence[0] += 1
    return runtime.gather_host_int_array(
        config, f'heldout_{optimizer_step}_{label}_{sequence[0]}', values
    )

  def all_ok(error: BaseException | None, label: str) -> None:
    flags = gather(label, [int(error is not None)])[:, 0]
    if flags.sum():
      raise RuntimeError(
          f'held-out evaluation {label} failed on ranks '
          f'{np.nonzero(flags)[0].tolist()}'
      ) from error

  # 0 = not done, 1 = done (summary replayed), 2 = lookup failed. Only rank 0
  # reads the output directory, which may be host-local.
  status = 0
  if primary:
    try:
      summary_path = root / 'summary.json'
      if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        expected = {
            'optimizer_step': optimizer_step,
            'run_id': config.run_id,
            'model': config.model_id,
            'dataset': dataset_id,
            'system_prompt': config.system_prompt,
            'split': evaluation.split,
            'max_examples': evaluation.max_examples,
            'max_new_tokens': rollout_config.max_tokens_to_generate,
            'prompt_length': rollout_config.max_prompt_length,
        }
        stale = {
            key: (summary.get(key), value)
            for key, value in expected.items()
            if summary.get(key) != value
        }
        if stale:
          raise RuntimeError(
              f'{summary_path} was written with different settings: {stale}; '
              'use a new evaluation.output_dir'
          )
        _log_wandb(wandb, summary)
        print('HELDOUT_EVAL_ALREADY_DONE ' + json.dumps(summary), flush=True)
        status = 1
    except Exception as error:  # pylint: disable=broad-except
      status = 2
      logger.exception('held-out summary lookup failed')
      print(f'HELDOUT_EVAL_LOOKUP_FAILED {error!r}'[:600], flush=True)
  status = int(gather('status', [status])[0, 0])
  if status == 2:
    raise RuntimeError(f'held-out eval {optimizer_step}: lookup failed on rank 0')
  if status == 1:
    return None

  local_error: BaseException | None = None
  max_new_tokens = rollout_config.max_tokens_to_generate
  try:
    if is_visualprobe:
      dataset, _ = data.load_visualprobe_rows(dataset_id, evaluation.split)
      prepare = data.PrepareVisualProbe()
    else:
      dataset = data._load_hf_dataset(dataset_id, evaluation.split)  # pylint: disable=protected-access
      prepare = data.PrepareGeo3K()
    total = len(dataset)
    if evaluation.max_examples is not None:
      total = min(total, evaluation.max_examples)
    positions = host_shard(total, hosts, rank)
    prepared = [prepare.map(dataset[p % total]) for p in positions]
    prompts = [
        data.apply_chat_template(processor, b['question'], config.system_prompt)
        for b in prepared
    ]
    cfg = copy.copy(rollout_config)
    cfg.temperature = 0.0
    cfg.top_p = 1.0
    cfg.top_k = None
    cfg.seed = 0
  except Exception as error:  # pylint: disable=broad-except
    local_error = error
    logger.exception('held-out evaluation setup failed')
  # Before generation, whose internal host gathers need every rank.
  all_ok(local_error, 'prepare')
  print(
      f'HELDOUT_EVAL_START rollout={rollout_step} optimizer={optimizer_step} '
      f'rank={rank} rows={len(positions)}',
      flush=True,
  )
  try:
    out = runtime.generate_in_chunks(
        rollout,
        prompts,
        [b['image'] for b in prepared],
        cfg,
        len(prompts) // EVAL_CHUNK_ROWS,
        -1000 - rollout_step,
        host_config=config,
    )
  except Exception as error:  # pylint: disable=broad-except
    local_error = error
    logger.exception('held-out generation failed')
  all_ok(local_error, 'generate')

  counts = np.zeros(len(_COUNT_FIELDS), dtype=np.int64)
  try:
    terminated = getattr(out, 'terminated', None)
    records = []
    for j, (position, example, text, tokens) in enumerate(
        zip(positions, prepared, out.text, out.tokens, strict=True)
    ):
      if position >= total:
        continue  # padding row
      label = example['label'][0]
      if is_visualprobe:
        answer = visualprobe.last_boxed(text)
        extraction_failed = answer is None or not visualprobe.normalize(answer)
        correct = visualprobe.answer_reward(text, label)
        formatted = visualprobe.format_reward(text)
      else:
        answer = extract_boxed_content(text)
        extraction_failed = not answer or answer == 'None'
        correct = geo3k.answer_reward(text, label)
        formatted = geo3k.format_reward(text)
      record = {
          'index': position,
          'output': text,
          'answer': answer,
          'ground_truth': label,
          'correct': float(correct),
          'format': float(formatted),
          'generated_tokens': len(tokens),
          'truncated': (
              not bool(terminated[j])
              if terminated is not None
              else len(tokens) >= max_new_tokens
          ),
          'extraction_failed': extraction_failed,
          'optimizer_step': optimizer_step,
          'rollout_step': rollout_step,
      }
      records.append(record)
      counts += np.asarray([
          1,
          int(record['correct'] > 0),
          int(record['format'] > 0),
          int(record['truncated']),
          int(record['extraction_failed']),
      ])
    root.mkdir(parents=True, exist_ok=True)
    (root / f'rank-{rank}.jsonl').write_text(
        ''.join(json.dumps(record) + '\n' for record in records)
    )
  except Exception as error:  # pylint: disable=broad-except
    local_error = error
    logger.exception('held-out scoring or write failed')
  all_ok(local_error, 'write')

  gathered = gather('counts', counts)
  summary: dict[str, Any] | None = None
  error_flag = 0
  if primary:
    try:
      summary = summarize_counts(gathered)
      if summary['total'] != total:
        raise RuntimeError(
            f'scored {summary["total"]} rows, expected {total}'
        )
      summary.update(
          optimizer_step=optimizer_step,
          rollout_step=rollout_step,
          run_id=config.run_id,
          model=config.model_id,
          dataset=dataset_id,
          system_prompt=config.system_prompt,
          split=evaluation.split,
          max_examples=evaluation.max_examples,
          max_new_tokens=max_new_tokens,
          prompt_length=rollout_config.max_prompt_length,
          hosts=hosts,
          observed_at=time.time(),
      )
      # Log first, then publish the summary: a crash in between re-runs the
      # evaluation instead of losing the W&B record.
      _log_wandb(wandb, summary)
      (root / 'summary.json').write_text(json.dumps(summary, indent=2))
      print('HELDOUT_EVAL_RESULT=' + json.dumps(summary), flush=True)
    except Exception as error:  # pylint: disable=broad-except
      error_flag = 1
      logger.exception('held-out aggregation failed')
      print(f'HELDOUT_EVAL_AGGREGATE_FAILED {error!r}'[:600], flush=True)
  if int(gather('aggregate', [error_flag])[0, 0]):
    raise RuntimeError(f'held-out eval {optimizer_step}: aggregation failed')
  return summary
