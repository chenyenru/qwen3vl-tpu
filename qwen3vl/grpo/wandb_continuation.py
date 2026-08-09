"""Rotate checkpoint tracking to a fresh W&B run after replay divergence."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import time

import wandb

from qwen3vl.grpo import tracking


def _args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument('--checkpoint-dir', required=True)
  parser.add_argument('--checkpoint-step', type=int, required=True)
  parser.add_argument('--expected-source-id', required=True)
  parser.add_argument('--expected-source-watermark', type=int, required=True)
  parser.add_argument('--destination-name', required=True)
  parser.add_argument('--entity', required=True)
  parser.add_argument('--project', required=True)
  return parser.parse_args()


def _empty_remote_run(entity: str, project: str, run_id: str) -> object:
  deadline = time.monotonic() + 90
  last_error = None
  while time.monotonic() < deadline:
    try:
      run = wandb.Api(timeout=30).run(f'{entity}/{project}/{run_id}')
      rows = list(run.scan_history(keys=['_step', 'trainer_step']))
      if rows:
        raise RuntimeError(
            f'Fresh continuation {run_id} unexpectedly has history: {rows}.'
        )
      return run
    except RuntimeError:
      raise
    except Exception as error:  # W&B creation is eventually consistent.
      last_error = error
      time.sleep(2)
  raise RuntimeError(f'Fresh W&B run {run_id} was not readable: {last_error}')


def _checkpoint_counters(directory: str, step: int) -> dict[str, int]:
  manifest = tracking.validate_resume_manifest(directory)
  immutable = manifest['immutable']
  updates_per_rollout = immutable.get('optimizer_updates_per_rollout')
  if (
      isinstance(updates_per_rollout, bool)
      or not isinstance(updates_per_rollout, int)
      or updates_per_rollout < 1
  ):
    raise RuntimeError(
        'Checkpoint manifest has no valid immutable '
        'optimizer_updates_per_rollout.'
    )
  path = os.path.join(directory, str(step), '_CHECKPOINT_METADATA')
  with open(path, encoding='utf-8') as file:
    custom = json.load(file).get('custom_metadata')
  expected = {
      'qwen3vl_full_state_schema_version': 1,
      'total_updates': step,
      'optimizer_step': step,
      'rollout_step': (
          step + updates_per_rollout - 1
      ) // updates_per_rollout,
  }
  observed = (
      {key: custom.get(key) for key in expected}
      if isinstance(custom, dict) else None
  )
  if observed != expected:
    raise RuntimeError(
        f'Checkpoint counters are {observed!r}, expected {expected!r}.'
    )
  return expected


def main() -> None:
  args = _args()
  if args.checkpoint_step < 1:
    raise ValueError('Checkpoint step must be positive.')
  if args.expected_source_watermark <= args.checkpoint_step:
    raise RuntimeError(
        'Fresh continuation requires W&B history ahead of the checkpoint.'
    )
  source = tracking.read_wandb_run_metadata(args.checkpoint_dir)
  watermark = tracking.read_int_file(
      args.checkpoint_dir, tracking.WANDB_LOGGED_UNTIL_FILENAME
  )
  if source is None or source.run_id != args.expected_source_id:
    raise RuntimeError('Checkpoint W&B source identity changed.')
  if source.entity != args.entity or source.project != args.project:
    raise RuntimeError('Checkpoint W&B source scope changed.')
  if watermark != args.expected_source_watermark:
    raise RuntimeError('Checkpoint W&B source watermark changed.')
  counters = _checkpoint_counters(args.checkpoint_dir, args.checkpoint_step)

  destination_id = wandb.util.generate_id()
  created = wandb.init(
      project=args.project,
      entity=args.entity,
      id=destination_id,
      name=args.destination_name,
      resume='never',
      mode='online',
      force=True,
      job_type='checkpoint-continuation',
      tags=['fresh-wandb-continuation'],
      notes=(
          f'Continue {source.url or source.run_id} from durable optimizer '
          f'checkpoint {args.checkpoint_step}; source logged through '
          f'{watermark}, so later updates are replayed in this new run.'
      ),
      config={
          'continuation_kind': 'fresh-run-from-checkpoint',
          'source_run_id': source.run_id,
          'source_watermark': watermark,
          'checkpoint_step': args.checkpoint_step,
      },
      settings={'init_timeout': 90.0, 'finish_timeout': 15.0},
  )
  try:
    destination = tracking.WandbRunMetadata(
        run_id=str(created.id),
        project=str(created.project),
        entity=getattr(created, 'entity', None) or None,
        original_name=getattr(created, 'name', None) or None,
        mode='online',
        url=getattr(created, 'url', None) or None,
    )
    if (
        destination.run_id != destination_id
        or destination.project != args.project
        or destination.entity != args.entity
        or destination.original_name != args.destination_name
        or int(created.step) != 0
    ):
      raise RuntimeError(f'Unexpected fresh W&B identity: {destination}.')
  except Exception:
    created.finish(exit_code=1)
    raise
  else:
    created.finish()
  _empty_remote_run(args.entity, args.project, destination_id)

  probe = wandb.init(
      project=args.project,
      entity=args.entity,
      id=destination_id,
      resume='must',
      mode='online',
      force=True,
      settings={'init_timeout': 90.0, 'finish_timeout': 15.0},
  )
  try:
    if str(probe.id) != destination_id or int(probe.step) != 0:
      raise RuntimeError('Fresh W&B run failed the resume=must probe.')
  except Exception:
    probe.finish(exit_code=1)
    raise
  else:
    probe.finish()
  _empty_remote_run(args.entity, args.project, destination_id)

  timestamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
  run_directory = os.path.dirname(args.checkpoint_dir.rstrip('/'))
  backup = os.path.join(
      run_directory,
      'wandb_metadata_backups',
      f'{timestamp}_{source.run_id}_to_{destination_id}',
  )
  os.makedirs(backup, exist_ok=False)
  filenames = (
      tracking.WANDB_RUN_METADATA_FILENAME,
      tracking.WANDB_RUN_ID_FILENAME,
      tracking.WANDB_LOGGED_UNTIL_FILENAME,
  )
  for filename in filenames:
    source_path = os.path.join(args.checkpoint_dir, filename)
    if not os.path.isfile(source_path):
      raise RuntimeError(f'Missing tracking file {source_path}.')
    shutil.copy2(source_path, os.path.join(backup, filename))

  transition = {
      'schema_version': 1,
      'kind': 'fresh-wandb-run-from-checkpoint',
      'created_at': timestamp,
      'checkpoint_step': args.checkpoint_step,
      'checkpoint_counters': counters,
      'source': source.as_dict(),
      'source_watermark': watermark,
      'destination': destination.as_dict(),
  }
  with open(
      os.path.join(backup, 'transition.json'), 'x', encoding='utf-8'
  ) as file:
    json.dump(transition, file, indent=2, sort_keys=True, allow_nan=False)
    file.write('\n')
    file.flush()
    os.fsync(file.fileno())

  # Publish structured metadata first, compatibility ID second, and baseline
  # last. An interrupted rotation therefore fails closed and is recoverable
  # from the immutable backup above.
  tracking._write_json_file(  # pylint: disable=protected-access
      args.checkpoint_dir,
      tracking.WANDB_RUN_METADATA_FILENAME,
      destination.as_dict(),
  )
  tracking.write_text_file(
      args.checkpoint_dir, tracking.WANDB_RUN_ID_FILENAME, destination.run_id
  )
  tracking.write_int_file(
      args.checkpoint_dir,
      tracking.WANDB_LOGGED_UNTIL_FILENAME,
      args.checkpoint_step,
  )
  if tracking.read_wandb_run_metadata(args.checkpoint_dir) != destination:
    raise RuntimeError('Persisted W&B continuation metadata failed validation.')
  if tracking.read_int_file(
      args.checkpoint_dir, tracking.WANDB_LOGGED_UNTIL_FILENAME
  ) != args.checkpoint_step:
    raise RuntimeError('Persisted W&B continuation watermark is invalid.')
  print(json.dumps({
      'backup_directory': backup,
      'checkpoint_step': args.checkpoint_step,
      'destination_id': destination_id,
      'source_id': source.run_id,
      'source_watermark': watermark,
  }, sort_keys=True))


if __name__ == '__main__':
  main()
