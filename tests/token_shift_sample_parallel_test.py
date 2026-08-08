from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from qwen3vl import chartqapro_passk
from qwen3vl.token_shift import causal
from scripts import eval_token_shift_causal as causal_worker
from scripts import eval_token_shift_sample_parallel as sample_parallel


def _partial_tree(
    root: Path,
    *,
    shard_index: int = 0,
    shard_count: int = 48,
    workers: int = 8,
) -> list[int]:
  budgets = (0, -1)
  config = {
      'phase': 'cross_sample',
      'source_revision': 'a' * 40,
      'samples_per_document': workers,
      'pod_count': 3,
      'workers_per_pod': 16,
      'budgets': list(budgets),
      'directions': list(causal.DIRECTIONS),
      'threshold_protocol': 'fixed_directional',
      'thresholds': {'forward': 0.03, 'reverse': 0.05},
      'execution_layout': (
          'eight_physical_hosts_one_sample_each_worker0_shard_commit_v1'
      ),
  }
  config_sha256 = causal_worker._canonical_hash(config)
  doc_ids = chartqapro_passk.shard_doc_ids(
      causal.EXPECTED_DOCUMENTS, shard_count, shard_index
  )
  for worker in range(workers):
    worker_root = root / f'worker_{worker:02d}'
    parts_dir = worker_root / 'parts'
    parts_dir.mkdir(parents=True)
    artifacts = {}
    for doc_id in doc_ids:
      for direction in causal.DIRECTIONS:
        path = parts_dir / (
            f'doc_{doc_id:05d}_sample_{worker:03d}_{direction}.json'
        )
        causal_worker._write_json(path, {
            'config_sha256': config_sha256,
            'doc_id': doc_id,
            'sample_index': worker,
            'direction': direction,
            'rows': [
                {
                    'doc_id': doc_id,
                    'sample_index': worker,
                    'direction': direction,
                    'budget': budget,
                }
                for budget in budgets
            ],
        })
        artifacts[path.name] = causal_worker._sha256(path)
    causal_worker._write_json(worker_root / 'manifest.json', {
        'partial_schema_version': sample_parallel.PARTIAL_SCHEMA_VERSION,
        'phase': 'cross_sample_partial',
        'source_revision': 'a' * 40,
        'physical_worker_index': worker,
        'physical_worker_count': workers,
        'sample_index': worker,
        'shared_shard_index': shard_index,
        'shared_shard_count': shard_count,
        'control_worker_index': 9,
        'endpoint_control': None,
        'doc_ids': doc_ids,
        'documents': len(doc_ids),
        'directions': list(causal.DIRECTIONS),
        'budgets': list(budgets),
        'config': config,
        'config_sha256': config_sha256,
        'artifacts_sha256': artifacts,
    })
  return doc_ids


def _assemble_args(tmp_path: Path) -> argparse.Namespace:
  return argparse.Namespace(
      partial_root=str(tmp_path / 'partials'),
      output_dir=str(tmp_path / 'output'),
      expected_workers=8,
      shared_shard_index=0,
      shared_shard_count=48,
      logical_workers_per_pod=16,
      pod_count=3,
      control_worker_index=9,
  )


def test_worker0_assembler_writes_complete_ordinary_shard(tmp_path: Path) -> None:
  args = _assemble_args(tmp_path)
  doc_ids = _partial_tree(Path(args.partial_root))

  sample_parallel.assemble_command(args)

  shard = Path(args.output_dir) / 'shard_00000'
  manifest = json.loads((shard / '_SUCCESS').read_text())
  assert manifest['worker_index'] == 0
  assert manifest['doc_ids'] == doc_ids
  assert manifest['sample_parallel']['sample_index_by_physical_worker'] == {
      str(index): index for index in range(8)
  }
  assert manifest['sample_parallel']['assembly_worker'] == 0
  assert manifest['sample_parallel']['bucket_writer_workers'] == [0]
  assert len(list((shard / 'document_bundles').glob('*.jsonl.gz'))) == len(
      doc_ids
  )
  assert (shard / 'causal_trajectories.jsonl').is_file()
  assert (shard / 'causal_metrics.parquet').is_file()


def test_worker0_assembler_fails_closed_on_missing_partial(tmp_path: Path) -> None:
  args = _assemble_args(tmp_path)
  _partial_tree(Path(args.partial_root))
  victim = next((Path(args.partial_root) / 'worker_07' / 'parts').glob('*.json'))
  victim.unlink()

  with pytest.raises(ValueError, match='checksum mismatch'):
    sample_parallel.assemble_command(args)
