#!/usr/bin/env python3
"""Embed a local VisualProbe JSON/JPEG snapshot in one portable Parquet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--snapshot', type=Path, required=True)
  parser.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()

  snapshot = args.snapshot.resolve()
  manifest_path = snapshot / 'val.json'
  documents = json.loads(manifest_path.read_text(encoding='utf-8'))
  if not isinstance(documents, list) or not documents:
    raise ValueError(f'{manifest_path} must contain a non-empty JSON list.')

  rows = []
  seen_ids = set()
  for document in documents:
    doc_id = str(document['doc_id'])
    if doc_id in seen_ids:
      raise ValueError(f'duplicate doc_id {doc_id!r}.')
    seen_ids.add(doc_id)
    images = document.get('images')
    if not isinstance(images, list) or len(images) != 1:
      raise ValueError(f'{doc_id} must reference exactly one image.')
    raw_path = str(images[0]).replace('\\', '/')
    prefix = 'VisualProbe_Hard/'
    relative_path = raw_path[len(prefix):] if raw_path.startswith(prefix) else raw_path
    image_path = (snapshot / relative_path).resolve()
    image_path.relative_to(snapshot)
    rows.append({
        'image': {'bytes': image_path.read_bytes(), 'path': image_path.name},
        'doc_id': doc_id,
        'problem': str(document['problem']),
        'solution': str(document['solution']),
        'data_source': str(document.get('data_source', 'visual_probe_hard')),
    })

  schema = pa.schema([
      pa.field(
          'image',
          pa.struct([
              pa.field('bytes', pa.binary(), nullable=False),
              pa.field('path', pa.string(), nullable=False),
          ]),
          nullable=False,
      ),
      pa.field('doc_id', pa.string(), nullable=False),
      pa.field('problem', pa.string(), nullable=False),
      pa.field('solution', pa.string(), nullable=False),
      pa.field('data_source', pa.string(), nullable=False),
  ])
  table = pa.Table.from_pylist(rows, schema=schema)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  pq.write_table(table, args.output, compression='zstd', row_group_size=8)
  print(
      f'wrote {len(rows)} rows to {args.output} '
      f'({args.output.stat().st_size} bytes)'
  )


if __name__ == '__main__':
  main()
