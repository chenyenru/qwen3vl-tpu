"""Write verl parquet files that replay the Geo3K v3 run's prompts in its order.

  python prepare_data.py --out data [--model-dir model]

train.parquet: 12,288 rows = 384 updates x 32 prompts, row k is the k-th entry
of v3's fixed order (train-order.json: Random(0) permutations of the 1,532
kept questions; the 569 always-right ones are not in it). With
data.train_batch_size=32 and data.shuffle=False, verl step s trains on rows
[32 (s - 1), 32 s): the same 32 questions as v3 update s.
test.parquet: the 601 test problems, held-out evaluation.

Prompts are built exactly as in qwen3vl/grpo/data.py (PrepareGeo3K): the
leading <image> marker is stripped and the instruction appended, then one image
item and the text form the user turn after the system prompt. Images keep
their original bytes and carry the TPU processor's resize bounds
(min_pixels 65,536, max_pixels 262,144), which verl hands to qwen_vl_utils.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import datasets
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DATASET, DATASET_REVISION = 'hiyouga/geometry3k', 'fd21e533e1e50d0662a2bf7b223e60511bd5f8b7'
MODEL, MODEL_REVISION = 'Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
ORDER_SHA256 = '4a2b3c19d94dd2caa8c13dfa109fc538b90402f1edf516e7607e798c9b90a41c'
UPDATES, PROMPTS_PER_UPDATE = 384, 32
SYSTEM_PROMPT = 'You are a helpful assistant.'
INSTRUCTION = ('Reason through the geometry problem inside <think>...</think> tags, '
               'then put the final answer inside \\boxed{}.')
MIN_PIXELS, MAX_PIXELS = 65536, 262144
_IMAGE_MARKER = re.compile(r'^\s*<image>\s*', flags=re.IGNORECASE)


def question(problem: str) -> str:
  return _IMAGE_MARKER.sub('', str(problem), count=1).strip() + ' ' + INSTRUCTION


def row(example, index, split, position=None):
  images = example['images']
  if len(images) != 1:
    raise ValueError(f'{split} row {index} has {len(images)} images')
  extra = {'split': split, 'index': index}
  if position is not None:
    extra.update(position=position, update=position // PROMPTS_PER_UPDATE + 1)
  return {
      'data_source': DATASET,
      'prompt': [{'role': 'system', 'content': SYSTEM_PROMPT},
                 {'role': 'user', 'content': '<image>' + question(example['problem'])}],
      'images': [{'bytes': images[0]['bytes'], 'min_pixels': MIN_PIXELS,
                  'max_pixels': MAX_PIXELS}],
      'ability': 'math',
      'reward_model': {'style': 'rule', 'ground_truth': str(example['answer'])},
      'extra_info': extra,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('--out', type=Path, default=HERE / 'data')
  parser.add_argument('--model-dir', type=Path, default=None,
                      help='also download the pinned model here')
  args = parser.parse_args()
  order_bytes = (HERE / 'train-order.json').read_bytes()
  if hashlib.sha256(order_bytes).hexdigest() != ORDER_SHA256:
    raise SystemExit('train-order.json does not match the v3 order hash')
  order = json.loads(order_bytes)[:UPDATES * PROMPTS_PER_UPDATE]

  data = datasets.load_dataset(DATASET, revision=DATASET_REVISION)
  data = data.cast_column('images', datasets.Sequence(datasets.Image(decode=False)))
  assert len(data['train']) == 2101 and len(data['test']) == 601
  args.out.mkdir(parents=True, exist_ok=True)
  train = data['train']
  rows = [row(train[i], i, 'train', position) for position, i in enumerate(order)]
  pq.write_table(pa.Table.from_pylist(rows), args.out / 'train.parquet')
  test = data['test']
  rows = [row(test[i], i, 'test') for i in range(len(test))]
  pq.write_table(pa.Table.from_pylist(rows), args.out / 'test.parquet')
  manifest = {
      'dataset': DATASET, 'dataset_revision': DATASET_REVISION,
      'model': MODEL, 'model_revision': MODEL_REVISION,
      'train_order_sha256': ORDER_SHA256, 'train_rows': len(order),
      'distinct_train_questions': len(set(order)), 'test_rows': len(test),
      'system_prompt': SYSTEM_PROMPT, 'instruction': INSTRUCTION,
      'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS,
      'files': {name: hashlib.sha256((args.out / name).read_bytes()).hexdigest()
                for name in ('train.parquet', 'test.parquet')},
  }
  (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
  if args.model_dir is not None:
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=MODEL_REVISION, local_dir=args.model_dir)
  print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
  main()
