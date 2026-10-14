"""Record the TPU stack's prompt tokens for every v3 question (run in this repo's env).

  JAX_PLATFORMS=cpu python make_expected_prompts.py MODEL_DIR > expected-prompts.json

For the 1,532 distinct training questions in train-order.json and the 601
test problems: the prompt exactly as the TPU trainer built it (PrepareGeo3K,
chat template, Qwen processor capped at 262,144 pixels), as token count, image
grid and the SHA-256 of the token ids; for the first 32 training questions (in
training order) and test problems also a pixel fingerprint (pixel_fingerprint).
check_prompts.py compares verl's prompts against this file.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare_data  # pylint: disable=wrong-import-position


PIXEL_PROFILES = 32


def prompt_record(processor, example, split, index, profile=False):
  from qwen3vl.grpo import data  # pylint: disable=import-outside-toplevel
  item = data.PrepareGeo3K().map(example)
  text = data.apply_chat_template(processor, item['question'], prepare_data.SYSTEM_PROMPT)
  out = processor(text=[text], images=[item['image']], return_tensors=None)
  ids = [int(token) for token in out['input_ids'][0]]
  record = {
      'split': split, 'index': index, 'tokens': len(ids),
      'image_grid_thw': [int(v) for v in out['image_grid_thw'][0]],
      'ids_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
  }
  if profile:
    record.update(pixel_fingerprint(out['pixel_values']))
  return record, ids


def pixel_fingerprint(pixel_values):
  """Mean over patches per dimension, and mean and RMS per patch (in order)."""
  pixels = np.asarray(pixel_values, np.float64)
  return {name: [round(float(v), 7) for v in values] for name, values in (
      ('pixel_profile', pixels.mean(axis=0)),
      ('patch_mean', pixels.mean(axis=1)),
      ('patch_rms', np.sqrt((pixels ** 2).mean(axis=1))))}


def main():
  # The TPU stack is imported here so check_prompts.py can use pixel_fingerprint.
  import datasets  # pylint: disable=import-outside-toplevel
  from qwen3vl.grpo import runtime  # pylint: disable=import-outside-toplevel
  from qwen3vl.utils import load_processor  # pylint: disable=import-outside-toplevel

  processor = load_processor(sys.argv[1])
  runtime.set_max_image_pixels(processor, prepare_data.MAX_PIXELS)
  order = json.loads((HERE / 'train-order.json').read_text())
  order = order[:prepare_data.UPDATES * prepare_data.PROMPTS_PER_UPDATE]
  geo3k = datasets.load_dataset(prepare_data.DATASET, revision=prepare_data.DATASET_REVISION)
  profiled = {'train': set(list(dict.fromkeys(order))[:PIXEL_PROFILES]),
              'test': set(range(PIXEL_PROFILES))}
  records, first_ids = [], None
  for split, indices in (('train', sorted(set(order))), ('test', range(len(geo3k['test'])))):
    for index in indices:
      record, ids = prompt_record(processor, geo3k[split][index], split, index,
                                  profile=index in profiled[split])
      records.append(record)
      if first_ids is None and split == 'train' and index == order[0]:
        first_ids = ids
  if first_ids is None:
    first_ids = prompt_record(processor, geo3k['train'][order[0]], 'train', order[0])[1]
  json.dump({
      'dataset_revision': prepare_data.DATASET_REVISION,
      'max_pixels': prepare_data.MAX_PIXELS,
      'processor': 'qwen3vl.utils.load_processor (Qwen2VLImageProcessor, transformers '
                   + __import__('transformers').__version__ + ')',
      'first_train_prompt': {'index': order[0], 'ids': first_ids},
      'prompts': records,
  }, sys.stdout)


if __name__ == '__main__':
  main()
