"""Check that verl builds every v3 prompt token-for-token like the TPU run.

  python check_prompts.py --model-dir MODEL_DIR [--data-dir data]

Runs verl's own prompt path without GPUs:
1. RLHFDataset builds the chat messages from the parquet rows,
2. RLHFDataset.process_vision_info resizes the
images (qwen_vl_utils)
3. agent loop's Continuous Token builder renders the prompt ids, with the data config run.sh produces.

- Reports pixel value difference of qwen3vl-tpu and verl.
Each training question and every test problem is compared with expected-prompts.json, made
by make_expected_prompts.py in the TPU stack: token count, image grid and the
SHA-256 of the token ids, which must be identical (exit non-zero otherwise).
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import check_config

HERE = Path(__file__).resolve().parent


def _plain(value):
  """A config section as a plain dict (missing sections become {})."""
  if value is None:
    return {}
  return OmegaConf.to_container(value) if OmegaConf.is_config(value) else dict(value)


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('--model-dir', required=True, type=Path)
  parser.add_argument('--data-dir', type=Path, default=HERE / 'data')
  parser.add_argument('--limit', type=int, default=None,
                      help='check only the first N distinct prompts per split')
  args = parser.parse_args()

  import verl
  from verl.utils.dataset.rl_dataset import RLHFDataset
  from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder
  from verl.utils.tokenizer.tokenizer import hf_processor, hf_tokenizer

  verl_config = Path(verl.__file__).resolve().parent / 'trainer/config'
  overrides = check_config.run_sh_overrides(model_dir=args.model_dir)
  with initialize_config_dir(str(verl_config), version_base=None):
    data_config = compose('ppo_trainer', overrides=overrides).data
  tokenizer = hf_tokenizer(str(args.model_dir))
  processor = hf_processor(str(args.model_dir))
  model_type = json.loads((args.model_dir / 'config.json').read_text())['model_type']
  builder = create_continuous_token_builder(
      tokenizer, hf_model_type=model_type,
      chat_template_kwargs=_plain(data_config.get('apply_chat_template_kwargs')),
      mm_processor_kwargs=_plain(data_config.get('mm_processor_kwargs')),
      processor=processor)
  patch_size = getattr(processor.image_processor, 'patch_size', 14)

  expected = json.loads((HERE / 'expected-prompts.json').read_text())
  wanted = {(r['split'], r['index']): r for r in expected['prompts']}
  checked, mismatches, pixel_diffs = 0, [], []
  for split in ('train', 'test'):
    dataset = RLHFDataset(str(args.data_dir / f'{split}.parquet'), tokenizer,
                          data_config, processor)
    seen = set()
    for position in range(len(dataset)):
      row = dataset[position]
      index = int(row['extra_info']['index'])
      if index in seen:
        continue
      seen.add(index)
      if args.limit is not None and len(seen) > args.limit:
        break
      messages = list(row['raw_prompt'])
      images, videos = asyncio.run(RLHFDataset.process_vision_info(
          messages, image_patch_size=patch_size, config=data_config))
      mm_inputs = {}
      ids = [int(t) for t in builder.build_initial_tokens(
          messages, images=images, videos=videos or None, mm_inputs_out=mm_inputs)]
      grid = mm_inputs.get('image_grid_thw')
      grid = [int(v) for v in (grid[0].tolist() if grid is not None else [])]
      got = {'tokens': len(ids), 'image_grid_thw': grid,
             'ids_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
      want = wanted[(split, index)]
      checked += 1
      if 'pixel_profile' in want and mm_inputs.get('pixel_values') is not None:
        profile = mm_inputs['pixel_values'].double().mean(dim=0).tolist()
        pixel_diffs.append(max(abs(a - b) for a, b in zip(profile, want['pixel_profile'])))
      if any(got[key] != want[key] for key in got):
        mismatches.append({'split': split, 'index': index, 'verl': got,
                           'tpu': {key: want[key] for key in got}})
        if index == expected['first_train_prompt']['index'] and split == 'train':
          tpu_ids = expected['first_train_prompt']['ids']
          first = next((i for i, (a, b) in enumerate(zip(ids, tpu_ids)) if a != b),
                       min(len(ids), len(tpu_ids)))
          print('first differing position', first,
                '\n verl:', repr(tokenizer.decode(ids[max(0, first - 8):first + 8])),
                '\n tpu: ', repr(tokenizer.decode(tpu_ids[max(0, first - 8):first + 8])))
  print(json.dumps({'checked': checked, 'mismatches': len(mismatches),
                    'examples': mismatches[:5]}, indent=2))
  if pixel_diffs:
    print(f'pixel values, {len(pixel_diffs)} images: largest per-dimension mean '
          f'difference {max(pixel_diffs):.5f}, median '
          f'{sorted(pixel_diffs)[len(pixel_diffs) // 2]:.5f}')
  if mismatches:
    raise SystemExit(f'{len(mismatches)} of {checked} prompts differ from the TPU run')
  print(f'PROMPTS OK: {checked} prompts identical to the TPU run')


if __name__ == '__main__':
  main()
