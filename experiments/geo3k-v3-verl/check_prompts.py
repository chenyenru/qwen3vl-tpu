"""Check that verl builds every v3 prompt token-for-token like the TPU run.

  python check_prompts.py --model-dir MODEL_DIR [--data-dir data]

Runs verl's own prompt path without GPUs, with the data config run.sh produces:
1. RLHFDataset builds the chat messages from the parquet rows,
2. RLHFDataset.process_multi_modal_info resizes the images (qwen_vl_utils), as
   the agent loop does,
3. the agent loop's Continuous Token builder renders the prompt ids and the
   rollout's pixel values,
4. the actor's processor call (AgentLoopWorker._compute_multi_modal_inputs)
   recomputes the pixel values the policy is trained on.

Each training question and every test problem is compared with
expected-prompts.json, made by make_expected_prompts.py in the TPU stack: token
count, image grid and the SHA-256 of the token ids must be identical, the
actor's pixel values must equal the rollout's, and for 64 images the pixel
fingerprint (per-dimension mean, per-patch mean and RMS) must agree with the
TPU run's within PIXEL_TOLERANCE. Exits non-zero otherwise.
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
# Fingerprints are stored to 7 decimals; the full pixel tensors of all 2,133
# images agreed with the TPU processor's to 6e-8. A different resampling filter
# moves patch means by ~1e-3.
PIXEL_TOLERANCE = 1e-5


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
  from verl.utils.tokenizer.tokenizer import build_multimodal_processor_inputs
  from verl.utils.tokenizer.tokenizer import hf_processor, hf_tokenizer
  import torch
  import make_expected_prompts

  verl_config = Path(verl.__file__).resolve().parent / 'trainer/config'
  overrides = check_config.run_sh_overrides(model_dir=args.model_dir)
  with initialize_config_dir(str(verl_config), version_base=None):
    data_config = compose('ppo_trainer', overrides=overrides).data
  tokenizer = hf_tokenizer(str(args.model_dir))
  processor = hf_processor(str(args.model_dir))
  model_type = json.loads((args.model_dir / 'config.json').read_text())['model_type']
  mm_processor_kwargs = _plain(data_config.get('mm_processor_kwargs'))
  builder = create_continuous_token_builder(
      tokenizer, hf_model_type=model_type,
      chat_template_kwargs=_plain(data_config.get('apply_chat_template_kwargs')),
      mm_processor_kwargs=mm_processor_kwargs, processor=processor)
  image_token_id = tokenizer.convert_tokens_to_ids('<|image_pad|>')
  patch_size = getattr(processor.image_processor, 'patch_size', 14)

  expected = json.loads((HERE / 'expected-prompts.json').read_text())
  wanted = {(r['split'], r['index']): r for r in expected['prompts']}
  checked, mismatches, pixel_diffs, actor_mismatches = 0, [], [], []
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
      images, videos, _ = asyncio.run(RLHFDataset.process_multi_modal_info(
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
      # The actor's own processor call on the decoded prompt (one image pad).
      collapsed = [t for i, t in enumerate(ids)
                   if not (t == image_token_id and i and ids[i - 1] == image_token_id)]
      actor = build_multimodal_processor_inputs(
          processor, text=[tokenizer.decode(collapsed, skip_special_tokens=True)],
          images=images, mm_processor_kwargs=mm_processor_kwargs)
      if not (torch.equal(actor['pixel_values'], mm_inputs['pixel_values'])
              and torch.equal(actor['image_grid_thw'], mm_inputs['image_grid_thw'])):
        actor_mismatches.append((split, index))
      if 'patch_mean' in want:
        ours = make_expected_prompts.pixel_fingerprint(mm_inputs['pixel_values'].double().numpy())
        diff = float('inf')
        if all(len(ours[key]) == len(want[key]) for key in ours):
          diff = max(abs(a - b) for key in ours for a, b in zip(ours[key], want[key]))
        pixel_diffs.append(diff)
        if diff > PIXEL_TOLERANCE:
          mismatches.append({'split': split, 'index': index, 'pixel_fingerprint_diff': diff})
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
  print(f'pixel fingerprints, {len(pixel_diffs)} images: largest difference '
        f'{max(pixel_diffs, default=float("nan")):.1e} (tolerance {PIXEL_TOLERANCE:.0e})')
  print(f'actor pixel values differing from the rollout\'s: {len(actor_mismatches)} '
        f'{actor_mismatches[:5]}')
  if len(pixel_diffs) < 64 and args.limit is None:
    mismatches.append({'pixel_fingerprints_checked': len(pixel_diffs)})
  if mismatches or actor_mismatches:
    raise SystemExit(f'{len(mismatches) + len(actor_mismatches)} of {checked} prompts '
                     'differ from the TPU run')
  print(f'PROMPTS OK: {checked} prompts identical to the TPU run')


if __name__ == '__main__':
  main()
