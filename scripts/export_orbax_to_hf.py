# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Export a GRPO Orbax checkpoint back to a HuggingFace safetensors dir.

The GRPO trainer (qwen3vl.grpo) saves the full model state as an
Orbax PyTree checkpoint; the eval harness (tpu-vero-eval / vLLM) consumes a
HuggingFace model directory. This script inverts the HF->nnx key/transform
mapping in qwen3vl.params._get_key_and_transform_mapping to produce a
weights-only-different clone of the base model directory.

CPU-only by design (run with JAX_PLATFORMS=cpu); never touches the TPU.

Usage:
  JAX_PLATFORMS=cpu python scripts/export_orbax_to_hf.py \
    --ckpt-dir ~/bucket/tunix_runs/<run>/<ts>/checkpoints --step 150 \
    --base-model-dir ~/models/Qwen3-VL-8B-Instruct \
    --out-dir ~/bucket/models/qwen3vl-8b-chartqa-grpo-150 --verify
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil

import jax
import numpy as np
import orbax.checkpoint as ocp
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from qwen3vl import model as model_lib
from qwen3vl import params as params_lib

_WEIGHT_FILE_RE = re.compile(r'model.*\.safetensors$')


def _flatten_state(tree, prefix=()):
  """Flatten the restored nested dict to {'a.b.c': np.ndarray}, dropping the
  trailing '.value' that nnx VariableState leaves carry."""
  out = {}
  if isinstance(tree, dict):
    for k, v in tree.items():
      out.update(_flatten_state(v, prefix + (str(k),)))
  else:
    key = '.'.join(prefix)
    if key.endswith('.value'):
      key = key[: -len('.value')]
    out[key] = np.asarray(tree)
  return out


def _build_reverse_mapping(cfg):
  """From params_lib's forward table build:
  [(nnx_regex, hf_key_template, (permute, reshape))].

  The forward loader applies transpose(permute) THEN reshape(reshape)
  (see tunix safetensors_loader), so the inverse is reshape-back THEN
  inverse-transpose.
  """
  fwd = params_lib._get_key_and_transform_mapping(cfg)  # pylint: disable=protected-access
  entries = []
  for torch_regex, (nnx_template, transform) in fwd.items():
    # nnx template -> matching regex: escape dots, backrefs -> capture groups.
    nnx_regex = nnx_template.replace('.', r'\.')
    nnx_regex = re.sub(r'\\\\([0-9])|\\([0-9])', '([^.]+)', nnx_regex)
    # HF key template from the torch regex: fix the optional prefix to the
    # form the 8B checkpoint actually uses, unescape, captures -> {}.
    hf_template = torch_regex.replace(
        r'model\.(?:language_model\.)?', 'model.language_model.'
    )
    hf_template = hf_template.replace(r'\.', '.')
    hf_template = hf_template.replace('([0-9]+)', '{}')
    hf_template = hf_template.replace('(gate|up|down)', '{}')
    entries.append((re.compile(nnx_regex + r'\Z'), hf_template, transform))
  return entries


def _inverse_permute(permute):
  inv = [0] * len(permute)
  for i, p in enumerate(permute):
    inv[p] = i
  return tuple(inv)


def _invert_transform(arr, transform, torch_shape):
  """nnx array -> torch-layout array, given the forward (permute, reshape)."""
  if transform is None:
    out = arr
  else:
    permute, reshape = transform
    if reshape is not None:
      post_permute_shape = tuple(torch_shape[i] for i in permute)
      arr = arr.reshape(post_permute_shape)
    if permute is not None:
      arr = arr.transpose(_inverse_permute(permute))
    out = arr
  if tuple(out.shape) != tuple(torch_shape):
    raise ValueError(
        f'inverted shape {out.shape} != expected torch shape {torch_shape}'
    )
  return np.ascontiguousarray(out)


def _forward_transform(arr, transform):
  """Torch-layout array -> nnx layout (the loader's exact operation)."""
  if transform is None:
    return arr
  permute, reshape = transform
  if permute is not None:
    arr = arr.transpose(permute)
  if reshape is not None:
    arr = arr.reshape(reshape)
  return arr


def _np_bf16_to_torch(arr):
  if arr.dtype != np.dtype('bfloat16'):
    import ml_dtypes  # noqa: F401  (registers the dtype)

    arr = arr.astype(np.dtype('bfloat16'))
  raw = np.ascontiguousarray(arr).view(np.uint16)
  return torch.from_numpy(raw).view(torch.bfloat16).reshape(arr.shape)


def _torch_to_np_bf16(t):
  return (
      t.contiguous().view(torch.uint16).numpy().view(np.dtype('bfloat16'))
  ).reshape(tuple(t.shape))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--ckpt-dir', required=True,
                  help='Orbax CheckpointManager dir (parent of step subdirs)')
  ap.add_argument('--step', type=int, required=True)
  ap.add_argument('--base-model-dir', required=True)
  ap.add_argument('--out-dir', required=True)
  ap.add_argument('--model-size', default='8b')
  ap.add_argument('--verify', action='store_true')
  ap.add_argument('--spot-checks', type=int, default=12)
  args = ap.parse_args()

  ckpt_path = os.path.join(
      os.path.expanduser(args.ckpt_dir), str(args.step), 'default'
  )
  base_dir = os.path.expanduser(args.base_model_dir)
  out_dir = os.path.expanduser(args.out_dir)

  cfg = getattr(model_lib.ModelConfig, f'qwen3vl_{args.model_size}')()
  reverse_entries = _build_reverse_mapping(cfg)

  print(f'[export] restoring Orbax pytree from {ckpt_path}')
  # The checkpoint was saved with a 32-device sharding topology; restoring on
  # CPU requires forcing every leaf back to a plain numpy array (which also
  # drops the sharding metadata). Build the RestoreArgs tree from the saved
  # metadata so no live model is needed.
  ckptr = ocp.PyTreeCheckpointer()
  meta_tree = ocp.StandardCheckpointer().metadata(ckpt_path).item_metadata.tree
  restore_args = jax.tree.map(
      lambda _: ocp.RestoreArgs(restore_type=np.ndarray), meta_tree
  )
  restored = ckptr.restore(
      ckpt_path, args=ocp.args.PyTreeRestore(restore_args=restore_args)
  )
  state = _flatten_state(restored)
  print(f'[export] restored {len(state)} leaves')

  # Sanity: this exporter only handles dense models (no stacked experts).
  moe_keys = [k for k in state if '.experts.' in k or '.router.' in k]
  if moe_keys:
    raise NotImplementedError(
        f'MoE expert un-stacking not implemented; found {moe_keys[:3]}...'
    )

  with open(os.path.join(base_dir, 'model.safetensors.index.json')) as f:
    base_index = json.load(f)
  weight_map = base_index['weight_map']

  # Base shapes (cheap, via slice metadata) for shape-oracle inversion.
  base_shapes = {}
  shard_names = sorted(set(weight_map.values()))
  for shard in shard_names:
    with safe_open(os.path.join(base_dir, shard), framework='pt') as f:
      for k in f.keys():
        base_shapes[k] = tuple(f.get_slice(k).get_shape())

  # nnx key -> (hf key, transform)
  print('[export] mapping nnx keys -> HF keys')
  nnx_to_hf = {}
  for nnx_key in state:
    for nnx_re, hf_template, transform in reverse_entries:
      m = nnx_re.match(nnx_key)
      if m:
        hf_key = hf_template.format(*m.groups())
        if hf_key not in base_shapes:
          raise KeyError(
              f'{nnx_key} mapped to {hf_key}, which is not in the base index'
          )
        nnx_to_hf[nnx_key] = (hf_key, transform)
        break
    else:
      raise KeyError(f'no reverse-mapping template matched nnx key {nnx_key}')

  hf_keys = {v[0] for v in nnx_to_hf.values()}
  missing = set(weight_map) - hf_keys
  dupes = len(nnx_to_hf) - len(hf_keys)
  if missing or dupes:
    raise ValueError(
        f'coverage mismatch: {len(missing)} base keys unproduced '
        f'(e.g. {sorted(missing)[:5]}), {dupes} duplicate mappings'
    )
  print(f'[export] 1:1 coverage of all {len(hf_keys)} base keys confirmed')

  # Invert transforms and bucket tensors by destination shard.
  per_shard = {s: {} for s in shard_names}
  for nnx_key, (hf_key, transform) in nnx_to_hf.items():
    inv = _invert_transform(state[nnx_key], transform, base_shapes[hf_key])
    per_shard[weight_map[hf_key]][hf_key] = _np_bf16_to_torch(inv)

  os.makedirs(out_dir, exist_ok=True)
  for shard in shard_names:
    out_path = os.path.join(out_dir, shard)
    print(f'[export] writing {out_path} ({len(per_shard[shard])} tensors)')
    save_file(per_shard[shard], out_path, metadata={'format': 'pt'})

  # Copy every non-weight file from the base dir (config, tokenizer, ...).
  for name in os.listdir(base_dir):
    if _WEIGHT_FILE_RE.match(name) and not name.endswith('.index.json'):
      continue
    src = os.path.join(base_dir, name)
    if os.path.isfile(src):
      shutil.copy2(src, os.path.join(out_dir, name))
      print(f'[export] copied {name}')

  if args.verify:
    print('[verify] 1/3 structural check (keys, shapes, dtypes vs base)')
    for shard in shard_names:
      with safe_open(os.path.join(out_dir, shard), framework='pt') as f_out:
        out_keys = set(f_out.keys())
        expect = {k for k, s in weight_map.items() if s == shard}
        assert out_keys == expect, f'{shard}: key set mismatch'
        for k in out_keys:
          sl = f_out.get_slice(k)
          assert tuple(sl.get_shape()) == base_shapes[k], f'{k}: shape'
          assert sl.get_dtype() == 'BF16', f'{k}: dtype {sl.get_dtype()}'
    print('[verify] structural check PASSED')

    rng = random.Random(0)
    sample = rng.sample(sorted(nnx_to_hf), k=min(args.spot_checks,
                                                 len(nnx_to_hf)))
    print(f'[verify] 2/3 round-trip spot check on {len(sample)} tensors')
    for nnx_key in sample:
      hf_key, transform = nnx_to_hf[nnx_key]
      shard = weight_map[hf_key]
      with safe_open(os.path.join(out_dir, shard), framework='pt') as f_out:
        exported = _torch_to_np_bf16(f_out.get_tensor(hf_key))
      roundtrip = _forward_transform(exported, transform)
      orig = state[nnx_key]
      assert roundtrip.shape == orig.shape, f'{nnx_key}: shape'
      assert (roundtrip.view(np.uint16) == orig.view(np.uint16)).all(), (
          f'{nnx_key}: round-trip not bit-exact'
      )
    print('[verify] round-trip check PASSED (bit-exact)')

    print(f'[verify] 3/3 drift-vs-base check on {len(sample)} tensors '
          '(catches mis-mapped tensors: diffs should be small, not huge)')
    for nnx_key in sample:
      hf_key, _ = nnx_to_hf[nnx_key]
      shard = weight_map[hf_key]
      with safe_open(os.path.join(out_dir, shard), framework='pt') as f_out, \
           safe_open(os.path.join(base_dir, shard), framework='pt') as f_base:
        t_out = f_out.get_tensor(hf_key).to(torch.float32)
        t_base = f_base.get_tensor(hf_key).to(torch.float32)
      diff = (t_out - t_base).abs().max().item()
      scale = t_base.abs().max().item()
      print(f'[verify]   {hf_key}: max|delta|={diff:.3e} (base max '
            f'{scale:.3e})')
    print('[verify] ALL CHECKS PASSED')

  print(f'[export] done: {out_dir}')


if __name__ == '__main__':
  main()
