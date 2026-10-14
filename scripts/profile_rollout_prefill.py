"""Time (and optionally trace) one rollout prefill on TPU.

Builds the vanilla rollout exactly as the trainer does (host-local model on
the rollout mesh, forced vision caps, the config's performance switches) and
prefills one prompt repeated ``rollout.generations_per_prompt`` times, the
shape of one GRPO rollout chunk. It reports, per repeat, the host image
processing time and the vision tower alone (both for the inputs the selected
prefill path encodes), then the whole prefill, and writes an xprof trace of
the last repeat on JAX process 0.

``--compare`` runs both prefill paths (every row, and once per repeated
prompt: performance.prefill_once) and reports how far their first sampled
tokens, first-token log-probabilities and KV caches (real prompt positions,
relative RMS) differ. As a yardstick it also reruns the per-row path with one
extra, empty vision padding window, which changes only bf16 rounding.
``--compare-vision BLOCKS`` (prefill once) compares the full padding window,
skipping it, and skipping it with Splash blocks BLOCKS
('block_q,block_kv,block_kv_compute') in the rollout's vision attention.

Run on every worker together (it initializes distributed JAX like the trainer;
each host then works alone):

  eval "$(python -m qwen3vl.grpo.config --config CONFIG)"
  TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 python scripts/profile_rollout_prefill.py \
      --config CONFIG --trace-dir /tmp/prefill-trace
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import time

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl import sampler as sampler_lib
from qwen3vl import vision as vision_lib
from qwen3vl.grpo import config as config_lib
from qwen3vl.grpo import data as data_lib
from qwen3vl.grpo import runtime as runtime_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.utils import encode_batch, load_processor, resolve_model_dir
from tunix.rl.rollout import base_rollout


def _parse():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('--config', required=True)
  parser.add_argument('--set', action='append', default=[])
  parser.add_argument('--row', type=int, default=0,
                      help='training row whose image and question to use')
  parser.add_argument('--repeats', type=int, default=3)
  parser.add_argument('--trace-dir', default=None)
  parser.add_argument('--compare', action='store_true')
  parser.add_argument('--compare-vision', default=None, metavar='BLOCKS')
  return parser.parse_args()


def _block(tree):
  jax.block_until_ready(jax.tree.leaves(tree))


def main():
  args = _parse()
  config = config_lib.TrainerConfig.from_yaml(args.config, args.set)
  config_lib.check_performance_environment(config, os.environ)
  runtime_lib.initialize_jax(rollout_engine='vanilla')
  rank = jax.process_index()

  model_config = getattr(
      model_lib.ModelConfig, f'qwen3vl_{config.model_size}')()
  model_config.decoder_attention_backend = config.decoder_attention_backend
  model_config = dataclasses.replace(
      model_config, remat_config=model_lib.RematConfig.NONE)
  model_dir = resolve_model_dir(config.model_id)
  mesh = runtime_lib.make_local_rollout_mesh(config.rollout_fsdp)
  model = params_lib.create_model_from_safe_tensors(
      model_dir, model_config, mesh=mesh, dtype=jnp.bfloat16)
  processor = load_processor(model_dir)
  runtime_lib.set_max_image_pixels(processor, config.max_image_pixels)
  rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
      model=model, processor=processor,
      cache_config_or_size=config.rollout_cache_size,
      forced_vision_length=config.forced_vision_length,
      forced_vision_windows=config.forced_vision_windows,
      forced_vision_hw=config.forced_vision_hw)
  sampler = rollout._sampler  # pylint: disable=protected-access
  rollout_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=config.max_new_tokens,
      max_prompt_length=config.rollout_prompt_len,
      temperature=config.temperature, top_p=config.top_p, top_k=config.top_k,
      eos_tokens=runtime_lib.qwen_stop_token_ids(processor),
      return_logprobs=True)

  rows, _, _ = data_lib.load_epoch_rows(config)
  item = data_lib.prepare_epoch_row(config.dataset_task).map(rows[args.row])
  generations = config.num_generations
  prompts = [data_lib.apply_chat_template(
      processor, item['question'], config.system_prompt)] * generations
  images = [item['image']] * generations
  caps = rollout.vision_hard_caps
  kwargs = rollout._sampler_kwargs(  # pylint: disable=protected-access
      prompts, rollout_config, images,
      rollout.row_seeds(0, generations), caps)

  def encode_vision_fn(params, pixels, grid):
    return nnx.merge(sampler._model_graphdef, params).encode_vision(  # pylint: disable=protected-access
        pixels, grid).tokens

  mesh_context = lambda: (
      jax.set_mesh(sampler._prefill_mesh)  # pylint: disable=protected-access
      if sampler._prefill_mesh is not None  # pylint: disable=protected-access
      else contextlib.nullcontext())

  current = dict(prefill_once=sampler_lib.PREFILL_ONCE,
                 skip=vision_lib.SKIP_PADDING_WINDOW,
                 blocks=vision_lib.VISION_SPLASH_BLOCKS, padded=False)
  if args.compare:
    # The yardstick adds an empty padding window; with the skip on it would be
    # dropped, so this comparison computes every window.
    full = dict(current, skip=False)
    variants = [dict(full, name='per_row', prefill_once=False),
                dict(full, name='prefill_once', prefill_once=True),
                dict(full, name='extra_padding_window', prefill_once=False,
                     padded=True)]
  elif args.compare_vision:
    once = dict(current, prefill_once=True)
    variants = [dict(once, name='padding_window', skip=False, blocks=None),
                dict(once, name='skip', skip=True, blocks=None),
                dict(once, name='skip_blocks', skip=True,
                     blocks=vision_lib.parse_splash_blocks(args.compare_vision))]
  else:
    variants = [dict(current, name='current')]
  padded_kwargs = dict(
      kwargs, forced_vision_length=caps[0] + config.max_image_patches,
      forced_vision_windows=caps[1] + 1,
      forced_vision_hw=caps[2] + config.max_image_patches)
  results, finals = [], {}
  for variant, repeat in (
      (variant, repeat) for variant in variants
      for repeat in range(args.repeats)):
    if variant['padded'] and repeat < args.repeats - 1:
      continue
    if repeat == 0 or variant['padded']:
      # Module switches are read while tracing: retrace for every variant.
      sampler_lib.PREFILL_ONCE = variant['prefill_once']
      vision_lib.SKIP_PADDING_WINDOW = variant['skip']
      vision_lib.VISION_SPLASH_BLOCKS = variant['blocks']
      jax.clear_caches()
      sampler._compiled_prefill_model_fn = jax.jit(sampler._prefill_model_fn)  # pylint: disable=protected-access
      encode_vision = jax.jit(encode_vision_fn)
    name = variant['name']
    # Component timings follow the path the sampler takes: with prefill_once
    # one copy of the prompt and its image under the scaled vision target.
    scaled = (sampler_lib._scale_vision_target(caps, 1, generations)  # pylint: disable=protected-access
              if sampler_lib.PREFILL_ONCE else None)
    # Without an exact scaled target the sampler encodes every row.
    rows = 1 if scaled is not None else generations
    target = scaled or caps
    traced_variant = [v for v in variants if not v['padded']][-1]
    tracing = (args.trace_dir and rank == 0 and repeat == args.repeats - 1
               and variant is traced_variant)
    if tracing:
      jax.profiler.start_trace(args.trace_dir)
    started = time.perf_counter()
    batch = encode_batch(
        processor, prompts[:rows], [[image] for image in images[:rows]],
        vcfg=model_config.vision_config,
        max_length=config.rollout_prompt_len, padding='max_length',
        truncation=False, pad_to_multiple_of=None, padding_side='left')
    pixels, grid = vision_lib.pad_vision_inputs(
        batch.pixel_values, batch.vision_grid, target_patches=target[0],
        target_windows=target[1], target_hw=target[2])
    host_sec = time.perf_counter() - started

    started = time.perf_counter()
    with mesh_context():
      tokens = encode_vision(
          sampler._flattened_model_state,  # pylint: disable=protected-access
          jnp.asarray(pixels, jnp.bfloat16), grid)
      _block(tokens)
    vision_sec = time.perf_counter() - started

    started = time.perf_counter()
    pending = sampler._start_generation(  # pylint: disable=protected-access
        **(padded_kwargs if variant['padded'] else kwargs))
    _block((pending['state'].token_buffer, pending['state'].cache))
    start_generation_sec = time.perf_counter() - started
    if tracing:
      jax.profiler.stop_trace()
    hbm = max((d.memory_stats() or {}).get('peak_bytes_in_use', 0)
              for d in jax.local_devices()) / 2**30
    results.append(dict(
        variant=name, repeat=repeat,
        host_encode_sec=round(host_sec, 2),
        vision_tower_sec=round(vision_sec, 2),
        start_generation_sec=round(start_generation_sec, 2),
        peak_hbm_gib=round(hbm, 2), traced=bool(tracing)))
    print('PREFILL_PROFILE ' + json.dumps(dict(rank=rank, **results[-1])),
          flush=True)
    if repeat == args.repeats - 1:
      finals[name] = pending
    del pending
  comparison = None
  if len(variants) > 1:
    base = finals[variants[0]['name']]
    valid = np.asarray(base['batch'].input_mask, bool)
    seq_len = base['seq_len']
    layers = [0, model_config.num_layers // 2, model_config.num_layers - 1]

    def compare(base, other):
      base, other = base['state'], other['state']
      def rel_rms(a, b):
        a = np.asarray(a, np.float32)[:, :seq_len][valid]
        b = np.asarray(b, np.float32)[:, :seq_len][valid]
        return float(np.sqrt(np.mean((a - b) ** 2) / np.mean(a ** 2)))
      return dict(
          first_tokens_equal=float(np.mean(
              np.asarray(base.token_buffer[:, seq_len])
              == np.asarray(other.token_buffer[:, seq_len]))),
          first_logprob_max_abs_diff=float(np.max(np.abs(
              np.asarray(base.sampled_logprobs_buffer[:, seq_len])
              - np.asarray(other.sampled_logprobs_buffer[:, seq_len])))),
          **{f'k_layer{layer}_rel_rms': rel_rms(
              base.cache[f'layer_{layer}']['k'],
              other.cache[f'layer_{layer}']['k']) for layer in layers},
          **{f'v_layer{layer}_rel_rms': rel_rms(
              base.cache[f'layer_{layer}']['v'],
              other.cache[f'layer_{layer}']['v']) for layer in layers},
          end_index_equal=bool(np.array_equal(
              np.asarray(base.cache['layer_0']['end_index']),
              np.asarray(other.cache['layer_0']['end_index']))))

    comparison = {
        variant['name']: compare(base, finals[variant['name']])
        for variant in variants[1:]}
    print('PREFILL_COMPARE ' + json.dumps(dict(rank=rank, **comparison)),
          flush=True)
  print('PREFILL_PROFILE_DONE ' + json.dumps(dict(
      rank=rank, rows=generations, image_size=list(item['image'].size),
      caps=list(caps), prompt_length=config.rollout_prompt_len,
      vision_tokens=int(np.sum(np.asarray(batch.vision_grid.row_token_counts))),
      results=results)), flush=True)


if __name__ == '__main__':
  main()
