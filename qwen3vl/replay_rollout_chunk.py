"""Replay one dumped vanilla-rollout chunk.

Usage:
  python -m qwen3vl.replay_rollout_chunk \
    --dump /tmp/qwen3vl_rollout_debug/step1_proc3_chunk0.json \
    --repeat 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from tunix.rl.rollout import base_rollout

from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.grpo import SEMANTICS_VERSION
from qwen3vl.grpo import data as grpo_data
from qwen3vl.grpo import runtime as grpo_runtime
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.utils import load_processor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _load_dump(path: Path):
  with path.open(encoding='utf-8') as f:
    payload = json.load(f)
  prompts = payload['prompts']
  raw_image_files = payload.get('image_files', [])
  if raw_image_files and all(
      isinstance(filename, str) for filename in raw_image_files
  ):
    # Legacy one-image-per-prompt dumps used a flat list. A single prompt may
    # also own every image in a flat list.
    if len(prompts) == 1:
      image_file_rows = [raw_image_files]
    elif len(raw_image_files) == len(prompts):
      image_file_rows = [[filename] for filename in raw_image_files]
    else:
      raise ValueError(
          'Flat image_files must contain one file per prompt; use nested '
          'image_files for multi-image rows.'
      )
  else:
    image_file_rows = raw_image_files or [[] for _ in prompts]
    if len(image_file_rows) != len(prompts):
      raise ValueError(
          'Nested image_files must contain exactly one row per prompt; got '
          f'{len(image_file_rows)} rows for {len(prompts)} prompts.'
      )

  image_rows = [
      [
          Image.open(path.parent / filename).convert('RGB')
          for filename in filenames
      ]
      for filenames in image_file_rows
  ]
  return payload, image_rows


@nnx.jit
def _per_token_logps(model, encoded):
  pixel_values = (
      None
      if encoded.pixel_values is None
      else jnp.asarray(encoded.pixel_values, dtype=jnp.bfloat16)
  )
  logits, _ = model(
      jnp.asarray(encoded.input_tokens),
      jnp.asarray(encoded.positions),
      pixel_values,
      encoded.vision_grid,
      cache=None,
      padding_mask=jnp.asarray(encoded.input_mask, dtype=jnp.bool_),
  )
  log_probs = jax.nn.log_softmax(logits[:, :-1, :].astype(jnp.float32), axis=-1)
  targets = jnp.asarray(encoded.input_tokens[:, 1:])
  return jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--dump', required=True, help='Dump JSON from QWEN3VL_DUMP_ROLLOUT_INPUTS.')
  parser.add_argument('--repeat', type=int, default=1)
  parser.add_argument('--model-dir', default=os.environ.get('QWEN3VL_MODEL_DIR', 'Qwen/Qwen3-VL-4B-Instruct'))
  parser.add_argument('--model-size', default=os.environ.get('QWEN3VL_MODEL_SIZE', '4b'))
  parser.add_argument('--cache-size', type=int, default=int(os.environ.get('QWEN3VL_ROLLOUT_CACHE_SIZE', '1536')))
  parser.add_argument('--max-new-tokens', type=int)
  parser.add_argument('--max-prompt-length', type=int)
  parser.add_argument('--max-seq-len', type=int, default=int(os.environ.get('QWEN3VL_MAX_SEQ_LEN', '1536')))
  parser.add_argument('--temperature', type=float)
  parser.add_argument('--top-p', type=float)
  parser.add_argument('--top-k', type=int)
  parser.add_argument('--rollout-fsdp', action='store_true', default=os.environ.get('QWEN3VL_ROLLOUT_FSDP', '0') == '1')
  parser.add_argument('--distributed', action='store_true', help='Call jax.distributed.initialize() before loading.')
  parser.add_argument(
      '--report',
      help='Optional JSON path for exact tokens, masks, positions, and log-probs.',
  )
  args = parser.parse_args()

  if args.distributed:
    jax.distributed.initialize()

  dump_path = Path(args.dump)
  payload, images = _load_dump(dump_path)
  schema_version = int(payload.get('schema_version', 0))
  if schema_version > grpo_runtime._ROLLOUT_DUMP_SCHEMA_VERSION:
    raise ValueError(
        f'Unsupported rollout dump schema {schema_version}; this replay tool '
        f'supports up to {grpo_runtime._ROLLOUT_DUMP_SCHEMA_VERSION}.'
    )
  prompts = payload['prompts']
  config = getattr(model_lib.ModelConfig, f'qwen3vl_{args.model_size.lower()}')()
  processor = load_processor(args.model_dir)
  mesh = grpo_runtime.make_local_rollout_mesh(args.rollout_fsdp)

  logger.info(
      'loading replay model model_dir=%s model_size=%s fsdp=%s devices=%s',
      args.model_dir,
      args.model_size,
      args.rollout_fsdp,
      [str(d) for d in jax.local_devices()],
  )
  model = params_lib.create_model_from_safe_tensors(
      args.model_dir, config, mesh=mesh, dtype=jnp.bfloat16
  )
  grpo_runtime.block_until_ready(nnx.state(model, nnx.Param))
  rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
      model=model,
      processor=processor,
      cache_config_or_size=args.cache_size,
  )
  rollout.seed_is_process_local = (
      payload.get('seed_scope') == 'effective_process_chunk'
  )

  max_new_tokens = (
      args.max_new_tokens
      if args.max_new_tokens is not None
      else int(payload.get(
          'max_tokens_to_generate',
          os.environ.get('QWEN3VL_MAX_NEW_TOKENS', '128'),
      ))
  )
  max_prompt_length = (
      args.max_prompt_length
      if args.max_prompt_length is not None
      else int(payload.get(
          'max_prompt_length',
          os.environ.get('QWEN3VL_ROLLOUT_PROMPT_LEN', '768'),
      ))
  )
  temperature = (
      args.temperature
      if args.temperature is not None
      else float(payload.get(
          'temperature',
          os.environ.get('QWEN3VL_TEMPERATURE', '1.0'),
      ))
  )
  top_p = (
      args.top_p
      if args.top_p is not None
      else payload.get(
          'top_p',
          float(os.environ.get('QWEN3VL_TOP_P', '0.95')),
      )
  )
  top_k = (
      args.top_k if args.top_k is not None else payload.get('top_k')
  )
  rollout_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=max_new_tokens,
      temperature=temperature,
      top_p=top_p,
      top_k=top_k,
      max_prompt_length=max_prompt_length,
      seed=payload.get('seed') or 0,
      eos_tokens=payload.get('eos_tokens'),
  )

  for i in range(args.repeat):
    rollout.debug_step = payload.get('step')
    rollout.debug_outer_chunk = payload.get('outer_chunk')
    rollout_config.seed = int(payload.get('seed') or 0)
    logger.info(
        'replay start repeat=%d/%d step=%s outer=%s proc=%d seed=%s',
        i + 1,
        args.repeat,
        payload.get('step'),
        payload.get('outer_chunk'),
        jax.process_index(),
        rollout_config.seed,
    )
    out = rollout.generate(prompts, rollout_config, images=images)
    logger.info(
        'replay done repeat=%d/%d prompt_seq_len=%s completions=%d',
        i + 1,
        args.repeat,
        out.prompt_seq_len,
        len(out.text),
    )
    encoded = grpo_data.build_exact_trajectory(
        processor,
        prompts,
        images,
        out.left_padded_prompt_tokens,
        out.tokens,
        vcfg=config.vision_config,
        max_seq_len=args.max_seq_len,
    )
    per_token_logps = np.asarray(_per_token_logps(model, encoded))
    shifted_mask = np.asarray(encoded.completion_mask[:, 1:], dtype=bool)
    generated_logps = [
        per_token_logps[row][shifted_mask[row]].tolist()
        for row in range(per_token_logps.shape[0])
    ]
    report = {
        'grpo_semantics': SEMANTICS_VERSION,
        'dump': str(dump_path),
        'repeat': i,
        'seed': rollout_config.seed,
        'prompt_seq_len': out.prompt_seq_len,
        'prompt_tokens': np.asarray(out.left_padded_prompt_tokens).tolist(),
        'completion_tokens': [np.asarray(tokens).tolist() for tokens in out.tokens],
        'completion_mask': np.asarray(encoded.completion_mask).astype(int).tolist(),
        'positions': np.asarray(encoded.positions).tolist(),
        'generated_per_token_logps': generated_logps,
        'texts': out.text,
    }
    logger.info(
        'parity trajectory verified repeat=%d completion_lengths=%s '
        'logp_means=%s',
        i + 1,
        [len(tokens) for tokens in out.tokens],
        [float(np.mean(values)) if values else 0.0 for values in generated_logps],
    )
    if args.report:
      report_path = Path(args.report)
      if args.repeat > 1:
        report_path = report_path.with_name(
            f'{report_path.stem}.repeat{i}{report_path.suffix or ".json"}'
        )
      report_path.parent.mkdir(parents=True, exist_ok=True)
      report_path.write_text(
          json.dumps(report, indent=2, sort_keys=True) + '\n',
          encoding='utf-8',
      )
      logger.info('wrote parity report to %s', report_path)


if __name__ == '__main__':
  main()
