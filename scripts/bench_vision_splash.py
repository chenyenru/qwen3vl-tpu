"""Time the rollout's per-window vision attention for several Splash block sizes.

One call is one vision layer's attention for one native-resolution image
(39,204 patches, 16 heads of 72, padding window skipped), as in a prefill-once
rollout. Run on every worker together; JAX process i times the block sizes
whose index is i modulo the process count, on its first local chip:

  TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 python scripts/bench_vision_splash.py
"""

from __future__ import annotations

import argparse
import functools
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from qwen3vl import vision
from qwen3vl.grpo import runtime as runtime_lib

CANDIDATES = (
    None,  # Splash defaults (128, 128, 128)
    (256, 256, 256), (512, 512, 256), (512, 512, 512), (512, 1024, 512),
    (1024, 512, 512), (1024, 1024, 512), (1024, 1024, 1024),
    (2048, 512, 512), (2048, 1024, 512), (1024, 2048, 512), (2048, 2048, 1024),
)


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('--patches', type=int, default=39204)
  parser.add_argument('--window', type=int, default=39296)
  parser.add_argument('--repeats', type=int, default=5)
  args = parser.parse_args()
  if args.patches > args.window:
    parser.error('--patches must not exceed --window (one image per window)')
  runtime_lib.initialize_jax(rollout_engine='vanilla')
  rank, count = jax.process_index(), jax.process_count()
  device = jax.local_devices()[0]
  mesh = jax.sharding.Mesh(np.asarray([device]), ('fsdp',))
  keys = jax.random.split(jax.random.key(0), 3)
  q, k, v = (jax.device_put(jax.random.normal(
      key, (16, args.patches, 72), jnp.bfloat16), device) for key in keys)
  cu = jnp.asarray([0, args.patches, args.patches], jnp.int32)
  reference = None
  for index, blocks in enumerate(CANDIDATES):
    if index % count != rank and blocks is not None:
      continue
    attend = jax.jit(functools.partial(
        vision._windowed_splash_vision_attention,  # pylint: disable=protected-access
        scale=72 ** -0.5, window=args.window, skip_last_window=True,
        blocks=blocks))
    row = dict(rank=rank, blocks=blocks or (128, 128, 128))
    try:
      with jax.set_mesh(mesh):
        started = time.perf_counter()
        out = jax.block_until_ready(attend(q, k, v, cu))
        row['compile_sec'] = round(time.perf_counter() - started, 1)
        times = []
        for _ in range(args.repeats):
          started = time.perf_counter()
          jax.block_until_ready(attend(q, k, v, cu))
          times.append(time.perf_counter() - started)
      row['sec'] = round(float(np.median(times)), 4)
      row['tflops'] = round(4 * args.patches**2 * 72 * 16 / row['sec'] / 1e12, 1)
      out = np.asarray(out, np.float32)
      if blocks is None:
        reference = out
      else:
        row['rel_rms_vs_default'] = (
            None if reference is None else float(np.sqrt(
                np.mean((out - reference) ** 2) / np.mean(reference ** 2))))
    except Exception as error:  # pylint: disable=broad-except
      row['error'] = repr(error)[:300]
    print('VISION_SPLASH_BENCH ' + json.dumps(row), flush=True)


if __name__ == '__main__':
  main()
