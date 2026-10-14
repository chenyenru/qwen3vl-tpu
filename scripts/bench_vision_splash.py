"""Time the rollout's per-window vision attention for several Splash block sizes.

One call is one vision layer's attention for one native-resolution image
(39,204 patches, 16 heads of 72, padding window skipped), as in a prefill-once
rollout. ``--actor`` instead times the actor's row-owned attention, forward
and backward, for one native row (``[1, 16, 39204, 72]``, the image window
and its empty padding window) and compares the q/k/v gradients with the
128 defaults. Run on every worker together; JAX process i times the block
sizes whose index is i modulo the process count, on its first local chip:

  TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 python scripts/bench_vision_splash.py [--actor]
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
# Actor: forward (q, kv, kv_compute), then dkv (q, kv, kv_compute), then dq
# (q, kv); six values use the fused backward kernel.
ACTOR_CANDIDATES = (
    None,
    (1024, 1024, 512),
    (1024, 1024, 512, 512, 512, 512, 512, 512),
    (1024, 1024, 512, 1024, 1024, 512, 1024, 1024),
    (1024, 1024, 512, 512, 1024, 512, 1024, 512),
    (1024, 1024, 512, 1024, 512, 512, 512, 1024),
    (1024, 1024, 512, 512, 512, 512),
    (1024, 1024, 512, 1024, 1024, 512),
    (1024, 1024, 512, 512, 1024, 512),
    (1024, 1024, 512, 256, 256, 256, 256, 256),
    (1024, 1024, 512, 2048, 1024, 512, 1024, 1024),
    (1024, 1024, 512, 1024, 2048, 512, 2048, 1024),
)


def bench_actor(args, rank, count):
  device = jax.local_devices()[0]
  mesh = jax.sharding.Mesh(np.asarray([device]), ('fsdp',))
  keys = jax.random.split(jax.random.key(0), 4)
  shape = (1, 16, args.patches, 72)
  q, k, v, cotangent = (jax.device_put(jax.random.normal(
      key, shape, jnp.bfloat16), device) for key in keys)
  cu = jnp.asarray([[0, args.patches, args.patches]], jnp.int32)
  reference = None
  for index, blocks in enumerate(ACTOR_CANDIDATES):
    if index % count != rank and blocks is not None:
      continue

    def loss(q, k, v, blocks=blocks):
      out = vision._splash_vision_attention(  # pylint: disable=protected-access
          q, k, v, cu, scale=72 ** -0.5, data_axis='fsdp', blocks=blocks)
      return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32))

    step = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
    forward = jax.jit(loss)
    row = dict(rank=rank, actor=True,
               blocks=blocks or (128,) * 8)
    try:
      with jax.set_mesh(mesh):
        started = time.perf_counter()
        grads = jax.block_until_ready(step(q, k, v))
        row['compile_sec'] = round(time.perf_counter() - started, 1)
        times, forward_times = [], []
        for _ in range(args.repeats):
          started = time.perf_counter()
          jax.block_until_ready(step(q, k, v))
          times.append(time.perf_counter() - started)
        jax.block_until_ready(forward(q, k, v))
        for _ in range(args.repeats):
          started = time.perf_counter()
          jax.block_until_ready(forward(q, k, v))
          forward_times.append(time.perf_counter() - started)
      row['fwd_bwd_sec'] = round(float(np.median(times)), 4)
      row['fwd_sec'] = round(float(np.median(forward_times)), 4)
      grads = [np.asarray(g, np.float32) for g in grads]
      if blocks is None:
        reference = grads
      elif reference is not None:
        row['grad_rel_rms_vs_default'] = [
            float(np.sqrt(np.mean((g - r) ** 2) / np.mean(r ** 2)))
            for g, r in zip(grads, reference)]
    except Exception as error:  # pylint: disable=broad-except
      row['error'] = repr(error)[:300]
    print('VISION_SPLASH_BENCH ' + json.dumps(row), flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('--patches', type=int, default=39204)
  parser.add_argument('--window', type=int, default=39296)
  parser.add_argument('--repeats', type=int, default=5)
  parser.add_argument('--actor', action='store_true')
  args = parser.parse_args()
  if not args.actor and args.patches > args.window:
    parser.error('--patches must not exceed --window (one image per window)')
  runtime_lib.initialize_jax(rollout_engine='vanilla')
  rank, count = jax.process_index(), jax.process_count()
  if args.actor:
    bench_actor(args, rank, count)
    return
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
