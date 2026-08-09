#!/usr/bin/env python3
"""Compare dense and Splash decoder attention on real TPU mesh layouts."""

from __future__ import annotations

import argparse
import contextlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from qwen3vl import decoder_attention as decoder


QUERY_LENGTH = 512
KEY_LENGTH = 1024
QUERY_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
FORWARD_MEAN_LIMIT = 5e-4
FORWARD_MAX_LIMIT = 2e-2
GRAD_MEAN_LIMIT = 1e-6
GRAD_MAX_LIMIT = 2e-3


def _compact_mask(batch: int) -> decoder.DecoderAttentionMask:
  query_positions = np.empty((batch, QUERY_LENGTH), dtype=np.int32)
  key_valid = np.zeros((batch, KEY_LENGTH), dtype=bool)
  key_valid[:, :QUERY_LENGTH] = True
  key_positions = np.zeros((batch, KEY_LENGTH), dtype=np.int32)
  for row in range(batch):
    positions = np.arange(QUERY_LENGTH, dtype=np.int32)
    pad = 8 + row % 25
    image_start = 48 + row % 31
    image_length = 96 + (row % 4) * 32
    image_end = image_start + image_length
    positions[image_start:image_end] = image_start
    positions[image_end:] -= image_length - 1
    positions[:pad] = 0
    query_positions[row] = positions
    key_positions[row, :QUERY_LENGTH] = positions
    key_valid[row, :pad] = False
  return decoder.DecoderAttentionMask(
      query_positions=jnp.asarray(query_positions),
      key_positions=jnp.asarray(key_positions),
      key_valid=jnp.asarray(key_valid),
  )


def _inputs(batch: int):
  keys = jax.random.split(jax.random.key(20260809), 3)
  query = jax.random.normal(
      keys[0],
      (batch, QUERY_LENGTH, QUERY_HEADS, HEAD_DIM),
      dtype=jnp.bfloat16,
  ) * jnp.bfloat16(0.1)
  key = jax.random.normal(
      keys[1],
      (batch, KEY_LENGTH, KV_HEADS, HEAD_DIM),
      dtype=jnp.bfloat16,
  ) * jnp.bfloat16(0.1)
  value = jax.random.normal(
      keys[2],
      (batch, KEY_LENGTH, KV_HEADS, HEAD_DIM),
      dtype=jnp.bfloat16,
  ) * jnp.bfloat16(0.1)
  return query, key, value, _compact_mask(batch)


def _error(actual: jax.Array, expected: jax.Array) -> dict[str, float]:
  delta = jnp.abs(actual.astype(jnp.float32) - expected.astype(jnp.float32))
  values = jax.device_get(
      jnp.stack((jnp.mean(delta), jnp.max(delta), jnp.sqrt(jnp.mean(delta**2))))
  )
  return {
      'mean_abs': float(values[0]),
      'max_abs': float(values[1]),
      'rms_abs': float(values[2]),
  }


def _run(mode: str) -> dict[str, object]:
  jax.distributed.initialize(initialization_timeout=300)
  if mode == 'local':
    devices = np.asarray(jax.local_devices(), dtype=object)
    mesh = jax.sharding.Mesh(
        devices.reshape((devices.size, 1)), ('fsdp', 'tp')
    )
    batch = 1
    # Match the canonical model activation spec. The decoder backend must
    # recognize that B=1 cannot be split over four local FSDP devices and
    # safely replicate this dimension.
    batch_axis = 'fsdp'
    head_axis = 'tp'
    query_spec = jax.sharding.PartitionSpec()
    key_spec = jax.sharding.PartitionSpec()
    ids_spec = jax.sharding.PartitionSpec()
  else:
    devices = np.asarray(jax.devices(), dtype=object)
    if devices.size != 64:
      raise RuntimeError(
          f'Actor parity requires 64 global devices, found {devices.size}.'
      )
    mesh = jax.sharding.Mesh(devices.reshape((16, 4)), ('fsdp', 'tp'))
    batch = 16
    batch_axis = 'fsdp'
    head_axis = 'tp'
    query_spec = jax.sharding.PartitionSpec(
        'fsdp', None, 'tp', None
    )
    key_spec = query_spec
    ids_spec = jax.sharding.PartitionSpec('fsdp', None)

  query, key, value, mask = _inputs(batch)
  query = jax.device_put(
      query, jax.sharding.NamedSharding(mesh, query_spec)
  )
  key = jax.device_put(key, jax.sharding.NamedSharding(mesh, key_spec))
  value = jax.device_put(value, jax.sharding.NamedSharding(mesh, key_spec))
  mask = decoder.DecoderAttentionMask(
      query_positions=jax.device_put(
          mask.query_positions, jax.sharding.NamedSharding(mesh, ids_spec)
      ),
      key_positions=jax.device_put(
          mask.key_positions, jax.sharding.NamedSharding(mesh, ids_spec)
      ),
      key_valid=jax.device_put(
          mask.key_valid, jax.sharding.NamedSharding(mesh, ids_spec)
      ),
  )
  scale = HEAD_DIM**-0.5

  def splash_fn(q, k, v, attention_mask):
    return decoder.splash_decoder_attention(
        q,
        k,
        v,
        attention_mask,
        scale=scale,
        batch_axis=batch_axis,
        head_axis=head_axis,
    )

  def dense_fn(q, k, v, attention_mask):
    return decoder.dense_decoder_attention(
        q, k, v, attention_mask, scale=scale
    )

  mesh_context = (
      jax.set_mesh(mesh) if mode == 'actor' else contextlib.nullcontext()
  )
  with mesh_context:
    if mode == 'actor':
      splash_call = jax.jit(splash_fn)
      dense_call = jax.jit(dense_fn)
    else:
      # Vanilla rollout is eager and recovers its mesh from NamedSharding.
      if not jax.sharding.get_abstract_mesh().empty:
        raise RuntimeError('Local parity expected an empty abstract mesh.')
      splash_call = splash_fn
      dense_call = dense_fn
    splash_output = splash_call(query, key, value, mask)
    dense_output = dense_call(query, key, value, mask)
    jax.block_until_ready((splash_output, dense_output))

    if mode == 'actor':
      # Gradients are a property of the globally sharded actor path. The local
      # vanilla-rollout path only executes a forward pass and has no active
      # abstract mesh while tracing a transpose, so testing gradients there
      # would exercise a layout that production never uses.
      def splash_loss(q, k, v, attention_mask):
        output = splash_fn(q, k, v, attention_mask)
        return jnp.mean(output.astype(jnp.float32) ** 2)

      def dense_loss(q, k, v, attention_mask):
        output = dense_fn(q, k, v, attention_mask)
        return jnp.mean(output.astype(jnp.float32) ** 2)

      splash_grad_call = jax.jit(
          jax.grad(splash_loss, argnums=(0, 1, 2))
      )
      dense_grad_call = jax.jit(
          jax.grad(dense_loss, argnums=(0, 1, 2))
      )
      splash_grads = splash_grad_call(query, key, value, mask)
      dense_grads = dense_grad_call(query, key, value, mask)
      jax.block_until_ready((splash_grads, dense_grads))
    else:
      splash_grads = ()
      dense_grads = ()

  forward = _error(splash_output, dense_output)
  gradients = {
      name: _error(actual, expected)
      for name, actual, expected in zip(
          ('query', 'key', 'value'), splash_grads, dense_grads
      )
  }
  finite = bool(
      jax.device_get(
          jnp.all(jnp.stack([
              jnp.all(jnp.isfinite(splash_output)),
              *(jnp.all(jnp.isfinite(grad)) for grad in splash_grads),
          ]))
      )
  )
  passed = (
      finite
      and forward['mean_abs'] <= FORWARD_MEAN_LIMIT
      and forward['max_abs'] <= FORWARD_MAX_LIMIT
      and all(
          values['mean_abs'] <= GRAD_MEAN_LIMIT
          and values['max_abs'] <= GRAD_MAX_LIMIT
          for values in gradients.values()
      )
  )
  return {
      'mode': mode,
      'passed': passed,
      'finite': finite,
      'process_index': jax.process_index(),
      'process_count': jax.process_count(),
      'local_device_count': jax.local_device_count(),
      'global_device_count': jax.device_count(),
      'mesh': str(mesh),
      'output_sharding': str(splash_output.sharding.spec),
      'forward': forward,
      'gradients': gradients,
      'limits': {
          'forward_mean_abs': FORWARD_MEAN_LIMIT,
          'forward_max_abs': FORWARD_MAX_LIMIT,
          'gradient_mean_abs': GRAD_MEAN_LIMIT,
          'gradient_max_abs': GRAD_MAX_LIMIT,
      },
      'semantics': decoder.DECODER_ATTENTION_SEMANTICS,
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--mode', choices=('local', 'actor'), required=True)
  args = parser.parse_args()
  report = _run(args.mode)
  print('DECODER_ATTENTION_PARITY=' + json.dumps(report, sort_keys=True))
  if not report['passed']:
    raise SystemExit(1)


if __name__ == '__main__':
  main()
