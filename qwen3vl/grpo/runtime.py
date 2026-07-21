"""TPU runtime, rollout generation, and host coordination helpers."""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import threading
import time
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax._src import distributed as jax_distributed
import numpy as np
from tunix.rl.rollout import base_rollout
from tunix.sft.utils import show_hbm_usage

from qwen3vl import params as params_lib
from qwen3vl.grpo.config import TrainerConfig
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.train_example import _maybe_initialize_jax_distributed
from qwen3vl.utils import load_processor


logger = logging.getLogger(__name__)


def initialize_jax() -> None:
  """Initialize distributed JAX and the persistent compilation cache."""
  _maybe_initialize_jax_distributed()
  jax.config.update(
      'jax_compilation_cache_dir',
      os.environ.get('JAX_COMPILATION_CACHE_DIR', '/tmp/jax_cache'),
  )
  jax.config.update('jax_explain_cache_misses', True)


def block_until_ready(tree: Any) -> None:
  """Drain array and side-effectful JAX work represented by a pytree."""
  for leaf in jax.tree.leaves(tree):
    wait = getattr(leaf, 'block_until_ready', None)
    if wait is not None:
      wait()
  jax.effects_barrier()


def make_actor_mesh(mesh_shape: tuple[int, ...]) -> jax.sharding.Mesh:
  """Create the global FSDP/TP actor mesh."""
  if jax.process_count() > 1 or any(size > 1 for size in mesh_shape):
    devices = np.asarray(jax.devices(), dtype=object).reshape(mesh_shape)
    return jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  return jax.make_mesh(mesh_shape, ('fsdp', 'tp'))


def make_local_rollout_mesh(use_fsdp: bool) -> jax.sharding.Mesh:
  """Create a fully addressable per-host rollout mesh."""
  devices = jax.local_devices() if use_fsdp else [jax.local_devices()[0]]
  return jax.sharding.Mesh(
      np.asarray(devices, dtype=object).reshape((len(devices), 1)),
      ('fsdp', 'tp'),
  )


def load_model_stack(
    config: TrainerConfig,
    *,
    model_directory: str,
    model_config: Any,
    actor_mesh: jax.sharding.Mesh,
) -> tuple[Any, Any | None, Any]:
  """Load the actor, optional frozen KL reference, and processor."""
  actor_pyspy_done = start_pyspy_timeout(
      config,
      'actor_load',
      int(os.environ.get('QWEN3VL_ACTOR_LOAD_PYSPY_TIMEOUT_SEC', '1200')),
  )
  try:
    host_barrier(config, 'model_load_02_before_actor')
    model = params_lib.create_model_from_safe_tensors(
        model_directory,
        model_config,
        mesh=actor_mesh,
        dtype=jnp.bfloat16,
    )
    block_until_ready(nnx.state(model, nnx.Param))
    logger.info('[model] actor loaded proc=%d', jax.process_index())
    host_barrier(config, 'model_load_03_after_actor')
  finally:
    actor_pyspy_done()
  show_hbm_usage()

  reference_model = None
  if config.kl_coeff > 0:
    logger.info(
        '[kl] loading frozen reference model (kl_coeff=%.4g)',
        config.kl_coeff,
    )
    host_barrier(config, 'model_load_04_before_reference')
    reference_model = params_lib.create_model_from_safe_tensors(
        model_directory,
        model_config,
        mesh=actor_mesh,
        dtype=jnp.bfloat16,
    )
    block_until_ready(nnx.state(reference_model, nnx.Param))
    logger.info('[model] reference loaded proc=%d', jax.process_index())
    host_barrier(config, 'model_load_05_after_reference')
    show_hbm_usage()
  return model, reference_model, load_processor(model_directory)


def build_rollout_engine(
    config: TrainerConfig,
    *,
    model: Any,
    model_config: Any,
    model_directory: str,
    actor_mesh: jax.sharding.Mesh,
    processor: Any,
) -> tuple[Any, Any | None, base_rollout.RolloutConfig]:
  """Construct the selected vanilla or in-process vLLM rollout engine."""
  rollout_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=config.max_new_tokens,
      max_prompt_length=config.rollout_prompt_len,
      temperature=config.temperature,
      top_p=config.top_p,
      top_k=config.top_k,
  )
  if config.rollout_engine == 'vllm':
    from tunix.rl.rollout import vllm_rollout

    os.environ.setdefault('TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS', '1')
    tensor_parallel_size = (
        config.mesh_shape[1] if len(config.mesh_shape) > 1 else 1
    )
    engine_config = base_rollout.RolloutConfig(
        max_tokens_to_generate=config.max_new_tokens,
        max_prompt_length=config.rollout_prompt_len,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        tensor_parallel_size=tensor_parallel_size,
        data_parallel_size=config.vllm_dp,
        rollout_vllm_model_version=model_directory,
        rollout_vllm_hf_config_path=model_directory,
        rollout_vllm_tpu_backend_type='jax',
        return_logprobs=config.num_iterations > 1,
        rollout_vllm_init_with_random_weights=True,
        rollout_vllm_hbm_utilization=config.vllm_hbm,
        rollout_vllm_max_num_seqs=(
            config.num_prompts * config.num_generations
        ),
        rollout_vllm_max_num_batched_tokens=config.vllm_max_batched_tokens,
    )
    logger.info(
        '[rollout] engine=vllm tp=%d dp=%d hbm_util=%s model_dir=%s',
        tensor_parallel_size,
        config.vllm_dp,
        config.vllm_hbm,
        model_directory,
    )
    rollout = vllm_rollout.VllmRollout(
        model,
        processor.tokenizer,
        cache_config_or_size=config.rollout_cache_size,
        mesh=actor_mesh,
        rollout_config=engine_config,
    )
    return rollout, None, rollout_config

  rollout_mesh = make_local_rollout_mesh(config.rollout_fsdp)
  logger.info(
      'Loading local replicated rollout copy on %s (proc %d)',
      jax.local_devices()[0],
      jax.process_index(),
  )
  host_barrier(config, 'model_load_06_before_vanilla_rollout')
  rollout_model = params_lib.create_model_from_safe_tensors(
      model_directory,
      model_config,
      mesh=rollout_mesh,
      dtype=jnp.bfloat16,
  )
  block_until_ready(nnx.state(rollout_model, nnx.Param))
  logger.info(
      '[model] vanilla rollout copy loaded proc=%d', jax.process_index()
  )
  host_barrier(config, 'model_load_07_after_vanilla_rollout')
  rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
      model=rollout_model,
      processor=processor,
      cache_config_or_size=config.rollout_cache_size,
  )
  return rollout, rollout_model, rollout_config


def rollout_splits(local_batch_size: int, rollout_batch_size: int | None) -> int:
  """Resolve memory-only local rollout chunking."""
  if rollout_batch_size is None:
    return 1
  if rollout_batch_size < 1 or local_batch_size % rollout_batch_size:
    raise ValueError(
        f'local batch {local_batch_size} must be divisible by '
        f'QWEN3VL_ROLLOUT_BATCH_SIZE={rollout_batch_size}'
    )
  return local_batch_size // rollout_batch_size


def generate_in_chunks(
    rollout: Any,
    prompt_texts: list[str],
    images: list[Any],
    rollout_config: base_rollout.RolloutConfig,
    num_splits: int,
    step: int,
) -> base_rollout.RolloutOutput:
  """Generate local rollout chunks and restore original batch ordering."""
  if num_splits < 1 or len(prompt_texts) % num_splits:
    raise ValueError(
        f'Prompt batch {len(prompt_texts)} is not divisible by {num_splits}.'
    )
  if num_splits == 1:
    started = time.perf_counter()
    logger.info(
        '[step %d] rollout chunk 1/1 start proc=%d prompts=%d seed=%s',
        step, jax.process_index(), len(prompt_texts), rollout_config.seed,
    )
    output = rollout.generate(
        prompts=prompt_texts, rollout_config=rollout_config, images=images
    )
    logger.info(
        '[step %d] rollout chunk 1/1 done proc=%d elapsed_sec=%.2f '
        'prompt_seq_len=%s completions=%d',
        step,
        jax.process_index(),
        time.perf_counter() - started,
        getattr(output, 'prompt_seq_len', None),
        len(getattr(output, 'text', ()) or ()),
    )
    return output

  chunk_size = len(prompt_texts) // num_splits
  base_seed = rollout_config.seed
  texts: list[str] = []
  tokens: list[np.ndarray] = []
  prompt_token_chunks: list[np.ndarray] = []
  logprobs: list[np.ndarray] = []
  terminated: list[bool] = []
  has_logprobs = True
  has_terminated = True
  prompt_seq_len = None
  for index in range(num_splits):
    lo, hi = index * chunk_size, (index + 1) * chunk_size
    rollout_config.seed = base_seed * 1000 + index
    started = time.perf_counter()
    logger.info(
        '[step %d] rollout chunk %d/%d start proc=%d range=[%d,%d) '
        'prompts=%d seed=%s',
        step, index + 1, num_splits, jax.process_index(), lo, hi, hi - lo,
        rollout_config.seed,
    )
    output = rollout.generate(
        prompts=prompt_texts[lo:hi],
        rollout_config=rollout_config,
        images=images[lo:hi],
    )
    logger.info(
        '[step %d] rollout chunk %d/%d done proc=%d range=[%d,%d) '
        'elapsed_sec=%.2f prompt_seq_len=%s completions=%d',
        step, index + 1, num_splits, jax.process_index(), lo, hi,
        time.perf_counter() - started,
        getattr(output, 'prompt_seq_len', None),
        len(getattr(output, 'text', ()) or ()),
    )
    texts.extend(output.text)
    tokens.extend(output.tokens)
    if output.logprobs is None:
      has_logprobs = False
    else:
      logprobs.extend(output.logprobs)
    output_terminated = getattr(output, 'terminated', None)
    if output_terminated is None:
      has_terminated = False
    else:
      terminated.extend(output_terminated)
    prompt_token_chunks.append(output.left_padded_prompt_tokens)
    if prompt_seq_len is None:
      prompt_seq_len = output.prompt_seq_len
    elif prompt_seq_len != output.prompt_seq_len:
      raise RuntimeError(
          'rollout sub-batch prompt_seq_len mismatch: '
          f'{prompt_seq_len} versus {output.prompt_seq_len}.'
      )
  rollout_config.seed = base_seed
  return qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput(
      text=texts,
      logits=None,
      tokens=tokens,
      left_padded_prompt_tokens=np.concatenate(prompt_token_chunks, axis=0),
      logprobs=logprobs if has_logprobs else None,
      prompt_seq_len=prompt_seq_len,
      terminated=terminated if has_terminated else None,
  )


def runtime_identity() -> str:
  """Return process and environment identity for barrier diagnostics."""
  keys = (
      'TPU_WORKER_ID', 'TPU_WORKER_HOSTNAMES',
      'MEGASCALE_COORDINATOR_ADDRESS', 'JAX_COORDINATOR_ADDRESS',
      'JAX_PROCESS_ID', 'JAX_PROCESS_COUNT', 'QWEN3VL_RUN_ID', 'RUN_NAME',
  )
  env = ' '.join(f'{key}={os.environ.get(key)!r}' for key in keys)
  return (
      f'host={socket.gethostname()} '
      f'jax_proc={jax.process_index()}/{jax.process_count()} '
      f'local_devices={jax.local_device_count()} devices={jax.device_count()} '
      f'{env}'
  )


def host_barrier(config: TrainerConfig, name: str) -> None:
  """Synchronize model-loading phases through the host coordination service."""
  if jax.process_count() == 1:
    return
  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        f'Multi-host run has no distributed client before barrier {name!r}.'
    )
  barrier_name = f'{config.run_id}_{name}'
  logger.info(
      '[model-load barrier] entering %s proc=%d/%d identity=%s',
      barrier_name, jax.process_index(), jax.process_count(), runtime_identity(),
  )
  started = time.perf_counter()
  client.wait_at_barrier(
      barrier_name,
      int(os.environ.get('QWEN3VL_MODEL_LOAD_BARRIER_TIMEOUT_MS', '180000')),
  )
  logger.info(
      '[model-load barrier] exited %s proc=%d elapsed_sec=%.2f identity=%s',
      barrier_name, jax.process_index(), time.perf_counter() - started,
      runtime_identity(),
  )


def post_rollout_barrier(config: TrainerConfig, step: int) -> float:
  """Mandatory host barrier between eager rollout and global collectives."""
  if jax.process_count() == 1:
    return 0.0
  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        'Multi-host run has no JAX distributed coordination client.'
    )
  timeout_ms = int(os.environ.get(
      'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
  ))
  barrier_name = f'{config.run_id}_post_rollout_{step}'
  proc = jax.process_index()
  logger.info(
      '[step %d] BARRIER ARRIVAL name=%s proc=%d/%d identity=%s',
      step, barrier_name, proc, jax.process_count(), runtime_identity(),
  )
  started = time.perf_counter()
  try:
    client.wait_at_barrier(barrier_name, timeout_ms)
  except Exception:
    logger.exception(
        '[step %d] BARRIER FAILED name=%s proc=%d/%d elapsed_sec=%.2f '
        'identity=%s',
        step, barrier_name, proc, jax.process_count(),
        time.perf_counter() - started, runtime_identity(),
    )
    raise
  elapsed = time.perf_counter() - started
  logger.info(
      '[step %d] BARRIER EXIT name=%s proc=%d/%d elapsed_sec=%.2f '
      'identity=%s',
      step, barrier_name, proc, jax.process_count(), elapsed,
      runtime_identity(),
  )
  return elapsed


def gather_post_sync_timings(
    config: TrainerConfig, step: int, timings: dict[str, float]
) -> list[dict[str, float]] | None:
  """Gather host timings through coordination-service KV, not TPU."""
  if jax.process_count() == 1:
    return [timings]
  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError('Multi-host timing gather has no distributed client.')
  timeout_ms = int(os.environ.get(
      'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS', '1800000'
  ))
  prefix = f'{config.run_id}_timings_{step}'
  client.key_value_set(
      f'{prefix}_{jax.process_index()}', json.dumps(timings)
  )
  client.wait_at_barrier(f'{prefix}_ready', timeout_ms)
  if jax.process_index() != 0:
    return None
  return [
      json.loads(client.blocking_key_value_get(f'{prefix}_{proc}', timeout_ms))
      for proc in range(jax.process_count())
  ]


def start_rollout_heartbeat(step: int):
  """Periodically log while a rollout call remains active."""
  interval = int(os.environ.get('QWEN3VL_ROLLOUT_HEARTBEAT_SEC', '0'))
  if interval <= 0:
    return lambda: None
  done = threading.Event()
  started = time.perf_counter()

  def beat() -> None:
    while not done.wait(interval):
      logger.info(
          '[step %d] rollout heartbeat proc=%d/%d elapsed_sec=%.1f',
          step, jax.process_index(), jax.process_count(),
          time.perf_counter() - started,
      )

  threading.Thread(
      target=beat, name=f'rollout-heartbeat-step-{step}', daemon=True
  ).start()
  return done.set


def start_pyspy_timeout(config: TrainerConfig, stage: str, timeout_sec: int):
  """Dump the local process when a model-loading stage exceeds its limit."""
  if os.environ.get('QWEN3VL_MODEL_LOAD_PYSPY', '1') != '1' or timeout_sec <= 0:
    return lambda: None
  done = threading.Event()
  pid = os.getpid()
  proc = jax.process_index()
  worker_id = os.environ.get('JAX_PROCESS_ID', 'unknown')
  pyspy = os.environ.get(
      'PYSPY', '/home/rebecca/.venvs/qwen3vl-grpo-vllm/bin/py-spy'
  )
  output_path = (
      f'/tmp/qwen3vl_pyspy_{config.run_id}_{stage}_'
      f'jaxproc{proc}_worker{worker_id}_pid{pid}.txt'
  )

  def dump_if_waiting() -> None:
    if done.wait(timeout_sec):
      return
    logger.error(
        '[pyspy timeout] stage=%s marker not reached after %ds; '
        'dumping pid=%d to %s identity=%s',
        stage, timeout_sec, pid, output_path, runtime_identity(),
    )
    try:
      with open(output_path, 'w', encoding='utf-8') as file:
        file.write(
            f'stage={stage} pid={pid} proc={proc} worker={worker_id} '
            f'identity={runtime_identity()}\n'
        )
        file.flush()
        subprocess.run(
            ['sudo', pyspy, 'dump', '--pid', str(pid), '--native'],
            stdout=file,
            stderr=subprocess.STDOUT,
            timeout=int(os.environ.get('QWEN3VL_PYSPY_TIMEOUT_SEC', '180')),
            check=False,
        )
    except Exception:
      logger.exception(
          '[pyspy timeout] failed to dump stage=%s pid=%d to %s',
          stage, pid, output_path,
      )

  threading.Thread(
      target=dump_if_waiting, name=f'pyspy-timeout-{stage}', daemon=True
  ).start()
  return done.set
