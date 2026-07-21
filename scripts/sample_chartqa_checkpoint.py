#!/usr/bin/env python3
"""Sample a restored GRPO checkpoint on a few ChartQA examples.

This is intentionally close to ``qwen3vl.grpo``: it restores the actor
checkpoint onto the training mesh, creates the vanilla rollout model, syncs it
from the actor, and generates with the same prompt template/reward functions.
Run it multi-host for checkpoints saved from a multi-host mesh.
"""

from __future__ import annotations

import argparse
import logging
import os
import time

import datasets
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from tunix.rl.rollout import base_rollout

from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.reward_fn import chartqa as chartqa_reward
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.train_example import _maybe_initialize_jax_distributed
from qwen3vl.train_example import resolve_model_dir
from qwen3vl.utils import load_processor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


DEFAULT_CKPT_DIR = (
    "/home/rebecca/bucket/tunix_runs/"
    "qwen3vl8b_chartqa_filtered_grpo_lr3e6_g16_v5p64_mb32_20260714T084932Z/"
    "20260714T084932Z/checkpoints"
)

DEFAULT_SYSTEM_PROMPT = (
    "You are given a chart image and a question about it. Think step by "
    "step inside <think>...</think> tags, then give only the final answer "
    "inside <answer>...</answer> tags."
)


def _block_until_ready(tree) -> None:
  for leaf in jax.tree.leaves(tree):
    block_until_ready = getattr(leaf, "block_until_ready", None)
    if block_until_ready is not None:
      block_until_ready()
  jax.effects_barrier()


def _barrier(name: str, run_id: str) -> None:
  if jax.process_count() == 1:
    return
  client = jax._src.distributed.global_state.client  # pylint: disable=protected-access
  client.wait_at_barrier(f"{run_id}_{name}", 30 * 60 * 1000)


def _make_mesh(mesh_shape: tuple[int, int]) -> jax.sharding.Mesh:
  devices = np.asarray(jax.devices(), dtype=object).reshape(mesh_shape)
  return jax.sharding.Mesh(devices, ("fsdp", "tp"))


def _make_local_rollout_mesh(use_fsdp: bool) -> jax.sharding.Mesh:
  devices = jax.local_devices() if use_fsdp else [jax.local_devices()[0]]
  return jax.sharding.Mesh(
      np.asarray(devices, dtype=object).reshape((len(devices), 1)),
      ("fsdp", "tp"),
  )


def _render_prompt(processor, question: str, system_prompt: str) -> str:
  return processor.apply_chat_template(
      [
          {"role": "system", "content": system_prompt},
          {
              "role": "user",
              "content": [
                  {"type": "image"},
                  {"type": "text", "text": question},
              ],
          },
      ],
      tokenize=False,
      add_generation_prompt=True,
  )


def _load_example(dataset_id: str, split: str, index: int, image_size: int):
  ds = datasets.load_dataset(dataset_id, split=split)
  item = ds[index]
  image = item["image"].convert("RGB").resize((image_size, image_size))
  label = item.get("label", item.get("answer"))
  if isinstance(label, str):
    label = [label]
  return str(item.get("query", item.get("question"))), image, list(label)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--ckpt-dir", default=os.environ.get("QWEN3VL_RESUME_FROM", DEFAULT_CKPT_DIR))
  parser.add_argument("--step", type=int, default=int(os.environ.get("QWEN3VL_RESUME_FROM_STEP", "150")))
  parser.add_argument("--model-dir", default=os.environ.get("QWEN3VL_MODEL_DIR", "Qwen/Qwen3-VL-8B-Instruct"))
  parser.add_argument("--model-size", default=os.environ.get("QWEN3VL_MODEL_SIZE", "8b"))
  parser.add_argument("--mesh-shape", default=os.environ.get("QWEN3VL_MESH_SHAPE", "8,4"))
  parser.add_argument("--dataset", default=os.environ.get("QWEN3VL_DATASET", "HuggingFaceM4/ChartQA"))
  parser.add_argument("--split", default=os.environ.get("QWEN3VL_DATASET_SPLIT", "train"))
  parser.add_argument("--index", type=int, default=int(os.environ.get("QWEN3VL_SAMPLE_INDEX", "0")))
  parser.add_argument("--image-size", type=int, default=int(os.environ.get("QWEN3VL_MAX_IMAGE_SIZE", "512")))
  parser.add_argument("--cache-size", type=int, default=int(os.environ.get("QWEN3VL_ROLLOUT_CACHE_SIZE", "1536")))
  parser.add_argument("--prompt-len", type=int, default=int(os.environ.get("QWEN3VL_ROLLOUT_PROMPT_LEN", "768")))
  parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("QWEN3VL_MAX_NEW_TOKENS", "128")))
  parser.add_argument("--temperature", type=float, default=float(os.environ.get("QWEN3VL_TEMPERATURE", "1.0")))
  parser.add_argument("--top-p", type=float, default=float(os.environ.get("QWEN3VL_TOP_P", "0.95")))
  parser.add_argument("--seed", type=int, default=int(os.environ.get("QWEN3VL_SAMPLE_SEED", "0")))
  parser.add_argument("--rollout-fsdp", action="store_true")
  parser.add_argument("--system-prompt", default=os.environ.get("QWEN3VL_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT))
  args = parser.parse_args()

  _maybe_initialize_jax_distributed()
  run_id = os.environ.get("QWEN3VL_RUN_ID", "sample_chartqa_checkpoint")
  jax.config.update(
      "jax_compilation_cache_dir",
      os.environ.get("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache"),
  )

  is_primary = jax.process_index() == 0
  mesh_shape = tuple(int(x) for x in args.mesh_shape.split(","))
  config = getattr(model_lib.ModelConfig, f"qwen3vl_{args.model_size}")()
  config.remat_config = model_lib.RematConfig.NONE

  _barrier("before_resolve", run_id)
  model_dir = resolve_model_dir(args.model_dir)
  processor = load_processor(model_dir)
  _barrier("after_resolve", run_id)

  logger.info(
      "loading actor proc=%d/%d model_dir=%s mesh=%s",
      jax.process_index(),
      jax.process_count(),
      model_dir,
      mesh_shape,
  )
  model = params_lib.create_model_from_safe_tensors(
      model_dir, config, mesh=_make_mesh(mesh_shape), dtype=jnp.bfloat16
  )
  _block_until_ready(nnx.state(model, nnx.Param))
  _barrier("actor_loaded", run_id)

  logger.info("restoring checkpoint %s step %d", args.ckpt_dir, args.step)
  resume_mgr = ocp.CheckpointManager(directory=args.ckpt_dir)
  abstract_params = nnx.state(model)
  restore_args = ocp.checkpoint_utils.construct_restore_args(
      target=abstract_params
  )
  restored = resume_mgr.restore(
      args.step,
      args=ocp.args.PyTreeRestore(
          item=abstract_params, restore_args=restore_args
      ),
  )
  nnx.update(model, restored)
  _block_until_ready(nnx.state(model, nnx.Param))
  resume_mgr.close()
  _barrier("checkpoint_restored", run_id)

  rollout_model = params_lib.create_model_from_safe_tensors(
      model_dir,
      config,
      mesh=_make_local_rollout_mesh(args.rollout_fsdp),
      dtype=jnp.bfloat16,
  )
  _block_until_ready(nnx.state(rollout_model, nnx.Param))
  rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
      model=rollout_model,
      processor=processor,
      cache_config_or_size=args.cache_size,
  )
  rollout.sync_from_actor(nnx.state(model, nnx.Param))
  _barrier("rollout_synced", run_id)

  question, image, label = _load_example(
      args.dataset, args.split, args.index, args.image_size
  )
  prompt = _render_prompt(processor, question, args.system_prompt)
  cfg = base_rollout.RolloutConfig(
      max_tokens_to_generate=args.max_new_tokens,
      max_prompt_length=args.prompt_len,
      temperature=args.temperature,
      top_p=args.top_p,
      seed=args.seed + jax.process_index(),
  )

  start = time.perf_counter()
  out = rollout.generate(prompts=[prompt], rollout_config=cfg, images=[image])
  text = out.text[0]
  answer_reward = chartqa_reward.check_answer(
      prompts=[question], completions=[text], label=[label]
  )[0]
  format_reward = chartqa_reward.check_format(
      prompts=[question], completions=[text]
  )[0]

  _barrier("sample_done", run_id)
  if is_primary:
    print("=== ChartQA checkpoint sample ===", flush=True)
    print(f"checkpoint: {args.ckpt_dir} step={args.step}", flush=True)
    print(f"dataset: {args.dataset} split={args.split} index={args.index}", flush=True)
    print(f"question: {question}", flush=True)
    print(f"label: {label}", flush=True)
    print(f"elapsed_sec: {time.perf_counter() - start:.2f}", flush=True)
    print(f"answer_reward: {answer_reward}", flush=True)
    print(f"format_reward: {format_reward}", flush=True)
    print("completion:", flush=True)
    print(text, flush=True)


if __name__ == "__main__":
  main()
