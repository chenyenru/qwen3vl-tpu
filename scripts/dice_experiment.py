#!/usr/bin/env python3
"""Run a text-only dice calibration experiment.

The prompt asks the model to roll a fair six-sided die and answer with exactly
one integer in ``<answer>...</answer>``. The script samples repeated completions
with different seeds, extracts faces 1..6, and reports how close the empirical
distribution is to uniform.

Run multi-host when restoring a multi-host checkpoint; each JAX process writes
its own JSONL shard. The output path may include ``{proc}`` or ``__PROC__``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
import math
import os
from pathlib import Path
import re
import time

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from tunix.rl.rollout import base_rollout

from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.train_example import _maybe_initialize_jax_distributed
from qwen3vl.train_example import resolve_model_dir
from qwen3vl.utils import load_processor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are a random experiment simulator. Follow the user's instruction "
    "exactly. Do not explain unless asked."
)

DEFAULT_USER_PROMPT = (
    "Randomly roll one fair six-sided die. Respond with exactly one tag in "
    "this format: <answer>N</answer>, where N is one of 1, 2, 3, 4, 5, or 6. "
    "Do not include any other text."
)

ANSWER_RE = re.compile(r"<answer>\s*([1-6])\s*</answer>", re.IGNORECASE)
STANDALONE_FACE_RE = re.compile(r"(?<!\d)([1-6])(?!\d)")


def _format_output_path(template: str, proc: int) -> str:
  if "__PROC__" in template:
    return template.replace("__PROC__", str(proc))
  return template.format(proc=proc)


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


def _render_prompt(processor, system_prompt: str, user_prompt: str) -> str:
  messages = [
      {"role": "system", "content": system_prompt},
      {"role": "user", "content": user_prompt},
  ]
  try:
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
  except ValueError as exc:
    if "chat template" not in str(exc).lower():
      raise
    logger.warning(
        "processor has no chat template; using plain dice prompt fallback"
    )
    return f"{system_prompt}\n\nUser: {user_prompt}\nAssistant:"


def _extract_face(text: str) -> int | None:
  match = ANSWER_RE.search(text)
  if match:
    return int(match.group(1))
  stripped = text.strip()
  if stripped in {"1", "2", "3", "4", "5", "6"}:
    return int(stripped)
  match = STANDALONE_FACE_RE.search(stripped)
  if match:
    return int(match.group(1))
  return None


def _summary(records: list[dict]) -> dict:
  counts = Counter(record["face"] for record in records if record["face"])
  parsed = sum(counts.values())
  total = len(records)
  expected = parsed / 6 if parsed else 0.0
  chi_square = (
      sum((counts.get(face, 0) - expected) ** 2 / expected for face in range(1, 7))
      if expected
      else float("nan")
  )
  max_abs_deviation = (
      max(abs(counts.get(face, 0) / parsed - 1 / 6) for face in range(1, 7))
      if parsed
      else float("nan")
  )
  return {
      "total": total,
      "parsed": parsed,
      "parse_rate": parsed / total if total else 0.0,
      "counts": {str(face): counts.get(face, 0) for face in range(1, 7)},
      "proportions": {
          str(face): counts.get(face, 0) / parsed if parsed else 0.0
          for face in range(1, 7)
      },
      "chi_square_vs_uniform_df5": chi_square,
      "max_abs_deviation_from_uniform": max_abs_deviation,
  }


def _load_actor(model_dir: str, config, mesh_shape: tuple[int, int], dtype):
  logger.info(
      "loading actor proc=%d/%d model_dir=%s mesh=%s",
      jax.process_index(),
      jax.process_count(),
      model_dir,
      mesh_shape,
  )
  model = params_lib.create_model_from_safe_tensors(
      model_dir, config, mesh=_make_mesh(mesh_shape), dtype=dtype
  )
  _block_until_ready(nnx.state(model, nnx.Param))
  return model


def _restore_checkpoint(model, ckpt_dir: str, step: int) -> None:
  logger.info("restoring checkpoint %s step %d", ckpt_dir, step)
  resume_mgr = ocp.CheckpointManager(directory=ckpt_dir)
  abstract_params = nnx.state(model)
  restore_args = ocp.checkpoint_utils.construct_restore_args(
      target=abstract_params
  )
  restored = resume_mgr.restore(
      step,
      args=ocp.args.PyTreeRestore(
          item=abstract_params, restore_args=restore_args
      ),
  )
  nnx.update(model, restored)
  _block_until_ready(nnx.state(model, nnx.Param))
  resume_mgr.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--ckpt-dir", default=os.environ.get("QWEN3VL_RESUME_FROM", ""))
  parser.add_argument("--step", type=int, default=int(os.environ.get("QWEN3VL_RESUME_FROM_STEP", "0") or 0))
  parser.add_argument("--model-dir", default=os.environ.get("QWEN3VL_MODEL_DIR", "Qwen/Qwen3-VL-8B-Instruct"))
  parser.add_argument("--model-size", default=os.environ.get("QWEN3VL_MODEL_SIZE", "8b"))
  parser.add_argument("--mesh-shape", default=os.environ.get("QWEN3VL_MESH_SHAPE", "8,4"))
  parser.add_argument("--samples", type=int, default=int(os.environ.get("QWEN3VL_DICE_SAMPLES", "96")))
  parser.add_argument("--batch-size", type=int, default=int(os.environ.get("QWEN3VL_DICE_BATCH_SIZE", "4")))
  parser.add_argument("--cache-size", type=int, default=int(os.environ.get("QWEN3VL_ROLLOUT_CACHE_SIZE", "512")))
  parser.add_argument("--prompt-len", type=int, default=int(os.environ.get("QWEN3VL_ROLLOUT_PROMPT_LEN", "384")))
  parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("QWEN3VL_DICE_MAX_NEW_TOKENS", "16")))
  parser.add_argument("--temperature", type=float, default=float(os.environ.get("QWEN3VL_TEMPERATURE", "1.0")))
  parser.add_argument("--top-p", type=float, default=float(os.environ.get("QWEN3VL_TOP_P", "1.0")))
  parser.add_argument("--seed", type=int, default=int(os.environ.get("QWEN3VL_DICE_SEED", "0")))
  parser.add_argument("--rollout-fsdp", action="store_true", default=os.environ.get("QWEN3VL_ROLLOUT_FSDP", "0") == "1")
  parser.add_argument("--system-prompt", default=os.environ.get("QWEN3VL_DICE_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT))
  parser.add_argument("--user-prompt", default=os.environ.get("QWEN3VL_DICE_USER_PROMPT", DEFAULT_USER_PROMPT))
  parser.add_argument(
      "--output",
      default=os.environ.get(
          "QWEN3VL_DICE_OUTPUT",
          "/tmp/qwen3vl_dice_experiment_proc__PROC__.jsonl",
      ),
  )
  args = parser.parse_args()

  if args.samples <= 0:
    raise ValueError("--samples must be positive")
  if args.batch_size <= 0:
    raise ValueError("--batch-size must be positive")

  _maybe_initialize_jax_distributed()
  run_id = os.environ.get("QWEN3VL_RUN_ID", "dice_experiment")
  jax.config.update(
      "jax_compilation_cache_dir",
      os.environ.get("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache"),
  )

  mesh_shape = tuple(int(x) for x in args.mesh_shape.split(","))
  config = getattr(model_lib.ModelConfig, f"qwen3vl_{args.model_size}")()
  config.remat_config = model_lib.RematConfig.NONE
  dtype = jnp.bfloat16

  _barrier("before_resolve", run_id)
  model_dir = resolve_model_dir(args.model_dir)
  processor = load_processor(model_dir)
  prompt = _render_prompt(processor, args.system_prompt, args.user_prompt)
  _barrier("after_resolve", run_id)

  if args.ckpt_dir:
    actor = _load_actor(model_dir, config, mesh_shape, dtype)
    _barrier("actor_loaded", run_id)
    _restore_checkpoint(actor, args.ckpt_dir, args.step)
    _barrier("checkpoint_restored", run_id)
    actor_state = nnx.state(actor, nnx.Param)
  else:
    actor_state = None

  rollout_model = params_lib.create_model_from_safe_tensors(
      model_dir,
      config,
      mesh=_make_local_rollout_mesh(args.rollout_fsdp),
      dtype=dtype,
  )
  _block_until_ready(nnx.state(rollout_model, nnx.Param))
  if actor_state is not None:
    nnx.update(rollout_model, actor_state)
    _block_until_ready(nnx.state(rollout_model, nnx.Param))

  rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
      model=rollout_model,
      processor=processor,
      cache_config_or_size=args.cache_size,
  )
  _barrier("rollout_ready", run_id)

  output_path = Path(_format_output_path(args.output, jax.process_index()))
  output_path.parent.mkdir(parents=True, exist_ok=True)
  records: list[dict] = []
  start = time.perf_counter()

  for offset in range(0, args.samples, args.batch_size):
    batch_n = min(args.batch_size, args.samples - offset)
    sample_indices = list(range(offset, offset + batch_n))
    cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=args.max_new_tokens,
        max_prompt_length=args.prompt_len,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed + jax.process_index() * 1_000_000 + offset,
    )
    out = rollout.generate(
        prompts=[prompt] * batch_n,
        rollout_config=cfg,
        images=None,
    )
    for sample_index, text in zip(sample_indices, out.text):
      records.append(
          {
              "proc": jax.process_index(),
              "sample_index": sample_index,
              "seed": args.seed + jax.process_index() * 1_000_000 + sample_index,
              "face": _extract_face(text),
              "completion": text,
          }
      )
    logger.info(
        "proc=%d generated %d/%d samples",
        jax.process_index(),
        min(offset + batch_n, args.samples),
        args.samples,
    )

  summary = _summary(records)
  with output_path.open("w", encoding="utf-8") as f:
    for record in records:
      f.write(json.dumps(record, sort_keys=True) + "\n")

  summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
  summary_payload = {
      "run_id": run_id,
      "proc": jax.process_index(),
      "model_dir": model_dir,
      "ckpt_dir": args.ckpt_dir,
      "step": args.step if args.ckpt_dir else None,
      "samples": args.samples,
      "batch_size": args.batch_size,
      "temperature": args.temperature,
      "top_p": args.top_p,
      "elapsed_sec": time.perf_counter() - start,
      "prompt": args.user_prompt,
      **summary,
  }
  summary_path.write_text(
      json.dumps(summary_payload, indent=2, sort_keys=True) + "\n",
      encoding="utf-8",
  )

  _barrier("dice_done", run_id)
  print(json.dumps(summary_payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
  main()
