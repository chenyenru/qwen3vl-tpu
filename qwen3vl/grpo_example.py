"""GRPO smoke for Qwen3-VL on ChartQA.

Standalone training loop modeled on ``train_example.py`` (SFT). Bypasses
``rl_cluster`` / ``PeftTrainer`` because their model-call signatures
assume the text-only Qwen3 interface; here we call Qwen3VL with its
native ``(input_tokens, positions_3d, pixel_values, vision_grid, cache,
padding_mask)`` signature.

Flow per step:
  1. Sample ``NUM_PROMPTS`` prompts (image + question + label).
  2. Tile to G generations per prompt.
  3. Roll out completions via Qwen3VLVanillaRollout (wraps Qwen3VLSampler).
  4. Score completions with chartqa.check_answer (string match + ±1%).
  5. Compute group-relative advantages.
  6. Re-tokenize prompt+completion as a multi-turn conversation via
     encode_messages (gives 3D M-RoPE positions and the completion mask).
  7. JIT grad step on ``-advantages * per_token_logps``, masked to
     completion tokens.

Designed for the smoke configuration: ``num_iterations=1``, ``beta=0`` —
no reference model, no clipping, no KL. We can layer those in once the
end-to-end loop is green.

Usage::

    python -m qwen3vl.grpo_example
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import threading
import time
from typing import Any

import datasets
from flax import nnx
from grain import python as grain
import jax
import jax.numpy as jnp
from jax._src import distributed as jax_distributed
from jax.experimental import multihost_utils
import numpy as np
import optax
import orbax.checkpoint as ocp
from transformers import AutoProcessor
from qwen3vl.reward_fn import chartqa as chartqa_reward
from qwen3vl import model as model_lib
from qwen3vl import params as params_lib
from qwen3vl.train_example import _maybe_initialize_jax_distributed
from qwen3vl.train_example import resolve_model_dir
from qwen3vl.utils import encode_messages
from qwen3vl.utils import load_processor
from qwen3vl.vision import VisionGridData
from tunix.rl.rollout import base_rollout
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from tunix.sft.utils import show_hbm_usage

logging.basicConfig(level=logging.INFO)
logging.getLogger().setLevel(logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameters (env-overridable)
# ---------------------------------------------------------------------------

MODEL_ID = os.environ.get('QWEN3VL_MODEL_DIR', 'Qwen/Qwen3-VL-4B-Instruct')
"""
Mode Size selects the tunix ModelConfig preset (qwen3vl_4b / qwen3vl_8b)
It must match the weights at QWEN3VL_MODEL_DIR. 8B is untied because it has lm_head; 4B is tied.
"""
MODEL_SIZE = os.environ.get('QWEN3VL_MODEL_SIZE', '4b').lower()
"""'vanilla' works. 'vllm' requires vLLM for inference and JAX for training. Gets OOM quickly."""
ROLLOUT_ENGINE = os.environ.get('QWEN3VL_ROLLOUT_ENGINE', 'vanilla').lower()
DATASET_ID = os.environ.get('QWEN3VL_DATASET', 'HuggingFaceM4/ChartQA')
DATASET_SPLIT = os.environ.get('QWEN3VL_DATASET_SPLIT', 'train')

NUM_PROMPTS = int(os.environ.get('QWEN3VL_NUM_PROMPTS', '2'))
NUM_GENERATIONS = int(os.environ.get('QWEN3VL_NUM_GENERATIONS', '4'))
MAX_NEW_TOKENS = int(os.environ.get('QWEN3VL_MAX_NEW_TOKENS', '128'))
MAX_SEQ_LEN = int(os.environ.get('QWEN3VL_MAX_SEQ_LEN', '1536'))
ROLLOUT_CACHE_SIZE = int(os.environ.get('QWEN3VL_ROLLOUT_CACHE_SIZE', '1536'))
"""forced prompt length for the sampler.
required for multi-host SPMD.
Each process pads to the same boundary -> decode JIT compiles a single graph for all workers.
Cover system,chat-template,vision image-pad tokens (256 for 512x512 image),question text,
generation-propmt suffix.
Default (768) leaves ~256 tokens for the question+template."""
ROLLOUT_PROMPT_LEN = int(os.environ.get('QWEN3VL_ROLLOUT_PROMPT_LEN', '768'))
MAX_IMAGE_SIZE = int(os.environ.get('QWEN3VL_MAX_IMAGE_SIZE', '512'))

LEARNING_RATE = float(os.environ.get('QWEN3VL_LR', '1e-6'))
"""global-norm gradient clip.
A small clip (~1.0) keeps the overfit curve from diverging when advantages spike."""
GRAD_CLIP = float(os.environ.get('QWEN3VL_GRAD_CLIP', '0'))
GRAD_ACCUM_STEPS = int(os.environ.get('QWEN3VL_GRAD_ACCUM_STEPS', '1'))
if GRAD_ACCUM_STEPS < 1:
  raise ValueError('QWEN3VL_GRAD_ACCUM_STEPS must be >= 1.')
"""linear LR warmup over N optimizer-update steps
steps measured in terms of minibatch.
i.e. with BATCH_SIZE/MINI_BATCH_SIZE=K -> N warmup steps -> N/K outer steps. 

If you're thinking "I want 100 rollout steps of warmup"
you need N = 100xK, not N = 100.
Otherwise you'll warmup much faster (or slower) than intended."""
LR_WARMUP_STEPS = int(os.environ.get('QWEN3VL_LR_WARMUP_STEPS', '0'))

"""
PPO-style clipped surrogate bounds.
Unset means plain -A*logp loss.
Mirrors tunix/rl/grpo/grpo_learner.py epsilon/epsilon_high.
"""
_clip_eps_low_str = os.environ.get('QWEN3VL_CLIP_EPS_LOW')
_clip_eps_high_str = os.environ.get('QWEN3VL_CLIP_EPS_HIGH')
if (_clip_eps_low_str is None) != (_clip_eps_high_str is None):
  raise ValueError(
      'Set both QWEN3VL_CLIP_EPS_LOW and QWEN3VL_CLIP_EPS_HIGH, or neither.'
  )
CLIP_EPS_LOW = float(_clip_eps_low_str) if _clip_eps_low_str is not None else None
CLIP_EPS_HIGH = float(_clip_eps_high_str) if _clip_eps_high_str is not None else None
"""
Whether KL loss is enabled. 
If disabled -> reference model loaded.
Mirrors grpo_learner.py's beta. Uses the same low-variance KL estimator as tunix/rl/common.py
"""
KL_COEFF = float(os.environ.get('QWEN3VL_KL_COEFF', '0'))
FORMAT_REWARD_WEIGHT = float(
    os.environ.get('QWEN3VL_FORMAT_REWARD', '0.1')
)
"""
Split each rollout's local batch into GLOBAL_BATCH/MINI_BATCH sequential gradient update.
i.e., Mini-Batch epochs over one rollout. Mirrors grpo_learner.py's `num_iterations`
"""
_mini_batch_size_str = os.environ.get('QWEN3VL_MINI_BATCH_SIZE')
"""
Split the rollout generation into LOCAL_BATCH/ROLLOUT_BATCH sequential `rollout.generate()` calls.
Vanilla sampler's KV cache is allocated proportional to 
the whole batch passed to one `generate()` call.
-> A larger G can blow up per-chip memory budget at rollout even when the train step fits.
"""
# Split rollout generation itself into LOCAL_BATCH/ROLLOUT_BATCH sequential
# `rollout.generate()` calls -- rollout is per-host (no cross-process
# concatenation), so this is in *local* units, unlike QWEN3VL_MINI_BATCH_SIZE
# above. The vanilla sampler's KV cache is allocated proportional to the
# whole batch passed to one generate() call (qwen3vl/sampler.py's
# `init_cache(batch_size, cache_size, ...)`), so a larger G can blow the
# per-chip memory budget at rollout even when the *train* step (which
# QWEN3VL_MINI_BATCH_SIZE already splits) would fit. Unset -> 1 split
# (today's exact single-call behavior).
_rollout_batch_size_str = os.environ.get('QWEN3VL_ROLLOUT_BATCH_SIZE')
"""
if enabled, shard per-host rollout model across all local chips (fsdp axis).
if disabled, will store the whole ~16gb bf16 copy on local_devices()[0].
pros: save chip0 ~12gb, avoid OOM
cons: require per-token all-gathers during decode.
note: tp=1 is unaffected <-> no hidden-dim sharding. vision-embedding correctly stored.
"""
ROLLOUT_FSDP = os.environ.get('QWEN3VL_ROLLOUT_FSDP', '0') == '1'
MAX_STEPS = int(os.environ.get('QWEN3VL_MAX_STEPS', '4'))
CKPT_EVERY_N_STEPS = int(os.environ.get('QWEN3VL_CKPT_EVERY_N_STEPS', '25'))
# How many checkpoints the manager retains (older ones are deleted). Raise
# for long runs where intermediate checkpoints should survive for later
# evaluation/comparison.
CKPT_MAX_TO_KEEP = int(os.environ.get('QWEN3VL_CKPT_MAX_TO_KEEP', '3'))

# wandb logging of verl-style RLVR training-health metrics (score/entropy/
# clipfrac/grad_norm/response_length/...). Off by default = zero extra compute.
# When on, ALL hosts compute the extra metrics (SPMD-uniform: gated by this
# global flag, NOT is_primary, so every process compiles the same graph) but
# only process 0 calls wandb.init/log. Auth: WANDB_API_KEY; project: WANDB_PROJECT.
WANDB_ENABLED = os.environ.get('QWEN3VL_WANDB', '0') == '1'
WANDB_RESUME = os.environ.get('WANDB_RESUME')
WANDB_RUN_NAME = os.environ.get('RUN_NAME', 'qwen3vl-grpo')
_WANDB_EXPLICIT_RUN_ID = os.environ.get('WANDB_RUN_ID') or None
_WANDB_RESUME_RUN_ID = (
    os.environ.get('RUN_NAME') or os.environ.get('QWEN3VL_RUN_ID') or None
)
WANDB_RUN_ID = _WANDB_EXPLICIT_RUN_ID
WANDB_RUN_ID_FILENAME = 'wandb_run_id.txt'
WANDB_LOGGED_UNTIL_FILENAME = 'wandb_logged_until.txt'
RUN_ID = os.environ.get('QWEN3VL_RUN_ID', 'default')
CKPT_DIR = os.environ.get(
    'QWEN3VL_CKPT_DIR', '/tmp/qwen3vl_grpo_chartqa_ckpts'
)
SAMPLE_DUMP_DIR = os.environ.get('QWEN3VL_SAMPLE_DUMP_DIR')
if SAMPLE_DUMP_DIR is None:
  SAMPLE_DUMP_DIR = os.path.join(os.path.dirname(CKPT_DIR), 'samples')
SAMPLE_DUMP_ENABLED = SAMPLE_DUMP_DIR not in ('', '0', 'false', 'False')
# Optional resume-from-checkpoint: point at a manager directory (the
# parent of step subdirs) and pass the step number separately. Only
# model params are restored — optimizer state is NOT saved by this
# trainer, so the resumed run starts with a fresh AdamW. Model-correct
# but not trajectory-identical (acceptable for smoke verification).
RESUME_FROM = os.environ.get('QWEN3VL_RESUME_FROM') or None
RESUME_FROM_STEP_STR = os.environ.get('QWEN3VL_RESUME_FROM_STEP')
RESUME_FROM_STEP = int(RESUME_FROM_STEP_STR) if RESUME_FROM_STEP_STR else None
# Old checkpoints produced by this trainer contain model parameters only.
# Set QWEN3VL_RESUME_OPTIMIZER=1 only for checkpoints produced after the
# full-state checkpoint patch below.
RESUME_OPTIMIZER = os.environ.get('QWEN3VL_RESUME_OPTIMIZER', '0') == '1'
RESUME_UPDATE_COUNT_STR = os.environ.get('QWEN3VL_RESUME_UPDATE_COUNT')


def _read_wandb_run_id_file(directory):
  if not directory:
    return None
  path = os.path.join(directory, WANDB_RUN_ID_FILENAME)
  try:
    with open(path) as f:
      return f.read().strip() or None
  except OSError:
    return None


def _read_int_file(directory, filename):
  if not directory:
    return None
  path = os.path.join(directory, filename)
  try:
    with open(path) as f:
      text = f.read().strip()
    return int(text) if text else None
  except (OSError, ValueError):
    return None


def _write_int_file(directory, filename, value):
  os.makedirs(directory, exist_ok=True)
  path = os.path.join(directory, filename)
  with open(path, 'w') as f:
    f.write(f'{int(value)}\n')


def _validate_wandb_append_only_resume(start_step):
  if not WANDB_ENABLED:
    return None
  logged_until = _read_int_file(CKPT_DIR, WANDB_LOGGED_UNTIL_FILENAME)
  if RESUME_FROM and logged_until is not None and start_step < logged_until:
    raise RuntimeError(
        'Refusing W&B resume that could overwrite old history: '
        f'{WANDB_LOGGED_UNTIL_FILENAME} says step {logged_until} was '
        f'already logged, but resume starts from checkpoint step {start_step}. '
        'Resume from a checkpoint at or after the logged step, set '
        'QWEN3VL_WANDB=0, or use a new WANDB_RUN_ID for a separate run.'
    )
  return logged_until


if WANDB_ENABLED and WANDB_RUN_ID is None and RESUME_FROM:
  # If resuming the same checkpoint directory, prefer the actual W&B id saved
  # by the original run. Do not silently fall back to RUN_NAME in this case:
  # if the original run used an auto-generated id, falling back can create or
  # attach to the wrong run and make old history appear overwritten. For
  # different-dir continuation runs, fall back to RUN_NAME/QWEN3VL_RUN_ID so the
  # continuation has a stable id.
  _same_ckpt_dir = os.path.abspath(RESUME_FROM) == os.path.abspath(CKPT_DIR)
  if _same_ckpt_dir:
    WANDB_RUN_ID = _read_wandb_run_id_file(CKPT_DIR)
    if WANDB_RUN_ID is None:
      raise RuntimeError(
          'W&B resume requested from the same checkpoint directory, but no '
          f'{WANDB_RUN_ID_FILENAME} exists in {CKPT_DIR}. Set WANDB_RUN_ID to '
          'the original W&B run id, or resume with QWEN3VL_WANDB=0.'
      )
  else:
    WANDB_RUN_ID = _WANDB_RESUME_RUN_ID
if WANDB_RESUME is None:
  WANDB_RESUME = 'must' if RESUME_FROM and WANDB_RUN_ID else 'allow'
"""
if overfit, capture NUM_PROMPTS prompts at start-up and reuse the same batch
for all training steps.
Goal: verify GRPO's optimization. reward should climb to 1.0 over a few dozen steps.
Mirrors gs1693's qwen3 simplereward_overfit_128 experiment.
"""
OVERFIT = os.environ.get('QWEN3VL_OVERFIT', '0') in ('1', 'true', 'True')
MESH_SHAPE = tuple(
    int(x) for x in os.environ.get('QWEN3VL_MESH_SHAPE', '1,1').split(',')
)

SYSTEM_PROMPT = os.environ.get(
    'QWEN3VL_SYSTEM_PROMPT',
    'You are given a chart image and a question about it. Think step by '
    'step inside <think>...</think> tags, then give only the final answer '
    'inside <answer>...</answer> tags.',
)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class _PrepareChartQA(grain.MapTransform):
  """Convert one ChartQA row to a dict of (prompt_text, image, label)."""

  def map(self, element: dict[str, Any]) -> dict[str, Any]:
    image = element['image'].convert('RGB')
    # Fixed square resize: required under multi-host so every JAX process
    # produces the same vision-patch count and the SPMD JIT sees one graph.
    image = image.resize((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE))
    label = element['label']
    if isinstance(label, str):
      label = [label]
    return {
        'image': image,
        'question': str(element['query']),
        'label': list(label),
    }


def create_dataset() -> grain.DataLoader:
  hf_ds = datasets.load_dataset(DATASET_ID, split=DATASET_SPLIT)
  # In overfit mode every host must train on the *same* fixed prompts so
  # the per-host gradients reinforce instead of fighting (the multi-host
  # different-prompt-per-host interference that caused the step-5 reward
  # collapse). NoSharding makes all processes iterate the identical
  # sequence, so each captures the same fixed_batch. The forced prompt
  # length + fixed image resize already keep shapes SPMD-uniform.
  if OVERFIT or jax.process_count() == 1:
    shard_options = grain.NoSharding()
  else:
    shard_options = grain.ShardByJaxProcess(drop_remainder=True)
  return grain.DataLoader(
      data_source=hf_ds,
      sampler=grain.IndexSampler(
          num_records=len(hf_ds),
          num_epochs=1000,  # effectively infinite for a smoke
          shard_options=shard_options,
      ),
      operations=[_PrepareChartQA()],
      worker_count=0,  # AutoProcessor is not fork-safe.
  )


# ---------------------------------------------------------------------------
# Prompt + rollout helpers
# ---------------------------------------------------------------------------


def _build_prompt_conversation(question: str, image) -> list[dict[str, Any]]:
  """Build the conversation up to (but not including) the assistant turn.

  ``apply_chat_template(..., add_generation_prompt=True)`` adds the
  trailing ``<|im_start|>assistant\n`` so the sampler decodes the
  assistant response.
  """
  return [
      {'role': 'system', 'content': SYSTEM_PROMPT},
      {
          'role': 'user',
          'content': [
              {'type': 'image', 'image': image},
              {'type': 'text', 'text': question},
          ],
      },
  ]


def _apply_chat_template(processor: AutoProcessor, question: str) -> str:
  """Render the prompt as a single string with <|image_pad|> placeholder.

  The image is wired in later via the sampler's image processor.
  """
  return processor.apply_chat_template(
      [
          {'role': 'system', 'content': SYSTEM_PROMPT},
          {
              'role': 'user',
              'content': [
                  {'type': 'image'},
                  {'type': 'text', 'text': question},
              ],
          },
      ],
      tokenize=False,
      add_generation_prompt=True,
  )


def _make_local_rollout_mesh() -> jax.sharding.Mesh:
  """Local mesh for per-host rollout generation.

  Default: a single local device -- the rollout model lives whole on
  local_devices()[0] (today's proven behavior). With
  QWEN3VL_ROLLOUT_FSDP=1: all local devices on the fsdp axis, so the
  rollout model's params are sharded 1/N per chip instead of one chip
  holding the entire replica. Either way the mesh is fully addressable
  (local devices only), so rollout stays a per-host single-process
  computation with no cross-host collectives.
  """
  if ROLLOUT_FSDP:
    devices = jax.local_devices()
  else:
    devices = [jax.local_devices()[0]]
  return jax.sharding.Mesh(
      np.asarray(devices, dtype=object).reshape((len(devices), 1)),
      ('fsdp', 'tp'),
  )


def _generate_in_chunks(
    rollout: qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout,
    prompt_strs: list[str],
    images: list[Any],
    rollout_config: base_rollout.RolloutConfig,
    num_splits: int,
    step: int | None = None,
) -> base_rollout.RolloutOutput:
  """Splits rollout generation into `num_splits` sequential calls.

  The vanilla sampler's KV cache is allocated proportional to the whole
  batch passed to one generate() call, so a large local batch (big G) can
  blow the per-chip memory budget even when the *train* step (already
  split by QWEN3VL_MINI_BATCH_SIZE) would fit. Each chunk gets its own seed
  so sub-batches don't share identical sampling randomness. Padding/
  truncation to `rollout_config.max_prompt_length` already happens inside
  `rollout.generate()` per call, so chunks arrive pre-aligned and just need
  concatenating. Identical to a single call when num_splits == 1.
  """
  if num_splits == 1:
    start = time.perf_counter()
    logger.info(
        '[step %s] rollout chunk 1/1 start proc=%d prompts=%d seed=%s',
        step if step is not None else '?',
        jax.process_index(),
        len(prompt_strs),
        rollout_config.seed,
    )
    out = rollout.generate(
        prompts=prompt_strs, rollout_config=rollout_config, images=images
    )
    logger.info(
        '[step %s] rollout chunk 1/1 done proc=%d elapsed_sec=%.2f '
        'prompt_seq_len=%s completions=%d',
        step if step is not None else '?',
        jax.process_index(),
        time.perf_counter() - start,
        getattr(out, 'prompt_seq_len', None),
        len(getattr(out, 'text', ()) or ()),
    )
    return out
  local_batch_size = len(prompt_strs)
  chunk_size = local_batch_size // num_splits
  base_seed = rollout_config.seed
  texts: list[str] = []
  tokens: list[np.ndarray] = []
  prompt_tokens_chunks: list[np.ndarray] = []
  prompt_seq_len = None
  for i in range(num_splits):
    lo, hi = i * chunk_size, (i + 1) * chunk_size
    rollout_config.seed = base_seed * 1000 + i
    start = time.perf_counter()
    logger.info(
        '[step %s] rollout chunk %d/%d start proc=%d range=[%d,%d) '
        'prompts=%d seed=%s',
        step if step is not None else '?',
        i + 1,
        num_splits,
        jax.process_index(),
        lo,
        hi,
        hi - lo,
        rollout_config.seed,
    )
    out = rollout.generate(
        prompts=prompt_strs[lo:hi],
        rollout_config=rollout_config,
        images=images[lo:hi],
    )
    logger.info(
        '[step %s] rollout chunk %d/%d done proc=%d range=[%d,%d) '
        'elapsed_sec=%.2f prompt_seq_len=%s completions=%d',
        step if step is not None else '?',
        i + 1,
        num_splits,
        jax.process_index(),
        lo,
        hi,
        time.perf_counter() - start,
        getattr(out, 'prompt_seq_len', None),
        len(getattr(out, 'text', ()) or ()),
    )
    texts.extend(out.text)
    tokens.extend(out.tokens)
    prompt_tokens_chunks.append(out.left_padded_prompt_tokens)
    if prompt_seq_len is None:
      prompt_seq_len = out.prompt_seq_len
    elif prompt_seq_len != out.prompt_seq_len:
      raise RuntimeError(
          f'rollout sub-batch prompt_seq_len mismatch: chunk 0 got '
          f'{prompt_seq_len}, chunk {i} got {out.prompt_seq_len}.'
      )
  rollout_config.seed = base_seed
  return base_rollout.RolloutOutput(
      text=texts,
      logits=None,
      tokens=tokens,
      left_padded_prompt_tokens=np.concatenate(prompt_tokens_chunks, axis=0),
      logprobs=None,
      prompt_seq_len=prompt_seq_len,
  )


def _dump_step_samples(
    step: int,
    batch: list[dict[str, Any]],
    prompt_strs: list[str],
    completions: list[str],
    answer_rewards: np.ndarray,
    format_rewards: np.ndarray,
    rewards: np.ndarray,
) -> None:
  """Append grouped rollout samples for offline reward/prompt analysis."""
  if not SAMPLE_DUMP_ENABLED:
    return

  os.makedirs(SAMPLE_DUMP_DIR, exist_ok=True)
  path = os.path.join(
      SAMPLE_DUMP_DIR, f'process_{jax.process_index():05d}.jsonl'
  )
  with open(path, 'a', encoding='utf-8') as f:
    for prompt_idx, item in enumerate(batch):
      lo = prompt_idx * NUM_GENERATIONS
      hi = lo + NUM_GENERATIONS
      responses = []
      for generation_idx, idx in enumerate(range(lo, hi)):
        responses.append({
            'generation_index': generation_idx,
            'text': completions[idx],
            'answer_reward': float(answer_rewards[idx]),
            'format_reward': float(format_rewards[idx]),
            'reward': float(rewards[idx]),
        })
      f.write(json.dumps({
          'run_id': RUN_ID,
          'step': step,
          'process_index': jax.process_index(),
          'process_count': jax.process_count(),
          'prompt_index': prompt_idx,
          'num_generations': NUM_GENERATIONS,
          'question': item['question'],
          'label': item['label'],
          'prompt': prompt_strs[lo],
          'responses': responses,
      }, ensure_ascii=False) + '\n')


def _block_until_ready(tree: Any) -> None:
  """Wait for all pending JAX work represented by arrays in a pytree."""
  for leaf in jax.tree.leaves(tree):
    block_until_ready = getattr(leaf, 'block_until_ready', None)
    if block_until_ready is not None:
      block_until_ready()

  # Wait for pending side-effectful JAX computations as well.
  jax.effects_barrier()


_MODEL_LOAD_BARRIER_TIMEOUT_MS = int(
    os.environ.get('QWEN3VL_MODEL_LOAD_BARRIER_TIMEOUT_MS', '180000')
)

_POST_ROLLOUT_BARRIER_TIMEOUT_MS = int(
    os.environ.get(
        'QWEN3VL_POST_ROLLOUT_BARRIER_TIMEOUT_MS',
        '1800000',  # 30 minutes
    )
)

ROLLOUT_HEARTBEAT_SEC = int(
    os.environ.get('QWEN3VL_ROLLOUT_HEARTBEAT_SEC', '0')
)


def _start_rollout_heartbeat(step: int):
  """Periodically log while a rollout call is still running."""
  if ROLLOUT_HEARTBEAT_SEC <= 0:
    return lambda: None

  done = threading.Event()
  start = time.perf_counter()

  def _beat():
    while not done.wait(ROLLOUT_HEARTBEAT_SEC):
      logger.info(
          '[step %d] rollout heartbeat proc=%d/%d elapsed_sec=%.1f',
          step,
          jax.process_index(),
          jax.process_count(),
          time.perf_counter() - start,
      )

  threading.Thread(
      target=_beat,
      name=f'rollout-heartbeat-step-{step}',
      daemon=True,
  ).start()
  return done.set


def _start_pyspy_timeout(stage: str, timeout_sec: int):
  """Dump this process with py-spy if a stage does not complete in time."""
  if os.environ.get('QWEN3VL_MODEL_LOAD_PYSPY', '1') != '1':
    return lambda: None
  if timeout_sec <= 0:
    return lambda: None

  done = threading.Event()
  pid = os.getpid()
  proc = jax.process_index()
  worker_id = os.environ.get('JAX_PROCESS_ID', 'unknown')
  pyspy = os.environ.get(
      'PYSPY', '/home/rebecca/.venvs/qwen3vl-grpo-vllm/bin/py-spy'
  )
  out_path = (
      f'/tmp/qwen3vl_pyspy_{RUN_ID}_{stage}_'
      f'jaxproc{proc}_worker{worker_id}_pid{pid}.txt'
  )

  def _dump_if_still_waiting():
    if done.wait(timeout_sec):
      return
    logger.error(
        '[pyspy timeout] stage=%s marker not reached after %ds; '
        'dumping pid=%d to %s identity=%s',
        stage,
        timeout_sec,
        pid,
        out_path,
        _runtime_identity(),
    )
    cmd = ['sudo', pyspy, 'dump', '--pid', str(pid), '--native']
    try:
      with open(out_path, 'w', encoding='utf-8') as f:
        f.write(
            f'stage={stage} pid={pid} proc={proc} '
            f'worker={worker_id} identity={_runtime_identity()}\n'
        )
        f.flush()
        subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=int(os.environ.get('QWEN3VL_PYSPY_TIMEOUT_SEC', '180')),
            check=False,
        )
    except Exception:
      logger.exception(
          '[pyspy timeout] failed to dump stage=%s pid=%d to %s',
          stage,
          pid,
          out_path,
      )

  threading.Thread(
      target=_dump_if_still_waiting,
      name=f'pyspy-timeout-{stage}',
      daemon=True,
  ).start()
  return done.set


def _runtime_identity() -> str:
  """Returns process/env identity for multi-host barrier diagnostics."""
  env_keys = (
      'TPU_WORKER_ID',
      'TPU_WORKER_HOSTNAMES',
      'MEGASCALE_COORDINATOR_ADDRESS',
      'JAX_COORDINATOR_ADDRESS',
      'JAX_PROCESS_ID',
      'JAX_PROCESS_COUNT',
      'QWEN3VL_RUN_ID',
      'RUN_NAME',
  )
  env = ' '.join(f'{k}={os.environ.get(k)!r}' for k in env_keys)
  return (
      f'host={socket.gethostname()} '
      f'jax_proc={jax.process_index()}/{jax.process_count()} '
      f'local_devices={jax.local_device_count()} devices={jax.device_count()} '
      f'{env}'
  )


def _post_rollout_barrier(step: int) -> None:
  if jax.process_count() == 1:
    return

  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        'Multi-host run has no JAX distributed coordination client.'
    )

  barrier_name = f'{RUN_ID}_post_rollout_{step}'
  proc = jax.process_index()

  logger.info(
      '[step %d] BARRIER ARRIVAL name=%s proc=%d/%d identity=%s',
      step,
      barrier_name,
      proc,
      jax.process_count(),
      _runtime_identity(),
  )

  start = time.perf_counter()
  try:
    client.wait_at_barrier(
        barrier_name,
        _POST_ROLLOUT_BARRIER_TIMEOUT_MS,
    )
  except Exception:
    logger.exception(
        '[step %d] BARRIER FAILED name=%s proc=%d/%d elapsed_sec=%.2f '
        'identity=%s',
        step,
        barrier_name,
        proc,
        jax.process_count(),
        time.perf_counter() - start,
        _runtime_identity(),
    )
    raise

  logger.info(
      '[step %d] BARRIER EXIT name=%s proc=%d/%d elapsed_sec=%.2f '
      'identity=%s',
      step,
      barrier_name,
      proc,
      jax.process_count(),
      time.perf_counter() - start,
      _runtime_identity(),
  )

def _host_barrier(name: str) -> None:
  """Synchronize JAX processes through the coordination service.

  This is deliberately a host-side barrier rather than a TPU collective. It
  makes every process enter distributed model-loading phases in the same order
  and gives the logs a precise last-completed phase when one process stalls.
  """
  if jax.process_count() == 1:
    return

  client = jax_distributed.global_state.client
  if client is None:
    raise RuntimeError(
        f'Multi-host run has no distributed client before barrier {name!r}.'
    )
  
  barrier_name = f'{RUN_ID}_{name}'

  logger.info(
      '[model-load barrier] entering %s proc=%d/%d identity=%s',
      barrier_name,
      jax.process_index(),
      jax.process_count(),
      _runtime_identity(),
  )
  start = time.perf_counter()
  client.wait_at_barrier(barrier_name, _MODEL_LOAD_BARRIER_TIMEOUT_MS)
  logger.info(
      '[model-load barrier] exited %s proc=%d elapsed_sec=%.2f identity=%s',
      barrier_name,
      jax.process_index(),
      time.perf_counter() - start,
      _runtime_identity(),
  )
# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def _log_wandb_step(wandb, step, rewards, answer_rewards, format_rewards,
                    advantages_np, group_std, chunk_metrics, resp_lens,
                    loss, lr):
  """Assemble the verl-style metric dict for one outer step and wandb.log it.

  chunk_metrics: list of (aux-dict, grad_norm) over the mini-batch chunks;
  resp_lens: list of per-sample completion-token-count arrays. All reductions
  are host-side floats (min/max/mean) so wandb sees plain scalars.
  """
  def mmm(a, prefix):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    return {f'{prefix}/mean': float(a.mean()),
            f'{prefix}/min': float(a.min()),
            f'{prefix}/max': float(a.max())}

  aux_list = [a for a, _ in chunk_metrics]
  gnorms = [g for _, g in chunk_metrics]
  agg = lambda key, fn: float(fn([a[key] for a in aux_list])) if aux_list else 0.0
  resp = np.concatenate(resp_lens) if resp_lens else np.zeros(1)

  m = {}
  m.update(mmm(rewards, 'actor_critic/score'))
  m.update(mmm(answer_rewards, 'actor_critic/rewards/answer'))
  m.update(mmm(format_rewards, 'actor_critic/rewards/format'))
  m.update(mmm(advantages_np, 'advantages'))
  m['advantages/collapse_frac'] = float(
      (np.asarray(group_std, dtype=np.float64).reshape(-1) < 1e-6).mean())
  m.update(mmm(resp, 'response_length'))
  m['actor/entropy/mean'] = agg('entropy_mean', np.mean)
  m['actor/entropy/min'] = agg('entropy_min', np.min)
  m['actor/entropy/max'] = agg('entropy_max', np.max)
  m['actor/pg_clipfrac'] = agg('clipfrac', np.mean)
  m['actor/ppo_kl/mean'] = agg('ppo_kl', np.mean)
  m['actor/ppo_kl/min'] = agg('ppo_kl', np.min)
  m['actor/ppo_kl/max'] = agg('ppo_kl', np.max)
  m['actor/grad_norm'] = float(np.mean(gnorms)) if gnorms else 0.0
  m['policy/logp_mean'] = agg('logp_mean', np.mean)
  m['loss'] = float(loss)
  m['optim/lr'] = float(lr)
  m['trainer_step'] = int(step)
  wandb.log(m, step=step)


def grpo_loss_fn(
    model: model_lib.Qwen3VL,
    input_tokens: jax.Array,  # [B, L]
    positions: jax.Array,  # [3, B, L]
    pixel_values: jax.Array,  # [P, C]
    vision_grid: VisionGridData,
    padding_mask: jax.Array,  # [B, L]
    completion_mask: jax.Array,  # [B, L] — 1 where loss applies
    advantages: jax.Array,  # [B]
    old_per_token_logps: jax.Array | None = None,  # [B, L-1]
    ref_per_token_logps: jax.Array | None = None,  # [B, L-1]
    clip_eps_low: float | None = None,
    clip_eps_high: float | None = None,
    kl_coeff: float = 0.0,
    log_metrics: bool = False,
) -> tuple[jax.Array, dict]:
  """Advantage-weighted per-token NLL on completion tokens.

  Default (clip_eps_low=None): today's plain single-iteration GRPO, no KL --
  loss = -E[A * log pi(a|s)], masked to completion tokens. Equivalent to
  REINFORCE with group-relative baseline.

  When clip_eps_low/high are set, switches to a PPO-style clipped surrogate
  with optional KL penalty against a frozen reference, mirroring
  tunix/rl/grpo/grpo_learner.py's grpo_loss_fn and tunix/rl/common.py's
  low_var_kl estimator. If old_per_token_logps is None (single-iteration
  case, no mini-batch epochs), the ratio is computed against
  stop_gradient(per_token_logps) -- evaluates to exactly 1 at this point, so
  the clipped objective degenerates to the same gradient as the plain loss
  above whenever the clip bounds don't bind.
  """
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  logits = logits[:, :-1, :].astype(jnp.float32)  # [B, L-1, V]
  targets = input_tokens[:, 1:]  # [B, L-1]
  log_probs = jax.nn.log_softmax(logits, axis=-1)
  per_token_logps = jnp.take_along_axis(
      log_probs, targets[..., None], axis=-1
  )[..., 0]  # [B, L-1]

  mask = completion_mask[:, 1:].astype(jnp.float32)  # [B, L-1]

  if clip_eps_low is None:
    per_token_loss = -jnp.expand_dims(advantages, 1) * per_token_logps
    clipped = jnp.zeros_like(per_token_logps)
    ppo_kl_tok = jnp.zeros_like(per_token_logps)
  else:
    old = (
        jax.lax.stop_gradient(per_token_logps)
        if old_per_token_logps is None
        else old_per_token_logps
    )
    adv = jnp.expand_dims(advantages, 1)
    coef_1 = jnp.exp(per_token_logps - old)
    coef_2 = jnp.clip(coef_1, 1 - clip_eps_low, 1 + clip_eps_high)
    per_token_loss = -jnp.minimum(coef_1 * adv, coef_2 * adv)
    # verl actor/pg_clipfrac: token clipped when the ratio leaves the trust band.
    clipped = (
        (coef_1 < 1 - clip_eps_low) | (coef_1 > 1 + clip_eps_high)
    ).astype(jnp.float32)
    # verl actor/ppo_kl: approx KL between new and old policy per token.
    ppo_kl_tok = old - per_token_logps
    if ref_per_token_logps is not None and kl_coeff > 0:
      # Schulman low-variance unbiased KL estimator (tunix's "low_var_kl"):
      # kl = ref_logp - logp; exp(kl) - kl - 1.
      kl_diff = ref_per_token_logps - per_token_logps
      kl = jnp.exp(kl_diff) - kl_diff - 1.0
      per_token_loss = per_token_loss + kl_coeff * kl

  denom = jnp.clip(jnp.sum(mask), min=1.0)
  loss = jnp.sum(per_token_loss * mask) / denom

  # --- verl-style training-health metrics (masked to completion tokens) ---
  # Only the CHEAP [B,L-1] reductions live here. The expensive full-vocab
  # entropy is computed in a SEPARATE no-grad forward (_entropy_step) so its
  # [B,L-1,V] intermediate never coexists with this fn's autodiff activations
  # -- stacking them peaked HBM ~90% and SIGABRT'd the run. Gated by the static
  # `log_metrics` flag: unset -> exactly today's compute.
  def _m_mean(x):
    return jnp.sum(x * mask) / denom
  if log_metrics:
    aux = {
        'logp_mean': _m_mean(per_token_logps),
        'clipfrac': _m_mean(clipped),
        'ppo_kl': _m_mean(ppo_kl_tok),
    }
  else:
    z = jnp.zeros(())
    aux = {'logp_mean': z, 'clipfrac': z, 'ppo_kl': z}
  return loss, aux


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------


def _train_step_impl(
    model: model_lib.Qwen3VL,
    optimizer: nnx.Optimizer,
    input_tokens: jax.Array,
    positions: jax.Array,
    pixel_values: jax.Array,
    vision_grid,
    padding_mask: jax.Array,
    completion_mask: jax.Array,
    advantages: jax.Array,
    old_per_token_logps: jax.Array | None = None,
    ref_per_token_logps: jax.Array | None = None,
    clip_eps_low: float | None = None,
    clip_eps_high: float | None = None,
    kl_coeff: float = 0.0,
    log_metrics: bool = False,
) -> tuple[jax.Array, dict, jax.Array]:
  """Single grad step. Mutates `model` and `optimizer` in place.

  Returns (loss, aux-metrics, grad_global_norm). aux is populated only when
  log_metrics is True (a static arg -> separate compiled variant, no default
  overhead). grad_norm is the RAW grad norm, before the optimizer's internal
  clip_by_global_norm -- so grad_norm > GRAD_CLIP means clipping bound.
  """

  def loss_only(m):
    return grpo_loss_fn(
        m,
        input_tokens=input_tokens,
        positions=positions,
        pixel_values=pixel_values,
        vision_grid=vision_grid,
        padding_mask=padding_mask,
        completion_mask=completion_mask,
        advantages=advantages,
        old_per_token_logps=old_per_token_logps,
        ref_per_token_logps=ref_per_token_logps,
        clip_eps_low=clip_eps_low,
        clip_eps_high=clip_eps_high,
        kl_coeff=kl_coeff,
        log_metrics=log_metrics,
    )

  (loss, aux), grads = nnx.value_and_grad(loss_only, has_aux=True)(model)
  grad_norm = optax.global_norm(grads)
  optimizer.update(model, grads)
  return loss, aux, grad_norm


# Jitted version, donating the optimizer state in place. Mirrors
# tunix.sft.peft_trainer's jit_train_and_eval_step pattern. clip_eps_low/high
# and kl_coeff are fixed hyperparameters for the whole run (read once from
# env vars at module load), so they're marked static rather than traced.
_train_step = nnx.jit(
    _train_step_impl,
    donate_argnames=('optimizer',),
    static_argnames=('clip_eps_low', 'clip_eps_high', 'kl_coeff', 'log_metrics'),
)


def _logps_step_impl(
    model: model_lib.Qwen3VL,
    input_tokens: jax.Array,
    positions: jax.Array,
    pixel_values: jax.Array,
    vision_grid,
    padding_mask: jax.Array,
) -> jax.Array:
  """Per-token logps for `model` with no gradient tracking. Used to cache
  old-policy (pre-update) and reference-policy logps once per outer step,
  before any mini-batch gradient update -- mirrors grpo_learner.py's
  get_old_per_token_logps/get_ref_per_token_logps, computed once and reused
  across all inner iterations."""
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  logits = logits[:, :-1, :].astype(jnp.float32)
  targets = input_tokens[:, 1:]
  log_probs = jax.nn.log_softmax(logits, axis=-1)
  per_token_logps = jnp.take_along_axis(
      log_probs, targets[..., None], axis=-1
  )[..., 0]
  return jax.lax.stop_gradient(per_token_logps)


_logps_step = nnx.jit(_logps_step_impl)


def _entropy_step_impl(
    model: model_lib.Qwen3VL,
    input_tokens: jax.Array,
    positions: jax.Array,
    pixel_values: jax.Array,
    vision_grid,
    padding_mask: jax.Array,
    completion_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Per-token policy entropy over completion tokens (masked mean/min/max),
  computed in a SEPARATE no-gradient forward. Kept out of grpo_loss_fn on
  purpose: the full-vocab entropy intermediate is [B, L-1, V] f32 (~7GB/chip at
  V=151936), and stacking it on the train step's autodiff activations peaked HBM
  ~90% and SIGABRT'd the run. Run alone (no backward tape) its peak is below the
  plain train step's, so the two big forwards run sequentially -> peak = max, not
  sum. Only invoked when wandb logging is enabled."""
  logits, _ = model(
      input_tokens,
      positions,
      pixel_values,
      vision_grid,
      cache=None,
      padding_mask=padding_mask,
  )
  logits = logits[:, :-1, :].astype(jnp.float32)
  log_probs = jax.nn.log_softmax(logits, axis=-1)
  entropy_tok = -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)  # [B, L-1]
  mask = completion_mask[:, 1:].astype(jnp.float32)
  denom = jnp.clip(jnp.sum(mask), min=1.0)
  ent_mean = jnp.sum(entropy_tok * mask) / denom
  ent_min = jnp.min(jnp.where(mask > 0, entropy_tok, jnp.inf))
  ent_max = jnp.max(jnp.where(mask > 0, entropy_tok, -jnp.inf))
  return (
      jax.lax.stop_gradient(ent_mean),
      jax.lax.stop_gradient(ent_min),
      jax.lax.stop_gradient(ent_max),
  )


_entropy_step = nnx.jit(_entropy_step_impl)


def _shard_optimizer_state(optimizer: nnx.Optimizer, mesh: jax.sharding.Mesh):
  """Apply sharding constraints to the optimizer state. Mirrors
  ``tunix.sft.peft_trainer.PeftTrainer._shard_optimizer``. Without this,
  the first jit call compiles twice and may put state on a single device.

  Scalar leaves (e.g. an LR-schedule's step counter, present only when
  QWEN3VL_LR_WARMUP_STEPS>0) are forced onto an explicit fully-replicated
  PartitionSpec rather than whatever nnx.get_partition_spec derives for
  them -- a cross-host CoreHalt was observed with schedule-based optimizers
  that this makes disappear, consistent with those 0-d leaves otherwise
  getting a spec that isn't identical (by construction) across hosts.
  """
  if mesh.empty:
    return
  optimizer_state = nnx.state(optimizer, nnx.optimizer.OptState)
  optimizer_pspecs = nnx.get_partition_spec(optimizer_state)
  replicated = jax.sharding.PartitionSpec()
  optimizer_pspecs = jax.tree.map(
      lambda leaf, pspec: replicated if leaf.ndim == 0 else pspec,
      optimizer_state,
      optimizer_pspecs,
  )
  optimizer_sharded_state = jax.lax.with_sharding_constraint(
      optimizer_state, optimizer_pspecs
  )
  nnx.update(optimizer, optimizer_sharded_state)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
  _maybe_initialize_jax_distributed()
  # Persistent compile cache. Prefer a native gs:// path so the cache is
  # shared across all hosts and survives reboots; JAX uses etils.epath
  # for paths containing `://`. A gcsfuse mount is treated as local (no
  # `://`) and would skip locking — unsafe under multi-host writes.
  # See jax/_src/lru_cache.py:39 + jax/_src/compiler.py:796 (writes only
  # from process_id == 0, so cross-host write contention is mitigated).
  jax.config.update(
      'jax_compilation_cache_dir',
      os.environ.get('JAX_COMPILATION_CACHE_DIR', '/tmp/jax_cache'),
  )
  jax.config.update('jax_explain_cache_misses', True)
  is_primary = jax.process_index() == 0
  if is_primary:
    os.makedirs(CKPT_DIR, exist_ok=True)

  # --- Mini-batch epoch splitting (mirrors grpo_learner.py's num_iterations:
  # split one rollout's local batch into NUM_SPLITS sequential gradient
  # updates). Unset QWEN3VL_MINI_BATCH_SIZE -> NUM_SPLITS=1 (today's
  # behavior: one rollout, one gradient step).
  local_batch_size = NUM_PROMPTS * NUM_GENERATIONS
  if _mini_batch_size_str is None:
    NUM_SPLITS = 1
  else:
    mini_batch_global = int(_mini_batch_size_str)
    global_batch = local_batch_size * jax.process_count()
    if global_batch % mini_batch_global != 0:
      raise ValueError(
          f'global train batch {global_batch} (NUM_PROMPTS={NUM_PROMPTS} * '
          f'NUM_GENERATIONS={NUM_GENERATIONS} * '
          f'process_count={jax.process_count()}) not divisible by '
          f'QWEN3VL_MINI_BATCH_SIZE={mini_batch_global}'
      )
    NUM_SPLITS = global_batch // mini_batch_global
    if local_batch_size % NUM_SPLITS != 0:
      raise ValueError(
          f'local batch {local_batch_size} not divisible by '
          f'NUM_SPLITS={NUM_SPLITS}'
      )
  logger.info(
      '[minibatch] num_splits=%d (local_batch=%d, mini_batch_local=%d)',
      NUM_SPLITS, local_batch_size, local_batch_size // NUM_SPLITS,
  )
  if NUM_SPLITS % GRAD_ACCUM_STEPS != 0:
    raise ValueError(
        f'NUM_SPLITS={NUM_SPLITS} must be divisible by '
        f'QWEN3VL_GRAD_ACCUM_STEPS={GRAD_ACCUM_STEPS}; checkpoints are '
        'saved only at outer-step boundaries, so accumulation must finish '
        'within each outer step.'
    )
  optimizer_updates_per_outer_step = NUM_SPLITS // GRAD_ACCUM_STEPS
  start_step = RESUME_FROM_STEP if (RESUME_FROM and RESUME_FROM_STEP) else 0
  default_resume_update_count = start_step * optimizer_updates_per_outer_step
  resume_update_count = (
      int(RESUME_UPDATE_COUNT_STR)
      if RESUME_UPDATE_COUNT_STR
      else default_resume_update_count
  )
  logger.info(
      '[optim] grad_accum_steps=%d optimizer_updates_per_outer_step=%d '
      'resume_update_count=%d',
      GRAD_ACCUM_STEPS,
      optimizer_updates_per_outer_step,
      resume_update_count,
  )

  # --- Rollout sub-batching (local units -- rollout is per-host, no
  # cross-process concatenation like the train-side mini-batch above).
  # Unset QWEN3VL_ROLLOUT_BATCH_SIZE -> ROLLOUT_SPLITS=1 (today's exact
  # single-call behavior).
  if _rollout_batch_size_str is None:
    ROLLOUT_SPLITS = 1
  else:
    rollout_batch_local = int(_rollout_batch_size_str)
    if local_batch_size % rollout_batch_local != 0:
      raise ValueError(
          f'local batch {local_batch_size} not divisible by '
          f'QWEN3VL_ROLLOUT_BATCH_SIZE={rollout_batch_local}'
      )
    ROLLOUT_SPLITS = local_batch_size // rollout_batch_local
  logger.info(
      '[rollout] rollout_splits=%d (local_batch=%d, rollout_batch_local=%d)',
      ROLLOUT_SPLITS, local_batch_size, local_batch_size // ROLLOUT_SPLITS,
  )

  # --- Mesh + model ---
  config = getattr(model_lib.ModelConfig, f'qwen3vl_{MODEL_SIZE}')()
  logger.info('[model] size=%s (from QWEN3VL_MODEL_SIZE)', MODEL_SIZE)
  # nnx.remat conflicts with the sampler's jax.lax.while_loop (decode loop):
  # the inner forward pass mutates Param state at a different trace level
  # inside the while_loop body and raises TraceContextError. The SFT path
  # disables remat only for sample generation and restores it; GRPO does
  # rollouts every step, so we disable it for the whole run. 4B params at
  # bf16 on 32 v5p chips fits comfortably without remat for our smoke.
  config.remat_config = model_lib.RematConfig.NONE

  # Keep every process in the same initialization phase. In particular,
  # create_model_from_safe_tensors() internally enters multihost assertions;
  # if one process is still resolving/downloading files while another enters
  # those assertions, the latter can wait indefinitely.
  _host_barrier('model_load_00_before_resolve')
  model_dir = resolve_model_dir(MODEL_ID)
  logger.info(
      '[preload] proc=%d/%d model_id=%r model_dir=%r model_size=%s '
      'mesh_shape=%s device_count=%d local_device_count=%d',
      jax.process_index(),
      jax.process_count(),
      MODEL_ID,
      model_dir,
      MODEL_SIZE,
      MESH_SHAPE,
      jax.device_count(),
      jax.local_device_count(),
  )
  logger.info(
      '[preload] proc=%d local_devices=%s',
      jax.process_index(),
      [
          (d.id, d.process_index, d.platform, d.device_kind)
          for d in jax.local_devices()
      ],
  )
  _host_barrier('model_load_01_after_resolve')

  logger.info(
      'Loading Qwen3-VL from %s on mesh %s (proc %d/%d)',
      model_dir,
      MESH_SHAPE,
      jax.process_index(),
      jax.process_count(),
  )
  if jax.process_count() > 1 or any(s > 1 for s in MESH_SHAPE):
    devices = np.asarray(jax.devices(), dtype=object).reshape(tuple(MESH_SHAPE))
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
  else:
    mesh = jax.make_mesh(MESH_SHAPE, ('fsdp', 'tp'))

  actor_pyspy_done = _start_pyspy_timeout(
      'actor_load',
      int(os.environ.get('QWEN3VL_ACTOR_LOAD_PYSPY_TIMEOUT_SEC', '1200')),
  )
  try:
    _host_barrier('model_load_02_before_actor')
    model = params_lib.create_model_from_safe_tensors(
        model_dir, config, mesh=mesh, dtype=jnp.bfloat16
    )
    _block_until_ready(nnx.state(model, nnx.Param))
    logger.info('[model] actor loaded proc=%d', jax.process_index())
    _host_barrier('model_load_03_after_actor')
  finally:
    actor_pyspy_done()
  show_hbm_usage()

  # Frozen KL reference model -- loaded from the pretrained weights directly
  # (NOT through RESUME_FROM below, which only applies to the trainable
  # actor), only when KL_COEFF>0. Never synced from the actor (unlike
  # rollout_model below); mirrors grpo_learner.py's reference-model role.
  ref_model = None
  if KL_COEFF > 0:
    logger.info('[kl] loading frozen reference model (kl_coeff=%.4g)', KL_COEFF)
    _host_barrier('model_load_04_before_reference')
    ref_model = params_lib.create_model_from_safe_tensors(
        model_dir, config, mesh=mesh, dtype=jnp.bfloat16
    )
    _block_until_ready(nnx.state(ref_model, nnx.Param))
    logger.info('[model] reference loaded proc=%d', jax.process_index())
    _host_barrier('model_load_05_after_reference')
    show_hbm_usage()

  # Backward-compatible model-only warm start for old checkpoints. New
  # full-state checkpoints are restored after optimizer construction below.
  if RESUME_FROM and not RESUME_OPTIMIZER:
    if RESUME_FROM_STEP is None:
      raise RuntimeError(
          'QWEN3VL_RESUME_FROM is set but QWEN3VL_RESUME_FROM_STEP is not.'
      )
    logger.info(
        'Warm-starting model params only from %s step %d '
        '(fresh Adam moments; LR schedule offset=%d)',
        RESUME_FROM,
        RESUME_FROM_STEP,
        resume_update_count,
    )
    resume_mgr = ocp.CheckpointManager(directory=RESUME_FROM)
    abstract_params = nnx.state(model)
    restore_args = ocp.checkpoint_utils.construct_restore_args(
        target=abstract_params
    )
    restored = resume_mgr.restore(
        RESUME_FROM_STEP,
        args=ocp.args.PyTreeRestore(
            item=abstract_params, restore_args=restore_args
        ),
    )
    nnx.update(model, restored)
    resume_mgr.close()
    show_hbm_usage()

  processor = load_processor(model_dir)

  # --- Rollout adapter ---
  _temp = float(os.environ.get('QWEN3VL_TEMPERATURE', '1.0'))
  _top_p_env = os.environ.get('QWEN3VL_TOP_P', '0.95')
  _top_p = None if _top_p_env in ('', 'none', 'None') else float(_top_p_env)
  rollout_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=MAX_NEW_TOKENS,
      max_prompt_length=ROLLOUT_PROMPT_LEN,
      temperature=_temp,
      top_p=_top_p,
  )

  if ROLLOUT_ENGINE == 'vllm':
    # In-process vLLM rollout (jax 0.9.2 env). vLLM loads its own copy of the
    # model from model_dir and colocates on the trainer mesh. A v5p-64 (32
    # chips) maps naturally to DP=hosts x TP=chips-per-host, which also yields
    # the per-host *replicated* generation the multimodal prefill path needs.
    # Set DP/mesh explicitly (tunix would otherwise infer dp from tp). The
    # actor->vLLM weight sync uses the qwen3vl vllm_jax mapping (auto-resolved
    # from the model's BackendMappingMixin) + caller-side allgather in
    # VllmRollout.update_params. NOTE: needs on-hardware validation.
    from tunix.rl.rollout import vllm_rollout  # local import: jax-0.9.2 env only
    # In-process vLLM: each host runs an INDEPENDENT TP=tp engine on its LOCAL
    # chips; data-parallelism across hosts comes from the 8 separate JAX
    # processes, NOT vLLM DP. So dp=1 + local device ids — otherwise the TPU
    # worker is handed a global device index it doesn't own (KeyError in
    # tpu_worker.init_device). Mirrors the vanilla per-host replicated rollout.
    os.environ.setdefault('TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS', '1')
    tp = MESH_SHAPE[1] if len(MESH_SHAPE) > 1 else 1
    dp = int(os.environ.get('QWEN3VL_VLLM_DP', '1'))
    vllm_rollout_config = base_rollout.RolloutConfig(
        max_tokens_to_generate=MAX_NEW_TOKENS,
        max_prompt_length=ROLLOUT_PROMPT_LEN,
        temperature=_temp,
        top_p=_top_p,
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        rollout_vllm_model_version=model_dir,
        rollout_vllm_hf_config_path=model_dir,
        rollout_vllm_tpu_backend_type='jax',
        rollout_vllm_init_with_random_weights=True,
        rollout_vllm_hbm_utilization=float(
            os.environ.get('QWEN3VL_VLLM_HBM', '0.3')
        ),
        rollout_vllm_max_num_seqs=NUM_PROMPTS * NUM_GENERATIONS,
        # Must be >= the per-image multimodal token budget (vLLM rejects engine
        # init otherwise: "max_tokens_per_mm_item > max_num_batched_tokens").
        # Qwen3-VL images expand to up to ~16k tokens.
        rollout_vllm_max_num_batched_tokens=int(
            os.environ.get('QWEN3VL_VLLM_MAX_BATCHED_TOKENS', '16384')
        ),
    )
    logger.info(
        '[rollout] engine=vllm tp=%d dp=%d hbm_util=%s model_dir=%s',
        tp, dp, os.environ.get('QWEN3VL_VLLM_HBM', '0.3'), model_dir,
    )
    rollout = vllm_rollout.VllmRollout(
        model,
        processor.tokenizer,
        cache_config_or_size=ROLLOUT_CACHE_SIZE,
        mesh=mesh,
        rollout_config=vllm_rollout_config,
    )
  else:
    # Vanilla rollout (default). Intentionally local/replicated: the Qwen3-VL
    # multimodal prefill path scatters vision embeddings into hidden states;
    # doing that with the actor's hidden dim sharded over tp corrupts image
    # tokens on TPU. Keep the train actor sharded, generate per-host.
    rollout_mesh = _make_local_rollout_mesh()
    logger.info(
        'Loading local replicated rollout copy on %s (proc %d)',
        jax.local_devices()[0],
        jax.process_index(),
    )
    _host_barrier('model_load_06_before_vanilla_rollout')
    rollout_model = params_lib.create_model_from_safe_tensors(
        model_dir, config, mesh=rollout_mesh, dtype=jnp.bfloat16
    )
    _block_until_ready(nnx.state(rollout_model, nnx.Param))
    logger.info('[model] vanilla rollout copy loaded proc=%d', jax.process_index())
    _host_barrier('model_load_07_after_vanilla_rollout')
    rollout = qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(
        model=rollout_model,
        processor=processor,
        cache_config_or_size=ROLLOUT_CACHE_SIZE,
    )

  # --- Optimizer (constructed and sharded inside the mesh) ---
  # For a model-only warm start, offset the LR schedule by the number of
  # optimizer updates that happened before the checkpoint. For a full-state
  # resume, the restored Optax state already contains the schedule counter.
  schedule_offset = 0 if RESUME_OPTIMIZER else resume_update_count
  if LR_WARMUP_STEPS > 0:
    # Linear 0 -> LEARNING_RATE over LR_WARMUP_STEPS optimizer-update calls,
    # then flat. optax.linear_schedule/join_schedules are long-standing
    # stable APIs (safer than newer warmup helpers that may not exist in
    # this pinned optax version).
    base_lr_schedule = optax.join_schedules(
        schedules=[
            optax.linear_schedule(
                init_value=0.0,
                end_value=LEARNING_RATE,
                transition_steps=LR_WARMUP_STEPS,
            ),
            optax.linear_schedule(
                init_value=LEARNING_RATE,
                end_value=LEARNING_RATE,
                transition_steps=1,
            ),
        ],
        boundaries=[LR_WARMUP_STEPS],
    )
    optimizer_lr_schedule = lambda count: base_lr_schedule(
        count + schedule_offset
    )
    logger.info(
        '[optim] lr warmup: linear 0 -> %.3g over %d optimizer updates, '
        'then flat; schedule_offset=%d',
        LEARNING_RATE,
        LR_WARMUP_STEPS,
        schedule_offset,
    )
    inner_tx = optax.adamw(optimizer_lr_schedule)
    lr_fn = base_lr_schedule
  else:
    inner_tx = optax.adamw(LEARNING_RATE)
    lr_fn = lambda _count: LEARNING_RATE
  if GRAD_CLIP > 0:
    # MultiSteps wraps this transformation below, so clipping happens after
    # gradient accumulation and before AdamW.
    inner_tx = optax.chain(
        optax.clip_by_global_norm(GRAD_CLIP), inner_tx
    )
    logger.info('[optim] grad clip_by_global_norm=%.3g, lr=%.3g',
                GRAD_CLIP, LEARNING_RATE)
  if GRAD_ACCUM_STEPS > 1:
    tx = optax.MultiSteps(
        inner_tx,
        every_k_schedule=GRAD_ACCUM_STEPS,
        use_grad_mean=True,
    )
    logger.info(
        '[optim] accumulating %d global microbatches per optimizer update',
        GRAD_ACCUM_STEPS,
    )
  else:
    tx = inner_tx
  with mesh:
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    _shard_optimizer_state(optimizer, mesh)

  # New checkpoints contain model + optimizer + total_updates. Restoring the
  # optimizer state preserves Adam moments, MultiSteps accumulation state,
  # and the LR schedule counter exactly.
  total_updates = resume_update_count if not RESUME_OPTIMIZER else 0
  if RESUME_FROM and RESUME_OPTIMIZER:
    if RESUME_FROM_STEP is None:
      raise RuntimeError(
          'QWEN3VL_RESUME_FROM is set but QWEN3VL_RESUME_FROM_STEP is not.'
      )
    logger.info(
        'Resuming full train state from %s step %d',
        RESUME_FROM,
        RESUME_FROM_STEP,
    )
    resume_mgr = ocp.CheckpointManager(directory=RESUME_FROM)
    abstract_train_state = {
        'model': nnx.state(model, nnx.Param),
        'optimizer': nnx.state(optimizer, nnx.optimizer.OptState),
        'total_updates': np.asarray(0, dtype=np.int64),
    }
    restore_args = ocp.checkpoint_utils.construct_restore_args(
        target=abstract_train_state
    )
    restored = resume_mgr.restore(
        RESUME_FROM_STEP,
        args=ocp.args.PyTreeRestore(
            item=abstract_train_state,
            restore_args=restore_args,
        ),
    )
    nnx.update(model, restored['model'])
    nnx.update(optimizer, restored['optimizer'])
    total_updates = int(np.asarray(restored['total_updates']))
    resume_mgr.close()
    logger.info('[resume] restored total_updates=%d', total_updates)
    show_hbm_usage()

  # The rollout copy is loaded from pretrained weights, so synchronize it
  # after either model-only or full-state restoration.
  if RESUME_FROM:
    actor_params = nnx.state(model, nnx.Param)
    _block_until_ready(actor_params)
    rollout.sync_from_actor(actor_params)
    if ROLLOUT_ENGINE != 'vllm':
      _block_until_ready(nnx.state(rollout_model, nnx.Param))

  # --- Dataset ---
  data_iter = iter(create_dataset())
  fixed_batch: list[dict[str, Any]] | None = None
  if OVERFIT:
    fixed_batch = [next(data_iter) for _ in range(NUM_PROMPTS)]
    logger.info(
        '[overfit] captured %d fixed prompts; will reuse for every step',
        len(fixed_batch),
    )

  # --- Checkpoint manager (process-0 writes; others participate in collective save) ---
  ckpt_mgr = ocp.CheckpointManager(
      directory=CKPT_DIR,
      options=ocp.CheckpointManagerOptions(
          save_interval_steps=CKPT_EVERY_N_STEPS,
          max_to_keep=CKPT_MAX_TO_KEEP,
      ),
  )

  _validate_wandb_append_only_resume(start_step)

  # --- wandb (process 0 only; every host still computes metrics when enabled) ---
  wandb = None
  if WANDB_ENABLED and is_primary:
    import wandb as _wandb
    wandb = _wandb
    wandb.init(
        project=os.environ.get('WANDB_PROJECT', 'qwen3vl-grpo-verify'),
        entity=os.environ.get('WANDB_ENTITY') or None,
        name=WANDB_RUN_NAME,
        id=WANDB_RUN_ID,
        resume=WANDB_RESUME if WANDB_RUN_ID else None,
        config={
            'model_size': MODEL_SIZE, 'lr': LEARNING_RATE,
            'grad_clip': GRAD_CLIP, 'lr_warmup_steps': LR_WARMUP_STEPS,
            'grad_accum_steps': GRAD_ACCUM_STEPS,
            'clip_eps_low': CLIP_EPS_LOW, 'clip_eps_high': CLIP_EPS_HIGH,
            'kl_coeff': KL_COEFF, 'num_prompts': NUM_PROMPTS,
            'num_generations': NUM_GENERATIONS, 'max_steps': MAX_STEPS,
            'mini_batch_size': os.environ.get('QWEN3VL_MINI_BATCH_SIZE'),
            'optimizer_updates_per_outer_step': optimizer_updates_per_outer_step,
            'format_reward_weight': FORMAT_REWARD_WEIGHT,
            'max_new_tokens': MAX_NEW_TOKENS, 'overfit': OVERFIT,
            'rollout_fsdp': ROLLOUT_FSDP,
        },
    )
    wandb.define_metric('trainer_step')
    wandb.define_metric('*', step_metric='trainer_step')
    try:
      with open(os.path.join(CKPT_DIR, WANDB_RUN_ID_FILENAME), 'w') as f:
        f.write(f'{wandb.run.id}\n')
    except OSError as e:
      logger.warning('[wandb] failed to save run id in %s: %s', CKPT_DIR, e)
    logger.info('[wandb] logging to project=%s name=%s id=%s resume=%s',
                os.environ.get('WANDB_PROJECT', 'qwen3vl-grpo-verify'),
                WANDB_RUN_NAME,
                wandb.run.id if wandb.run is not None else WANDB_RUN_ID,
                WANDB_RESUME if WANDB_RUN_ID else None)
  # Continue the outer step counter from the checkpoint. total_updates was
  # either restored from the full train state or initialized from the explicit
  # model-only resume offset above.
  if start_step:
    logger.info(
        '[resume] continuing from step %d -> %d; total_updates=%d',
        start_step,
        MAX_STEPS,
        total_updates,
    )

  for step in range(start_step + 1, MAX_STEPS + 1):
    # 1. Sample NUM_PROMPTS prompts on each process (or reuse the fixed
    # batch when running in overfit mode).
    if fixed_batch is not None:
      batch = fixed_batch
    else:
      batch = [next(data_iter) for _ in range(NUM_PROMPTS)]

    # 2. Tile to NUM_GENERATIONS per prompt.
    questions = [b['question'] for b in batch for _ in range(NUM_GENERATIONS)]
    images = [b['image'] for b in batch for _ in range(NUM_GENERATIONS)]
    labels = [b['label'] for b in batch for _ in range(NUM_GENERATIONS)]
    prompt_strs = [_apply_chat_template(processor, q) for q in questions]

    # 3. Rollout. Vary the seed per step so we actually explore — without
    # this the sampler is deterministic and overfit mode (fixed prompts)
    # would loop at the same completions forever.
    rollout_config.seed = step
    logger.info('[step %d] rolling out %d completions', step, len(prompt_strs))
    _t_roll = time.perf_counter()
    stop_rollout_heartbeat = _start_rollout_heartbeat(step)
    try:
      rollout_out = _generate_in_chunks(
          rollout, prompt_strs, images, rollout_config, ROLLOUT_SPLITS, step
      )
    finally:
      stop_rollout_heartbeat()
    logger.info(
      '[step %d] before rollout drain proc=%d/%d',
      step,
      jax.process_index(),
      jax.process_count(),
    )

    _block_until_ready({
      'tokens': rollout_out.tokens,
      'prompt_tokens': rollout_out.left_padded_prompt_tokens,
    })
    local_rollout_sec = time.perf_counter() - _t_roll

    logger.info(
        '[step %d] local rollout complete sec=%.2f proc=%d/%d',
        step,
        local_rollout_sec,
        jax.process_index(),
        jax.process_count(),
    )


    _post_rollout_barrier(step)
    
    logger.info(
        '[step %d] all hosts completed rollout; local_rollout_sec=%.2f',
        step,
        local_rollout_sec,
    )
    # 3b. One-time cluster-wide assertion that every host padded the
    # prompt to the same forced length. The Phase 4 silent-death failure
    # mode was per-process prompt-length divergence → different compiled
    # decode graphs → the run hangs ~7 min in with no traceback. This
    # check makes the regression loud at step 1 instead of silent later.
    if step == 1:
      local_len = jnp.asarray(rollout_out.prompt_seq_len, dtype=jnp.int32)
      all_lens = multihost_utils.process_allgather(local_len)
      all_lens_np = np.asarray(all_lens)
      if not np.all(all_lens_np == ROLLOUT_PROMPT_LEN):
        raise RuntimeError(
            f'prompt_seq_len mismatch across hosts: got {all_lens_np.tolist()},'
            f' expected {ROLLOUT_PROMPT_LEN}. Sampler is no longer respecting'
            ' forced_prompt_length — multi-host SPMD will silent-die.'
        )
      logger.info(
          '[step 1] prompt_seq_len OK across %d hosts: %d',
          int(all_lens_np.size),
          ROLLOUT_PROMPT_LEN,
      )

    # 4. Score. Keep the answer reward at its native scale and apply the
    # configurable weight to the format reward contribution.
    answer_rewards = np.array(
        chartqa_reward.check_answer(
            prompts=questions,
            completions=rollout_out.text,
            label=labels,
        ),
        dtype=np.float32,
    )
    raw_format_rewards = np.array(
        chartqa_reward.check_format(
            prompts=questions, completions=rollout_out.text
        ),
        dtype=np.float32,
    )
    if step == start_step + 1 and is_primary:
      logger.info(
          '[reward] raw_format_unique=%s format_reward_weight=%.4g',
          np.unique(raw_format_rewards).tolist(),
          FORMAT_REWARD_WEIGHT,
      )
    format_rewards = FORMAT_REWARD_WEIGHT * raw_format_rewards
    rewards = answer_rewards + format_rewards

    _dump_step_samples(
        step,
        batch,
        prompt_strs,
        rollout_out.text,
        answer_rewards,
        format_rewards,
        rewards,
    )

    # Diagnostic: show what the model actually produced for the first
    # completion so we can tell empty/truncated/no-format apart.
    if is_primary:
      _first = rollout_out.text[0] if rollout_out.text else ''
      logger.info(
          '[step %d] completion[0] len=%d label=%r ans_r=%.2f fmt_r=%.2f'
          ' text=%r',
          step,
          len(_first),
          labels[0],
          float(answer_rewards[0]),
          float(format_rewards[0]),
          _first[:300],
      )

    # 5. Group-relative advantages: (r - mean) / (std + eps).
    grouped = rewards.reshape(NUM_PROMPTS, NUM_GENERATIONS)
    mean = grouped.mean(axis=-1, keepdims=True)
    std = grouped.std(axis=-1, ddof=1, keepdims=True)
    advantages_np = ((grouped - mean) / (std + 1e-4)).reshape(-1)

    logger.info(
        '[step %d] rewards mean=%.3f min=%.3f max=%.3f advantages |range|=[%.3f, %.3f]',
        step,
        float(rewards.mean()),
        float(rewards.min()),
        float(rewards.max()),
        float(advantages_np.min()),
        float(advantages_np.max()),
    )

    # 6. Split the local tiled batch into NUM_SPLITS contiguous mini-batch
    # chunks and build one set of training inputs (prompt + completion
    # conversations) per chunk. Each chunk gets its own encode_messages call
    # -- vision_grid bakes cu_seqlens/position data jointly over its batch,
    # so a pre-built EncodedBatch can't be sliced after the fact.
    mini_bs = local_batch_size // NUM_SPLITS
    chunks = []
    for i in range(NUM_SPLITS):
      lo, hi = i * mini_bs, (i + 1) * mini_bs
      conversations = []
      for q, img, comp in zip(
          questions[lo:hi], images[lo:hi], rollout_out.text[lo:hi]
      ):
        conversations.append([
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {
                'role': 'user',
                'content': [
                    {'type': 'image', 'image': img},
                    {'type': 'text', 'text': q},
                ],
            },
            {'role': 'assistant', 'content': comp},
        ])
      encoded = encode_messages(
          processor,
          conversations,
          loss_roles={'assistant'},
          vcfg=config.vision_config,
          max_seq_len=MAX_SEQ_LEN,
          padding='max_length',
          truncation=True,
      )
      chunks.append({
          'encoded': encoded,
          'advantages': jnp.array(advantages_np[lo:hi], dtype=jnp.float32),
      })

    # 6b. Old-policy (and reference-policy) logps -- computed ONCE per
    # chunk, before any gradient update this step, using the pre-update
    # actor params. Skipped entirely when clipping is disabled (matches
    # today's zero-extra-forward-pass cost).
    if CLIP_EPS_LOW is not None:
      with mesh:
        for c in chunks:
          e = c['encoded']
          logps_kwargs = dict(
              input_tokens=jnp.array(e.input_tokens),
              positions=jnp.array(e.positions),
              pixel_values=jnp.array(e.pixel_values, dtype=jnp.bfloat16),
              vision_grid=e.vision_grid,
              padding_mask=jnp.array(e.input_mask).astype(jnp.bool_),
          )
          c['old_logps'] = _logps_step(model, **logps_kwargs)
          c['ref_logps'] = (
              _logps_step(ref_model, **logps_kwargs)
              if ref_model is not None
              else None
          )

    # 7. Sequential mini-batch gradient updates, all from this one rollout
    # (jitted, optimizer donated in place). With MultiSteps, optimizer.update
    # is called for every microbatch but parameters/LR/Adam state advance only
    # once every GRAD_ACCUM_STEPS calls.
    last_loss = None
    last_lr = float(lr_fn(total_updates))
    chunk_metrics = [] if WANDB_ENABLED else None  # (aux, grad_norm) per chunk
    resp_lens = [] if WANDB_ENABLED else None       # completion tokens per sample
    with mesh:
      for chunk_idx, c in enumerate(chunks):
        e = c['encoded']
        common_kwargs = dict(
            input_tokens=jnp.array(e.input_tokens),
            positions=jnp.array(e.positions),
            pixel_values=jnp.array(e.pixel_values, dtype=jnp.bfloat16),
            vision_grid=e.vision_grid,
            padding_mask=jnp.array(e.input_mask).astype(jnp.bool_),
            completion_mask=jnp.array(e.completion_mask),
            advantages=c['advantages'],
        )
        # Pre-update policy entropy in a separate no-grad forward, pulled to
        # host BEFORE the train step so its full-vocab buffers free first (the
        # two big forwards must not coexist -- see _entropy_step).
        ent_stats = None
        if WANDB_ENABLED:
          em, emin, emax = _entropy_step(
              model,
              input_tokens=common_kwargs['input_tokens'],
              positions=common_kwargs['positions'],
              pixel_values=common_kwargs['pixel_values'],
              vision_grid=common_kwargs['vision_grid'],
              padding_mask=common_kwargs['padding_mask'],
              completion_mask=common_kwargs['completion_mask'],
          )
          ent_stats = (float(em), float(emin), float(emax))
        if CLIP_EPS_LOW is not None:
          last_loss, aux, gnorm = _train_step(
              model,
              optimizer,
              **common_kwargs,
              old_per_token_logps=c['old_logps'],
              ref_per_token_logps=c['ref_logps'],
              clip_eps_low=CLIP_EPS_LOW,
              clip_eps_high=CLIP_EPS_HIGH,
              kl_coeff=KL_COEFF,
              log_metrics=WANDB_ENABLED,
          )
        else:
          last_loss, aux, gnorm = _train_step(
              model, optimizer, **common_kwargs, log_metrics=WANDB_ENABLED)
        if (chunk_idx + 1) % GRAD_ACCUM_STEPS == 0:
          # The inner AdamW transformation uses the LR corresponding to the
          # current real optimizer-update count, then increments its state.
          last_lr = float(lr_fn(total_updates))
          total_updates += 1
        if WANDB_ENABLED:
          aux_h = {k: float(v) for k, v in aux.items()}
          aux_h['entropy_mean'], aux_h['entropy_min'], aux_h['entropy_max'] = (
              ent_stats)
          chunk_metrics.append((aux_h, float(gnorm)))
          resp_lens.append(np.asarray(e.completion_mask).sum(axis=1))
    actor_params = nnx.state(model, nnx.Param)

    # Ensure the global-mesh training update has completed before starting
    # a copy into the local rollout mesh.
    logger.info('[step %d] syncing rollout weights', step)
    _block_until_ready(actor_params)
    rollout.sync_from_actor(actor_params)

    # Ensure rollout weights are ready before the next generation step.
    logger.info('[step %d] draining train work', step)
    if ROLLOUT_ENGINE != 'vllm':
      _block_until_ready(nnx.state(rollout_model, nnx.Param))
    logger.info('[step %d] loss=%.4f', step, float(last_loss))
    if WANDB_ENABLED and is_primary and wandb is not None:
      if RESUME_FROM and step <= start_step:
        raise RuntimeError(
            f'Refusing to log W&B step {step} during resume from step '
            f'{start_step}; this would overwrite old history.'
        )
      _log_wandb_step(
          wandb, step, rewards, answer_rewards, format_rewards,
          advantages_np, std, chunk_metrics, resp_lens,
          float(last_loss), last_lr)
      try:
        _write_int_file(CKPT_DIR, WANDB_LOGGED_UNTIL_FILENAME, step)
      except OSError as e:
        logger.warning(
            '[wandb] failed to save logged-step watermark in %s: %s',
            CKPT_DIR,
            e,
        )

    # 7b. Characterize peak HBM after step 1 (rollout + train step both
    # done) so we know our margin to OOM. Cheap; one-shot.
    if step == 1:
      show_hbm_usage()

    # Save checkpoint at the configured cadence, plus always save the last
    # step even when MAX_STEPS is not a multiple of the cadence.
    should_save_ckpt = step % CKPT_EVERY_N_STEPS == 0 or step == MAX_STEPS
    if should_save_ckpt:
      force_ckpt_save = step == MAX_STEPS and step % CKPT_EVERY_N_STEPS != 0
      logger.info('[step %d] saving checkpoint', step)
      ckpt_mgr.save(
          step,
          args=ocp.args.PyTreeSave(item={
              'model': nnx.state(model, nnx.Param),
              'optimizer': nnx.state(optimizer, nnx.optimizer.OptState),
              'total_updates': np.asarray(total_updates, dtype=np.int64),
          }),
          force=force_ckpt_save,
      )
      ckpt_mgr.wait_until_finished()

  ckpt_mgr.close()
  if wandb is not None:
    wandb.finish()
  logger.info('GRPO smoke complete. Checkpoints in %s', CKPT_DIR)


if __name__ == '__main__' and '__file__' in globals():
  main()
