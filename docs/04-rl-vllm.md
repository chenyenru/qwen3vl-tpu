# 04 — Pipeline C: GRPO RL with the in-process vLLM rollout

Same GRPO training as pipeline B, but the rollout (the generate step) is served
by an **in-process vLLM engine** instead of the pure-JAX decode loop. ~2.7×
faster rollouts and it fits larger group sizes. The actor's weights are synced
into vLLM every step via the `qwen3vl` `vllm_jax` weight mapping.

## Prerequisites

- Everything in [`03-rl-vanilla.md`](03-rl-vanilla.md)'s prerequisites — **same
  unified env**, no extra setup. (vLLM is already in `$VENV`.)

## Run it

```bash
bash scripts/run_rl_vllm.sh           # 4-step smoke (defaults)
```

Reproduce the overfit reward-climb on vLLM (the verified 8B result):

```bash
QWEN3VL_MODEL_SIZE=8b \
QWEN3VL_OVERFIT=1 \
QWEN3VL_LR=3e-6 \
QWEN3VL_GRAD_CLIP=1.0 \
QWEN3VL_NUM_PROMPTS=2 \
QWEN3VL_NUM_GENERATIONS=4 \
QWEN3VL_MAX_STEPS=30 \
QWEN3VL_VLLM_HBM=0.15 \
RUN_NAME=qwen3vl_8b_chartqa_overfit_vllm \
  bash scripts/run_rl_vllm.sh
```

Reward mean climbs `0.625 → 0.875 → 1.000` (by step 3) and holds through step 30
— a coherent `<answer>…</answer>` completion (ans_r=1.0) confirms the
actor→vLLM weight sync is correct. Curve:
[`results/overfit_8b_vllm_reward_curve.png`](results/overfit_8b_vllm_reward_curve.png).

## How the vLLM rollout is wired (the important architecture note)

Multi-host GRPO uses one global `DP=NUM_WORKERS, TP=CHIPS_PER_HOST` vLLM mesh.
Every JAX controller receives the same host-ordered global prompt/image batch,
executes the same global vLLM schedule, and returns only its process-local
rows. This is required because the rollout and actor share one distributed
PJRT runtime: independent host-local engines advance launch IDs differently
and can hang when execution returns to the actor's global FSDP collectives.

The `run_rl_vllm.sh` wrapper therefore enables
`QWEN3VL_VLLM_GLOBAL_MESH=1`. The runtime fails closed if a multi-host vLLM
run attempts to use local engines.

Weight sync each step reshards the actor's global FSDP state directly into
vLLM via `transfer_state_with_mappings` and
`BACKEND_MAPPINGS['vllm_jax']` (defined in
`qwen3vl/mapping_vllm_jax.py`; it maps Tunix nnx params to tpu-inference flat
state, including the vision patch-embed `Conv3D` reshape). It does not first
replicate the full 8B state into every host.

Qwen3-VL's current vision encoder still has literal tensor batch `B=1`.
Multiple images are concatenated along the vision sequence and separated by
segment IDs. Vision attention is consequently replicated over vLLM's DP axis
while its heads remain TP-sharded. This is correct but leaves a rollout
throughput optimization opportunity.

## vLLM-specific tunables

| Var | Default | Meaning |
|---|---|---|
| `QWEN3VL_VLLM_HBM` | `0.3` | HBM fraction for vLLM's paged KV. **Lower to ~0.15 if the train step OOMs** (the actor + gradient program also need HBM). |
| `QWEN3VL_VLLM_MAX_BATCHED_TOKENS` | `16384` | Scheduler token budget. It must cover the configured prompt and multimodal prefill shape. With fixed 512×512 images and matching `mm_processor_kwargs.max_pixels`, `4096` is verified. |
| `QWEN3VL_VLLM_GLOBAL_MESH` | `1` in `run_rl_vllm.sh` | Required for multi-host GRPO; uses one global DP/TP rollout mesh. |

All other knobs are shared with pipeline B — see
[`03-rl-vanilla.md`](03-rl-vanilla.md) and [`grpo_launch.sh`](../scripts/grpo_launch.sh).

For long generations, set `QWEN3VL_MAX_SEQ_LEN` and
`QWEN3VL_ROLLOUT_CACHE_SIZE` to at least
`QWEN3VL_ROLLOUT_PROMPT_LEN + QWEN3VL_MAX_NEW_TOKENS`, and enable actor
training buckets with `QWEN3VL_TRAIN_SEQ_LEN_BUCKETS=auto`. The rollout cache
still reserves the configured maximum, but each completion training
micro-batch uses the smallest bucket that fits its actual generated length.
The bucket decision is coordinated across hosts before global FSDP execution,
so all hosts retain identical non-batch shapes. Omitting the variable preserves
the legacy behavior of padding every actor trajectory to
`QWEN3VL_MAX_SEQ_LEN`.

## vanilla vs vLLM — when to use which

| | vanilla (B) | vLLM (C) |
|---|---|---|
| Rollout speed (8B, G=4, warmed) | ~2.5 s | **~0.9 s (≈2.7× faster)** |
| Cold rollout compile | ~51 s | ~12 s |
| Group size G=8 | OOM'd | fits (paged KV) |
| Moving parts | fewest | vLLM engine + weight sync |

Full table: [`results/timing_vanilla_vs_vllm.md`](results/timing_vanilla_vs_vllm.md).
Use vLLM when rollout time dominates or you want larger G; vanilla is the
fallback with the fewest moving parts.

## When X fails, check Y

| Symptom | Check |
|---|---|
| Multi-host runtime rejects local vLLM engines | Launch through `run_rl_vllm.sh` or set `QWEN3VL_VLLM_GLOBAL_MESH=1`. |
| `KeyError: <n>` in `tpu_worker.init_device` | Check that the global-mesh tpu-inference patches are present on every worker. |
| `max_tokens_per_mm_item > max_num_batched_tokens` | Align `QWEN3VL_MAX_IMAGE_SIZE` with the real preprocessing bound, then raise `QWEN3VL_VLLM_MAX_BATCHED_TOKENS` if the resulting prefill still exceeds it. |
| OOM at train step (vLLM fit, gradient didn't) | lower `QWEN3VL_VLLM_HBM` (0.3 → 0.15). |
| `JAX does not support per-request seed` | known TPU constraint; the rollout passes `seed=None`. |
| `has no sync_from_actor` / weight-sync crash | stale `vendor/tunix` checkout — pinned to the `setup-repo-extraction` branch; `git submodule update --init --recursive` to refresh. |
| Incoherent completions but reward moves | check the `vllm_jax` mapping is loaded (`BACKEND_MAPPINGS['vllm_jax']` import in `qwen3vl/__init__.py`). |

---

Back to [`README`](../README.md).
