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

This is **not** vLLM data-parallelism. Each host runs an **independent**
`TP=CHIPS_PER_HOST` vLLM engine on its **local** chips (`dp=1`); the
data-parallelism across the slice is the `NUM_WORKERS` separate JAX processes —
exactly mirroring the vanilla per-host replicated rollout. The launcher
therefore sets:

- `TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1` — otherwise the TPU worker is handed a
  *global* device index it doesn't own → `KeyError` in `tpu_worker.init_device`.
- `tensor_parallel_size = CHIPS_PER_HOST`, `data_parallel_size = 1`.

Weight sync each step: the FSDP-sharded actor params are gathered
(`process_allgather`, tiled) then pushed into vLLM via
`transfer_state_with_mappings` using `BACKEND_MAPPINGS['vllm_jax']` (defined in
`qwen3vl/mapping_vllm_jax.py` — it maps tunix nnx params →
tpu-inference flat state, including the vision patch-embed `Conv3D` reshape).

## vLLM-specific tunables

| Var | Default | Meaning |
|---|---|---|
| `QWEN3VL_VLLM_HBM` | `0.3` | HBM fraction for vLLM's paged KV. **Lower to ~0.15 if the train step OOMs** (the actor + gradient program also need HBM). |
| `QWEN3VL_VLLM_MAX_BATCHED_TOKENS` | `16384` | token budget; must exceed the per-image multimodal expansion (~16k tokens for one Qwen3-VL image) or vLLM rejects the batch. |

All other knobs are shared with pipeline B — see
[`03-rl-vanilla.md`](03-rl-vanilla.md) and [`grpo_launch.sh`](../scripts/grpo_launch.sh).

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
| `KeyError: <n>` in `tpu_worker.init_device` | `TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1` + `dp=1` (launcher sets these). |
| `max_tokens_per_mm_item > max_num_batched_tokens` | raise `QWEN3VL_VLLM_MAX_BATCHED_TOKENS` (≥16384). |
| OOM at train step (vLLM fit, gradient didn't) | lower `QWEN3VL_VLLM_HBM` (0.3 → 0.15). |
| `JAX does not support per-request seed` | known TPU constraint; the rollout passes `seed=None`. |
| `has no sync_from_actor` / weight-sync crash | stale `vendor/tunix` checkout — pinned to the `setup-repo-extraction` branch; `git submodule update --init --recursive` to refresh. |
| Incoherent completions but reward moves | check the `vllm_jax` mapping is loaded (`BACKEND_MAPPINGS['vllm_jax']` import in `qwen3vl/__init__.py`). |

---

Back to [`README`](../README.md).
