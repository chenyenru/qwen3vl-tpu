# qwen3vl-tpu — Qwen3-VL on TPU: inference, RL, eval, reproducible

Run **Qwen3-VL** on a multi-host Google Cloud TPU four ways, from one clone and
one config file:

| # | Pipeline | What it does | Headline result |
|---|---|---|---|
| **A** | **Inference** | vLLM multimodal serving via the `tpu-inference` JAX backend | Correct image captions, TP=4 + Ray across the slice |
| **B** | **RL — vanilla rollout** | Multi-host GRPO on ChartQA; pure-JAX rollout | Overfit reward climb **0.375 → 1.0**, held |
| **C** | **RL — vLLM rollout** | Same GRPO; in-process vLLM rollout + live weight sync | **8B** overfit **0.625 → 1.0**; rollout **≈2.7× faster** than vanilla |
| **D** | **Eval** | Qwen3-VL benchmarks via `tpu-vero-eval` (a `lmms-eval` fork), sharded across the slice | Full ChartQA (2500 examples) in **~26 min** vs. ~1.5-2h single-host |

> ### One environment runs all four
> No juggling Python envs. A single `uv` venv (jax 0.9.2, with vLLM +
> tpu-inference + tunix + this repo's own `qwen3vl` package + tpu-vero-eval)
> serves inference, both RL rollout engines, and eval. Build it once with
> `scripts/setup_env.sh`. Details: [`docs/ENVIRONMENTS.md`](docs/ENVIRONMENTS.md).

Built and verified on a **TPU v5p-64** (8 hosts × 4 chips). Parameterized for any
same-shape multi-host slice.

---

## Quickstart (5 steps)

```bash
# 1. Clone (with submodules) and configure (edit YOUR TPU name, zone, bucket, model)
export EDITOR=code
git clone --recurse-submodules git@github.com:chenyenru/qwen3vl-tpu.git && cd qwen3vl-tpu
cp config.example.sh config.sh && $EDITOR config.sh

# 2. Build the one env on every worker (pulls the pinned submodules + builds the venv)
bash scripts/setup_env.sh

# 3. Get the model: HuggingFace -> your bucket -> every worker's local disk
bash scripts/00_download_model.sh
bash scripts/01_stage_model.sh

# 4. Run a pipeline -------------------------------------------------------
#    A) inference
bash scripts/start_ray_cluster.sh && bash scripts/run_inference.sh
#    B) GRPO, vanilla rollout (4-step smoke)
bash scripts/run_rl_vanilla.sh
#    C) GRPO, vLLM rollout (4-step smoke)
bash scripts/run_rl_vllm.sh
#    D) eval (smoke)
LIMIT=16 TASKS=chartqa_qwen3vl_zs SHARDED=1 bash scripts/run_eval.sh

# 5. Reproduce the overfit reward-climb (vLLM, 8B)
QWEN3VL_OVERFIT=1 QWEN3VL_LR=3e-6 QWEN3VL_GRAD_CLIP=1.0 \
  QWEN3VL_MAX_STEPS=30 QWEN3VL_MODEL_SIZE=8b QWEN3VL_VLLM_HBM=0.15 \
  bash scripts/run_rl_vllm.sh
```

Prerequisites (gcloud, SSH-to-all-workers, a writable GCS bucket, a gcsfuse
mount) are in [`docs/00-prerequisites.md`](docs/00-prerequisites.md).

---

## The RL result

GRPO drives a tiny fixed batch to reward 1.0 and *holds* it (when every
completion in a group is correct, GRPO's within-group advantages go to 0 and the
policy freezes at the optimum — the flat 1.0 is the signal of a learned policy):

![vLLM 8B overfit reward curve](docs/results/overfit_8b_vllm_reward_curve.png)

And the in-process vLLM rollout is **≈2.7× faster** per rollout than the pure-JAX
one (more at longer generations), and fits group sizes that OOM the vanilla path
— full numbers in [`docs/results/timing_vanilla_vs_vllm.md`](docs/results/timing_vanilla_vs_vllm.md).

---

## Documentation

| Doc | For |
|---|---|
| [`docs/00-prerequisites.md`](docs/00-prerequisites.md) | Slice, gcloud, bucket, gcsfuse, `config.sh` |
| [`docs/01-download-model.md`](docs/01-download-model.md) | HF download → bucket → workers (+ "is there a JAX conversion?" — no) |
| [`docs/02-inference.md`](docs/02-inference.md) | Pipeline A — inference |
| [`docs/03-rl-vanilla.md`](docs/03-rl-vanilla.md) | Pipeline B — vanilla-rollout GRPO (+ SPMD pitfalls) |
| [`docs/04-rl-vllm.md`](docs/04-rl-vllm.md) | Pipeline C — vLLM-rollout GRPO |
| [`docs/ENVIRONMENTS.md`](docs/ENVIRONMENTS.md) | The one env (+ legacy envs, provenance) |
| [`docs/results/`](docs/results/) | Evidence: reward curves, timing, sample output |
| [`AGENTS_README.md`](AGENTS_README.md) | A terse checklist for AI agents setting someone up |

## How this repo is organized

Unlike its predecessor (`vlm-tpu`), this **is** a code repo, not just a
runbook: the GRPO trainer, Qwen3-VL model, and vLLM weight-mapping code live
here in [`qwen3vl/`](qwen3vl/) as code you own and edit directly. The three
serving/training frameworks it builds on are pinned **git submodules** under
[`vendor/`](vendor/), each receiving only the patches needed to support them
— not further active development:

| Submodule | Branch @ pin | Role |
|---|---|---|
| [`vendor/tunix`](vendor/tunix) → [`CLRT19/tunix`](https://github.com/CLRT19/tunix) | `setup-repo-extraction` | GRPO framework: rollout base classes, weight-sync plumbing, trainer — the qwen3vl-specific model/trainer code that used to live here now lives in this repo's `qwen3vl/` |
| [`vendor/tpu-inference`](vendor/tpu-inference) → [`CLRT19/tpu-inference`](https://github.com/CLRT19/tpu-inference) | `qwen3-inference` | Dense Qwen3-VL model (PR #1522) + v5p fixes; vLLM's JAX backend |
| [`vendor/vllm`](vendor/vllm) → [`chenyenru/vllm`](https://github.com/chenyenru/vllm) | `tpu-local-requirements` | vLLM (TPU target) |
| [`vendor/tpu-vero-eval`](vendor/tpu-vero-eval) → [`chenyenru/tpu-vero-eval`](https://github.com/chenyenru/tpu-vero-eval) | `main` | Eval harness (fork of `lmms-eval`), TPU/Qwen3-VL specialized |

Pins are exact commits (see `.gitmodules` / `git submodule status`), so
updates upstream won't move your build. Bump one deliberately:
```bash
cd vendor/<name> && git checkout <ref> && cd ../.. && git add vendor/<name> && git commit
```

```
config.example.sh   # copy to config.sh; the ONE place you set paths/TPU/bucket
qwen3vl/             # GRPO trainer, Qwen3-VL model, vLLM weight mapping — your code
vendor/              # git submodules: vllm, tpu-inference, tunix, tpu-vero-eval
scripts/             # download, stage, setup_env, ray, run_{inference,rl_vanilla,rl_vllm,eval}
docs/                # prerequisites, per-pipeline guides, ENVIRONMENTS, results/
env/                 # frozen requirements (the unified env + 2 legacy freezes)
```

## Notes

- **No offline "convert to JAX" step** — the trainer and server load HF
  `.safetensors` directly and shard onto the mesh at JIT time. See
  [`docs/01-download-model.md`](docs/01-download-model.md).
- **Multi-host only** — a v5p-64 is one SPMD slice; every pipeline fans out to
  all hosts. The MoE Qwen3-VL variant is out of scope (dense path only).
- **`jobman`** (a separate TPU job-queue tool) can also drive this repo's
  eval pipeline directly — its queue tasks clone `tpu-vero-eval` independently
  for automated/preemptible runs, rather than through this repo's
  `vendor/tpu-vero-eval` submodule.
