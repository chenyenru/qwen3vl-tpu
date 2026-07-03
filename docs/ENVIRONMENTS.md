# Environments

This project runs on **one** Python environment. Earlier in development there
were three (an inference-only env and a training-only env on different JAX
versions); we converged on a single **unified** env that runs all four
pipelines (inference, vanilla-rollout GRPO, vLLM-rollout GRPO, and eval). The
legacy envs are preserved at the bottom for provenance and as a rollback
target — **you do not need them.**

---

## The one environment — `qwen3vl-grpo-vllm` (jax 0.9.2)

| | |
|---|---|
| **Path** | `$VENV` (default `~/.venvs/qwen3vl-grpo-vllm`) |
| **Manager** | `uv` venv, CPython 3.12 |
| **Core pins** | `jax==0.9.2  jaxlib==0.9.2  libtpu==0.0.39  flax==0.12.4` |
| **Stack** | `vllm==0.19.1rc1.dev321+g6dc949140.tpu` (editable, `vendor/vllm`) · `tpu_inference` (editable, `vendor/tpu-inference`) · `tunix` (editable, `vendor/tunix`) · `qwen3vl` (editable, this repo) · `lmms_eval` (editable, `vendor/tpu-vero-eval`) · `torch==2.10.0+cpu` · `torchax==0.0.11` · `transformers==4.57.1` · `qwix==0.1.2` · `ray==2.55.1` · `datasets==4.8.5` |
| **Full freeze** | [`env/requirements-qwen3vl-grpo-vllm.txt`](../env/requirements-qwen3vl-grpo-vllm.txt) (260 pkgs, pre-`qwen3vl`/eval-extras baseline) |
| **Build** | [`scripts/setup_env.sh`](../scripts/setup_env.sh) — run once, fans out to all workers |

### Why one env is enough

It is a **superset** that covers every pipeline:

- **vLLM-rollout GRPO** — the env was built for this; verified green (8B overfit,
  reward 0.625 → 1.0).
- **vanilla-rollout GRPO** — tunix is installed here on jax 0.9.2; the
  vanilla-vs-vLLM timing comparison ran both engines in this same env.
- **vLLM inference** — its `jax / jaxlib / libtpu / flax / vllm / tpu_inference /
  ray` pins are *identical* to the original inference-only env; it's that env
  plus the (additive) tunix packages, so `multi_modal_inference.py` runs on it too.
- **Eval** — `tpu-vero-eval` (a fork of `lmms-eval`) and its extra deps
  (`accelerate`, `qwen-vl-utils`, `math-verify`, …) are installed into this
  same venv by `setup_env.sh`, so `scripts/run_eval.sh` needs no separate env.

### This repo + its submodules

`vendor/{vllm,tpu-inference,tunix,tpu-vero-eval}` are git submodules, pinned
to specific commits (see `.gitmodules` and `git submodule status`) — the
fork URLs/refs that used to live in `config.sh` env vars now live there
instead. This repo's own `qwen3vl/` package (the GRPO trainer, Qwen3-VL model,
and vLLM-rollout weight-mapping code) is installed editable alongside them.

### Build / recreate it

```bash
git clone --recurse-submodules "$REPO_URL" qwen3vl-tpu && cd qwen3vl-tpu
cp config.example.sh config.sh    # edit paths first
bash scripts/setup_env.sh         # clones this repo + submodules, builds $VENV on every worker
```

`setup_env.sh` encodes the exact verified recipe. A few non-obvious steps it
handles for you:

1. **`libtpu` is not pulled automatically** (no `[tpu]` extra index in the
   resolve) — it is installed explicitly from the jax-releases find-links.
2. **`tpu-inference` is installed *with* its deps** so `torchax` comes along;
   vLLM's TPU platform import (`from tpu_inference.platforms import TpuPlatform`)
   fails without it.
3. **Submodules only resolve inside this repo's own `.git` tree** — the
   per-worker step clones this repo itself first (using `$REPO_URL`/`$REPO_REF`
   from `config.sh`), then runs `git submodule update --init --recursive`,
   rather than cloning each fork independently.

It also pins `datasets==4.8.5` (the combined resolve otherwise backtracks to
2.14.4, which breaks on pyarrow 24).

### Verify on all workers

```bash
gcloud compute tpus tpu-vm ssh "$TPU_NAME" --zone "$ZONE" --worker=all \
  --command "$VENV/bin/python -c 'import jax,vllm,tpu_inference,tunix,qwen3vl,lmms_eval; print(jax.__version__, vllm.__version__)'"
```

---

## Models & data (not envs, but needed to reproduce)

- **Base weights:** downloaded from HuggingFace (`$HF_MODEL_ID`) → your bucket
  `$GCS_BUCKET/models/$MODEL_NAME` (`scripts/00_download_model.sh`) → staged to
  every worker's `$MODEL_DIR` (`scripts/01_stage_model.sh`). Loaded **directly**
  as HF `.safetensors` — no offline JAX conversion (see
  [`01-download-model.md`](01-download-model.md)).
- **GRPO checkpoints:** `$BUCKET_MOUNT/tunix_runs/<RUN_NAME>/<UTC-timestamp>/checkpoints/`.
- **JAX compile cache (shared, native gs://):** `$JAX_COMPILATION_CACHE_DIR`.

---

## Appendix — legacy single-purpose envs (provenance only)

Kept so the tested setups are never lost. **Not used by this repo's scripts.**
Freezes are in [`env/`](../env/).

### Legacy env A — tunix GRPO trainer (jax 0.10.1)

- **Path:** `~/miniconda3/envs/tunix` (conda, Python 3.11)
- **Pins:** `jax==0.10.1  jaxlib==0.10.1  libtpu==0.0.37  flax==0.12.7  optax==0.2.8  orbax-checkpoint==0.11.40  grain==0.2.16  transformers==4.57.1`
- **Freeze:** [`env/requirements-tunix-grpo.txt`](../env/requirements-tunix-grpo.txt)
- **Was:** the original Phase-4 multi-host vanilla-GRPO env. Superseded — the
  unified env runs vanilla GRPO on jax 0.9.2.
- Recreate: `conda create -y -n tunix python=3.11 && conda activate tunix && pip install -r env/requirements-tunix-grpo.txt`

### Legacy env B — vLLM inference only (jax 0.9.2)

- **Path:** `~/.venvs/qwen3vl-inference` (uv venv, Python 3.12)
- **Pins:** `jax==0.9.2  jaxlib==0.9.2  libtpu==0.0.39  flax==0.12.4  vllm==…g6dc949140.tpu  tpu-inference==0.0.0  torch==2.10.0  transformers==4.57.6  ray==2.55.1`
- **Freeze:** [`env/requirements-qwen3vl-inference.txt`](../env/requirements-qwen3vl-inference.txt)
- **Was:** the original Phase-1 inference env. The unified env is a strict
  superset (same core pins + tunix), so inference runs there too.

### The jax fault line (historical)

tunix's GRPO stack originally ran on **jax 0.10.1 / libtpu 0.0.37 / flax 0.12.7**,
while vLLM + tpu-inference hard-pin **jax 0.9.2 / jaxlib 0.9.2 / libtpu 0.0.39 /
flax 0.12.4**. They could not share one interpreter. The resolution was to build
the unified env on the **0.9.2** side and re-run vanilla GRPO there — which
worked. So today **everything runs on jax 0.9.2**; the 0.10.1 env is only a
rollback target.

> **Golden rule (still in force):** never upgrade/mutate a *proven* env in place.
> For new experiments, clone or build fresh and leave the working env frozen.
