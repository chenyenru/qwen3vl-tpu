# AGENTS_README — setting someone up on qwen3vl-tpu

You are an AI agent helping a human reproduce Qwen3-VL inference, RL, and eval
on a multi-host TPU. This is the terse operational checklist. The human-facing
walkthrough is [`README.md`](README.md) + `docs/`; read those for *why*. Below is
*what to do* and *what breaks*.

## Ground truth

- **One env runs everything** (inference, vanilla GRPO, vLLM GRPO, eval): a uv
  venv, CPython 3.12, **jax 0.9.2**. Don't reintroduce the old jax-0.10.1 split.
- **Multi-host is mandatory.** A v5p-64 is a single SPMD slice — `libtpu` needs
  all hosts to init. Every run fans out with `--worker=all`. No single-host runs.
- **Everything is parameterized in `config.sh`** (copied from
  `config.example.sh`). Never hard-code a path; read it from config.
- **Dense Qwen3-VL only.** Ignore the MoE variant.
- **`vllm`, `tpu-inference`, `tunix`, `tpu-vero-eval` are git submodules**
  under `vendor/` — pinned commits, not env vars. Bump a pin with
  `cd vendor/<name> && git checkout <ref> && cd ../.. && git add vendor/<name> && git commit`.
  The GRPO trainer, Qwen3-VL model, and vLLM weight-mapping code live in this
  repo's own `qwen3vl/` package (not inside the `tunix` submodule) — that's
  the code you edit for experiments.

## Setup order (do not reorder)

```bash
git clone --recurse-submodules "$REPO_URL" qwen3vl-tpu && cd qwen3vl-tpu
cp config.example.sh config.sh      # then edit: TPU_NAME ZONE GCS_BUCKET RAY_HEAD_IP HF_MODEL_ID MODEL_NAME MODEL_SIZE
# prereqs: gcloud auth; `gcloud components install alpha`; SSH to --worker=all once; gcsfuse-mount $GCS_BUCKET at $BUCKET_MOUNT on every worker
bash scripts/setup_env.sh           # clones this repo + submodules @ pinned refs + builds $VENV on all workers (~15-25 min/worker)
bash scripts/00_download_model.sh   # HF -> $GCS_BUCKET/models/$MODEL_NAME  (run once; needs huggingface-cli + ~20GB disk)
bash scripts/01_stage_model.sh      # bucket -> every worker's $MODEL_DIR
# then ONE of:
bash scripts/start_ray_cluster.sh && bash scripts/run_inference.sh   # A
bash scripts/run_rl_vanilla.sh                                       # B
bash scripts/run_rl_vllm.sh                                          # C
bash scripts/run_eval.sh                                             # D
```

Verify the env on all workers before running:
```bash
gcloud compute tpus tpu-vm ssh "$TPU_NAME" --zone "$ZONE" --worker=all \
  --command "$VENV/bin/python -c 'import jax,vllm,tpu_inference,tunix,qwen3vl,lmms_eval; print(jax.__version__)'"
```

## The env build has a few non-obvious steps (already in setup_env.sh)

1. `libtpu==0.0.39` is **not** auto-pulled — installed explicitly from the
   jax-releases find-links.
2. `tpu-inference` is installed **with deps** so `torchax` comes along; without
   it `from tpu_inference.platforms import TpuPlatform` fails → "tpu_inference
   not found". Also pin `datasets==4.8.5` (resolver backtracks to a broken 2.14.4).
3. Submodules only resolve inside this repo's `.git` tree — the per-worker
   step clones **this repo** first, then runs
   `git submodule update --init --recursive`, rather than cloning each fork
   independently.

## Multi-host SPMD invariants (violating these = silent hang ~5-7 min in)

The trainer enforces these; warn the human before they tweak related knobs.

1. **Forced prompt length** (`QWEN3VL_ROLLOUT_PROMPT_LEN=768`) — all processes
   must compile the same decode graph.
2. **Replicated rollout model** — rollout is a per-host `(1,1)` copy, not the
   TP-sharded actor (vision-embedding scatter corrupts under TP sharding).
3. **Gather before reshard** — `process_allgather(x, tiled=True)` on FSDP-sharded
   actor params before resharding to the rollout mesh.
4. **Fixed image size** (`QWEN3VL_MAX_IMAGE_SIZE=512`) — variable sizes →
   per-process recompiles → launch-id mismatch.

## vLLM-rollout specifics (pipeline C)

- Per-host **independent** TP engine, **not** vLLM DP: `tp=CHIPS_PER_HOST`,
  `dp=1`, and `TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1` (else `KeyError` in
  `tpu_worker.init_device`). The launcher sets these.
- Weight sync each step via `BACKEND_MAPPINGS['vllm_jax']`
  (`qwen3vl/mapping_vllm_jax.py`).
- HBM is tight: if the train step OOMs, lower `QWEN3VL_VLLM_HBM` (0.3 → 0.15).
- `QWEN3VL_VLLM_MAX_BATCHED_TOKENS` must exceed the per-image mm budget (≥16384).

## Where things land

- Per-worker run log: `/tmp/qwen3vl_grpo_run.log` (tail via `ssh --worker=0`).
- Launcher log (local): `./logs/<ts>_<RUN_NAME>/launcher.log`.
- Checkpoints: `$BUCKET_MOUNT/tunix_runs/<RUN_NAME>/<ts>/checkpoints/<step>/`.
- JAX compile cache: `$JAX_COMPILATION_CACHE_DIR` (native `gs://`, shared, locked).

## When X fails, check Y

| Symptom | Fix |
|---|---|
| `tpu_inference not found` / `current_platform` ImportError | torchax missing → re-run `setup_env.sh` (tpu-inference *with* deps). |
| Run hangs ~5-7 min, no error | an SPMD invariant broke (above). Revert prompt-len / image-size tweaks. |
| `KeyError: <n>` in `tpu_worker.init_device` | vLLM got a global device id → ensure `dp=1` + `TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1`. |
| `max_tokens_per_mm_item > max_num_batched_tokens` | raise `QWEN3VL_VLLM_MAX_BATCHED_TOKENS`. |
| OOM at train step | lower G (`QWEN3VL_NUM_GENERATIONS`) or `QWEN3VL_VLLM_HBM`. |
| `JAX does not support per-request seed` | known; rollout passes `seed=None`. |
| Slow cold start every run | `$JAX_COMPILATION_CACHE_DIR` must be a `gs://` URL, not a gcsfuse path. |
| Checkpoints missing | `$BUCKET_MOUNT` gcsfuse mount absent on workers. |
| `pkill -f qwen3vl.grpo` kills your shell | anchor the exact trainer command: `pkill -9 -f '^/home/rebecca/\.venvs/qwen3vl-grpo-vllm/bin/python -m qwen3vl\.grpo$'`. |
| `vendor/<name>` is empty / import fails right after clone | forgot `--recurse-submodules` or `git submodule update --init --recursive`. |

## Source to read when debugging deeper (in this repo + its submodules)

- Trainer: `qwen3vl/grpo/` (`config`, `data`, `runtime`, `training`, `tracking`,
  and the high-level `runner`) — this repo's own code, not a submodule.
- Rollouts: `qwen3vl/rollout/qwen3vl_vanilla_rollout.py` (this repo) and
  `vendor/tunix/tunix/rl/rollout/vllm_rollout.py` (framework-level, in tunix).
- vLLM weight map: `qwen3vl/mapping_vllm_jax.py`.
- Inference model: `vendor/tpu-inference/tpu_inference/models/jax/qwen3_vl.py`;
  driver `vendor/tpu-inference/examples/multi_modal_inference.py`.
- Eval task configs + launcher: `vendor/tpu-vero-eval/lmms_eval/tasks/`,
  `vendor/tpu-vero-eval/examples/eval_qwen3vl_tpu.sh`.

## Hard rules

- Don't mutate a *proven* env in place; clone/rebuild for experiments.
- Don't push these changes anywhere the human didn't ask; use feature branches on
  the submodule forks.
- `vendor/tunix` is pinned to a *different* branch (`setup-repo-extraction`)
  than the original `phase5-vllm-rollout` — it has the qwen3vl-specific model
  code removed (extracted into this repo's `qwen3vl/`) but keeps every
  framework-level patch (rollout base classes, weight-sync plumbing, etc.).
  Don't "helpfully" re-add qwen3vl files into the submodule.
- Stuck after two failed rounds, or about to make a deep structural change? Stop
  and get a second opinion rather than iterating on speculation.
