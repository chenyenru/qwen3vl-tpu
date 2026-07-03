# 02 — Pipeline A: Qwen3-VL inference with vLLM

Run multimodal (image → text) inference with `Qwen3-VL` on TPU, served by vLLM
through the `tpu-inference` JAX backend (dense path, from PR #1522). Tensor-
parallel over one host's chips, with a Ray executor spanning the slice.

## Prerequisites

- [`00-prerequisites.md`](00-prerequisites.md) done (slice, gcloud, bucket,
  `config.sh`, `setup_env.sh`).
- Model staged ([`01-download-model.md`](01-download-model.md)).

## Run it

```bash
bash scripts/start_ray_cluster.sh     # 1. bring up Ray across the slice (once)
bash scripts/run_inference.sh         # 2. caption the bundled cherry-blossom image
```

`run_inference.sh` runs tpu-inference's `examples/multi_modal_inference.py` on
worker 0 (the Ray head). Defaults: `--tensor-parallel-size $CHIPS_PER_HOST`,
`--num-prompts 1`, `--modality image`.

Override:

```bash
NUM_PROMPTS=4 bash scripts/run_inference.sh     # all 4 built-in questions
TP_SIZE=4     bash scripts/run_inference.sh     # explicit TP
```

When you're done, free the chips:

```bash
bash scripts/start_ray_cluster.sh stop
```

## What "good" looks like

The driver loads the model (compile-dominated, a few minutes cold — the shared
JAX cache makes re-runs fast), then prints a caption. On the reference run the
cherry-blossom asset (Tokyo Skytree framed by sakura) was captioned correctly on
the first try. A sample transcript + the reference timings are in
[`results/inference_sample_output.md`](results/inference_sample_output.md).

Expected log landmarks:
- `Automatically detected platform tpu_jax` (the tpu-inference backend loaded).
- Per-request throughput lines (prompt tok/s, decode tok/s).
- The generated text.

## How it's wired (for when you need to dig)

- **Driver:** `vendor/tpu-inference/examples/multi_modal_inference.py` — has a
  `run_qwen3_vl()` builder (chat template identical to Qwen2.5-VL) selected
  automatically for any model path containing `qwen3…vl`. It sets
  `additional_config={"vision_warmup_config": {"image_shapes": [[448, 448]]}}`,
  which `precompile_vision_encoder` consumes to warm the vision tower.
- **Model:** `vendor/tpu-inference/tpu_inference/models/jax/qwen3_vl.py`
  (`Qwen3VLForConditionalGeneration` — vision tower with DeepStack, text model,
  MRoPE, weight mapping). Registered in
  `tpu_inference/models/common/model_loader.py`.
- **Backend:** vLLM with `tpu_backend_type="jax"`; the Ray executor distributes
  TP across the slice. Env knobs the script sets: `TPU_MULTIHOST_BACKEND=ray`,
  `JAX_PLATFORMS=''`, `SKIP_JAX_PRECOMPILE=1`, `VLLM_XLA_CHECK_RECOMPILATION=0`.

## When X fails, check Y

| Symptom | Check |
|---|---|
| `ray` not found / TP can't place workers | `start_ray_cluster.sh` ran; `RAY_HEAD_IP` is worker-0's **internal** IP; `ray status` shows all nodes. |
| `tpu_inference not found` / `current_platform` ImportError | `torchax` missing from `$VENV` — rebuild with `setup_env.sh` (installs tpu-inference *with* deps). |
| Hang at init for minutes | Normal cold compile. Re-runs hit `$JAX_COMPILATION_CACHE_DIR`. |
| OOM at load | Lower TP or `--gpu-memory-utilization` (vLLM reuses that flag name on TPU). |
| Wrong/garbled caption | Confirm the model dir is the **Instruct** variant and fully staged (`config.json` + all shards). |

---

Back to [`README`](../README.md) · next: [`03-rl-vanilla.md`](03-rl-vanilla.md)
