# 01 — Download the model & get it onto the TPU

## TL;DR

```bash
bash scripts/00_download_model.sh     # HuggingFace -> local -> your GCS bucket  (run once)
bash scripts/01_stage_model.sh        # bucket -> every worker's local disk
```

After this, every worker has the weights at `$MODEL_DIR`
(default `~/models/$MODEL_NAME`), ready for any pipeline.

## The flow

```
HuggingFace ──huggingface-cli download──▶ local dir
            ──gcloud storage cp -r──────▶ $GCS_BUCKET/models/$MODEL_NAME
            ──gcloud storage cp -r (×N)─▶ each worker: $MODEL_DIR
```

- **`00_download_model.sh`** pulls `$HF_MODEL_ID` (config.json + the safetensors
  shards + processor + tokenizer) to a local dir, then uploads the folder to
  `$GCS_BUCKET/models/$MODEL_NAME`. Run it once from any machine with
  `huggingface-cli`, `gcloud`, and ~20 GB free disk (the controller is fine).
- **`01_stage_model.sh`** copies that bucket folder onto the **local disk of
  every worker** with `gcloud storage cp -r` (fanned out via `--worker=all`).
  Training/serving read from local disk, not gcsfuse, so the sharded load is
  fast. It's idempotent (skips workers that already have the model; `FORCE=1` to
  re-copy).

Use `gcloud storage cp -r` for the bucket upload. `00_download_model.sh` removes
Hugging Face's local `.cache` directory before the copy so only the model files
end up in the bucket. The worker fan-out still uses `gcloud storage cp -r` in
`01_stage_model.sh`.

## "Which script converts the weights to JAX format?"

**None — there is no offline conversion step.** This is the most common point of
confusion, so to be explicit:

- The weights stay as HuggingFace **`.safetensors`** the whole time.
- **Training (`qwen3vl`, this repo)** loads them directly at runtime and
  shards them onto the JAX mesh at JIT-compile time:
  `qwen3vl.params …` → `params.create_model_from_safe_tensors(model_dir, config, mesh=…)`.
- **Inference (tpu-inference)** does the same on its side:
  `tpu_inference/models/jax/qwen3_vl.py: load_weights` → `weight_utils.load_hf_weights`.

So "transfer to JAX" = **download the safetensors → stage them → let the loader
shard them onto the mesh.** There is nothing to pre-convert, no `.msgpack` /
Orbax base checkpoint to produce. (Orbax *is* used — but only to save the
**trained** GRPO checkpoints afterward, not to convert the base model.)

## Model sizes

`config.sh` selects which model:

| `HF_MODEL_ID` | `MODEL_NAME` | `MODEL_SIZE` |
|---|---|---|
| `Qwen/Qwen3-VL-8B-Instruct` | `Qwen3-VL-8B-Instruct` | `8b` |
| `Qwen/Qwen3-VL-4B-Instruct` | `Qwen3-VL-4B-Instruct` | `4b` |

`MODEL_SIZE` picks the matching tunix `ModelConfig` (`qwen3vl_8b` / `qwen3vl_4b`)
for the GRPO pipelines; inference reads the architecture straight from the model
dir's `config.json` so it doesn't need it.

## Verify the staging

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" --zone "$ZONE" --worker=all \
  --command "ls \$HOME/models/$MODEL_NAME | tr '\n' ' '; echo"
# expect: config.json model-00001-of-*.safetensors … tokenizer.json preprocessor_config.json …

gcloud alpha compute tpus tpu-vm ssh "rebecca@$TPU_NAME" --zone "$ZONE" --worker=all \
  --ssh-key-file="$HOME/.ssh/google_compute_engine" \
  --command "ls \$HOME/models/$MODEL_NAME | tr '\n' ' '; echo"
```


---

Next: [`02-inference.md`](02-inference.md) ·
[`03-rl-vanilla.md`](03-rl-vanilla.md) · [`04-rl-vllm.md`](04-rl-vllm.md)
