# Model staging

## Prerequisites

- Configure `HF_MODEL_ID`, `MODEL_NAME`, `GCS_BUCKET`, and `MODEL_DIR`.
- Authenticate `hf` for gated models.
- Use a bucket in the TPU's region.

## Command

```bash
source ./config.sh
bash scripts/00_download_model.sh
bash scripts/01_stage_model.sh
```

The first command downloads Hugging Face safetensors and uploads them once.
The second copies them to every worker's local disk. No offline JAX conversion
is required.

## Expected result

Every worker has the same `config.json`, tokenizer/processor files, and complete
safetensors shards under `MODEL_DIR`.

## Verification

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
  --zone "$ZONE" --worker=all --batch-size="$NUM_WORKERS" \
  --command="test -f '$MODEL_DIR/config.json'; ls '$MODEL_DIR'/model-*.safetensors"
```

The GRPO and pass@k preflights perform stricter identity and completeness
checks before loading the model.

## Common failures

| Failure | Action |
| --- | --- |
| `hf` is missing | Install `huggingface_hub` |
| Gated download is denied | Run `hf auth login` |
| Bucket and TPU regions differ | Stop and choose a same-region bucket |
| One worker is missing shards | Rerun `01_stage_model.sh` with `FORCE=1` |

Next: [vanilla GRPO](03-rl-vanilla.md) or
[vanilla pass@k](05-passk-eval.md).
