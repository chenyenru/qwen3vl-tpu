# Model and dataset staging

## Model

Set `HF_MODEL_ID`, `MODEL_NAME`, `MODEL_SIZE`, `GCS_BUCKET` and `MODEL_DIR` in
`config.sh` (the defaults are Qwen3-VL-8B-Instruct). Log in with `hf auth
login` first if the model is gated.

```bash
source ./config.sh
bash scripts/00_download_model.sh
bash scripts/01_stage_model.sh
```

The first script downloads the Hugging Face safetensors once and uploads them
to `$GCS_BUCKET/models/$MODEL_NAME`. The second copies them to every worker's
local disk at `MODEL_DIR`; loading from local disk is much faster than through
gcsfuse. No JAX conversion step is needed: the trainer loads the safetensors
directly.

Check every worker:

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
  --zone "$ZONE" --worker=all --batch-size="$NUM_WORKERS" \
  --command="test -f '$MODEL_DIR/config.json'; ls '$MODEL_DIR'/model-*.safetensors"
```

## Dataset

`data.id` is either a Hugging Face Hub id or a local `datasets.save_to_disk`
directory. Every worker loads the dataset itself into `HF_DATASETS_CACHE` on
its local disk; don't put that cache on gcsfuse, because dataset file locks
aren't safe there. The preflight requires the cache directory to exist.

Fill the cache on every worker before the first run (Geo3K is small):

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
  --zone "$ZONE" --worker=all --batch-size="$NUM_WORKERS" \
  --command="mkdir -p '$HF_DATASETS_CACHE' && HF_DATASETS_CACHE='$HF_DATASETS_CACHE' '$VENV_PYTHON' -c \"import datasets; [datasets.load_dataset('hiyouga/geometry3k', split=s) for s in ('train', 'test')]\""
```

The Geo3K recipe also reads `config/geo3k/always-right-excluded.json` from
the repository checkout on each worker. It lists the 569 training questions
that the base model answered correctly in every sampled answer; they are
dropped before training.

## Common failures

| Failure | Action |
| --- | --- |
| `hf` is missing | Install `huggingface_hub` |
| Gated download is denied | Run `hf auth login` |
| Bucket and TPU regions differ | Use a same-region bucket |
| One worker is missing shards | Rerun `01_stage_model.sh` with `FORCE=1` |
| Preflight: dataset cache is missing | Create `HF_DATASETS_CACHE` on every worker (command above) |

Next: [running GRPO](03-grpo.md).
