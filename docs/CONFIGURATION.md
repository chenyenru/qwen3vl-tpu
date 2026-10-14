# Trainer configuration

GRPO training uses a typed YAML file as its primary configuration interface.
These configs are checked in:

- [`config/grpo/geo3k-8b.yaml`](../config/grpo/geo3k-8b.yaml): the Geo3K
  recipe, with comments on every non-default value.
- [`config/grpo/visualprobe-8b-native.yaml`](../config/grpo/visualprobe-8b-native.yaml)
  and [`config/grpo/visualprobe-8b-1024.yaml`](../config/grpo/visualprobe-8b-1024.yaml):
  VisualProbe with images up to about 10 megapixels or downscaled to 1024²
  (see [HIGH_RESOLUTION.md](HIGH_RESOLUTION.md)).
- [`config/grpo/base.yaml`](../config/grpo/base.yaml): a small ChartQA smoke
  run listing most keys with their defaults.

Run it directly with:

```bash
python -m qwen3vl.grpo --config config/grpo/base.yaml
```

The multi-host launcher accepts the same arguments and resolves the YAML on
the controller before distributing the configuration to workers:

```bash
bash scripts/run_rl_vanilla.sh --config config/grpo/base.yaml
```

For small experiment changes, use repeatable dotted overrides. Values use YAML
syntax, so booleans, lists, numbers, and `null` retain their types:

```bash
python -m qwen3vl.grpo \
  --config config/grpo/base.yaml \
  --set training.max_steps=20 \
  --set rollout.temperature=0.8 \
  --set logging.wandb_enabled=true
```

The loader rejects unknown groups, unknown keys, and values of the wrong type.
Strings in YAML support environment expansion, for example
`checkpoint.directory: ${RUN_ROOT}/checkpoints`. Keep infrastructure settings
such as TPU topology, cloud project, zone, and service account in the launcher
environment; model, data, rollout, optimization, checkpoint, and experiment
logging settings belong in YAML.

## Groups

| Group | What it controls |
| --- | --- |
| `model` | Model path (Hugging Face safetensors directory), size, decoder attention |
| `data` | Dataset id or local directory, split, task (`geo3k`, `visualprobe` or `chartqa`), epochs, shuffle seed, system prompt, `exclude_indices_file` |
| `rollout` | Prompts per host, answers per prompt, token budget, prompt width, KV-cache size, generation chunk size, sampling |
| `training` | Optimizer, learning-rate schedule, GRPO loss (clipping, KL, aggregation), rewards, micro-batches, number of updates |
| `vision` | Image size and pixel caps, fixed vision shapes |
| `checkpoint` | Directory, cadence, retention, resume point |
| `evaluation` | Held-out evaluation during training (see below) |
| `logging` | W&B and sample dumps |
| `runtime` | Run id, mesh `[hosts, chips per host]` |
| `performance` | Speed and numerics switches (see below) |

### evaluation

| Key | Default | Meaning |
| --- | --- | --- |
| `every_n_updates` | `0` (off) | Evaluate at step 0, every N optimizer updates and at the end |
| `dataset_id` | `data.id` | Dataset to evaluate (VisualProbe keeps its held-out sets in separate repositories) |
| `split` | `test` | Dataset split to evaluate |
| `max_examples` | all | Evaluate only the first N examples |
| `max_new_tokens` | `rollout.max_new_tokens` | Answer budget |
| `prompt_length` | `rollout.prompt_length` | Prompt width; keep it fixed across runs you compare |
| `output_dir` | `<checkpoint dir>/../heldout` | Scored generations and `summary.json` per evaluation |

Evaluation uses greedy decoding and the task's scorer (Geo3K or
VisualProbe). It runs on any number of hosts and is replayed, not rerun, when
a resumed run reaches a step that already has a `summary.json` written with
the same dataset, split, budget and prompt width. Point `output_dir` at shared storage (the gcsfuse mount or `gs://`), so
every host's generations land in one place and a restart finds the summary.

### performance

Each key maps to the `QWEN3VL_*` environment variable the modules read. A key
left unset (`null`) keeps the module default and isn't exported. The modules
read these variables when they are imported, so `scripts/run_rl_vanilla.sh`
exports them before starting the trainer. For a direct `python -m qwen3vl.grpo
--config ...` run, export them first with
`eval "$(python -m qwen3vl.grpo.config --config ...)"`; the trainer refuses to
start if the environment doesn't match the config.
[`OPTIMIZATION.md`](OPTIMIZATION.md) explains what each one does and how much
it saved.

| Key | Variable | Recipe value |
| --- | --- | --- |
| `logits_f32` | `QWEN3VL_LOGITS_F32` | `true` |
| `gc` | `QWEN3VL_GC` | `update` |
| `grad_sharding` | `QWEN3VL_GRAD_SHARDING` | `param` |
| `remat` | `QWEN3VL_REMAT` | default (`block`) |
| `kv_write` | `QWEN3VL_KV_WRITE` | `shared_cond` |
| `causal_mask` | `QWEN3VL_CAUSAL_MASK` | `index` |
| `vision_window_max` | `QWEN3VL_VISION_WINDOW_MAX` | `1024` |
| `actor_vision_min_patches` | `QWEN3VL_ACTOR_VISION_MIN_PATCHES` | `1024` |
| `prefill_once` | `QWEN3VL_PREFILL_ONCE` | default (off); on in the VisualProbe configs |
| `vision_splash_blocks` | `QWEN3VL_VISION_SPLASH_BLOCKS` | default (Splash's 128); `'1024,1024,512'` in the VisualProbe configs |
| `actor_vision_splash_blocks` | `QWEN3VL_ACTOR_VISION_SPLASH_BLOCKS` | default (Splash's 128); `'1024,1024,512,1024,1024,512'` (fused backward) in the VisualProbe configs |
| `sort_micro_by_length` | `QWEN3VL_SORT_MICRO_BY_LENGTH` | `true` |
| `decode_group` | `QWEN3VL_DECODE_GROUP` | `2` |
| `decode_cb_slots`, `decode_cb_admit`, `decode_cb_segment`, `decode_cb_min_slots` | `QWEN3VL_DECODE_CB_*` | `32`, `16`, `32`, `16` |
| `debug_nonfinite` | `QWEN3VL_DEBUG_NONFINITE` | `'0'` |

`debug_nonfinite` is a string (`'0'`, `'1'` or `lagged`); quote it in
overrides: `--set "performance.debug_nonfinite='1'"`.

### data.task: visualprobe

[VisualProbe](https://huggingface.co/datasets/Mini-o3/VisualProbe_train)
(Mini-o3) asks short questions about small details in large photos.
`data.id` and `evaluation.dataset_id` are local downloads of the
`Mini-o3/VisualProbe_*` dataset repositories; the split names the JSON file
(`train` for VisualProbe_train, `val` for VisualProbe_Easy/Medium/Hard).
Images are read at their stored resolution and the Qwen processor scales them
under `vision.max_image_pixels`. The reward is a normalized exact match of the
last `\boxed{}` against the short answer (lower case, no punctuation,
apostrophes or articles); Mini-o3 grades with an LLM judge instead, so this is
stricter.

### data.exclude_indices_file

Geo3K only. A JSON list of training-row indices, or a mapping with an
`excluded` list, dropped before the epoch schedule is built. Relative paths
resolve against the repository checkout on each worker. The recipe uses
`config/geo3k/always-right-excluded.json`.

## Resolved configuration

At startup, process 0 writes the fully resolved configuration to
`resolved_config.yaml` next to the checkpoint directory and includes it in the
Weights & Biases configuration.

The old `QWEN3VL_*` environment variables remain supported when `--config` is
omitted. The multi-host launcher also uses that representation internally as a
transport after resolving YAML: it forwards every non-empty `QWEN3VL_*`
variable to the workers (`scripts/lib/forward_env.sh`). It is a compatibility
detail, not the source of truth for new experiment definitions.
