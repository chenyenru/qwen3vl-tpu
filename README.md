# qwen3vl-tpu

Multi-host Qwen3-VL multimodal GRPO training and evaluation on TPUs.

Goal of this repository: a modular, working example of multimodal GRPO on a
multi-host Cloud TPU slice in pure JAX, with Qwen3-VL as the model. The model,
rollout, reward and data pieces are separate modules, so you can swap the
task or the reward without touching the distributed training loop.

## Results: Geo3K

Qwen3-VL-8B-Instruct on [Geo3K](https://huggingface.co/datasets/hiyouga/geometry3k)
(2,101 training and 601 test geometry problems with diagrams), trained with
[`config/grpo/geo3k-8b.yaml`](config/grpo/geo3k-8b.yaml) on a v5p-64.
Held-out accuracy is greedy decoding with a 4,096-token answer budget on all
601 test problems.

| Optimizer updates | Passes over training questions | Held-out correct | Accuracy |
| --- | --- | --- | --- |
| 0 (base model) | 0 | 350 / 601 | 58.2% |
| 48 | 1 | 356 / 601 | 59.2% |
| 96 | 2 | 389 / 601 | 64.7% |
| 192 | 4 | 422 / 601 | 70.2% |
| 288 | 6 | 427 / 601 | 71.0% |
| 368 (best) | 7.7 | 453 / 601 | 75.4% |
| 384 (final) | 8 | 442 / 601 | 73.5% |

![Held-out accuracy on the 601 Geo3K test problems](docs/images/geo3k-v3-heldout.svg)

Held-out accuracy at each evaluated checkpoint (greedy decoding, 4,096-token
budget, all 601 test problems; 48 updates = one pass over the training
questions); the dashed line is the base model. After about 5 passes, accuracy
fluctuates between 71.0% and 75.4%; one evaluation's standard error is about
±2 points. The final answers had no truncations and no extraction failures. To run it yourself, follow the quickstart below and
[docs/03-grpo.md](docs/03-grpo.md#geo3k-the-reference-recipe), which also
shows the training reward and answer-length curves to expect.

The recipe:
- 256 answers per optimizer update (32 prompts × 8), one on-policy update per
  rollout, learning rate 2e-6;
- fp32 master weights;
- DAPO-style clip-higher and token-mean loss, no KL;
- a single-`\boxed{}` training reward;
- the 569 questions the base model always solves dropped from training.

[`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) covers what made it learn and
what made it fast (6.4× per answer since the first run).

## Quickstart

```bash
git clone git@github.com:chenyenru/qwen3vl-tpu.git
cd qwen3vl-tpu
git submodule update --init vendor/tunix
cp config.example.sh config.sh
$EDITOR config.sh            # TPU name, zone, bucket, model
source ./config.sh
export REPO_REF="$(git rev-parse HEAD)"

bash scripts/setup_env.sh        # venv on every worker
bash scripts/00_download_model.sh
bash scripts/01_stage_model.sh   # model on every worker's local disk

bash scripts/run_rl_vanilla.sh --config config/grpo/geo3k-8b.yaml
```

Start with [prerequisites](docs/00-prerequisites.md): you need a TPU slice,
a bucket in the same region mounted on every worker, and SSH to every worker.

## Guides

- [Prerequisites and TPU setup](docs/00-prerequisites.md)
- [Environment](docs/ENVIRONMENTS.md)
- [Model and dataset staging](docs/01-download-model.md)
- [Running GRPO](docs/03-grpo.md)
- [Trainer configuration](docs/CONFIGURATION.md)
- [Optimization guide](docs/OPTIMIZATION.md)
- [High-resolution images (up to ~10 megapixels)](docs/HIGH_RESOLUTION.md)

## How it fits together

```text
qwen3vl/
  model.py, vision.py, params.py   Qwen3-VL in JAX/Flax NNX, safetensors loader
  sampler.py                       decode loop (KV cache, continuous batching)
  rollout/                         rollout engine used by the trainer
  reward_fn/                       task rewards (geo3k.py, visualprobe.py, chartqa.py)
  grpo/
    config.py                      typed YAML config
    data.py                        datasets, prompts, epoch schedule, scoring
    runner.py                      the GRPO loop (rollout, rewards, updates)
    training.py                    loss, optimizer, gradient accumulation
    runtime.py                     multi-host helpers, chunked generation
    heldout_eval.py                held-out evaluation during training
config/grpo/                       base.yaml (small ChartQA smoke), geo3k-8b.yaml,
                                   visualprobe-8b-{native,1024}.yaml
config/geo3k/                      Geo3K question filter
scripts/                           setup, staging, launch, preflight
tests/                             CPU tests
experiments/                       records of the internal Geo3K runs
vendor/tunix                       pinned Tunix fork (submodule)
```

The launcher (`scripts/run_rl_vanilla.sh`) resolves the YAML on the controller.
It then runs a preflight on every worker: same checkout and imports, model and
dataset paths, a same-region bucket mount, and a real cross-host collective.
After that it starts `python -m qwen3vl.grpo` on all workers with pure-JAX
multi-host.

### Adding a task

1. Write the reward in `qwen3vl/reward_fn/<task>.py`. It returns per-answer
   accuracy and format scores.
2. In `qwen3vl/grpo/data.py`:
   - add a `Prepare<Task>` transform that yields `image`, `question` and
     `label`;
   - add a branch in `create_dataset`, or, for one image per question and
     exact epochs, add the task to `EPOCH_TASKS` and to `load_epoch_rows`
     and `prepare_epoch_row` (as `visualprobe` does);
   - add a branch in `score_completions`.
3. Add the task name to the allow-list in `TrainerConfig.validate`
   (`qwen3vl/grpo/config.py`) and to `--dataset-task` in
   `scripts/grpo_multihost_preflight.py`.
4. Copy `config/grpo/geo3k-8b.yaml` and change the `data` section.

## TODO

- GPU parity: run the same recipe on GPUs and compare it with this TPU run.
- The speed ideas listed at the end of [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md).

## License

Apache 2.0. See [LICENSE](LICENSE).
