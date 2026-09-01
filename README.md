# qwen3vl-tpu

Multi-host Qwen3-VL multimodal training and evaluation on Cloud TPUs.

## Supported workflows

| Workflow | Status | Entry point |
| --- | --- | --- |
| Vanilla GRPO | Supported | `scripts/run_rl_vanilla.sh` |
| Vanilla ChartQA/DocVQA pass@k | Supported | `scripts/run_eval_chartqa_vanilla_passk.sh` |

## Quickstart

```bash
git clone git@github.com:chenyenru/qwen3vl-tpu.git
cd qwen3vl-tpu
git submodule update --init vendor/tunix vendor/tpu-vero-eval
cp config.example.sh config.sh
$EDITOR config.sh
export REPO_REF="$(git rev-parse HEAD)"

bash scripts/setup_env.sh
bash scripts/00_download_model.sh
bash scripts/01_stage_model.sh

# Small vanilla GRPO run.
bash scripts/run_rl_vanilla.sh \
  --config config/grpo/base.yaml \
  --set model.path="$MODEL_DIR" \
  --set runtime.mesh_shape="[$NUM_WORKERS, $CHIPS_PER_HOST]" \
  --set checkpoint.directory="$BUCKET_MOUNT/tunix_runs/grpo-smoke/checkpoints"
```

Before a production run, complete the multihost checks in
[`docs/00-prerequisites.md`](docs/00-prerequisites.md). Make sure TPU workers have unique home names, and TPU and GCS regions match.

The optional `configs` submodule contains private machine-specific launch
recipes and is intentionally not initialized by the quickstart.

## Guides

- [Trainer configuration](docs/CONFIGURATION.md)
- [Prerequisites and multihost safety](docs/00-prerequisites.md)
- [Vanilla GRPO](docs/03-rl-vanilla.md)
- [Vanilla pass@k](docs/05-passk-eval.md)
- [Environment](docs/ENVIRONMENTS.md)
- [Model staging](docs/01-download-model.md)

## Repository layout

```text
qwen3vl/   trainer, model, vanilla rollout, scoring
scripts/   setup, launch, preflight, evaluation
tests/     CPU contract and safety tests
vendor/    pinned framework submodules
docs/      operational guides
configs/   optional private launch recipes (submodule)
```

## License

Apache 2.0. See [LICENSE](LICENSE).
