# qwen3vl-tpu

Multi-host Qwen3-VL training and evaluation on Google Cloud TPU.

## Supported workflows

| Workflow | Status | Entry point |
| --- | --- | --- |
| Vanilla GRPO | Supported | `scripts/run_rl_vanilla.sh` |
| Vanilla ChartQA/DocVQA pass@k | Supported | `scripts/run_eval_chartqa_vanilla_passk.sh` |
| vLLM inference or rollout | Unsupported | Historical code only; see the warning in its guide |

The supported path uses a pure-JAX vanilla rollout. Do not use vLLM results as
correctness evidence for this branch.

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
bash scripts/run_rl_vanilla.sh
```

Before a production run, complete the multihost checks in
[`docs/00-prerequisites.md`](docs/00-prerequisites.md). TPU worker homes are
not shared, and TPU and GCS regions must match.

## Guides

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
docs/      operational guides and archived notes
```

The Tunix runtime pin is exact. `tpu-vero-eval` supplies a scorer contract
fixture. The retained vLLM submodules are not part of vanilla setup or gates.

## Jobman

Use Jobman only to hold TPU capacity. Deploy an exact committed SHA to every
worker and launch training or evaluation manually. A branch name alone is not
a reproducible source identifier.
