# Running GRPO

Complete the [prerequisites](00-prerequisites.md), the
[environment](ENVIRONMENTS.md) and [model and dataset staging](01-download-model.md)
first.

## Geo3K (the reference recipe)

```bash
source ./config.sh
tmux new -s grpo   # the launcher stays attached to the workers for the whole run
bash scripts/run_rl_vanilla.sh --config config/grpo/geo3k-8b.yaml
```

What happens:

1. On the controller, the YAML is resolved and validated
   (`scripts/lib/resolve_config.py`, which needs only PyYAML). Every
   `QWEN3VL_*` setting is forwarded to the workers.
2. The preflight runs on every worker. It checks the same checkout, imports,
   model and dataset paths, the same-region gcsfuse mount, the mesh, and a
   cross-host collective.
3. `python -m qwen3vl.grpo` starts on all workers. Model load and compile
   take about 15–20 minutes. A held-out evaluation runs at step 0, then
   training begins.

On a v5p-64 the recipe takes about 77 s per optimizer update, including the
held-out evaluation every 16 updates. The 384 updates take about 8 hours.
[README](../README.md) shows the expected held-out accuracy.

### What a run looks like

Figure 1 shows held-out accuracy over the reference run (the same settings,
on a v5p-64); Figure 2 shows the training reward and answer length that go
with it.

![Held-out accuracy on the 601 Geo3K test problems](images/geo3k-v3-heldout.svg)

Figure 1: Held-out accuracy of Qwen3-VL-8B-Instruct trained with
`config/grpo/geo3k-8b.yaml`. Each point is greedy decoding with a 4,096-token
budget on all 601 Geo3K test problems; every 48 updates is one pass over the
1,532 training questions. Accuracy rises from 350 (the base model) to 422
after 4 passes, then fluctuates between 427 and 453 (best, update 368) and
ends at 442. One evaluation's standard error is about ±12, so neighboring
points differ mostly by noise. The orange line averages the evaluations
within one pass (±24 updates) of each point, drawn only where that whole
window fits inside the run. It flattens at about 434–444 from update 240 on.

![Training reward and mean answer length](images/geo3k-v3-training.svg)

Figure 2: Training rollouts of the same run, per update (light) and 16-update
moving average (dark), each over 256 sampled answers. (a) Total reward
(0.9 × answer + 0.1 × format + overlong penalty) starts near zero because
about a quarter of the base model's answers hit the 4,096-token cap and are
penalized. It climbs to about 0.57 as truncation disappears. Answer accuracy
under the training reward, which requires exactly one `\boxed{}`, rises from
0.33 to 0.63. (b) Mean answer length falls from about 2,050 to about 600
tokens during the first pass, as truncation drops from 26% to near 0. It then
grows back to 1,000–1,500 tokens.

If held-out extraction failures climb instead of falling, or answer length
keeps shrinking while held-out accuracy drops, stop and check the reward
setup. Those were the signs of the collapse described in
[OPTIMIZATION.md](OPTIMIZATION.md#batch-size-learning-rate-and-reward).

### Smaller slices

The recipe uses 32 prompts × 8 answers per update. Keep that product when you
change the slice:

- `runtime.mesh_shape: [hosts, chips_per_host]`;
- `rollout.prompts_per_process` × hosts = `training.prompt_micro_batch_size`
  (for example 8 per host on 4 hosts);
- size `performance.decode_cb_slots` to the answers each host generates per
  rollout (`prompts_per_process` × 8).

Override on the command line instead of editing the file:

```bash
bash scripts/run_rl_vanilla.sh --config config/grpo/geo3k-8b.yaml \
  --set runtime.mesh_shape='[4, 4]' \
  --set rollout.prompts_per_process=8 \
  --set performance.decode_cb_slots=64
```

Memory is tight at the recipe's 4,096-token answers on 95 GiB v5p chips. On
chips with less HBM, lower `rollout.max_new_tokens` and the sequence limits
together. That changes the experiment, so compare against your own baseline.

## ChartQA smoke run

`config/grpo/base.yaml` is a small ChartQA run (4B model, 4 steps) for
checking a new setup:

```bash
bash scripts/run_rl_vanilla.sh \
  --config config/grpo/base.yaml \
  --set model.path="$MODEL_DIR" \
  --set runtime.mesh_shape="[$NUM_WORKERS, $CHIPS_PER_HOST]" \
  --set checkpoint.directory="$BUCKET_MOUNT/tunix_runs/grpo-smoke/checkpoints"
```

ChartQA rewards mix answer and format scores with one alpha:
`total = (1 - alpha) * answer + alpha * format`, set by
`training.reward_alpha` in [0, 1].

## Watching a run

- **Controller logs:** `logs/<date>_<run>/` holds `launcher.log` and the
  preflight reports.
- **Worker logs:** each worker logs to `/tmp/qwen3vl_grpo_run_<user>.log`.
- **Per step**, the logs show:
  - the rollout time and the reward mean;
  - `optimizer_step=N loss=...`;
  - the finite check before every update.
- **Held-out results** print as `HELDOUT_EVAL_RESULT={...}` on JAX process 0.
  They are written to `<checkpoint dir>/../heldout/update-NNNNNN/`, with
  `summary.json` and one `rank-*.jsonl` of scored generations per host.
- **W&B:** set `logging.wandb_enabled: true` after `wandb login` on the
  worker that runs JAX process 0. That is not necessarily TPU worker 0; check
  the log line that names `jax_proc=0/...`. Held-out metrics appear under
  `heldout/*`, plotted against `heldout/optimizer_step`.
- **Resolved config:** `resolved_config.yaml` is written next to the
  checkpoint directory.

## Checkpoints and resume

Checkpoints hold the model, the optimizer state and the step counters.
`checkpoint.every_n_steps` and `checkpoint.max_to_keep` control them, and the
final step is always saved. To continue from a checkpoint:

```bash
bash scripts/run_rl_vanilla.sh --config config/grpo/geo3k-8b.yaml \
  --set checkpoint.resume_from="$BUCKET_MOUNT/qwen3vl-8b-geo3k/checkpoints" \
  --set checkpoint.resume_step=192
```

Resume restores the model, optimizer, update count and rollout step. The
prompt order continues exactly as long as the dataset, seed, batch sizes and
host count are unchanged. On resume the held-out evaluation at the restored
step is replayed from its `summary.json` instead of rerun. W&B starts a new
run unless you set `logging.wandb_run_id` and `logging.wandb_resume`.

If a step's loss or gradient isn't finite, the trainer refuses the update and
exits; no weights change. A replay from the last checkpoint usually passes.
See [Optimization guide](OPTIMIZATION.md#finite-gate-and-transient-nans).

## Prompt sampling

For Geo3K, prompts follow an exact-epoch schedule. Each kept question appears
once per pass, in a seeded shuffle (`data.shuffle_seed`). Each optimizer
update takes a contiguous slice of the schedule, split across hosts. If the
last batch of the final pass is short, the trainer refuses a `max_steps` that
would reach it; raise `data.train_epochs` instead.

## Common failures

| Failure | Action |
| --- | --- |
| A barrier timeout names one worker | Inspect that worker's log; don't remove the barrier |
| Preflight mismatch between workers | Rerun `setup_env.sh` with one `REPO_REF` |
| Out of HBM | Lower `rollout.batch_size`, `performance.decode_cb_slots` or the sequence limits |
| `max_steps exceeds finite epoch schedule` | Raise `data.train_epochs` |
| Held-out results missing | Set `evaluation.every_n_updates` (it is 0 by default) |
