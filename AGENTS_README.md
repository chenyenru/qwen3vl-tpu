# Agent checklist

Use this checklist for supported vanilla GRPO and pass@k work.

## Before launch

1. Read `state.md` for live capacity and run state.
2. Use a persistent Jobman hold; launch the real command manually.
3. Verify TPU zone and every GCS bucket are in the same region.
4. Deploy one exact committed SHA to every worker.
5. Run the checked-in multihost preflight. Any missing file, dirty source, or
   checksum mismatch blocks launch.
6. Confirm no stale trainer owns libtpu.

TPU worker homes, virtual environments, and `/tmp` directories are not shared.
Never assume a file copied to worker 0 exists elsewhere.

## Supported commands

```bash
bash scripts/run_rl_vanilla.sh
bash scripts/run_eval_chartqa_vanilla_passk.sh
```

The production pass@k launcher accepts only the vanilla backend. vLLM code is
retained for provenance but is unsupported.

## Multihost invariants

- Keep the post-rollout host barrier before the first global collective.
- Use the actor mesh required by the launcher and keep prompt/image shapes
  identical across workers.
- Treat behavior log-probabilities sampled during vanilla rollout as PPO
  `old_log_probs`.
- Abort on nonfinite loss, ratios, or gradients.
- Resume only from a complete Tunix model/optimizer/update/rollout checkpoint
  whose run manifest matches.

## Resume and W&B

- `QWEN3VL_RESUME_FROM` points to the checkpoint-manager root.
- `QWEN3VL_RESUME_FROM_STEP` is the numeric checkpoint step.
- W&B identity comes from the resume source, not `RUN_NAME`.
- Resume uses the original run with `resume="must"`.
- Same-run checkpoint continuation supports W&B `online` mode only.
- If W&B is ahead of the checkpoint, the run fails closed. Set
  `QWEN3VL_WANDB_REWIND=1` only when truncating that W&B tail is intended.

## Logs and checkpoints

- Per-worker compatibility log: `/tmp/qwen3vl_grpo_run_<user>.log`
- Local launcher log: `logs/<timestamp>_<run>/launcher.log`
- Checkpoints: `$BUCKET_MOUNT/tunix_runs/<run>/<timestamp>/checkpoints`

## Process safety

`pgrep -f` and `pkill -f` can match their own command line. Use a bracketed
pattern such as `qwen3vl[.]grpo` or anchor the exact trainer command.

Do not remove the post-rollout barrier, rewrite experiment-referenced history,
or modify a proven environment in place.
