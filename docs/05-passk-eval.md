# Vanilla pass@k

The supported evaluator uses the pure-JAX vanilla rollout for ChartQA and
DocVQA. The production launcher rejects other backends.

## Prerequisites

- Complete [multihost setup and safety checks](00-prerequisites.md).
- Stage the base model, dataset, and any GRPO checkpoint on every worker.
- Use a same-region output bucket.

## Command

```bash
export EVAL_TASK=chartqa
export CHECKPOINT_DIR=/path/to/checkpoints
export CHECKPOINT_STEPS=120,140
export MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct
export GCS_OUTPUT=gs://same-region-bucket/lmms_eval/my-run
export NUM_CANDIDATES=64
export CANDIDATE_SEED_STEP=0
export ROLLOUT_ENGINE=vanilla

bash scripts/run_eval_chartqa_vanilla_passk.sh
```

Use the same `CANDIDATE_SEED_STEP` across checkpoints for paired candidate
sampling.

Full overrides are defined in the
[launcher](../scripts/run_eval_chartqa_vanilla_passk.sh).

### Resume

Rerun the same command. Matching completed shards are reused. A changed
checkpoint, dataset, prompt, scorer, sampling option, source revision, shard
layout, or region is rejected; use a new output prefix.

## Expected result

Each run records an immutable fingerprint of its dataset, checkpoint, prompt,
scorer, sampling, sharding, source, and region. Every shard and merged result
must carry the same fingerprint.

`_SUCCESS` is written last. Existing output is reused only when the complete
fingerprint matches.

Metrics:

- `chartqa_relaxed_lmms_v1`: bundled lmms-eval ChartQA scoring.
- `chartqa_strict_reward_v1`: the stricter training reward.
- `pass@k`: unbiased `1 - C(n-c,k) / C(n,k)`.
- DocVQA: ANLS and expected-best ANLS at k.

## Verification

- Every expected document ID occurs exactly once.
- Every document has the requested candidate count.
- Shard and result fingerprints match.
- Worker `DONE-*` markers exist and no `FAILURE-*` marker exists.
- The merged result is written before `_SUCCESS`.

## Common failures

| Failure | Action |
| --- | --- |
| Fingerprint mismatch | Use the original configuration or a new output prefix |
| GCS authentication/network error | Repair access; it is not treated as missing output |
| Worker heartbeat becomes stale | Inspect its log and failure marker |
| Checkpoint counter mismatch | Use a complete, consistent Tunix checkpoint |
| TPU and bucket regions differ | Stop and choose a same-region bucket |
