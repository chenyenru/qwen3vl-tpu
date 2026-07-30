# Archived dice randomness experiment

> Historical experiment only. It is not a supported workflow or a correctness
> gate.

This probe asked Qwen3-VL to emit one tagged value from 1 through 6, then
recorded parse rate, face counts, chi-square against uniformity, and maximum
deviation from 1/6. It compared checkpoints and sampling settings; it did not
test access to physical randomness.

The repro code remains in:

- `scripts/dice_experiment.py`
- `scripts/run_dice_experiment.sh`

Each worker writes a JSONL shard and summary under `/tmp` by default. Historical
checkpoint paths and results are intentionally not part of the operational
guides.

Use [vanilla GRPO](03-rl-vanilla.md) and
[vanilla pass@k](05-passk-eval.md) for supported workflows.
