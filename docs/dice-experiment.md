# Dice Randomness Experiment

This experiment asks Qwen3-VL to simulate one fair six-sided die roll:

```text
Randomly roll one fair six-sided die. Respond with exactly one tag in this
format: <answer>N</answer>, where N is one of 1, 2, 3, 4, 5, or 6.
Do not include any other text.
```

It is a calibration / sampling-behavior probe, not evidence that the model has
access to physical randomness. With fixed weights and deterministic seeds, the
model is a pseudorandom sampler over learned token probabilities.

## What It Measures

- Parse rate: how often the model obeys the requested answer format.
- Face distribution: empirical counts for faces 1..6.
- Chi-square statistic against the uniform distribution.
- Max absolute deviation from 1/6.

The output is useful for comparing:

- base model vs GRPO checkpoints;
- temperature / top-p settings;
- prompt variants that demand a random-looking answer;
- whether training has biased the model toward specific numeric answers.

## Script

Main script:

```bash
scripts/dice_experiment.py
```

Launcher for all TPU workers:

```bash
scripts/run_dice_experiment.sh
```

Each worker writes its own JSONL shard and summary JSON. By default:

```text
/tmp/qwen3vl_dice_experiment_<run_id>_proc<proc>.jsonl
/tmp/qwen3vl_dice_experiment_<run_id>_proc<proc>.jsonl.summary.json
```

## Example: Ahat Checkpoint

Run this only when the local TPU is free, since it loads the model and optional
checkpoint on all workers.

```bash
cd /home/rebecca/repo/qwen3vl-tpu

QWEN3VL_RUN_ID=dice_ahat_step150_$(date -u +%Y%m%dT%H%M%SZ) \
QWEN3VL_RESUME_FROM=/home/rebecca/bucket/tunix_runs/qwen3vl8b_vero_p2_g8_150_20260716T023453Z/20260716T023453Z/checkpoints \
QWEN3VL_RESUME_FROM_STEP=150 \
QWEN3VL_DICE_SAMPLES=96 \
QWEN3VL_DICE_BATCH_SIZE=4 \
QWEN3VL_DICE_MAX_NEW_TOKENS=16 \
QWEN3VL_ROLLOUT_CACHE_SIZE=512 \
QWEN3VL_ROLLOUT_PROMPT_LEN=384 \
QWEN3VL_TEMPERATURE=1.0 \
QWEN3VL_TOP_P=1.0 \
QWEN3VL_ROLLOUT_FSDP=1 \
bash scripts/run_dice_experiment.sh
```

Total samples = `QWEN3VL_DICE_SAMPLES * NUM_WORKERS`.

## Interpreting Results

For 8 workers and 96 samples per worker, total parsed samples should be near
768 if format following is good. Expected count per face is then 128.

Useful quick reads:

- Low parse rate: prompt/format following problem.
- One face heavily overrepresented: learned numeric prior or sampling issue.
- Very uniform at low temperature: possible deterministic cycling or prompt
  overconstraint; inspect raw completions and seeds.
- Very nonuniform at high temperature: model distribution is not calibrated to
  the requested fair die.

The chi-square statistic has 5 degrees of freedom when all samples parse. As a
rough guide, values around 11 or higher are worth inspecting, and values around
15 or higher are strong evidence of nonuniformity for this simple probe.
