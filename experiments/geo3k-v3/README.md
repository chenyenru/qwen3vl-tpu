# Geo3K 8B GRPO v3 - experiment configuration (copies)

Copies of the files that configure the v3 run in `/home/rebecca/geo3k-8b-v3-v5p64-20261011` (TPU zhuangl-v5p-64), as
running on 2026-10-14 (continuation to 384 updates, Jobman shard `train-seed0-cont384`). The experiment directory remains
authoritative; `protocol-train.json` records per-file hashes, decisions and open items, and `protocol-train.sha256` is its
hash. Model code: `qwen3vl/` and `tests/` on this branch (identical to the experiment's `source/`).

Run geometry (2026-10-13 batch change): 256 answers per optimizer update (32 prompts x 8; 4 prompts per host), one
on-policy update per rollout, dynamic sampling off, LR 2e-6 (10 warmup steps, then constant), fp32 master weights,
single-boxed training reward, rollout prompt width 384, continuous batching (32 slots, admit 16, min 16). Held-out eval
(greedy, 4096 tokens, prompt width 1024, all 601 test rows) every 8 updates to 48, then every 16; checkpoints every 32.

- `config-train.yaml` - trainer config.
- `launch_worker_train.sh` - per-worker launcher (env flags: GC pause, gradient sharding, grouped decode, vision bucket
  floor, fp32 logits, NaN probe off, continuous batching, eval prompt width).
- `train_entry.py` - data order/geometry (fixed order file, contiguous 32-prompt slice per update).
- `supervisor.py`, `launch_train.py` - recovery supervisor and Jobman launcher (shard, totals, completion check).
- `protocol-train.json` / `.sha256` - manifest.
- `test_preflight.py` - registration preflight (runs only inside the experiment directory).
- `guard_v3b.py` - stop-and-report guard (held-out extraction failures > GUARD_EXTRACTION_MAX=197, logp_mean < -0.92);
  to resume after a guard stop, stop the guard unit first, then remove PAUSE.
- `clone_v3_experiment.py` - how the experiment was created from v2.
- `decision-log-optimization.jsonl` - user and agent decisions (batch change, continuations, v4/v5, pinned checkpoint).
- `GOAL.md` - the optimization goal, correctness gate and decision log for the throughput work.

Held-out results (correct/601): 350 at update 0; 356 at 48 (1 pass); 389 at 96; 408 at 144; 422 at 192; 427 at 224;
440 at 256 (checkpoint pinned at `.../pinned/checkpoint-256-heldout440/`); 444 at 304; 432 at 320; 445 at 336;
435 at 352; 453 at 368 (best); 442 at the final update 384 (0 truncated, 0 extraction failures). Final checkpoint:
`gs://rebecca_central1/qwen3vl-8b-geo3k-v3-v5p64-20261011/checkpoints/384`. Supporting
measurements and reviews are under the experiment's `analysis/` directory (not copied).
