# Experiment records

Records of the internal Geo3K runs on a v5p-64. They point at private paths,
buckets and a capacity scheduler, so they aren't runnable as-is. To run the
recipe, use [`config/grpo/geo3k-8b.yaml`](../config/grpo/geo3k-8b.yaml) (see
[docs/03-grpo.md](../docs/03-grpo.md)).

| Run | Change | Held-out (of 601) |
| --- | --- | --- |
| [`geo3k-v3`](geo3k-v3) | 256 answers per update, LR 2e-6, fp32 master weights, single-boxed reward | 350 → 442 at the final update 384 (best 453 at 368) |
| [`geo3k-v4`](geo3k-v4) | v3 with 768 answers per update | 380 after 4 passes |
| [`geo3k-v5`](geo3k-v5) | v4 with LR 3e-6 | stopped at 1.5 passes (343) |
| [`geo3k-v3-verl`](geo3k-v3-verl) | v3 recipe for verl v0.9.1 on GPUs: same prompts (checked token for token), order, objective and rewards | not run yet |

Each directory has the trainer config, the worker launcher and its
environment flags, the data entry point, and the supervisor. It also has the
protocol manifest with per-file hashes, the decision log, and a README with
the results. v3 used a fixed data order and its own held-out evaluator; the
repository versions are `data.exclude_indices_file` with a seeded shuffle, and
`qwen3vl/grpo/heldout_eval.py`.
