# Geo3K 8B GRPO v4 - experiment configuration (copies)

Copies from `/home/rebecca/geo3k-8b-v4-v5p64-20261013` (TPU zhuangl-v5p-64; completed 2026-10-13). v4 = v3's code and
settings with 768 answers per optimizer update (96 prompts x 8; 12 prompts per host), one on-policy update per rollout,
64 updates (4 passes over the 1,532-question pool, same data order as v3), LR 2e-6, fresh start from step 0. Continuous
batching 96 slots; held-out eval every 8 updates; checkpoints every 16.

Files as for v3 (`config-train.yaml`, `launch_worker_train.sh`, `train_entry.py`, `supervisor.py`, `launch_train.py`,
`protocol-train.json` / `.sha256`, `test_preflight.py`), plus `clone_v4_experiment.py` (how v4 was derived from v3),
`stage_workers.py` (worker staging with tree-hash check), `guard_v4.py` (hardened guard, Codex reviews 12-12f) and
`decision-log.jsonl`.

Held-out (correct/601) at updates 0..64 by 8: 350, 340, 362, 345, 345, 346, 372, 375, 380. One transient NaN at update
31 (bitwise-identical replay from checkpoint 16 passed it). Final checkpoint
`gs://rebecca_central1/qwen3vl-8b-geo3k-v4-v5p64-20261013/checkpoints/64`.
