# Geo3K 8B GRPO v3 - experiment configuration (copies)

Copies of the files that configure the v3 run in `/home/rebecca/geo3k-8b-v3-v5p64-20261011` (TPU zhuangl-v5p-64), as
merged on 2026-10-12 for the restart. The experiment directory remains authoritative; `protocol-train.json` records
per-file hashes, decisions and open items, and `protocol-train.sha256` is its hash.

- `launch_worker_train.sh` - per-worker launcher; enables QWEN3VL_GC=update, QWEN3VL_GRAD_SHARDING=param,
  QWEN3VL_DECODE_GROUP=2, QWEN3VL_ACTOR_VISION_MIN_PATCHES=1024, QWEN3VL_LOGITS_F32=1, QWEN3VL_DEBUG_NONFINITE=0.
- `config-train.yaml` - trainer config (completion_micro_batch_size: 2).
- `protocol-train.json` / `.sha256` - manifest (source == this branch @ a1576a9 for qwen3vl/ and tests/).
- `test_preflight.py` - registration preflight (runs only inside the experiment directory).
- `GOAL.md` - the agreed optimization goal, correctness gate and decision log.

Supporting measurements and reviews are under the experiment's `analysis/` directory (not copied).
