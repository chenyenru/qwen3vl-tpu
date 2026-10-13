# Geo3K 8B GRPO v3 - experiment configuration (copies)

Copies of the files that configure the v3 run in `/home/rebecca/geo3k-8b-v3-v5p64-20261011` (TPU zhuangl-v5p-64), as
merged on 2026-10-12 and updated 2026-10-13 (continuous batching, rollout prompt width 384) for the restart. The experiment directory remains authoritative; `protocol-train.json` records
per-file hashes, decisions and open items, and `protocol-train.sha256` is its hash.

- `launch_worker_train.sh` - per-worker launcher; enables QWEN3VL_GC=update, QWEN3VL_GRAD_SHARDING=param,
  QWEN3VL_DECODE_GROUP=2, QWEN3VL_ACTOR_VISION_MIN_PATCHES=1024, QWEN3VL_LOGITS_F32=1, QWEN3VL_DEBUG_NONFINITE=0, and
  (2026-10-13) QWEN3VL_DECODE_CB_SLOTS=128 ADMIT=16 SEGMENT=32 MIN_SLOTS=32 (continuous batching of training rollouts),
  QWEN3VL_EVAL_PROMPT_LEN=1024 (held-out eval keeps its prompt width).
- `config-train.yaml` - trainer config (completion_micro_batch_size: 2; rollout.prompt_length 384; training buckets
  [1024,1536,3072,4096,4480], max_sequence_length 4480; cache_size 5120 for the eval).
- `protocol-train.json` / `.sha256` - manifest (source == this branch for qwen3vl/ and tests/; the commit is recorded in
  the experiment's analysis/merge-20261013/NOTES.md).
- `test_preflight.py` - registration preflight (runs only inside the experiment directory).
- `GOAL.md` - the agreed optimization goal, correctness gate and decision log.

Supporting measurements and reviews are under the experiment's `analysis/` directory (not copied).
