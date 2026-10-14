# Geo3K 8B GRPO v5 - experiment configuration (copies)

Copies from `/home/rebecca/geo3k-8b-v5-v5p64-20261013` (TPU zhuangl-v5p-64; paused by the user 2026-10-13 at update 24).
v5 = v4 exactly with the learning rate raised from 2e-6 to 3e-6 (v2's rate), fresh start from step 0. The only
semantic diff from v4 is `learning_rate` in `config-train.yaml` (and its pins in the manifest and preflight).

Files as for v4, with `clone_v5_experiment.py` and `guard_v5.py`.

Held-out (correct/601) at updates 0, 8, 16, 24: 350, 357, 344, 343. Transient NaN at update 21 (replay from checkpoint
16 passed it). Stopped to resume v3; durable checkpoint 16 kept.
