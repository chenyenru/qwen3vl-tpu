# Rollout timing — vanilla vs in-process vLLM (Qwen3-VL-8B GRPO)

> Historical record only. The vLLM backend is unsupported and these numbers
> are not current performance or correctness claims.

Recorded 2026-05-23 on `zhuangl-v5p-64` (8 hosts × 4 chips, mesh fsdp=8/tp=4).

**Identical config, same env (env 3, jax 0.9.2); only the rollout engine differs:**
`QWEN3VL_MODEL_SIZE=8b OVERFIT=1 LR=3e-6 GRAD_CLIP=1.0 G=4 (NUM_PROMPTS=1)
MAX_NEW_TOKENS=128 TEMP=1.0 TOP_P=0.95 MESH=8,4`, 6 steps. vLLM `hbm_util=0.15`.
Time = wall-clock around `rollout.generate()` per step (`rollout_sec` log line).

| step | vanilla (s) | vLLM (s) | note |
|---:|---:|---:|---|
| 1 | 51.13 | 11.65 | cold — rollout graph compile |
| 2 | 6.57 | 9.74 | still warming (shape compiles) |
| 3 | 6.14 | 2.52 | |
| 4 | 3.52 | 2.25 | |
| 5 | 2.55 | **0.77** | warmed + overfit (short completions) |
| 6 | 2.46 | **1.08** | warmed |

**Steady-state (steps 5-6, fully warmed + overfit):**
- vanilla ≈ **2.5 s** / 4 completions
- vLLM ≈ **0.9 s** / 4 completions
- **vLLM ≈ 2.7× faster** per rollout.

## Notes / caveats
- **Cold compile:** vanilla's pure-JAX decode-loop graph is much costlier to compile
  (51 s) than vLLM's openXLA decode (≈12 s) — one-time, amortized over a run.
- **Completions shorten as the policy overfits** (reward→1.0), so both engines speed
  up over steps; steps 5-6 (reward already 1.0 on both) are the fairest comparison.
- **Short generations here (128 tok).** vLLM's edge (continuous batching + paged KV)
  widens with longer generations / more completions per group — the 2.7× is a
  conservative, short-output figure.
- **Memory:** at **G=8** vanilla **OOM'd** at the train step (it holds a replicated
  full-precision 8B rollout copy *plus* the G=8 gradient program ~68 G), while vLLM
  completed G=8 (paged KV + `hbm_util=0.15`). So vLLM is both faster here and fits a
  larger group size.
- Single run per engine (no cross-run averaging); the trend is consistent and large.

**Bottom line:** the in-process vLLM rollout is ~2.7× faster per rollout on this
8B/G=4/128-tok setup (more at scale) and fits configs vanilla can't. Vanilla remains
the default fallback (`QWEN3VL_ROLLOUT_ENGINE` unset).
