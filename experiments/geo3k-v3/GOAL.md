# Optimization goal (agreed with the user 2026-10-12 ~11:00 UTC)

v3 restarts on code that is (1) as correct as fp32 within bf16 noise, then (2) as fast as practical.
Correctness first, then optimization. v3 stays PAUSED until the user approves the restart.

## Stage 1: correctness gate (TPU, all 8 hosts, vs a true fp32 reference: fp32 params, fp32 vision, highest matmul)
- C1 (revised with the user 2026-10-12 ~12:50): vs a dtype-audited fp32 reference on real sampled completions, each
  candidate's pooled per-token |d logp| <= 1.2x the mb1 + QWEN3VL_LOGITS_F32 baseline, and no row > 1.5x its own mb1
  error. (The absolute 0.005 bound is unreachable even for today's code on real long completions: mb1 pooled 0.0069.)
- C2 on-policy gradients (ratio ~1) vs fp32 gradient: mb2 and any bucket within 1.5x of mb1's error.
- C3 padding inertness: same row in bucket 3072 vs 4096 within C1/C2 tolerance.
- C4 rollout vs training logp agreement: importance ratio mean ~1, spread no worse than today.
- C5 the 6-9 nat outlier tokens: explained; fixed or shown inherent to bf16.
- C6 CPU suite on branch geo3k-v3-opt-20261012 (chenyenru/qwen3vl-tpu): all pass or pre-existing failures explained.
- C7 grouped decode: same distribution (passed, analysis/group-check/RESULTS.md).
- C8 training stays finite without the per-micro-step NaN-probe sync (QWEN3VL_DEBUG_NONFINITE=0); the step-1 NaN of the
  dynamic-sampling run (suspected async race) must not return. If finite: make the probe non-blocking (async copy, lagged check).

## Stage 2: optimization (only after Stage 1; every change must keep Stage 1 passing)
- Report and optimize both phases of a rollout step separately (user, 2026-10-12): generation (slowest host) and
  training (4 optimizer updates). Baseline today: generation ~390 s, training ~475 s; mb1 candidate ~315 / ~266 s;
  mb2 + f32 logits ~314 / ~214 s.
- Targets: whole step <= 525 s (~9 h / 240 steps), stretch <= 450 s; training phase <= 200 s (stretch <= 160 s).
- Training ideas queued: per-micro sync removal (C8), lighter remat (HBM headroom), less padding (buckets/packing),
  mesh layout (less TP all-reduce), micro-batch 4, compile time.
- STOP RULE (user): stop when the next idea is worth less than ~5%, applied per phase (generation, training). Then merge into source/
  (protocol hashes, source_patches/performance, test_preflight.py, restage) and ask the user to restart v3.

## Reviews (user, 2026-10-12)
- Ask both Fable and Codex (read-only) to review: the code changes, the Stage-1 correctness evidence before declaring the
  gate passed, and the merge before restaging. Record both reviews and how each finding was resolved.

## Status (2026-10-12 11:45 UTC)
- C1 pass with QWEN3VL_LOGITS_F32=1 (required for mb2); C2 pass (mb2 1.12x mb1); C3 pass; C5 explained (bf16
  sensitivity in repeated text; 'near-tie' wording superseded at 20:00, see correctness2/RESULTS.md); C7 pass. Pending: C4 (ratios in the sync-off run), C6 (CPU suite), C8.
  Evidence: analysis/correctness/RESULTS.md. Reviews of this evidence: to request from Fable and Codex.
- 12:15 UTC: reviews 2 (Fable, Codex) both: Stage 1 NOT passed (reference not fully fp32, gradients not on-policy,
  C3 not measured directly, per-row C1 rule undefined, C7 thin). Actions: reviews/review2-resolution-plan.md;
  correctness2 bench + HF fp32 check + group-check v2. C6 passed (pre-existing failures only, cpu-suite/RESULTS.md).
  C8: finite for 8 updates with the per-micro sync off (nonfinite-off/RESULTS.md); training phase -10%.
- 12:50 UTC: correctness2 (real completions, audited fp32 ref): mb2 pooled 1.01x mb1 (rows 0.74-1.37x) -> C1 PASS under
  the revised rule; C2 pass (mb2 grad cos 0.87 vs mb1 0.69 to fp32); C3 pass (direct grad cos 0.997); clipping negligible.
  Open, non-blocking, pre-existing: bf16-vs-fp32 gradient cosine 0.69-0.87 on this batch (record; revisit after the gate).
  Pending: HF independent fp32 check (C5), group-check2 (C7), Fable+Codex review of the new evidence.
- 20:00 UTC: C5 closed (HF fp32 == our fp32 at the outliers; HF bf16 shows comparable multi-nat errors). C7 pass
  (group-check2: grouped decode perturbs less than reordering rows; -38% decode). HF fp32 validates our fp32 reference on
  real rows (mean 0.0004). Remat: <5% at mb2 -> not adopted. Full-candidate trainer run in progress.
  Next: Fable + Codex review 3 of correctness2, group-check2, HF checks, nonfinite-off, remat.
- 20:40 UTC: user chose to prepare the restart before the remaining benches. Full candidate passed (attempt7: warm update
  ~49.6 s, training ~200 s/step, rollout <=313 s, est. ~530 s/step, 8 finite updates, peak HBM 79.8 GiB). Merge applied:
  backup analysis/pre-merge-20261012/, staged diff analysis/merge-20261012/merge.diff, manifest 9b2d458caf58, preflight 13/13,
  23 files hash-verified on all 8 workers, TPU READY+IDLE, no v3 checkpoints (fresh start). Fable+Codex merge review:
  GO conditional on the recorded fixes (done). Waiting for the user's go to lift PAUSE.
- 2026-10-13 ~02:00 UTC (round 4, dev-opt4): user chose continuous batching (CB) for generation and asked for
  correctness3/c4 before any merge; later: keep held-out eval at prompt width 1024, stop optimizing, prepare the merge.
  Results: CB rollout step 547.8 -> 474.1 s; + rollout prompt width 384 and buckets [1024,1536,3072,4096,4480] -> 423.5 s
  (integ-cb, integ-p384). Gate: C2 PASS (correctness3: mb2 error 0.65x mb1 vs fp32, exact ratio 1); C3 PASS (buckets
  2048-5120, correctness3; width 384 bitwise-inert in fp32 and buckets 1024/1536/4480 within bf16 noise, correctness3b); C4 PASS (c4cb: merged numerics halve the
  per-token sampler-trainer spread vs pre-merge); C7 for CB PASS (cb-check, c4cb, c4p384: CB == grouped on every token).
  Reviews 5-7 (Fable + Codex): no blocking finding. Merge staged in analysis/merge-20261013 (not applied); v3 PAUSED.
