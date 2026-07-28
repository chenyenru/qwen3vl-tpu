# Rollout Prefill Debug Matrix

Use this when a host reaches `vision_prefill_model_start` but never reaches
`vision_prefill_model_dispatch_returned` or the post-rollout barrier.

Enable sample dumps for replay:

```bash
export QWEN3VL_DUMP_ROLLOUT_INPUTS=/tmp/qwen3vl_rollout_debug
```

Each process writes one JSON payload per outer chunk plus its PNG inputs. The
payload records the exact process-local, chunk-transformed seed and sampling
configuration. `image_files` is nested by prompt, so text-only and multi-image
rows are both replayable. The JSON file is published atomically after all of
its images have been written.

The launcher starts the grpomon monitor stack by default:

```bash
QWEN3VL_START_GRPOMON=1
QWEN3VL_RESTART_GRPOMON=1
```

Disable it only for non-TPU/unit-test runs:

```bash
export QWEN3VL_START_GRPOMON=0
```

## Matrix

Run a one-step small test with fixed prompt/image sizes:

```bash
export QWEN3VL_NUM_PROMPTS=2
export QWEN3VL_NUM_GENERATIONS=4
export QWEN3VL_MAX_STEPS=1
export QWEN3VL_MAX_IMAGE_SIZE=512
export QWEN3VL_ROLLOUT_PROMPT_LEN=768
```

| Test | Outer rollout splitting | Rollout FSDP | Internal chunked prefill |
| ---- | ----------------------- | ------------ | ------------------------ |
| A | off | off | off |
| B | on | off | on |
| C | off | on | on |
| D | on | on | on |

Suggested knobs:

```bash
# Outer rollout splitting off/on
unset QWEN3VL_ROLLOUT_BATCH_SIZE
export QWEN3VL_ROLLOUT_BATCH_SIZE=8

# Rollout FSDP off/on
export QWEN3VL_ROLLOUT_FSDP=0
export QWEN3VL_ROLLOUT_FSDP=1

# Internal chunked prefill debug switches
export QWEN3VL_DISABLE_CHUNKED_PREFILL=1
export QWEN3VL_PREFILL_CHUNK_SIZE=768
```

Replay a dumped failing chunk:

```bash
python -m qwen3vl.replay_rollout_chunk \
  --dump /tmp/qwen3vl_rollout_debug/step1_proc3_chunk0.json \
  --repeat 5
```

Interpretation:

- A passes, B fails: repeated `generate()` calls or local chunk lifecycle.
- A/B pass, C fails: local rollout FSDP or local-device collectives.
- All modes fail on the same dump: input-specific sampler/model issue.
- Failure stays with one physical worker: TPU worker/runtime issue.
- Failure moves with the dumped input: data-dependent issue.

## 2026-07-15 Smoke Result

Run:

```bash
RUN_NAME=qwen3vl8b_diag_D_G4_split_fsdp_prefill_20260715T213016Z
QWEN3VL_NUM_PROMPTS=2
QWEN3VL_NUM_GENERATIONS=4
QWEN3VL_MAX_STEPS=1
QWEN3VL_TRAIN_MICRO_BATCH_SIZE=16
QWEN3VL_ROLLOUT_BATCH_SIZE=4
QWEN3VL_ROLLOUT_FSDP=1
QWEN3VL_DUMP_ROLLOUT_INPUTS=/tmp/qwen3vl_rollout_debug
```

Result: Test D passed on the local v5p-64 run.

Key worker-0 markers:

```text
[step 1] rollout chunk 1/2 done ... elapsed_sec=91.11
[step 1] rollout chunk 2/2 done ... elapsed_sec=2.02
[step 1] local rollout complete sec=93.31 proc=0/8
[step 1] BARRIER EXIT ... post_rollout_1
[step 1] prompt_seq_len OK across 8 hosts: 768
[step 1] loss=0.0000
GRPO smoke complete
```

Worker 1 and worker 3 were checked directly after the run. Both reached
`local rollout complete`, `BARRIER EXIT`, `loss=0.0000`, and
`GRPO smoke complete`; neither had a live `python -m qwen3vl.grpo` process
afterwards.

The smoke result means the chunked vanilla rollout path is not inherently
wedging under this small G=4, split-prefill, rollout-FSDP configuration. The
post-rollout host barrier also worked as intended.

## Known Diagnostic Noise

The actor-load py-spy timeout can fire before actor loading eventually
completes:

```text
[pyspy timeout] stage=actor_load marker not reached after 900s
```

For long actor loads, treat this as diagnostic evidence rather than a run
failure. The timeout is still useful because the dump can show whether actor
load is blocked in safetensors sharding, TPU execution, or host I/O.

The 2026-07-15 smoke run also exposed a launcher bug: every worker printed
`GRPO smoke complete`, but `launcher.log` reported exit status 1 and showed
blank `exit=` lines. The cause was nested `bash -lc "..."` expansion in
`scripts/grpo_launch.sh`; the remote shell expanded `${exit_code}` before the
inner shell set it. The fix is to pass the remote script as one shell-quoted
argument and capture the Python exit code with `set +e` around the trainer.

Expected healthy launcher tail after the fix:

```text
[worker-hostname] exit=0; log=/tmp/qwen3vl_grpo_run_rebecca.log
GRPO smoke complete
```
