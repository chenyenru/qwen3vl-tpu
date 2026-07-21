# Vanilla ChartQA pass@64: Tunix Review Gate

This evaluator restores the actor subtree from a full-state Orbax GRPO
checkpoint and runs the same pure-JAX inference stack as training:

`Qwen3VLVanillaRollout` → `Qwen3VLSampler`

The implementation is
[`scripts/eval_chartqa_vanilla_passk.py`](../scripts/eval_chartqa_vanilla_passk.py),
with deterministic and aggregation helpers in
[`qwen3vl/chartqa_passk.py`](../qwen3vl/chartqa_passk.py).

## Tunix comparison

The draft was reviewed against
`GRPOLearner._generate_and_compute_advantage()`, `RLLearner._prepare_data()`,
the `RLLearner` evaluation lifecycle, and `RLCluster.generate()` in the
vendored Tunix revision.

| Contract | Tunix behavior | Standalone evaluator | Result |
|---|---|---|---|
| Rollout types | Builds `base_rollout.RolloutConfig`; returns `base_rollout.RolloutOutput` | Uses the same config and `Qwen3VLVanillaRollout`; validates text, token-row, and prompt-row cardinality | Match |
| Prompt repetition | `np.repeat(prompt, sample_repeat)`, so each prompt's `G` samples are contiguous | Evaluates candidate indices `0..G-1` contiguously per document | Match |
| Rollout micro-batching | `RLCluster.generate()` chunks then concatenates in input order | Batch size one, preserving the same ordering | Match; intentional memory-safe specialization |
| Prompt preparation | Chat template with generation prompt; image associated one-to-one with prompt | Exact GRPO system prompt and chat template; RGB image resized to 512×512 | Match |
| Sampling | Config controls temperature, top-p, top-k, prompt and response limits | temperature 1.0, top-p 0.95, unrestricted top-k, prompt 768, response 128, cache 1,536 | Match |
| Padding and IDs | Uses `rollout.pad_id()`/`eos_id()`; completion tensors are right-padded | Uses both rollout IDs; raw token rows stay unchanged and a right-padded 128-token row is constructed only for contract checking | Match |
| Termination | Completion length stops at padding and EOS is recorded by rollout output | Preserves sampler `terminated`; token inference is only a fallback for engines lacking metadata | Match |
| Alignment | Repeated prompts, completions, labels, tokens, and reward inputs retain the same row order | Stable trajectory ID `<doc_id>_<candidate_index>` and aligned candidate arrays | Match |
| Reward | Reward functions receive aligned prompt/completion/label arrays | Reports canonical ChartQA ±5% and the training reward's strict ±1% | Match plus explicit dual scoring |
| Aggregation | Tunix metrics declare mean/min/max/sum reducers | Stores empirical prefix pass@k (`any(correct[:k])`) per document and merges shard numerators weighted by document/split counts | Intentional metric definition; never averages shard averages |
| Evaluation lifecycle | One generation pass in `Mode.EVAL`; no `num_iterations` replay | One generation per candidate and no replay or optimizer mutation | Match |
| Trainer-only work | Embedded eval also builds advantages, optional reference/old log-probs, `TrainExample`, and actor eval loss | Omits all of these | Intentional: pass@k needs rollout and scoring, not GRPO training diagnostics |
| Checkpoint load | Actor state is already resident in the learner | Partially restores only the `model` subtree into the vanilla rollout model | Intentional standalone equivalent; hardware smoke is the restore gate |

The evaluator writes every shard's JSONL and summary before its `_SUCCESS`
marker. A checkpoint-level `_SUCCESS` is written only after all 256 shard
summaries merge to exactly 2,500 unique document IDs and the expected
candidate count.

`pass@k` is a binary solve indicator for each document: it is 1 when any of
the first `k` generated candidates is correct and 0 otherwise. The reported
dataset metric is the mean of those indicators. Stored outputs carry the
`prefix_any_v1` metric-semantics tag; retrying an older completed output
rescores its saved candidate outcomes under this definition without rerunning
generation.

## Verification status

The CPU contract suite is run with TPU discovery disabled because the live
trainer owns the libtpu lock:

```bash
JAX_PLATFORMS=cpu PYTHONPATH="$PWD:$PWD/vendor/tunix" \
  "$VENV_PYTHON" -m pytest -q \
  tests/chartqa_vanilla_passk_test.py \
  qwen3vl/rollout/test_qwen3vl_vanilla_rollout.py
```

The initial gate passed 18 tests. The final gate also includes full-state
Orbax subtree restore argument/shape validation, retry skipping, negative top-k normalization,
and shell/Python syntax checks. Hardware execution is
blocked until these tests remain green. The jobman task then runs a mandatory
all-eight-worker smoke (checkpoint 224, one shard per worker, two candidates)
before it can start the five-checkpoint pass@64 evaluation.

Final result: 21 evaluator/rollout tests pass on CPU; the three GRPO
parity/metrics suites add another 23 passing tests.

## Next training run controlled delta

The next training run keeps ChartQA, Tunix-v1 GRPO, prompts, rewards,
batching, optimizer, and every other setting unchanged. Only these sampling
and length controls change:

- `QWEN3VL_ROLLOUT_PROMPT_LEN=18432`
- `QWEN3VL_MAX_NEW_TOKENS=18432`
- `QWEN3VL_MAX_SEQ_LEN=36864`
- `QWEN3VL_ROLLOUT_CACHE_SIZE=36864`
- `QWEN3VL_TEMPERATURE=1.0`
- `QWEN3VL_TOP_P=1.0`
- `QWEN3VL_TOP_K=-1` (normalized to unrestricted sampling before JAX)

A checkpoint-disabled compilation and HBM smoke is required before that full
training run.
