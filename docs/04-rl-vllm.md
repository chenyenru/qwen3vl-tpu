# vLLM GRPO rollout — unsupported

The in-process TPU vLLM rollout path is retained for experiment provenance.
It is known to be unreliable and is excluded from correctness, release, and
Jobman acceptance gates.

Do not use its historical speed or reward results as evidence for current
training correctness.

Use [vanilla GRPO](03-rl-vanilla.md).
