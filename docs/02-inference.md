# vLLM inference — unsupported

The TPU vLLM inference backend in this repository is known to be unreliable.
Its code and pinned dependencies remain for experiment provenance, but it is
not a supported workflow and is not part of the mainline correctness gate.

Use the pure-JAX vanilla rollout for supported training and pass@k work:

- [Vanilla GRPO](03-rl-vanilla.md)
- [Vanilla pass@k](05-passk-eval.md)

Historical vLLM commands and results may not represent the current source,
hardware, or metric semantics.
