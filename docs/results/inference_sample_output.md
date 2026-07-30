# Archived vLLM inference sample

> Historical record only. TPU vLLM inference is unsupported, and these results
> are not current correctness or performance guidance.

Reference end-to-end run of `Qwen3-VL-8B-Instruct` (dense path) on a TPU v5p-64
via vLLM + `tpu-inference`, tensor-parallel 4 with the Ray executor across all 8
hosts. The bundled `cherry_blossom.jpg` (Tokyo Skytree framed by sakura,
1770×1180) was captioned correctly on the first try.

| Metric | Value |
|---|---|
| Init (incl. compile) | 305.66 s (compile 301.12 s; re-runs hit the JAX cache) |
| Inference (1 prompt) | 26.14 s |
| Prompt throughput | 37.46 tok/s |
| Decode throughput | 2.45 tok/s |
| Sampling | `temperature=0.2`, `max_tokens=64` |

**Question:** "What is the content of this image?"

**Historical output** (truncated at the 64-token cap):

```text
This image captures a beautiful and iconic scene: **the Tokyo Skytree,
framed by blooming cherry blossoms (sakura) against a clear blue sky.**

Here's a breakdown of the content:

*   **Foreground & Framing:** The image is shot from a low angle,
looking up through the branches
```
