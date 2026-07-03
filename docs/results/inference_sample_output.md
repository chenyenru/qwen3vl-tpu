# Inference — sample run (pipeline A)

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

**Output** (truncated at the 64-token cap):

```
This image captures a beautiful and iconic scene: **the Tokyo Skytree,
framed by blooming cherry blossoms (sakura) against a clear blue sky.**

Here's a breakdown of the content:

*   **Foreground & Framing:** The image is shot from a low angle,
looking up through the branches
```

Reproduce:

```bash
bash scripts/start_ray_cluster.sh
bash scripts/run_inference.sh        # NUM_PROMPTS=4 for all four built-in questions
```

The four built-in questions in the driver: "What is the content of this image?",
"Describe the content of this image in detail.", "What's in the image?", "Where
is this image taken?". Raise `max_tokens` in
`examples/multi_modal_inference.py` for fuller captions.
