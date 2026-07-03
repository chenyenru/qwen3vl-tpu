# Results — evidence that each pipeline works

| File | Pipeline | What it shows |
|---|---|---|
| [`inference_sample_output.md`](inference_sample_output.md) | A — inference | Correct cherry-blossom caption + throughput on v5p-64. |
| [`overfit_reward_curve.png`](overfit_reward_curve.png) | B — vanilla GRPO | 4B overfit reward climb `0.375 → 1.0`, held (stabilized recipe). |
| [`overfit_8b_vllm_reward_curve.png`](overfit_8b_vllm_reward_curve.png) | C — vLLM GRPO | 8B + vLLM rollout overfit reward climb `0.625 → 1.0`, held through step 30. |
| [`timing_vanilla_vs_vllm.md`](timing_vanilla_vs_vllm.md) | B vs C | Rollout wall-clock: vLLM ≈ 2.7× faster, fits G=8 where vanilla OOMs. |
| `cherry_blossom.jpg` | A — inference | The test image used by `run_inference.sh`. |

These are records of actual runs on the original v5p-64 slice. Your own numbers
will differ with hardware/config, but the trends (reward climbs to 1.0 and holds;
vLLM rollout faster) should reproduce.
