"""verl single-turn agent loop that drops the stop token, as the TPU sampler did.

The TPU run cut each answer at its first stop token (qwen3vl/sampler.py,
_trim_generated_row): the stop token and its log-probability were never part
of the completion, so it was not trained on, and the DAPO overlong length and
the truncation count excluded it. vLLM returns the stop token and verl gives it
loss mask 1. This loop removes it from the response ids, mask and rollout
log-probs before verl builds the batch, so the loss, the length penalty and the
held-out truncation count (no stop token within 4,096 tokens, i.e.
overlong_reward == -1) follow v3.

run.sh registers it through actor_rollout_ref.rollout.agent.agent_loop_config_path
(agent_loop.yaml) and puts this directory on PYTHONPATH.
"""

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

# protocol-train.json decoding.stop_token_ids: <|endoftext|>, <|im_end|>; the
# model's generation_config.json eos_token_id, which vLLM stops on.
STOP_TOKEN_IDS = frozenset({151643, 151645})


def trim_stop_token(output: AgentLoopOutput) -> AgentLoopOutput:
  """Drops a final generated stop token with its mask and log-prob entries."""
  ids, mask = output.response_ids, output.response_mask
  if ids and mask and ids[-1] in STOP_TOKEN_IDS and mask[-1] == 1:
    output.response_ids = ids[:-1]
    output.response_mask = mask[:-1]
    if output.response_logprobs is not None:
      output.response_logprobs = output.response_logprobs[:-1]
  return output


class StopTrimmedSingleTurnAgentLoop(SingleTurnAgentLoop):

  async def run(self, sampling_params, **kwargs) -> AgentLoopOutput:
    return trim_stop_token(await super().run(sampling_params, **kwargs))
