"""CPU tests for grouped rollout chunks: Qwen3VLVanillaRollout.generate_group and generate_in_chunks(QWEN3VL_DECODE_GROUP)."""

from unittest import mock

import numpy as np
import pytest
from tunix.rl.rollout import base_rollout

from qwen3vl.grpo import runtime
from qwen3vl.rollout import qwen3vl_vanilla_rollout as rollout_lib
from tests.qwen3vl_vanilla_rollout_test import _FakeProcessor, _FakeSampler


class _GroupSampler(_FakeSampler):

  def generate_group_with_tokens(self, requests):
    self.group_requests = list(requests)
    return [self.generate_with_tokens(**r) for r in requests]


def _rollout():
  with mock.patch.object(rollout_lib.qwen3vl_sampler_lib, 'Qwen3VLSampler', _GroupSampler):
    return rollout_lib.Qwen3VLVanillaRollout(
        model=object(), processor=_FakeProcessor(), cache_config_or_size=128,
        forced_vision_length=4096, forced_vision_windows=5, forced_vision_hw=4096)


def test_generate_group_forwards_each_request() -> None:
  r = _rollout()
  cfg = base_rollout.RolloutConfig(max_tokens_to_generate=4, max_prompt_length=8, temperature=1.0)
  outs = r.generate_group([
      dict(prompts=['a', 'b'], rollout_config=cfg, images=None, row_seeds=[1, 2], vision_target=(1024, 2, 1024)),
      dict(prompts=['c', 'd'], rollout_config=cfg, images=None, row_seeds=[3, 4], vision_target=None),
  ])
  sent = r._sampler.group_requests
  assert [s['row_seeds'] for s in sent] == [[1, 2], [3, 4]]
  assert (sent[0]['forced_vision_length'], sent[0]['forced_vision_windows']) == (1024, 2)
  assert sent[1]['forced_vision_length'] == 4096  # hard caps when no target
  assert len(outs) == 2 and all(o.left_padded_prompt_tokens.shape == (2, 8) for o in outs)
  with pytest.raises(ValueError, match='row seed'):
    r.generate_group([dict(prompts=['a'], rollout_config=cfg, row_seeds=None)])


def test_row_seeds_are_distinct_and_deterministic() -> None:
  r = _rollout()
  seeds = r.row_seeds(1005, 64)
  assert len(set(seeds)) == 64 and seeds == r.row_seeds(1005, 64)
  assert set(seeds).isdisjoint(r.row_seeds(1004, 64))
  assert all(0 <= s < 2**32 for s in seeds)


class _ChunkRollout:
  """generate / generate_group / row_seeds stand-in that tags each output row."""

  def __init__(self):
    self.calls = []

  def _out(self, prompts, seed):
    return rollout_lib.Qwen3VLRolloutOutput(
        text=[f'{p}@{seed}' for p in prompts], logits=None,
        tokens=[np.asarray([len(p)], np.int32) for p in prompts],
        left_padded_prompt_tokens=np.zeros((len(prompts), 3), np.int32),
        logprobs=[np.zeros(1, np.float32) for _ in prompts],
        prompt_seq_len=3, terminated=[True] * len(prompts))

  def generate(self, prompts, rollout_config, images):
    self.calls.append(('generate', rollout_config.seed))
    return self._out(prompts, rollout_config.seed)

  def generate_group(self, requests):
    self.calls.append(('group', [r['rollout_config'].seed for r in requests]))
    for r in requests:
      assert r['row_seeds'] == self.row_seeds(r['rollout_config'].seed, len(r['prompts']))
    return [self._out(r['prompts'], r['rollout_config'].seed) for r in requests]

  def row_seeds(self, seed, count):
    return [seed * 100 + i for i in range(count)]


@pytest.mark.parametrize('group', [1, 2, 4])
def test_generate_in_chunks_groups_preserve_order_and_seeds(monkeypatch, group) -> None:
  monkeypatch.setattr(runtime, 'DECODE_GROUP', group)
  rollout = _ChunkRollout()
  cfg = base_rollout.RolloutConfig(max_tokens_to_generate=4, max_prompt_length=3)
  cfg.seed = 7
  prompts = [f'p{i}' for i in range(8)]
  out = runtime.generate_in_chunks(rollout, prompts, [None] * 8, cfg, 4, 1)
  assert out.text == [f'p{i}@{7000 + i // 2}' for i in range(8)]
  assert cfg.seed == 7
  if group == 1:
    assert rollout.calls == [('generate', 7000 + i) for i in range(4)]
  else:
    assert rollout.calls == [('group', [7000 + i for i in range(g, g + group)])
                             for g in range(0, 4, group)]


def test_generate_in_chunks_falls_back_when_group_does_not_divide(monkeypatch) -> None:
  monkeypatch.setattr(runtime, 'DECODE_GROUP', 3)
  rollout = _ChunkRollout()
  cfg = base_rollout.RolloutConfig(max_tokens_to_generate=4, max_prompt_length=3)
  cfg.seed = 1
  runtime.generate_in_chunks(rollout, [f'p{i}' for i in range(8)], [None] * 8, cfg, 4, 1)
  assert [c[0] for c in rollout.calls] == ['generate'] * 4


def test_unapplied_group_flag_is_logged(monkeypatch, caplog) -> None:
  monkeypatch.setattr(runtime, 'DECODE_GROUP', 3)
  cfg = base_rollout.RolloutConfig(max_tokens_to_generate=4, max_prompt_length=3)
  cfg.seed = 1
  with caplog.at_level('WARNING'):
    runtime.generate_in_chunks(_ChunkRollout(), [f'p{i}' for i in range(8)], [None] * 8, cfg, 4, 1)
  assert 'QWEN3VL_DECODE_GROUP=3 not applied' in caplog.text
