"""CPU tests for continuously batched rollout chunks: Qwen3VLVanillaRollout.generate_continuous and
generate_in_chunks(continuous=True, QWEN3VL_DECODE_CB_SLOTS)."""

from unittest import mock

import numpy as np
import pytest
from tunix.rl.rollout import base_rollout

from qwen3vl.grpo import runtime
from qwen3vl.rollout import qwen3vl_vanilla_rollout as rollout_lib
from tests.decode_group_runtime_test import _ChunkRollout
from tests.qwen3vl_vanilla_rollout_test import _FakeProcessor, _FakeSampler


class _ContinuousSampler(_FakeSampler):

  def generate_continuous_with_tokens(self, groups, slots, segment_steps, min_slots):
    self.groups = list(groups)
    self.cb_args = (slots, segment_steps, min_slots)
    outs = []
    for g in groups:
      out = self.generate_with_tokens(**g)
      # Tag each row with its prompt so the regrouping order is visible.
      out['texts'] = list(g['prompts'])
      out['completion_tokens'] = [np.asarray([s], np.int32) for s in g['row_seeds']]
      outs.append(out)
    return outs


def _rollout():
  with mock.patch.object(rollout_lib.qwen3vl_sampler_lib, 'Qwen3VLSampler', _ContinuousSampler):
    return rollout_lib.Qwen3VLVanillaRollout(
        model=object(), processor=_FakeProcessor(), cache_config_or_size=128,
        forced_vision_length=4096, forced_vision_windows=5, forced_vision_hw=4096)


def _cfg(seed=1, **kw):
  cfg = base_rollout.RolloutConfig(max_tokens_to_generate=4, max_prompt_length=8, temperature=1.0, **kw)
  cfg.seed = seed
  return cfg


def test_generate_continuous_splits_rows_into_admission_groups() -> None:
  r = _rollout()
  reqs = [dict(prompts=[f'c{c}r{i}' for i in range(4)], rollout_config=_cfg(c), images=None,
               row_seeds=[10 * c + i for i in range(4)], vision_target=(1024, 2, 1024)) for c in range(3)]
  outs = r.generate_continuous(reqs, admit_rows=2, slots=4, segment_steps=8, min_slots=2)
  sent = r._sampler.groups
  assert len(sent) == 6 and [g['row_seeds'] for g in sent] == [[0, 1], [2, 3], [10, 11], [12, 13], [20, 21], [22, 23]]
  # Per-row share of the hard caps (4096 patches / 4 rows per request * 2 rows), not the chunk target.
  assert all((g['forced_vision_length'], g['forced_vision_windows'], g['forced_vision_hw']) == (2048, 3, 2048)
             for g in sent)
  assert r._sampler.cb_args == (4, 8, 2)
  assert all(g['cache_size'] == 8 + 4 for g in sent)  # prompt width + max_new_tokens
  assert [o.text for o in outs] == [[f'c{c}r{i}' for i in range(4)] for c in range(3)]
  assert [[int(t[0]) for t in o.tokens] for o in outs] == [[10 * c + i for i in range(4)] for c in range(3)]
  assert all(o.left_padded_prompt_tokens.shape == (4, 8) for o in outs)


def test_generate_continuous_rejects_bad_requests() -> None:
  r = _rollout()
  ok = dict(prompts=['a', 'b'], rollout_config=_cfg(), images=None, row_seeds=[1, 2])
  with pytest.raises(ValueError, match='row seed'):
    r.generate_continuous([dict(ok, row_seeds=None)], admit_rows=2, slots=2)
  with pytest.raises(ValueError, match='divisible'):
    r.generate_continuous([ok], admit_rows=4, slots=4)
  with pytest.raises(ValueError, match='identical sampling'):
    other = base_rollout.RolloutConfig(max_tokens_to_generate=5, max_prompt_length=8, temperature=1.0)
    r.generate_continuous([ok, dict(ok, rollout_config=other)], admit_rows=2, slots=2)
  with pytest.raises(ValueError, match='equal-size'):
    r.generate_continuous([ok, dict(ok, prompts=['a'], row_seeds=[1])], admit_rows=1, slots=2)


class _CBChunkRollout(_ChunkRollout):

  def generate_continuous(self, requests, admit_rows, slots, segment_steps, min_slots):
    self.calls.append(('continuous', [r['rollout_config'].seed for r in requests], admit_rows, slots,
                       segment_steps, min_slots))
    for r in requests:
      assert r['row_seeds'] == self.row_seeds(r['rollout_config'].seed, len(r['prompts']))
    return [self._out(r['prompts'], r['rollout_config'].seed) for r in requests]


@pytest.mark.parametrize('group', [1, 2])
def test_generate_in_chunks_continuous_uses_one_pool_and_chunk_seeds(monkeypatch, group) -> None:
  monkeypatch.setattr(runtime, 'DECODE_GROUP', group)
  monkeypatch.setattr(runtime, 'DECODE_CB_SLOTS', 8)
  monkeypatch.setattr(runtime, 'DECODE_CB_ADMIT', 2)
  monkeypatch.setattr(runtime, 'DECODE_CB_SEGMENT', 16)
  monkeypatch.setattr(runtime, 'DECODE_CB_MIN_SLOTS', 4)
  rollout = _CBChunkRollout()
  cfg = _cfg(7)
  prompts = [f'p{i}' for i in range(8)]
  out = runtime.generate_in_chunks(rollout, prompts, [None] * 8, cfg, 4, 1, continuous=True)
  assert out.text == [f'p{i}@{7000 + i // 2}' for i in range(8)]
  assert cfg.seed == 7
  assert rollout.calls == [('continuous', [7000, 7001, 7002, 7003], 2, 8, 16, 4)]


def test_generate_in_chunks_continuous_off_by_default(monkeypatch) -> None:
  monkeypatch.setattr(runtime, 'DECODE_GROUP', 2)
  monkeypatch.setattr(runtime, 'DECODE_CB_SLOTS', 8)
  rollout = _CBChunkRollout()
  # continuous=False (held-out evaluation): grouped decode as before.
  runtime.generate_in_chunks(rollout, [f'p{i}' for i in range(8)], [None] * 8, _cfg(7), 4, 1)
  assert [c[0] for c in rollout.calls] == ['group', 'group']
  monkeypatch.setattr(runtime, 'DECODE_CB_SLOTS', 0)
  rollout = _CBChunkRollout()
  runtime.generate_in_chunks(rollout, [f'p{i}' for i in range(8)], [None] * 8, _cfg(7), 4, 1, continuous=True)
  assert [c[0] for c in rollout.calls] == ['group', 'group']


def test_single_chunk_still_uses_continuous_batching(monkeypatch) -> None:
  monkeypatch.setattr(runtime, 'DECODE_CB_SLOTS', 8)
  rollout = _CBChunkRollout()
  out = runtime.generate_in_chunks(rollout, [f'p{i}' for i in range(4)], [None] * 4, _cfg(3), 1, 1, continuous=True)
  assert [c[0] for c in rollout.calls] == ['continuous']
  assert out.text == [f'p{i}@3000' for i in range(4)]


def test_generate_continuous_rejects_mixed_images() -> None:
  r = _rollout()
  a = dict(prompts=['a', 'b'], rollout_config=_cfg(), images=None, row_seeds=[1, 2])
  b = dict(a, images=['x', 'y'], row_seeds=[3, 4])
  for reqs in ([a, b], [b, a]):
    with pytest.raises(ValueError, match='every request or no request'):
      r.generate_continuous(reqs, admit_rows=2, slots=2)
