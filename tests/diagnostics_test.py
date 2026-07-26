"""Tests for best-effort multi-host diagnostic artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from qwen3vl import diagnostics


class DiagnosticsTest(unittest.TestCase):

  def test_identity_and_rollout_stage_files_are_written(self):
    old_env = {
        name: os.environ.get(name)
        for name in (
            'QWEN3VL_RUN_SAFE',
            'QWEN3VL_RUN_ID',
            'RUN_NAME',
            'QWEN3VL_IDENTITY_PATH',
            'QWEN3VL_ROLLOUT_SHAPES_PATH',
        )
    }
    try:
      with tempfile.TemporaryDirectory() as tmpdir:
        identity_path = Path(tmpdir) / 'identity.json'
        shapes_path = Path(tmpdir) / 'shapes.jsonl'
        os.environ['QWEN3VL_RUN_SAFE'] = 'diag_test'
        os.environ['QWEN3VL_RUN_ID'] = 'run-1'
        os.environ['RUN_NAME'] = 'run-1'
        os.environ['QWEN3VL_IDENTITY_PATH'] = str(identity_path)
        os.environ['QWEN3VL_ROLLOUT_SHAPES_PATH'] = str(shapes_path)

        diagnostics.write_identity_file()
        diagnostics.record_rollout_stage(
            'vision_prefill_model_start',
            pixel_values_shape=(4096, 1536),
            vision_grid_cu_seqlens=[0, 1024, 2048, 3072, 4096],
        )

        identity = json.loads(identity_path.read_text(encoding='utf-8'))
        self.assertEqual(identity['run_safe'], 'diag_test')
        self.assertEqual(identity['run_id'], 'run-1')

        lines = shapes_path.read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), 1)
        event = json.loads(lines[0])
        self.assertEqual(event['stage'], 'vision_prefill_model_start')
        self.assertEqual(event['pixel_values_shape'], [4096, 1536])

        last = diagnostics.last_stage_payload()
        self.assertEqual(last['stage'], 'vision_prefill_model_start')
        self.assertEqual(last['vision_grid_cu_seqlens'], [0, 1024, 2048, 3072, 4096])
    finally:
      for name, value in old_env.items():
        if value is None:
          os.environ.pop(name, None)
        else:
          os.environ[name] = value


if __name__ == '__main__':
  unittest.main()
