"""Regression tests for fast-checkpoint to slow-processor pixel limits."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from qwen3vl.utils import _restore_image_pixel_limits, load_processor


class ImageProcessorLimitsTest(unittest.TestCase):

  def _load(self, config):
    # Exercise the actual loader boundary without downloading a tokenizer.
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'preprocessor_config.json'
      path.write_text(json.dumps(config))
      with (
          mock.patch('transformers.AutoTokenizer.from_pretrained'),
          mock.patch(
              'transformers.models.qwen2_vl.processing_qwen2_vl.Qwen2VLProcessor'
          ) as processor,
      ):
        load_processor(directory)
      return processor.call_args.kwargs['image_processor']

  def _large_area_config(self):
    return {
        'image_processor_type': 'Qwen2VLImageProcessorFast',
        'size': {'shortest_edge': 65536, 'longest_edge': 16777216},
        'min_pixels': None, 'max_pixels': None,
        'patch_size': 16, 'merge_size': 2, 'temporal_patch_size': 2,
        'image_mean': [0.5, 0.5, 0.5], 'image_std': [0.5, 0.5, 0.5],
    }

  def test_saved_size_survives_null_legacy_limits(self):
    processor = self._load(self._large_area_config())
    self.assertEqual(processor.size, {
        'shortest_edge': 65536, 'longest_edge': 16777216,
    })
    self.assertEqual(processor.min_pixels, 65536)
    self.assertEqual(processor.max_pixels, 16777216)
    self.assertEqual(processor.patch_size, 16)
    self.assertEqual(processor.merge_size, 2)
    self.assertEqual(processor.image_mean, [0.5, 0.5, 0.5])

  def test_saved_size_survives_absent_legacy_limits(self):
    processor = self._load({'size': {
        'shortest_edge': 4096, 'longest_edge': 4194304,
    }})
    self.assertEqual(processor.min_pixels, 4096)
    self.assertEqual(processor.max_pixels, 4194304)

  def test_non_null_legacy_limits_override_size(self):
    config = self._large_area_config()
    config.update(min_pixels=4096, max_pixels=2000000)
    processor = self._load(config)
    self.assertEqual(processor.size, {
        'shortest_edge': 4096, 'longest_edge': 2000000,
    })
    self.assertEqual(processor.max_pixels, 2000000)

  def test_partial_legacy_override_preserves_other_saved_limit(self):
    config = self._large_area_config()
    config['max_pixels'] = 22000000
    processor = self._load(config)
    self.assertEqual(processor.size, {
        'shortest_edge': 65536, 'longest_edge': 22000000,
    })

  def test_missing_limits_keep_processor_defaults(self):
    default = Qwen2VLImageProcessor()
    processor = self._load({})
    self.assertEqual(processor.size, default.size)
    self.assertEqual(processor.min_pixels, default.min_pixels)
    self.assertEqual(processor.max_pixels, default.max_pixels)

  def test_invalid_limits_fail_closed(self):
    for value in (0, -1, True, 1.5, '1000'):
      with self.subTest(value=value), self.assertRaises(ValueError):
        _restore_image_pixel_limits(Qwen2VLImageProcessor(), {
            'size': {'longest_edge': value},
        })
    with self.assertRaisesRegex(ValueError, 'exceeds'):
      _restore_image_pixel_limits(Qwen2VLImageProcessor(), {
          'min_pixels': 10000, 'max_pixels': 1000,
      })

  def test_real_image_above_old_cap_is_not_downscaled(self):
    processor = self._load(self._large_area_config())
    # 1.44 MP, above the erroneous 1,003,520 cap but below saved 16.78 MP.
    encoded = processor(images=[Image.new('RGB', (800, 1792))])
    np.testing.assert_array_equal(encoded['image_grid_thw'], [[1, 112, 50]])
    self.assertEqual(encoded['pixel_values'].shape, (5600, 1536))

  def test_real_small_image_uses_saved_minimum(self):
    processor = self._load(self._large_area_config())
    encoded = processor(images=[Image.new('RGB', (64, 64))])
    np.testing.assert_array_equal(encoded['image_grid_thw'], [[1, 16, 16]])

  def test_processor_save_reload_preserves_limits(self):
    processor = self._load(self._large_area_config())
    with tempfile.TemporaryDirectory() as directory:
      processor.save_pretrained(directory)
      saved = json.loads((Path(directory) / 'preprocessor_config.json').read_text())
    reloaded = self._load(saved)
    self.assertEqual(reloaded.size, processor.size)


if __name__ == '__main__':
  unittest.main()
