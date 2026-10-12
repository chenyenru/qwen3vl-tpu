from PIL import Image
import pytest

from qwen3vl.grpo.data import PrepareGeo3K, dataset_sampling_manifest
from qwen3vl.grpo.config import TrainerConfig
from qwen3vl.reward_fn.geo3k import INSTRUCTION


def test_geo3k_preserves_image_and_appends_instruction_once():
    row = PrepareGeo3K().map({
        'images': [Image.new('RGB', (80, 40))],
        'problem': '<image> What is x?', 'answer': '7',
    })
    assert row['image'].size == (80, 40)
    assert row['question'] == 'What is x? ' + INSTRUCTION
    assert row['label'] == ['7']


def test_geo3k_rejects_unsupported_image_count():
    with pytest.raises(ValueError, match='one image'):
        PrepareGeo3K().map({'images': [], 'problem': 'x?', 'answer': '7'})


def test_geo3k_manifest_has_correct_image_and_reward_semantics(monkeypatch):
    monkeypatch.setattr('qwen3vl.grpo.data._load_hf_dataset', lambda *args: list(range(5)))
    config = TrainerConfig.from_dict({'data': {'task': 'geo3k'}})
    manifest = dataset_sampling_manifest(config, process_count=1)
    assert manifest['prompt_dataset_scorer_semantics'] == 'verl-geo3k-mathruler-boxed-format-v1'
    assert manifest['prompt_dataset_image_semantics'] == 'processor-aspect-ratio-area-cap-v1'
    assert manifest['prompt_dataset_selected_rows'] == 5


def test_geo3k_preserves_padding_mask():
    row = PrepareGeo3K().map({
        'images': [Image.new('RGB', (80, 40))],
        'problem': 'x?', 'answer': '7', 'sample_weight': 0.0,
        'source_index': 3, 'epoch': -1,
    })
    assert row['sample_weight'] == 0.0
    assert row['source_index'] == 3
    assert row['epoch'] == -1
