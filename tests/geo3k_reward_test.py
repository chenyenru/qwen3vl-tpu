import pytest

from qwen3vl.reward_fn import geo3k


def test_geo3k_format_contract():
    assert geo3k.format_reward(r'<think>Reason.</think>\boxed{42}') == 1
    assert geo3k.format_reward(r'<answer>42</answer>') == 0
    assert geo3k.format_reward(r'\boxed{42}') == 0


def test_geo3k_reward_uses_boxed_math_answer():
    accuracy, formatting = geo3k.score(
        [r'<think>Compute.</think>\boxed{\frac{1}{2}}', r'\boxed{3}'],
        [['0.5'], ['2']],
    )
    assert accuracy == [1.0, 0.0]
    assert formatting == [1.0, 0.0]
    assert .9 * accuracy[0] + .1 * formatting[0] == 1.0


def test_geo3k_rejects_ambiguous_labels():
    with pytest.raises(ValueError, match='exactly one'):
        geo3k.score(['x'], [['1', '2']])
    with pytest.raises(ValueError, match='cardinality'):
        geo3k.score(['x'], [])
