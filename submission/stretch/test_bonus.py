"""Reproducible S3/S4 examples; run explicitly with pytest submission/stretch."""

import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.json_verifier import verify_json
from submission.stretch.objective_variant import fixed_length_loss


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity":12}', "12"),
    (' {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity":0}', "0"),
])
def test_json_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity":9,"net_quantity":12}',
    '{"net_quantity":12,"net_quantity":9}',
    '{"net_quantity":true}', '{"net_quantity":false}',
    '{"net_quantity":12.0}', '{"net_quantity":"12"}',
    '{"net_quantity":13}', '{"net_quantity":null}',
    '{"net_quantity":NaN}', '{"net_quantity":Infinity}',
    '{"net_quantity":12,"extra":0}', '{"extra":12}',
    '[12]', '12', 'null', '{"net_quantity":12} trailing',
])
def test_json_rejects_exploits(text):
    assert verify_json(text, "12") == 0.0


def test_json_truncation_and_reference_contract():
    assert verify_json('{"net_quantity":12}', "12", True) == 0.0
    assert verify_json('{"net_quantity":12}', "012") == 0.0
    assert verify_json('{"net_quantity":12}', "12", 0) == 0.0


def test_fixed_length_hand_calculation():
    # Numerator = -1 + 1 + 1 + 1 = 2. Batch=2, max_len=4: loss = 2/8.
    losses, masks = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert fixed_length_loss(losses, masks, 4) == 0.25
    assert aggregate_loss(losses, masks, "grpo") == 0.0
    assert aggregate_loss(losses, masks, "dapo") == 0.5
    # Adding masked padding must not change the fixed-denominator objective.
    assert fixed_length_loss([[-1.0, 999.0], [1.0, 1.0, 1.0]], [[1, 0], [1, 1, 1]], 4) == 0.25


def test_fixed_length_zero_and_invalid_inputs():
    assert fixed_length_loss([], [], 4) == 0.0
    assert fixed_length_loss([[7.0]], [[0]], 4) == 0.0
    for losses, masks, limit in [([[1.0, 2.0]], [[1, 1]], 1),
                                 ([[1.0]], [[True]], 4),
                                 ([[float("nan")]], [[0]], 4),
                                 ([[1.0]], [[1]], True)]:
        with pytest.raises(ValueError):
            fixed_length_loss(losses, masks, limit)
