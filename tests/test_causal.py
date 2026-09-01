# SPDX-License-Identifier: MIT
"""Tests for causal direction construction and reversible intervention hooks."""

import pytest
import torch

from rlens.causal import (
    DirectionAblation, ablate_direction, continuation_equivalence_log_likelihood,
    matched_control_token, token_direction,
)


def test_token_direction_uses_transposed_jacobian_and_normalizes():
    jacobian = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    unembedding = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    result = token_direction(jacobian, unembedding, 1)
    expected = torch.tensor([1.0, 2.0])
    expected /= expected.norm()
    assert torch.allclose(result, expected)


def test_ablation_removes_projection_without_mutating_input():
    activation = torch.tensor([[3.0, 4.0]])
    original = activation.clone()
    result = ablate_direction(activation, torch.tensor([1.0, 0.0]))
    assert torch.equal(activation, original)
    assert torch.allclose(result, torch.tensor([[0.0, 4.0]]))
    with pytest.raises(ValueError):
        ablate_direction(activation, torch.tensor([1.0, 0.0]), strength=2)


def test_direction_hook_is_removed_after_context():
    layer = torch.nn.Identity()
    value = torch.tensor([[[3.0, 4.0]]])
    with DirectionAblation([layer], {0: torch.tensor([1.0, 0.0])}, position=0):
        assert torch.allclose(layer(value), torch.tensor([[[0.0, 4.0]]]))
    assert torch.equal(layer(value), value)


def test_matched_control_is_deterministic_and_not_candidate():
    ranks = torch.tensor([0, 1, 2, 3])
    unembedding = torch.tensor([[1.0, 0.0], [0.9, 0.0], [1.05, 0.0], [4.0, 0.0]])
    first = matched_control_token(0, ranks, unembedding, seed=2, rank_window=2)
    second = matched_control_token(0, ranks, unembedding, seed=2, rank_window=2)
    assert first == second
    assert first in {1, 2}


class _FixedLogitsModel:
    def __call__(self, input_ids):
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 4)
        logits[:, 0, :] = torch.tensor([0.0, 1.0, 2.0, 3.0])
        return type("Output", (), {"logits": logits})()


def test_equivalence_likelihood_sums_distinct_valid_continuations():
    model = _FixedLogitsModel()
    prefix = torch.tensor([[0]])
    first = torch.tensor([[1]])
    second = torch.tensor([[2]])
    one = continuation_equivalence_log_likelihood(model, prefix, [first])
    both = continuation_equivalence_log_likelihood(
        model, prefix, [first, second, first]
    )
    expected = torch.logaddexp(torch.tensor(one), torch.tensor(
        continuation_equivalence_log_likelihood(model, prefix, [second])
    ))
    assert both == pytest.approx(float(expected))
