# SPDX-License-Identifier: MIT
"""Causal tests for hypotheses proposed by token-level lens evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

import torch


def token_direction(jacobian: torch.Tensor, unembedding: torch.Tensor,
                    token_id: int, *, epsilon: float = 1e-12) -> torch.Tensor:
    """Return normalized ``J.T @ W_U[token_id]`` in source-activation space."""
    matrix = jacobian.detach().float()
    row = unembedding.detach().float()[int(token_id)]
    direction = matrix.transpose(-2, -1).matmul(row)
    norm = direction.norm()
    if not torch.isfinite(norm) or float(norm) <= epsilon:
        raise ValueError("candidate token has a degenerate causal direction")
    return direction / norm


def ablate_direction(activation: torch.Tensor, direction: torch.Tensor, *,
                     strength: float = 1.0) -> torch.Tensor:
    """Remove a direction from the final dimension without mutating the input."""
    if not 0 <= strength <= 1:
        raise ValueError("ablation strength must be between zero and one")
    unit = direction.to(device=activation.device, dtype=activation.dtype)
    unit = unit / unit.norm().clamp_min(torch.finfo(activation.dtype).eps)
    projection = (activation * unit).sum(dim=-1, keepdim=True) * unit
    return activation - strength * projection


def _replace_tensor(output: Any, position: int, direction: torch.Tensor,
                    strength: float) -> Any:
    if torch.is_tensor(output):
        changed = output.clone()
        changed[:, position, :] = ablate_direction(
            changed[:, position, :], direction, strength=strength
        )
        return changed
    if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
        return (_replace_tensor(output[0], position, direction, strength), *output[1:])
    raise TypeError("layer hook expected a tensor or tensor-first tuple")


class DirectionAblation(AbstractContextManager["DirectionAblation"]):
    """Temporarily ablate layer-specific directions at one sequence position."""
    def __init__(self, layers: Sequence[Any], directions: Mapping[int, torch.Tensor],
                 *, position: int, strength: float = 1.0):
        self.layers, self.directions = layers, dict(directions)
        self.position, self.strength = int(position), float(strength)
        self._handles = []

    def __enter__(self) -> "DirectionAblation":
        for layer, direction in self.directions.items():
            module = self.layers[int(layer)]

            def hook(_module, _inputs, output, *, value=direction):
                return _replace_tensor(output, self.position, value, self.strength)

            self._handles.append(module.register_forward_hook(hook))
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def continuation_log_likelihood(model, prefix_ids: torch.Tensor,
                                target_ids: torch.Tensor) -> float:
    """Teacher-forced continuation log likelihood for one batch item."""
    full = torch.cat((prefix_ids, target_ids), dim=1)
    logits = model(full).logits[:, :-1].float().log_softmax(dim=-1)
    start = prefix_ids.shape[1] - 1
    target_logits = logits[:, start:start + target_ids.shape[1], :]
    selected = target_logits.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return float(selected.sum().item())


def continuation_equivalence_log_likelihood(
    model,
    prefix_ids: torch.Tensor,
    target_id_sequences: Sequence[torch.Tensor],
) -> float:
    """Log probability mass assigned to distinct valid continuations."""
    if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1:
        raise ValueError("equivalence likelihood currently requires one prefix")
    unique = {}
    for target_ids in target_id_sequences:
        if not torch.is_tensor(target_ids) or target_ids.ndim != 2:
            raise TypeError("target continuations must be rank-two tensors")
        if target_ids.shape[0] != prefix_ids.shape[0] or target_ids.shape[1] < 1:
            raise ValueError("target continuations must be non-empty and batch-aligned")
        key = tuple(int(value) for value in target_ids.detach().cpu().reshape(-1))
        unique.setdefault(key, target_ids)
    if not unique:
        raise ValueError("at least one valid continuation is required")
    values = torch.tensor([
        continuation_log_likelihood(model, prefix_ids, target_ids)
        for target_ids in unique.values()
    ], dtype=torch.float64)
    return float(torch.logsumexp(values, dim=0))


def matched_control_token(candidate_id: int, ranks: torch.Tensor,
                          unembedding: torch.Tensor, *, seed: int = 0,
                          rank_window: int = 16, norm_fraction: float = 0.1) -> int:
    """Choose a deterministic control matched on rank and unembedding norm."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    candidate_rank = int(ranks[int(candidate_id)])
    norms = unembedding.detach().float().norm(dim=-1).cpu()
    candidate_norm = float(norms[int(candidate_id)])
    tolerance = max(candidate_norm * norm_fraction, 1e-8)
    eligible = torch.where(
        ((ranks.cpu() - candidate_rank).abs() <= rank_window)
        & ((norms - candidate_norm).abs() <= tolerance)
    )[0]
    eligible = eligible[eligible != int(candidate_id)]
    if eligible.numel() == 0:
        raise ValueError("no rank-and-norm matched control token exists")
    index = int(torch.randint(eligible.numel(), (1,), generator=generator))
    return int(eligible[index])
