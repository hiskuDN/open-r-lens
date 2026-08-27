# SPDX-License-Identifier: MIT
"""Tests for readable, comparison-oriented lens output helpers."""

from __future__ import annotations

import math

import torch

from rlens.readout import (
    readable_top_tokens,
    stable_top_tokens,
    target_trace,
    token_text,
)


class _Tokenizer:
    pieces = {
        0: "<pad>",
        1: " hello",
        2: "hello",
        3: "\n",
        4: "\ufffd",
        5: "world",
        6: " stable",
        7: "new",
        8: "target",
        9: ".",
    }
    raw = {**pieces, 4: "<0xFF>"}
    all_special_ids = [0]

    def decode(self, ids, **_kwargs):
        return "".join(self.pieces[int(token_id)] for token_id in ids)

    def convert_ids_to_tokens(self, token_id):
        return self.raw[int(token_id)]


def _logits(**scores: float) -> torch.Tensor:
    values = torch.full((1, len(_Tokenizer.pieces)), -10.0)
    for token_id, score in scores.items():
        values[0, int(token_id)] = score
    return values


def test_token_text_filters_noise_and_marks_leading_space():
    tokenizer = _Tokenizer()
    assert token_text(tokenizer, 0) is None
    assert token_text(tokenizer, 3) is None
    assert token_text(tokenizer, 4) is None
    assert token_text(tokenizer, 1) == {
        "text": " hello",
        "display": "\u2420hello",
        "concept": "hello",
    }


def test_readable_top_tokens_filters_and_deduplicates_concepts():
    tokenizer = _Tokenizer()
    logits = _logits(**{"0": 10, "4": 9, "1": 8, "2": 7, "5": 6})
    entries = readable_top_tokens(logits, tokenizer, top_k=2)

    assert [entry["concept"] for entry in entries] == ["hello", "world"]
    assert entries[0]["token_id"] == 1
    assert entries[0]["rank"] == 3  # two filtered vocabulary entries rank above it
    assert entries[0]["probability"] > entries[1]["probability"]


def test_target_trace_uses_one_based_rank_and_sums_variants():
    tokenizer = _Tokenizer()
    by_layer = {
        0: _logits(**{"1": 1, "2": 0, "5": 3, "8": 2}),
        1: _logits(**{"1": 5, "2": 4, "5": 3, "8": 2}),
    }
    result = target_trace(by_layer, [0, 1], [1, 2], tokenizer)

    assert result["best_rank"] == 1
    assert result["best_rank_layer"] == 1
    assert result["trace"][0]["rank"] == 3
    assert result["trace"][1]["winning_token"] == "\u2420hello"
    expected = torch.softmax(by_layer[1].flatten(), dim=0)[[1, 2]].sum().item()
    assert math.isclose(result["trace"][1]["candidate_probability"], expected)


def test_stable_top_tokens_requires_adjacent_layers():
    tokenizer = _Tokenizer()
    by_layer = {
        2: _logits(**{"6": 9, "7": 8}),
        4: _logits(**{"6": 8, "5": 7}),
        8: _logits(**{"6": 7, "7": 6}),
        9: _logits(**{"5": 9, "8": 8}),
    }
    stable = stable_top_tokens(
        by_layer, [2, 4, 8, 9], tokenizer, top_k=2, min_consecutive=2
    )

    assert stable[0]["concept"] == "stable"
    assert stable[0]["first_layer"] == 2
    assert stable[0]["last_layer"] == 8
    assert stable[0]["consecutive_layers"] == 3
    # "new" appears twice, but not at adjacent positions in the layer list.
    assert not any(entry["concept"] == "new" for entry in stable)


def test_stable_concepts_exclude_punctuation_by_default():
    tokenizer = _Tokenizer()
    by_layer = {
        0: _logits(**{"9": 10, "6": 9}),
        1: _logits(**{"9": 10, "6": 9}),
    }

    stable = stable_top_tokens(by_layer, [0, 1], tokenizer, top_k=2)

    assert [entry["concept"] for entry in stable] == ["stable"]
