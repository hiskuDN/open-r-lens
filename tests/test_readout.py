# SPDX-License-Identifier: MIT
"""Tests for readable, comparison-oriented lens output helpers."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from rlens.readout import (
    beam_search_phrases,
    compare_concept_rankings,
    compare_phrase_beams,
    concept_token_ids,
    confidence_ranked_concepts,
    cross_layer_phrase_ranking,
    readable_top_tokens,
    score_token_sequence,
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
        10: " world",
        11: " idea",
        12: " ends",
        13: "?",
        14: ".Ar",
        15: "word|--",
    }
    raw = {**pieces, 4: "<0xFF>"}
    all_special_ids = [0]
    eos_token_id = 0

    def decode(self, ids, **_kwargs):
        return "".join(self.pieces[int(token_id)] for token_id in ids)

    def convert_ids_to_tokens(self, token_id):
        return self.raw[int(token_id)]

    def __call__(self, text, **_kwargs):
        exact = {piece: token_id for token_id, piece in self.pieces.items()}
        if text in exact:
            return SimpleNamespace(input_ids=[exact[text]])
        if text == "phrase":
            return SimpleNamespace(input_ids=[7, 8])
        if text == " phrase":
            return SimpleNamespace(input_ids=[6, 7, 8])
        return SimpleNamespace(input_ids=[7, 8])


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


def test_concept_token_ids_groups_bare_and_leading_space_forms():
    tokenizer = _Tokenizer()
    entry = token_text(tokenizer, 1) | {"token_id": 1}

    assert concept_token_ids(tokenizer, entry) == [1, 2]


def test_candidate_token_sequences_keeps_complete_variants():
    from rlens.evaluate import candidate_token_sequences

    sequences = candidate_token_sequences(_Tokenizer(), "phrase")

    assert sequences == [
        {"form": "bare", "text": "phrase", "token_ids": [7, 8]},
        {
            "form": "leading_space",
            "text": " phrase",
            "token_ids": [6, 7, 8],
        },
    ]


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


def test_teacher_forced_sequence_score_uses_every_token():
    tokenizer = _Tokenizer()
    logits_by_step = [
        {
            0: _logits(**{"7": 5, "5": 3}),
            1: _logits(**{"7": 1, "5": 5}),
        },
        {
            0: _logits(**{"8": 5, "5": 3}),
            1: _logits(**{"8": 2, "5": 5}),
        },
    ]

    result = score_token_sequence(logits_by_step, [0, 1], [7, 8], tokenizer)

    assert result["decoded_text"] == "newtarget"
    assert result["token_count"] == 2
    assert result["best_layer"] == 0
    assert result["best_worst_token_rank"] == 1
    assert [step["token_id"] for step in result["layers"][0]["steps"]] == [7, 8]


def test_bounded_beam_search_builds_and_stops_readable_phrases():
    tokenizer = _Tokenizer()

    def logits_for_prefix(prefix):
        if not prefix:
            return _logits(**{"14": 11, "15": 10, "1": 9, "6": 8})
        if prefix == (1,):
            return _logits(**{"10": 9, "11": 7})
        if prefix == (1, 10):
            return _logits(**{"9": 9, "12": 7})
        if prefix == (6,):
            return _logits(**{"11": 8, "10": 7})
        return _logits(**{"9": 8, "13": 7})

    phrases = beam_search_phrases(
        logits_for_prefix,
        tokenizer,
        beam_width=2,
        max_tokens=3,
        top_n=2,
    )

    assert phrases[0]["text"] == " hello world."
    assert phrases[0]["display"] == "␠hello␠world."
    assert phrases[0]["completion_reason"] == "punctuation"
    assert phrases[0]["lexical_tokens"] == 2
    assert len(phrases) <= 2


def test_compare_phrase_beams_reports_exact_overlap_and_unique_outputs():
    baseline = [
        {"text": " Shared", "display": "␠Shared", "average_log_probability": -2.0},
        {"text": " old", "display": "␠old", "average_log_probability": -3.0},
    ]
    variant = [
        {"text": " shared", "display": "␠shared", "average_log_probability": -1.5},
        {"text": " new", "display": "␠new", "average_log_probability": -2.5},
    ]

    comparison = compare_phrase_beams(baseline, variant)

    assert comparison["exact_overlap"] == 1 / 3
    assert comparison["shared"][0]["average_log_probability_delta"] == 0.5
    assert comparison["baseline_only"] == ["␠old"]
    assert comparison["variant_only"] == ["␠new"]
    assert compare_phrase_beams([], [])["exact_overlap"] is None


def test_cross_layer_phrase_ranking_suppresses_one_layer_spikes():
    def phrase(text, probabilities):
        return {
            "text": text,
            "display": text,
            "token_ids": [1, 2],
            "anchor_hits": [],
            "sequence_score": {
                "layers": [
                    {"layer": layer, "average_log_probability": value}
                    for layer, value in enumerate(probabilities)
                ]
            },
        }

    persistent = phrase("persistent", [-1.0, -1.0, -1.0, -1.0])
    spike = phrase("spike", [-0.5, -5.0, -5.0, -5.0])

    ranked = cross_layer_phrase_ranking(
        [persistent, spike],
        [0, 1, 2, 3],
        top_n=1,
        max_log_probability_gap=2.0,
        min_persistence=0.5,
        min_consecutive=2,
    )

    assert ranked[0]["text"] == "persistent"
    assert ranked[0]["passes_stability_filter"] is True
    assert ranked[0]["top_candidate_persistence"] == 0.75
    assert ranked[0]["longest_consecutive"] == 3
    assert ranked[0]["relative_cross_layer_score"] == 1.0
    assert ranked[1]["text"] == "spike"
    assert ranked[1]["passes_stability_filter"] is False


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


def test_confidence_ranking_rewards_probability_and_persistence():
    tokenizer = _Tokenizer()
    by_layer = {
        0: _logits(**{"6": 7, "7": 6, "5": 1}),
        1: _logits(**{"6": 7, "5": 6, "7": 1}),
        2: _logits(**{"6": 7, "5": 6, "7": 1}),
    }

    ranked = confidence_ranked_concepts(
        by_layer, [0, 1, 2], tokenizer, top_k=2, limit=3
    )

    assert ranked[0]["concept"] == "stable"
    assert ranked[0]["top_k_persistence"] == 1.0
    assert ranked[0]["longest_consecutive"] == 3
    assert ranked[0]["relative_confidence"] == 1.0
    assert 0.0 <= ranked[0]["mean_normalized_entropy"] <= 1.0
    assert 0.0 <= ranked[0]["mean_top1_margin_ratio"] <= 1.0
    assert ranked[0]["confidence_score"] > ranked[-1]["confidence_score"]
    assert len(ranked[0]["probability_mass_by_layer"]) == 3


def test_compare_rankings_separates_shared_and_divergent_concepts():
    baseline = [
        {"concept": "shared", "display": "shared", "confidence_score": 0.4},
        {"concept": "old", "display": "old", "confidence_score": 0.3},
    ]
    variant = [
        {"concept": "shared", "display": "shared", "confidence_score": 0.5},
        {"concept": "new", "display": "new", "confidence_score": 0.6},
    ]

    comparison = compare_concept_rankings(baseline, variant)

    assert comparison["shared"][0]["concept"] == "shared"
    assert math.isclose(comparison["shared"][0]["agreement"], 0.8)
    assert comparison["divergent"][0]["concept"] == "new"
    assert comparison["divergent"][0]["status"] == "variant_only"
