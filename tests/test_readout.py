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
    consolidate_phrase_beams,
    cross_layer_phrase_ranking,
    dominant_text_script,
    phrase_content_span,
    readable_top_tokens,
    score_reference_sequence,
    score_token_sequence,
    select_phrase_family_candidates,
    select_phrase_proposal_layers,
    select_relevant_token_anchors,
    scope_phrase_candidate_to_lens,
    stable_lifted_token_anchors,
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


def test_reference_sequence_score_has_no_synthetic_layer_axis():
    tokenizer = _Tokenizer()
    result = score_reference_sequence(
        [_logits(**{"7": 5}), _logits(**{"8": 4})],
        [7, 8],
        tokenizer,
    )

    assert result["decoded_text"] == "newtarget"
    assert result["token_count"] == 2
    assert len(result["steps"]) == 2
    assert "layers" not in result


def test_phrase_content_span_uses_late_lift_and_skips_function_words():
    phrase = {
        "reference_score": {
            "steps": [
                {"step": 0, "token": "␠He", "token_id": 1, "log_probability": -1.0},
                {
                    "step": 1,
                    "token": "␠thought",
                    "token_id": 2,
                    "log_probability": -5.0,
                },
            ]
        },
        "sequence_score": {
            "layers": [
                {
                    "layer": layer,
                    "steps": [
                        {"log_probability": -3.0},
                        {"log_probability": -2.0},
                    ],
                }
                for layer in range(4)
            ]
        },
    }

    span = phrase_content_span(phrase)

    assert span["status"] == "selected"
    assert span["text"] == "thought"
    assert span["token_ids"] == [2]
    assert span["tail_layers"] == [3]
    assert span["mean_log_probability_lift"] == 3.0
    assert span["components"][0]["is_content_candidate"] is False


def test_phrase_content_span_can_report_no_content_token():
    phrase = {
        "reference_score": {
            "steps": [
                {"step": 0, "token": "␠He", "token_id": 1, "log_probability": -1.0},
                {"step": 1, "token": "␠had", "token_id": 2, "log_probability": -2.0},
            ]
        },
        "sequence_score": {
            "layers": [
                {
                    "layer": 0,
                    "steps": [
                        {"log_probability": -1.0},
                        {"log_probability": -2.0},
                    ],
                }
            ]
        },
    }

    span = phrase_content_span(phrase)

    assert span["status"] == "no_content_token"
    assert span["text"] is None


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


def test_contrastive_beam_search_avoids_generic_reference_favorite():
    tokenizer = _Tokenizer()

    def lens_logits(prefix):
        if not prefix:
            return _logits(**{"1": 6, "6": 5.5})
        if prefix == (1,):
            return _logits(**{"10": 6})
        if prefix == (6,):
            return _logits(**{"11": 6})
        return _logits(**{"9": 6})

    def reference_logits(prefix):
        if not prefix:
            return _logits(**{"1": 10, "6": 0})
        if prefix == (1,):
            return _logits(**{"10": 6})
        if prefix == (6,):
            return _logits(**{"10": 10, "11": 0})
        return _logits(**{"9": 6})

    raw = beam_search_phrases(
        lens_logits,
        tokenizer,
        beam_width=1,
        max_tokens=2,
        top_n=1,
    )
    contrastive = beam_search_phrases(
        lens_logits,
        tokenizer,
        reference_logits_for_prefix=reference_logits,
        contrastive_weight=1.0,
        beam_width=1,
        max_tokens=2,
        top_n=1,
    )
    guarded = beam_search_phrases(
        lens_logits,
        tokenizer,
        reference_logits_for_prefix=reference_logits,
        contrastive_weight=1.0,
        min_reference_average_log_probability=-6.0,
        beam_width=1,
        max_tokens=2,
        top_n=1,
    )

    assert raw[0]["text"] == " hello world"
    assert contrastive[0]["text"] == " stable idea"
    assert contrastive[0]["average_log_probability_lift"] > 0
    assert guarded[0]["text"] == " hello world"


def test_consolidate_phrase_beams_keeps_concise_completed_representative():
    phrases = [
        {
            "text": " He thought",
            "display": "␠He␠thought",
            "token_ids": [1, 2],
            "token_count": 2,
            "completion_reason": "eos",
            "average_log_probability": -1.0,
            "average_contrastive_score": -1.0,
        },
        {
            "text": " He thought he",
            "display": "␠He␠thought␠he",
            "token_ids": [1, 2, 3],
            "token_count": 3,
            "completion_reason": "max_tokens",
            "average_log_probability": -0.5,
            "average_contrastive_score": -0.5,
        },
        {
            "text": " She knew",
            "display": "␠She␠knew",
            "token_ids": [4, 5],
            "token_count": 2,
            "completion_reason": "eos",
            "average_log_probability": -2.0,
            "average_contrastive_score": -2.0,
        },
    ]

    families = consolidate_phrase_beams(phrases)

    assert [family["text"] for family in families] == [
        " He thought",
        " She knew",
    ]
    assert families[0]["family_key"] == "he thought"
    assert families[0]["family_size"] == 2
    assert len(families[0]["family_members"]) == 2


def test_candidate_limit_allocates_one_member_per_phrase_family_first():
    phrases = [
        {"text": "He thought", "best": 6.0},
        {"text": "He thought he", "best": 5.0},
        {"text": "He thought about it", "best": 4.0},
        {"text": "He looked", "best": 3.0},
        {"text": "He looked at", "best": 2.0},
        {"text": "He had", "best": 1.0},
    ]

    selected = select_phrase_family_candidates(
        phrases,
        limit=3,
        score_key="best",
    )

    assert [phrase["text"] for phrase in selected] == [
        "He thought",
        "He looked",
        "He had",
    ]


def test_candidate_limit_can_reserve_space_for_priority_proposals():
    phrases = [
        {"text": "high scoring phrase", "best": 6.0, "priority": 0},
        {"text": "another phrase", "best": 5.0, "priority": 0},
        {"text": "latent", "best": 1.0, "priority": 1},
    ]

    selected = select_phrase_family_candidates(
        phrases,
        limit=2,
        score_key="best",
        priority_key="priority",
    )

    assert [phrase["text"] for phrase in selected] == [
        "latent",
        "high scoring phrase",
    ]


def test_phrase_proposal_layers_cover_the_latter_half():
    layers = list(range(10))

    assert select_phrase_proposal_layers(layers, count=3) == [5, 7, 9]
    assert select_phrase_proposal_layers(layers, count=1) == [9]
    assert select_phrase_proposal_layers(layers, count=10) == [5, 6, 7, 8, 9]


def test_stable_lifted_token_anchors_require_adjacent_top_token_evidence():
    tokenizer = _Tokenizer()
    logits = {
        2: _logits(**{"1": 9, "8": 8}),
        4: _logits(**{"10": 9, "8": 8}),
        6: _logits(**{"11": 9, "12": 8}),
    }
    reference = _logits(**{"5": 8, "8": -4})

    anchors = stable_lifted_token_anchors(
        logits,
        reference,
        [2, 4, 6],
        tokenizer,
        top_k=2,
        limit=2,
    )

    assert [anchor["concept"] for anchor in anchors] == ["target"]
    assert anchors[0]["proposal_layers"] == [2, 4]
    assert anchors[0]["longest_consecutive"] == 2
    assert anchors[0]["mean_log_probability_lift"] > 0
    assert anchors[0]["anchor_validation"]["passes"] is True


def test_relevant_anchor_selection_filters_generic_words_and_abstains():
    def anchor(concept, persistence, contrastive):
        return {
            "concept": concept,
            "text": concept,
            "display": concept,
            "top_k_persistence": persistence,
            "mean_contrastive_score": contrastive,
            "anchor_validation": {"passes": True},
        }

    result = select_relevant_token_anchors(
        [
            anchor("why", 1.0, 5.0),
            anchor("grief", 0.75, 2.0),
            anchor("unrelated", 1.0, 4.0),
        ],
        {"why": 0.6, "grief": 0.4, "unrelated": 0.05},
        limit=2,
        min_semantic_similarity=0.1,
        prompt_script="latin",
    )

    assert [entry["concept"] for entry in result["selected"]] == ["grief"]
    assert result["generic_rejected_count"] == 1
    assert result["low_similarity_rejected_count"] == 1
    assert result["selected"][0]["anchor_validation"]["passes"] is True

    abstained = select_relevant_token_anchors(
        [anchor("why", 1.0, 5.0)],
        {"why": 0.8},
    )
    assert abstained["selected"] == []


def test_relevant_anchor_selection_rejects_recurring_background_terms():
    anchor = {
        "concept": "meanwhile",
        "text": "Meanwhile",
        "display": "Meanwhile",
        "top_k_persistence": 1.0,
        "mean_contrastive_score": 3.0,
        "anchor_validation": {"passes": True},
    }

    result = select_relevant_token_anchors(
        [anchor],
        {"meanwhile": 0.8},
        background_document_frequencies={"meanwhile": 0.4},
        max_background_document_frequency=0.2,
    )

    assert result["selected"] == []
    assert result["background_rejected_count"] == 1
    assert (
        result["candidates"][0]["anchor_validation"]["rejection_reason"]
        == "recurring_background_anchor"
    )


def test_anchor_selection_rejects_cross_script_surface_artifacts():
    result = select_relevant_token_anchors(
        [
            {
                "concept": "但她",
                "text": "但她",
                "display": "但她",
                "top_k_persistence": 1.0,
                "mean_contrastive_score": 2.0,
                "anchor_validation": {"passes": True},
            }
        ],
        {"但她": 0.8},
        prompt_script=dominant_text_script("She kept the coffee mug."),
    )

    assert dominant_text_script("月曜日の次の日") == "cjk"
    assert result["selected"] == []
    assert result["script_mismatch_rejected_count"] == 1


def test_content_anchor_privileges_are_scoped_to_the_proposing_lens():
    candidate = {
        "text": "latent",
        "proposal_mode": "content_anchor",
        "anchor_validation": {"passes": True},
        "anchor_hits": [
            {
                "kind": "content_anchor",
                "lens": "j-lens",
                "anchor_validation": {"passes": True, "source": "j-lens"},
            }
        ],
    }

    owned = scope_phrase_candidate_to_lens(candidate, "j-lens")
    cross_lens = scope_phrase_candidate_to_lens(candidate, "r-lens")

    assert owned["proposal_mode"] == "content_anchor"
    assert owned["anchor_validation"] == {
        "passes": True,
        "source": "j-lens",
    }
    assert cross_lens["proposal_mode"] == "cross_lens_anchor"
    assert "anchor_validation" not in cross_lens


def test_owned_anchor_can_upgrade_a_shared_layer_beam_candidate():
    candidate = {
        "text": "latent",
        "proposal_mode": "layer_beam",
        "anchor_hits": [
            {
                "kind": "layer_beam",
                "lens": "r-lens",
            },
            {
                "kind": "content_anchor",
                "lens": "r-lens",
                "anchor_validation": {"passes": True},
            },
        ],
    }

    scoped = scope_phrase_candidate_to_lens(candidate, "r-lens")

    assert scoped["proposal_mode"] == "content_anchor"
    assert scoped["anchor_validation"]["passes"] is True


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

    family_comparison = compare_phrase_beams(
        [
            {
                "text": " He thought",
                "display": "␠He␠thought",
                "family_key": "he thought",
                "average_log_probability": -2.0,
            }
        ],
        [
            {
                "text": " He thought he",
                "display": "␠He␠thought␠he",
                "family_key": "he thought",
                "average_log_probability": -1.0,
            }
        ],
    )
    assert family_comparison["exact_overlap"] == 1.0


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


def test_cross_layer_phrase_ranking_balances_likelihood_with_reference_lift():
    def phrase(text, probabilities, reference_probability):
        return {
            "text": text,
            "display": text,
            "token_ids": [1, 2],
            "anchor_hits": [],
            "reference_score": {
                "average_log_probability": reference_probability,
            },
            "sequence_score": {
                "layers": [
                    {"layer": layer, "average_log_probability": value}
                    for layer, value in enumerate(probabilities)
                ]
            },
        }

    generic = phrase("generic", [-0.5] * 4, -0.2)
    specific = phrase("specific", [-1.0] * 4, -5.0)

    ranked = cross_layer_phrase_ranking(
        [generic, specific],
        [0, 1, 2, 3],
        top_n=1,
        contrastive_weight=0.5,
    )

    assert ranked[0]["text"] == "specific"
    assert ranked[0]["passes_stability_filter"] is True
    assert ranked[0]["mean_log_probability_lift"] == 4.0
    assert ranked[0]["relative_cross_layer_score"] == 1.0
    assert ranked[1]["text"] == "generic"


def test_cross_layer_phrase_ranking_rejects_implausible_reference_phrase():
    def phrase(text, reference_probability):
        return {
            "text": text,
            "display": text,
            "token_ids": [1, 2],
            "reference_score": {
                "average_log_probability": reference_probability,
            },
            "sequence_score": {
                "layers": [
                    {"layer": layer, "average_log_probability": -1.0}
                    for layer in range(4)
                ]
            },
        }

    plausible = phrase("plausible", -2.0)
    implausible = phrase("implausible", -10.0)
    ranked = cross_layer_phrase_ranking(
        [plausible, implausible],
        [0, 1, 2, 3],
        top_n=2,
        contrastive_weight=0.5,
        min_reference_average_log_probability=-6.0,
    )

    assert ranked[0]["text"] == "plausible"
    assert ranked[0]["passes_stability_filter"] is True
    assert ranked[1]["text"] == "implausible"
    assert ranked[1]["passes_reference_filter"] is False
    assert ranked[1]["passes_stability_filter"] is False


def test_validated_content_anchor_bypasses_surface_reference_floor():
    anchor = {
        "text": "latent",
        "display": "latent",
        "token_ids": [8],
        "proposal_mode": "content_anchor",
        "anchor_validation": {"passes": True},
        "reference_score": {"average_log_probability": -10.0},
        "sequence_score": {
            "layers": [
                {"layer": layer, "average_log_probability": -1.0}
                for layer in range(4)
            ]
        },
    }

    ranked = cross_layer_phrase_ranking(
        [anchor],
        [0, 1, 2, 3],
        top_n=1,
        contrastive_weight=0.5,
        min_reference_average_log_probability=-6.0,
    )

    assert ranked[0]["passes_reference_filter"] is True
    assert ranked[0]["reference_filter_exempt"] is True
    assert ranked[0]["mean_contrastive_score"] == 2.0
    assert ranked[0]["contrastive_reference_average_log_probability"] == -6.0
    assert ranked[0]["passes_stability_filter"] is True


def test_cross_layer_phrase_ranking_can_require_relative_strength():
    def phrase(text, log_probability):
        return {
            "text": text,
            "display": text,
            "token_ids": [1, 2],
            "sequence_score": {
                "layers": [
                    {
                        "layer": layer,
                        "average_log_probability": log_probability,
                    }
                    for layer in range(4)
                ]
            },
        }

    ranked = cross_layer_phrase_ranking(
        [phrase("strong", -0.1), phrase("weak", -2.0)],
        [0, 1, 2, 3],
        top_n=2,
        min_relative_cross_layer_score=0.2,
    )

    assert ranked[0]["text"] == "strong"
    assert ranked[0]["passes_stability_filter"] is True
    assert ranked[1]["relative_cross_layer_score"] < 0.2
    assert ranked[1]["passes_stability_filter"] is False


def test_cross_layer_phrase_family_combines_prefix_variant_evidence():
    def phrase(text, token_ids, probabilities, completion_reason):
        return {
            "text": text,
            "display": text,
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "completion_reason": completion_reason,
            "sequence_score": {
                "layers": [
                    {"layer": layer, "average_log_probability": value}
                    for layer, value in enumerate(probabilities)
                ]
            },
        }

    short = phrase("He thought", [1, 2], [-1, -5, -1, -5], "eos")
    extended = phrase(
        "He thought he", [1, 2, 3], [-5, -1, -5, -1], "max_tokens"
    )
    other = phrase("She knew", [4, 5], [-2, -2, -2, -2], "eos")

    ranked = cross_layer_phrase_ranking(
        [short, extended, other],
        [0, 1, 2, 3],
        top_n=1,
        max_log_probability_gap=2.0,
        min_persistence=0.5,
        min_consecutive=2,
    )

    assert ranked[0]["text"] == "He thought"
    assert ranked[0]["family_key"] == "he thought"
    assert ranked[0]["family_size"] == 2
    assert ranked[0]["top_candidate_persistence"] == 1.0
    assert ranked[0]["longest_consecutive"] == 4
    assert ranked[0]["passes_stability_filter"] is True
    assert {
        entry["selected_member_text"] for entry in ranked[0]["layer_trace"]
    } == {"He thought", "He thought he"}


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
