# SPDX-License-Identifier: MIT
"""Tests for batch readable-output calibration summaries."""

import math

from rlens.calibration import (
    DEFAULT_SELECTION_CONFIG,
    aggregate_calibration_records,
    anchor_background_profile,
    attach_semantic_relevance,
    calibration_records,
    evaluate_selection_config,
    recurring_anchor_frequencies,
    split_calibration_records,
    summarize_calibration_reports,
    sweep_selection_thresholds,
)


def _phrase(
    text,
    *,
    stable,
    core=None,
    persistence=0.5,
    reference_ok=True,
):
    return {
        "text": text,
        "family_key": text,
        "passes_stability_filter": stable,
        "passes_reference_filter": reference_ok,
        "top_candidate_persistence": persistence,
        "mean_contrastive_score": -1.0,
        "reference_average_log_probability": -2.0,
        "layer_trace": [
            {"candidate_rank": 1, "contrastive_score_gap": 0.0}
            for _ in range(4)
        ],
        "content_span": {
            "status": "selected" if core else "no_content_token",
            "text": core,
        },
    }


def _report():
    return {
        "category": "association",
        "items": [
            {
                "name": "grief",
                "targets": [
                    {
                        "text": "grief",
                        "lenses": {
                            "j-lens": {"best_rank": 20},
                            "r-lens": {"best_rank": 10},
                        },
                        "comparison": {"rank_gain": 10},
                    }
                ],
                "cross_layer_phrases": {
                    "candidate_count": 4,
                    "family_count": 2,
                    "lenses": {
                        "j-lens": [
                            _phrase("felt grief", stable=True, core="grief"),
                            _phrase(
                                "rare noise",
                                stable=False,
                                reference_ok=False,
                            ),
                        ],
                        "r-lens": [
                            _phrase("felt sorrow", stable=True, core="sorrow"),
                            _phrase("he had", stable=True, persistence=0.75),
                        ],
                    },
                    "comparison": {"exact_overlap": 0.5},
                },
            },
            {
                "name": "joy",
                "targets": [
                    {
                        "text": "joy",
                        "lenses": {
                            "j-lens": {"best_rank": 2000},
                            "r-lens": {"best_rank": 1000},
                        },
                        "comparison": {"rank_gain": 1000},
                    }
                ],
                "cross_layer_phrases": {
                    "candidate_count": 2,
                    "family_count": 2,
                    "lenses": {
                        "j-lens": [
                            _phrase("she smiled", stable=False, core="smiled"),
                        ],
                        "r-lens": [
                            _phrase("felt joy", stable=True, core="joy"),
                        ],
                    },
                    "comparison": {"exact_overlap": 0.0},
                },
            },
        ],
    }


def test_calibration_records_keep_item_denominators_and_exact_hits():
    records = calibration_records(_report())

    assert len(records) == 2
    assert records[0]["candidate_count"] == 4
    assert records[0]["family_count"] == 2
    assert records[0]["lenses"]["j-lens"]["lexical_core_target_hit"] is True
    assert records[0]["lenses"]["r-lens"]["lexical_core_target_hit"] is False
    assert records[1]["comparison"]["target_rank_gains"] == [1000]


def test_aggregate_calibration_records_reports_coverage_and_rank_metrics():
    summary = aggregate_calibration_records(calibration_records(_report()))

    assert summary["item_count"] == 2
    assert math.isclose(summary["family_compression_rate"], 1 / 3)
    assert summary["lenses"]["j-lens"]["stable_item_coverage"] == 0.5
    assert summary["lenses"]["j-lens"]["core_family_coverage"] == 1.0
    assert summary["lenses"]["j-lens"]["target_hit_at_1000"] == 0.5
    assert summary["lenses"]["r-lens"]["stable_item_coverage"] == 1.0
    assert summary["lenses"]["r-lens"]["target_hit_at_1000"] == 1.0
    assert summary["comparison"]["variant_rank_win_rate"] == 1.0
    assert summary["comparison"]["median_target_rank_gain"] == 505.0


def test_summarize_calibration_reports_groups_categories():
    report = _report()
    other = {**report, "category": "poetry"}

    summary = summarize_calibration_reports([report, other])

    assert summary["overall"]["item_count"] == 4
    assert set(summary["categories"]) == {"association", "poetry"}
    assert len(summary["records"]) == 4


def test_calibration_scores_only_selected_readable_outputs():
    report = _report()
    cross_layer = report["items"][0]["cross_layer_phrases"]
    cross_layer["stable"] = {
        "j-lens": [cross_layer["lenses"]["j-lens"][0]],
        "r-lens": [cross_layer["lenses"]["r-lens"][1]],
    }

    record = calibration_records(report)[0]

    assert record["lenses"]["r-lens"]["stable_family_count"] == 2
    assert record["lenses"]["r-lens"]["output_family_count"] == 1
    assert record["lenses"]["r-lens"]["core_labels"] == []


def _selection_candidate(text, relevance, rank):
    return {
        "semantic_text": text,
        "lexical_target_hit": relevance == 1.0,
        "semantic_relevance": relevance,
        "mean_contrastive_score": -0.1 * rank,
        "reference_average_log_probability": -2.0,
        "layer_trace": [
            {
                "candidate_rank": rank,
                "contrastive_score_gap": 0.1 * (rank - 1),
            }
            for _ in range(8)
        ],
    }


def _selection_record(name):
    return {
        "category": "association",
        "name": name,
        "targets": [name],
        "lenses": {
            "r-lens": {
                "candidates": [
                    _selection_candidate(name, 0.8, 1),
                    _selection_candidate("generic", 0.0, 2),
                ]
            }
        },
    }


def test_semantic_relevance_uses_own_targets_and_split_local_hard_negatives():
    records = [
        {
            "category": "association",
            "name": "grief",
            "targets": ["grief"],
            "lenses": {
                "r-lens": {
                    "candidates": [
                        {
                            "semantic_text": "sorrow",
                            "lexical_target_hit": False,
                        }
                    ]
                }
            },
        },
        {
            "category": "association",
            "name": "joy",
            "targets": ["joy"],
            "lenses": {"r-lens": {"candidates": []}},
        },
    ]
    embeddings = {
        "sorrow": [1.0, 0.0],
        "grief": [0.9, 0.1],
        "joy": [0.0, 1.0],
    }

    candidate = attach_semantic_relevance(records, embeddings)[0]["lenses"][
        "r-lens"
    ]["candidates"][0]

    assert candidate["semantic_similarity"] > 0.99
    assert candidate["hard_negative_similarity"] == 0.0
    assert candidate["semantic_relevance"] > 0.99


def test_split_is_deterministic_and_category_stratified():
    records = [
        {"category": category, "name": f"{category}-{index}"}
        for category in ("association", "poetry")
        for index in range(4)
    ]

    first = split_calibration_records(records, seed=7)
    second = split_calibration_records(records, seed=7)

    assert first == second
    assert {record["category"] for record in first[0]} == {
        "association",
        "poetry",
    }
    assert {record["category"] for record in first[1]} == {
        "association",
        "poetry",
    }


def test_selection_config_recomputes_output_from_target_blind_thresholds():
    metrics = evaluate_selection_config(
        [_selection_record("grief")],
        "r-lens",
        {**DEFAULT_SELECTION_CONFIG, "top_n": 1},
    )

    assert metrics["item_coverage"] == 1.0
    assert metrics["mean_outputs_per_item"] == 1.0
    assert metrics["semantic_objective"] == 0.8


def test_selection_config_keeps_validated_content_anchor_exemption():
    record = _selection_record("grief")
    anchor = record["lenses"]["r-lens"]["candidates"][0]
    anchor["reference_average_log_probability"] = -10.0
    anchor["reference_filter_exempt"] = True

    metrics = evaluate_selection_config(
        [record],
        "r-lens",
        {**DEFAULT_SELECTION_CONFIG, "top_n": 1},
    )

    assert metrics["item_coverage"] == 1.0
    assert metrics["semantic_objective"] == 0.8


def test_anchor_background_profile_counts_lens_owned_documents_without_targets():
    records = []
    for name, r_anchor in (("one", "meanwhile"), ("two", "meanwhile")):
        records.append(
            {
                "category": "poetry",
                "name": name,
                "targets": ["secret-target"],
                "lenses": {
                    "j-lens": {
                        "candidates": [
                            {
                                "semantic_text": "unique",
                                "reference_filter_exempt": name == "one",
                            }
                        ]
                    },
                    "r-lens": {
                        "candidates": [
                            {
                                "semantic_text": r_anchor,
                                "reference_filter_exempt": True,
                            },
                            {
                                "semantic_text": "ordinary phrase",
                                "reference_filter_exempt": False,
                            },
                        ]
                    },
                },
            }
        )

    profile = anchor_background_profile(records, minimum_document_count=2)

    assert profile["categories"]["poetry"]["lenses"]["r-lens"] == {
        "meanwhile": {"document_count": 2, "document_frequency": 1.0}
    }
    assert profile["categories"]["poetry"]["lenses"]["j-lens"] == {}
    assert "secret-target" not in str(profile)
    assert recurring_anchor_frequencies(profile, "poetry", "r-lens") == {
        "meanwhile": 1.0
    }
    assert recurring_anchor_frequencies(profile, "missing", "r-lens") == {}


def test_anchor_background_profile_keeps_previously_suppressed_concepts():
    records = [
        {
            "category": "poetry",
            "name": str(index),
            "lenses": {
                "r-lens": {
                    "anchor_background_concepts": ["suddenly"],
                    "candidates": [],
                }
            },
        }
        for index in range(2)
    ]

    profile = anchor_background_profile(records)

    assert profile["categories"]["poetry"]["lenses"]["r-lens"][
        "suddenly"
    ]["document_frequency"] == 1.0


def test_threshold_sweep_selects_on_tuning_and_reports_holdout_once():
    records = [_selection_record(f"item-{index}") for index in range(4)]
    grid = {
        "top_n": (1, 2),
        "min_persistence": (0.25,),
        "min_consecutive": (2,),
        "max_log_probability_gap": (2.0,),
        "reference_average_log_probability_floor": (-6.0,),
        "min_relative_cross_layer_score": (0.0,),
    }

    result = sweep_selection_thresholds(records, "r-lens", grid=grid)

    assert result["evaluated_config_count"] == 2
    assert result["selected"]["config"]["top_n"] == 1
    assert result["selected"]["tuning"]["semantic_objective"] == 0.8
    assert result["selected"]["holdout"]["semantic_objective"] == 0.8
    assert math.isclose(
        result["heldout_comparison"]["semantic_objective_delta"], 0.2
    )
    assert result["heldout_comparison"]["generalizes"] is True
    assert (
        result["heldout_comparison"]["guidance"]
        == "replicate_candidate_before_changing_defaults"
    )


def test_threshold_sweep_keeps_defaults_when_tuning_choice_regresses():
    records = [_selection_record(f"item-{index}") for index in range(4)]
    _, holdout = split_calibration_records(records)
    holdout_names = {record["name"] for record in holdout}
    for record in records:
        if record["name"] in holdout_names:
            record["lenses"]["r-lens"]["candidates"] = [
                _selection_candidate("generic", 0.0, 1),
                _selection_candidate(record["name"], 0.8, 2),
            ]
    grid = {
        "top_n": (1, 2),
        "min_persistence": (0.25,),
        "min_consecutive": (2,),
        "max_log_probability_gap": (2.0,),
        "reference_average_log_probability_floor": (-6.0,),
        "min_relative_cross_layer_score": (0.0,),
    }

    result = sweep_selection_thresholds(records, "r-lens", grid=grid)

    assert result["selected"]["config"]["top_n"] == 1
    assert result["heldout_comparison"]["semantic_objective_delta"] < 0
    assert result["heldout_comparison"]["generalizes"] is False
    assert result["heldout_comparison"]["guidance"] == "keep_runtime_defaults"
