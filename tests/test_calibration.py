# SPDX-License-Identifier: MIT
"""Tests for batch readable-output calibration summaries."""

import math

from rlens.calibration import (
    aggregate_calibration_records,
    calibration_records,
    summarize_calibration_reports,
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
        "passes_stability_filter": stable,
        "passes_reference_filter": reference_ok,
        "top_candidate_persistence": persistence,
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
