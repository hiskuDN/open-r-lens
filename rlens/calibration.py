# SPDX-License-Identifier: MIT
"""Aggregate readable-lens reports into comparable calibration metrics."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean, median
from typing import Any


def _words(value: object) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return tuple(re.findall(r"\w+(?:['’‑-]\w+)*", text))


def _contains_words(container: Sequence[str], candidate: Sequence[str]) -> bool:
    if not candidate or len(candidate) > len(container):
        return False
    width = len(candidate)
    return any(
        tuple(container[start : start + width]) == tuple(candidate)
        for start in range(len(container) - width + 1)
    )


def _core_matches_target(core: object, targets: Sequence[object]) -> bool:
    core_words = _words(core)
    return any(
        _contains_words(core_words, target_words)
        or _contains_words(target_words, core_words)
        for target in targets
        if (target_words := _words(target))
    )


def calibration_records(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract compact per-item measurements from one inspection report."""

    category = str(report.get("category", ""))
    records = []
    for item in report.get("items", ()):
        targets = [target.get("text", "") for target in item.get("targets", ())]
        cross_layer = item.get("cross_layer_phrases") or {}
        rankings = cross_layer.get("lenses") or {}
        selected_rankings = cross_layer.get("stable") or {}
        lens_records = {}
        for lens, ranking in rankings.items():
            stable = [
                phrase
                for phrase in ranking
                if phrase.get("passes_stability_filter")
            ]
            selected = selected_rankings.get(lens, stable)
            cores = [
                phrase["content_span"]["text"]
                for phrase in selected
                if isinstance(phrase.get("content_span"), Mapping)
                and phrase["content_span"].get("status") == "selected"
            ]
            ranks = [
                int(target["lenses"][lens]["best_rank"])
                for target in item.get("targets", ())
                if lens in target.get("lenses", {})
                and target["lenses"][lens].get("best_rank") is not None
            ]
            lens_records[str(lens)] = {
                "family_count": len(ranking),
                "stable_family_count": len(stable),
                "output_family_count": len(selected),
                "reference_rejected_count": sum(
                    not phrase.get("passes_reference_filter", True)
                    for phrase in ranking
                ),
                "stability_rejected_count": len(ranking) - len(stable),
                "stable_persistence": [
                    float(phrase["top_candidate_persistence"])
                    for phrase in selected
                ],
                "core_labels": cores,
                "lexical_core_target_hit": any(
                    _core_matches_target(core, targets) for core in cores
                ),
                "target_best_ranks": ranks,
            }

        comparison = cross_layer.get("comparison") or {}
        rank_gains = [
            int(target["comparison"]["rank_gain"])
            for target in item.get("targets", ())
            if isinstance(target.get("comparison"), Mapping)
            and target["comparison"].get("rank_gain") is not None
        ]
        lens_names = list(lens_records)
        core_overlap = None
        if len(lens_names) == 2:
            left = {_words(core) for core in lens_records[lens_names[0]]["core_labels"]}
            right = {_words(core) for core in lens_records[lens_names[1]]["core_labels"]}
            union = left | right
            core_overlap = len(left & right) / len(union) if union else None
        records.append(
            {
                "category": category,
                "name": str(item.get("name", "")),
                "target_count": len(targets),
                "candidate_count": int(cross_layer.get("candidate_count", 0)),
                "family_count": int(cross_layer.get("family_count", 0)),
                "lenses": lens_records,
                "comparison": {
                    "stable_family_overlap": comparison.get("exact_overlap"),
                    "core_overlap": core_overlap,
                    "target_rank_gains": rank_gains,
                },
            }
        )
    return records


def _mean(values: Sequence[float | int]) -> float | None:
    return fmean(values) if values else None


def _median(values: Sequence[float | int]) -> float | None:
    return float(median(values)) if values else None


def aggregate_calibration_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize per-item calibration records without hiding denominators."""

    lens_names = sorted(
        {str(lens) for record in records for lens in record.get("lenses", {})}
    )
    lens_summaries = {}
    for lens in lens_names:
        entries = [
            record["lenses"][lens]
            for record in records
            if lens in record.get("lenses", {})
        ]
        family_count = sum(entry["family_count"] for entry in entries)
        stable_count = sum(entry["stable_family_count"] for entry in entries)
        output_count = sum(entry["output_family_count"] for entry in entries)
        core_count = sum(len(entry["core_labels"]) for entry in entries)
        ranks = [rank for entry in entries for rank in entry["target_best_ranks"]]
        persistence = [
            value for entry in entries for value in entry["stable_persistence"]
        ]
        lens_summaries[lens] = {
            "item_count": len(entries),
            "family_count": family_count,
            "stable_family_count": stable_count,
            "output_family_count": output_count,
            "stable_item_coverage": (
                sum(entry["stable_family_count"] > 0 for entry in entries)
                / len(entries)
                if entries
                else None
            ),
            "mean_stable_families_per_item": (
                stable_count / len(entries) if entries else None
            ),
            "mean_output_families_per_item": (
                output_count / len(entries) if entries else None
            ),
            "core_label_count": core_count,
            "core_family_coverage": core_count / output_count if output_count else None,
            "core_item_coverage": (
                sum(bool(entry["core_labels"]) for entry in entries) / len(entries)
                if entries
                else None
            ),
            "lexical_core_target_item_rate": (
                sum(bool(entry["lexical_core_target_hit"]) for entry in entries)
                / len(entries)
                if entries
                else None
            ),
            "reference_rejection_rate": (
                sum(entry["reference_rejected_count"] for entry in entries)
                / family_count
                if family_count
                else None
            ),
            "stability_rejection_rate": (
                sum(entry["stability_rejected_count"] for entry in entries)
                / family_count
                if family_count
                else None
            ),
            "mean_stable_persistence": _mean(persistence),
            "target_rank_count": len(ranks),
            "median_target_best_rank": _median(ranks),
            "mean_reciprocal_rank": _mean([1 / rank for rank in ranks if rank > 0]),
            "target_hit_at_10": _mean([rank <= 10 for rank in ranks]),
            "target_hit_at_100": _mean([rank <= 100 for rank in ranks]),
            "target_hit_at_1000": _mean([rank <= 1000 for rank in ranks]),
        }

    candidate_count = sum(int(record.get("candidate_count", 0)) for record in records)
    family_count = sum(int(record.get("family_count", 0)) for record in records)
    family_overlaps = [
        float(value)
        for record in records
        if (value := record["comparison"].get("stable_family_overlap")) is not None
    ]
    core_overlaps = [
        float(value)
        for record in records
        if (value := record["comparison"].get("core_overlap")) is not None
    ]
    rank_gains = [
        int(value)
        for record in records
        for value in record["comparison"].get("target_rank_gains", ())
    ]
    return {
        "item_count": len(records),
        "target_count": sum(int(record.get("target_count", 0)) for record in records),
        "candidate_count": candidate_count,
        "family_count": family_count,
        "family_compression_rate": (
            1 - family_count / candidate_count if candidate_count else None
        ),
        "lenses": lens_summaries,
        "comparison": {
            "mean_stable_family_overlap": _mean(family_overlaps),
            "mean_core_overlap": _mean(core_overlaps),
            "target_rank_gain_count": len(rank_gains),
            "mean_target_rank_gain": _mean(rank_gains),
            "median_target_rank_gain": _median(rank_gains),
            "variant_rank_win_rate": _mean([gain > 0 for gain in rank_gains]),
            "rank_tie_rate": _mean([gain == 0 for gain in rank_gains]),
        },
    }


def summarize_calibration_reports(
    reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build overall and per-category summaries from inspection reports."""

    records = [record for report in reports for record in calibration_records(report)]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)
    return {
        "schema_version": 1,
        "records": records,
        "overall": aggregate_calibration_records(records),
        "categories": {
            category: aggregate_calibration_records(category_records)
            for category, category_records in sorted(by_category.items())
        },
    }
