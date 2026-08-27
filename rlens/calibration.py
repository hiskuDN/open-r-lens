# SPDX-License-Identifier: MIT
"""Aggregate readable-lens reports into comparable calibration metrics."""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean, median
from typing import Any


DEFAULT_SELECTION_CONFIG = {
    "top_n": 3,
    "min_persistence": 0.25,
    "min_consecutive": 2,
    "max_log_probability_gap": 2.0,
    "reference_average_log_probability_floor": -6.0,
    "min_relative_cross_layer_score": 0.0,
}

DEFAULT_THRESHOLD_GRID = {
    "top_n": (1, 2, 3),
    "min_persistence": (0.25, 0.5, 0.75),
    "min_consecutive": (2, 4, 8),
    "max_log_probability_gap": (0.5, 1.0, 2.0),
    "reference_average_log_probability_floor": (-6.0, -4.0, -3.0),
    "min_relative_cross_layer_score": (0.0, 0.1, 0.25),
}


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


def _compact_candidate(
    phrase: Mapping[str, Any], targets: Sequence[object]
) -> dict[str, Any]:
    content_span = phrase.get("content_span")
    core_label = (
        str(content_span["text"])
        if isinstance(content_span, Mapping)
        and content_span.get("status") == "selected"
        else None
    )
    semantic_text = core_label or str(phrase.get("text", ""))
    return {
        "text": str(phrase.get("text", "")),
        "family_key": str(phrase.get("family_key", "")),
        "semantic_text": semantic_text,
        "core_label": core_label,
        "lexical_target_hit": _core_matches_target(semantic_text, targets),
        "mean_contrastive_score": float(phrase["mean_contrastive_score"]),
        "reference_average_log_probability": float(
            phrase["reference_average_log_probability"]
        ),
        "reference_filter_exempt": bool(
            phrase.get("reference_filter_exempt", False)
        ),
        "layer_trace": [
            {
                "candidate_rank": entry.get("candidate_rank"),
                "contrastive_score_gap": entry.get("contrastive_score_gap"),
            }
            for entry in phrase.get("layer_trace", ())
        ],
    }


def calibration_records(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract compact per-item measurements from one inspection report."""

    category = str(report.get("category", ""))
    records = []
    for item in report.get("items", ()):
        targets = [target.get("text", "") for target in item.get("targets", ())]
        cross_layer = item.get("cross_layer_phrases") or {}
        rankings = cross_layer.get("lenses") or {}
        selected_rankings = cross_layer.get("stable") or {}
        anchor_diagnostics = item.get("content_anchor_diagnostics") or {}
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
                "anchor_background_concepts": sorted(
                    {
                        str(candidate.get("concept", ""))
                        for candidate in (
                            anchor_diagnostics.get(lens, {}).get(
                                "candidates", ()
                            )
                        )
                        if candidate.get("anchor_validation", {}).get(
                            "rejection_reason"
                        )
                        in (None, "recurring_background_anchor")
                        and candidate.get("concept")
                    }
                ),
                "candidates": [
                    _compact_candidate(phrase, targets) for phrase in ranking
                ],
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
                "targets": targets,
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


def anchor_background_profile(
    records: Sequence[Mapping[str, Any]],
    *,
    minimum_document_count: int = 2,
) -> dict[str, Any]:
    """Measure recurring content anchors without consulting evaluation targets."""

    if minimum_document_count < 1:
        raise ValueError("minimum_document_count must be positive")

    category_item_counts: dict[str, int] = defaultdict(int)
    category_documents: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    global_documents: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for record in records:
        category = str(record.get("category", ""))
        category_item_counts[category] += 1
        for lens, lens_record in record.get("lenses", {}).items():
            if "anchor_background_concepts" in lens_record:
                concepts = {
                    " ".join(_words(concept))
                    for concept in lens_record["anchor_background_concepts"]
                }
            else:
                concepts = {
                    " ".join(_words(candidate.get("semantic_text", "")))
                    for candidate in lens_record.get("candidates", ())
                    if candidate.get("reference_filter_exempt", False)
                }
            concepts.discard("")
            for concept in concepts:
                category_documents[category][str(lens)][concept] += 1
                global_documents[str(lens)][concept] += 1

    def summarize(
        counts: Mapping[str, int], denominator: int
    ) -> dict[str, dict[str, float | int]]:
        return {
            concept: {
                "document_count": count,
                "document_frequency": count / denominator if denominator else 0.0,
            }
            for concept, count in sorted(counts.items())
            if count >= minimum_document_count
        }

    item_count = len(records)
    return {
        "method": (
            "document frequency of lens-owned candidates that pass every "
            "gate except the background gate; evaluation targets are not used"
        ),
        "minimum_document_count": minimum_document_count,
        "item_count": item_count,
        "lenses": {
            lens: summarize(counts, item_count)
            for lens, counts in sorted(global_documents.items())
        },
        "categories": {
            category: {
                "item_count": category_item_counts[category],
                "lenses": {
                    lens: summarize(counts, category_item_counts[category])
                    for lens, counts in sorted(lenses.items())
                },
            }
            for category, lenses in sorted(category_documents.items())
        },
    }


def recurring_anchor_frequencies(
    profile: Mapping[str, Any],
    category: str,
    lens: str,
    *,
    minimum_document_count: int = 2,
) -> dict[str, float]:
    """Return category-specific anchor frequencies that have enough support."""

    if minimum_document_count < 1:
        raise ValueError("minimum_document_count must be positive")
    category_profile = profile.get("categories", {}).get(category, {})
    concepts = category_profile.get("lenses", {}).get(lens, {})
    return {
        str(concept): float(stats["document_frequency"])
        for concept, stats in concepts.items()
        if int(stats.get("document_count", 0)) >= minimum_document_count
    }


def _cosine_similarity(
    left: Sequence[float], right: Sequence[float]
) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def attach_semantic_relevance(
    records: Sequence[Mapping[str, Any]],
    embeddings: Mapping[str, Sequence[float]],
) -> list[dict[str, Any]]:
    """Score candidate concepts against their targets and hard negatives."""

    enriched = copy.deepcopy(records)
    all_targets = [
        (str(record["category"]), str(record["name"]), str(target))
        for record in enriched
        for target in record.get("targets", ())
    ]
    for record in enriched:
        own_key = (str(record["category"]), str(record["name"]))
        own_targets = [str(target) for target in record.get("targets", ())]
        own_normalized = {_words(target) for target in own_targets}
        negative_targets = [
            target
            for category, name, target in all_targets
            if (category, name) != own_key and _words(target) not in own_normalized
        ]
        for lens in record.get("lenses", {}).values():
            for candidate in lens.get("candidates", ()):
                text = str(candidate["semantic_text"])
                if text not in embeddings:
                    raise KeyError(f"missing semantic embedding for {text!r}")
                positive = max(
                    (
                        _cosine_similarity(embeddings[text], embeddings[target])
                        for target in own_targets
                    ),
                    default=0.0,
                )
                if candidate.get("lexical_target_hit"):
                    positive = 1.0
                hard_negative = max(
                    (
                        _cosine_similarity(embeddings[text], embeddings[target])
                        for target in negative_targets
                    ),
                    default=None,
                )
                relevance = (
                    positive
                    if hard_negative is None
                    else positive - hard_negative
                )
                candidate["semantic_similarity"] = positive
                candidate["hard_negative_similarity"] = hard_negative
                candidate["semantic_relevance"] = max(0.0, min(1.0, relevance))
    return enriched


def split_calibration_records(
    records: Sequence[Mapping[str, Any]],
    *,
    holdout_fraction: float = 0.5,
    seed: int = 0,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Create a deterministic category-stratified tuning/holdout split."""

    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between zero and one")
    by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_category[str(record.get("category", ""))].append(record)

    tuning = []
    holdout = []
    for category, category_records in sorted(by_category.items()):
        if len(category_records) < 2:
            raise ValueError(
                f"category {category!r} needs at least two items for a held-out split"
            )
        ordered = sorted(
            category_records,
            key=lambda record: hashlib.sha256(
                f"{seed}:{category}:{record.get('name', '')}".encode()
            ).digest(),
        )
        holdout_count = max(
            1, min(len(ordered) - 1, round(len(ordered) * holdout_fraction))
        )
        holdout.extend(ordered[:holdout_count])
        tuning.extend(ordered[holdout_count:])
    return tuning, holdout


def _longest_true_run(values: Sequence[bool]) -> int:
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def evaluate_selection_config(
    records: Sequence[Mapping[str, Any]],
    lens: str,
    config: Mapping[str, float | int],
) -> dict[str, Any]:
    """Apply target-blind thresholds and measure their semantic relevance."""

    item_outputs = []
    stable_count = 0
    for record in records:
        if lens not in record.get("lenses", {}):
            continue
        candidates = record["lenses"][lens].get("candidates", ())
        eligible = [
            candidate
            for candidate in candidates
            if candidate.get("reference_filter_exempt", False)
            or candidate["reference_average_log_probability"]
            >= float(config["reference_average_log_probability_floor"])
        ]
        best_contrastive = max(
            (candidate["mean_contrastive_score"] for candidate in eligible),
            default=0.0,
        )
        scored = []
        for candidate in eligible:
            present = [
                entry.get("candidate_rank") is not None
                and int(entry["candidate_rank"]) <= int(config["top_n"])
                and entry.get("contrastive_score_gap") is not None
                and float(entry["contrastive_score_gap"])
                <= float(config["max_log_probability_gap"])
                for entry in candidate.get("layer_trace", ())
            ]
            persistence = sum(present) / len(present) if present else 0.0
            consecutive = _longest_true_run(present)
            score = (
                math.exp(
                    float(candidate["mean_contrastive_score"])
                    - float(best_contrastive)
                )
                * persistence
            )
            scored.append((candidate, persistence, consecutive, score))
        maximum_score = max((entry[3] for entry in scored), default=0.0)
        stable = [
            (candidate, score)
            for candidate, persistence, consecutive, score in scored
            if persistence >= float(config["min_persistence"])
            and consecutive >= int(config["min_consecutive"])
            and (
                score / maximum_score if maximum_score > 0 else 0.0
            )
            >= float(config["min_relative_cross_layer_score"])
        ]
        stable.sort(key=lambda entry: entry[1], reverse=True)
        stable_count += len(stable)
        selected = [candidate for candidate, _ in stable[: int(config["top_n"])]]
        item_outputs.append(selected)

    item_count = len(item_outputs)
    output_count = sum(len(outputs) for outputs in item_outputs)
    relevance_by_item = [
        (
            fmean(float(output.get("semantic_relevance", 0.0)) for output in outputs)
            if outputs
            else 0.0
        )
        for outputs in item_outputs
    ]
    best_relevance_by_item = [
        max(
            (float(output.get("semantic_relevance", 0.0)) for output in outputs),
            default=0.0,
        )
        for outputs in item_outputs
    ]
    mean_relevance = _mean(relevance_by_item)
    mean_best_relevance = _mean(best_relevance_by_item)
    return {
        "item_count": item_count,
        "stable_family_count": stable_count,
        "output_family_count": output_count,
        "item_coverage": (
            sum(bool(outputs) for outputs in item_outputs) / item_count
            if item_count
            else None
        ),
        "mean_outputs_per_item": output_count / item_count if item_count else None,
        "mean_item_semantic_relevance": mean_relevance,
        "mean_best_semantic_relevance": mean_best_relevance,
        "semantic_objective": (
            (float(mean_relevance) + float(mean_best_relevance)) / 2
            if mean_relevance is not None and mean_best_relevance is not None
            else None
        ),
        "lexical_target_item_rate": (
            sum(
                any(output.get("lexical_target_hit") for output in outputs)
                for outputs in item_outputs
            )
            / item_count
            if item_count
            else None
        ),
    }


def sweep_selection_thresholds(
    records: Sequence[Mapping[str, Any]],
    lens: str,
    *,
    holdout_fraction: float = 0.5,
    seed: int = 0,
    minimum_tuning_coverage: float = 0.8,
    grid: Mapping[str, Sequence[float | int]] = DEFAULT_THRESHOLD_GRID,
    baseline_config: Mapping[str, float | int] = DEFAULT_SELECTION_CONFIG,
) -> dict[str, Any]:
    """Choose thresholds on tuning items and evaluate once on held-out items."""

    if not 0 <= minimum_tuning_coverage <= 1:
        raise ValueError("minimum_tuning_coverage must be between zero and one")
    if not any(lens in record.get("lenses", {}) for record in records):
        raise ValueError(f"calibration records do not contain lens {lens!r}")
    missing_keys = set(DEFAULT_SELECTION_CONFIG) - set(grid)
    if missing_keys:
        raise ValueError(f"threshold grid is missing keys: {sorted(missing_keys)}")
    empty_keys = [key for key, values in grid.items() if not values]
    if empty_keys:
        raise ValueError(f"threshold grid has no values for: {sorted(empty_keys)}")
    tuning, holdout = split_calibration_records(
        records, holdout_fraction=holdout_fraction, seed=seed
    )
    keys = tuple(grid)
    trials = []
    for values in itertools.product(*(grid[key] for key in keys)):
        config = dict(zip(keys, values, strict=True))
        metrics = evaluate_selection_config(tuning, lens, config)
        trials.append({"config": config, "tuning": metrics})
    eligible = [
        trial
        for trial in trials
        if trial["tuning"]["item_coverage"] is not None
        and trial["tuning"]["item_coverage"] >= minimum_tuning_coverage
    ]
    if not eligible:
        eligible = trials
    eligible.sort(
        key=lambda trial: (
            trial["tuning"]["semantic_objective"],
            trial["tuning"]["item_coverage"],
            -trial["tuning"]["mean_outputs_per_item"],
        ),
        reverse=True,
    )
    selected = eligible[0]
    baseline_tuning = evaluate_selection_config(tuning, lens, baseline_config)
    baseline_holdout = evaluate_selection_config(holdout, lens, baseline_config)
    selected_holdout = evaluate_selection_config(
        holdout, lens, selected["config"]
    )
    objective_delta = (
        float(selected_holdout["semantic_objective"])
        - float(baseline_holdout["semantic_objective"])
    )
    generalizes = (
        objective_delta > 0
        and selected_holdout["item_coverage"] >= minimum_tuning_coverage
    )
    return {
        "lens": lens,
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "minimum_tuning_coverage": minimum_tuning_coverage,
        "evaluated_config_count": len(trials),
        "tuning_items": [
            f"{record['category']}/{record['name']}" for record in tuning
        ],
        "holdout_items": [
            f"{record['category']}/{record['name']}" for record in holdout
        ],
        "baseline": {
            "config": dict(baseline_config),
            "tuning": baseline_tuning,
            "holdout": baseline_holdout,
        },
        "selected": {
            **selected,
            "holdout": selected_holdout,
        },
        "heldout_comparison": {
            "semantic_objective_delta": objective_delta,
            "coverage_delta": (
                float(selected_holdout["item_coverage"])
                - float(baseline_holdout["item_coverage"])
            ),
            "generalizes": generalizes,
            "guidance": (
                "replicate_candidate_before_changing_defaults"
                if generalizes
                else "keep_runtime_defaults"
            ),
        },
        "top_tuning_trials": eligible[:10],
    }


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
