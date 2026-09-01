# SPDX-License-Identifier: MIT
"""Held-out calibration and reliability gates for concept evidence."""

from __future__ import annotations

import hashlib
import math
import random
import statistics
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


CALIBRATION_SCHEMA = "concept_calibration.v1"


def canonical_concept(value: str) -> str:
    """Canonicalize labels with the same surface policy as lens tokens."""
    return unicodedata.normalize("NFKC", value).strip().casefold()


def normalize_answer_sets(
    values: Sequence[str | Sequence[str]],
) -> list[list[str]]:
    """Normalize one non-empty set of accepted surface answers per concept.

    Matching is Unicode-normalized and case-insensitive, while the first
    normalized display spelling is retained for tokenization and reports.
    """
    normalized = []
    for concept_index, value in enumerate(values):
        answers = [value] if isinstance(value, str) else list(value)
        seen, group = set(), []
        for answer in answers:
            if not isinstance(answer, str):
                raise TypeError("answers must be strings")
            display = unicodedata.normalize("NFKC", answer).strip()
            canonical = canonical_concept(display)
            if canonical and canonical not in seen:
                seen.add(canonical)
                group.append(display)
        if not group:
            raise ValueError(f"answer set {concept_index} is empty")
        normalized.append(group)
    if not normalized:
        raise ValueError("at least one answer set is required")
    return normalized


def answer_vocabulary(
    values: Sequence[str | Sequence[str]],
) -> dict[str, list[Any]]:
    """Build a deduplicated surface vocabulary and concept acceptance sets."""
    groups = normalize_answer_sets(values)
    answers: list[str] = []
    indices: dict[str, int] = {}
    accepted = []
    for group in groups:
        concept_indices = []
        for answer in group:
            canonical = canonical_concept(answer)
            if canonical not in indices:
                indices[canonical] = len(answers)
                answers.append(answer)
            concept_indices.append(indices[canonical])
        accepted.append(concept_indices)
    return {"answers": answers, "accepted_indices": accepted}


def item_answer_set(
    item: Mapping[str, Any],
    *,
    target_key: str = "target",
    aliases_key: str = "target_aliases",
) -> list[str]:
    """Return a normalized primary target plus optional accepted aliases."""
    primary = item.get(target_key)
    if not isinstance(primary, str) or not primary.strip():
        return []
    aliases = item.get(aliases_key, ())
    if aliases is None:
        aliases = ()
    if isinstance(aliases, str) or not isinstance(aliases, Sequence):
        raise TypeError(f"{aliases_key} must be a sequence of strings")
    return normalize_answer_sets([[primary, *aliases]])[0]


def answer_set_margin(scores: Sequence[float], accepted_indices: Sequence[int]) -> float:
    """Return best accepted score minus best rejected score.

    Max aggregation makes eligibility invariant to the number of aliases. The
    causal outcome uses probability-mass aggregation separately.
    """
    values = [float(value) for value in scores]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("answer scores must be finite and non-empty")
    accepted = {int(index) for index in accepted_indices}
    if not accepted or min(accepted) < 0 or max(accepted) >= len(values):
        raise ValueError("accepted answer index is out of range")
    rejected = set(range(len(values))) - accepted
    if not rejected:
        raise ValueError("an answer set needs at least one rejected alternative")
    return max(values[index] for index in accepted) - max(
        values[index] for index in rejected
    )


def crossfit_known_concepts(
    prompt_scores: Sequence[Sequence[Sequence[float]]],
    accepted_indices: Sequence[Sequence[int]],
    *,
    heldout_prompt: int,
    minimum_prompt_wins: int | None = None,
) -> dict[str, Any]:
    """Estimate known concepts without consulting one held-out prompt.

    ``prompt_scores[prompt][concept][answer]`` contains comparable surface
    answer scores. A concept is known only when a strict majority of evidence
    prompts gives a positive accepted-vs-rejected margin and the median margin
    is also positive.
    """
    prompts = list(prompt_scores)
    heldout_prompt = int(heldout_prompt)
    if len(prompts) < 3 or not 0 <= heldout_prompt < len(prompts):
        raise ValueError("cross-fitting needs at least three prompts and a valid holdout")
    concept_count = len(accepted_indices)
    if concept_count < 1:
        raise ValueError("cross-fitting needs at least one concept")
    evidence_prompts = [
        index for index in range(len(prompts)) if index != heldout_prompt
    ]
    default_wins = len(evidence_prompts) // 2 + 1
    required_wins = default_wins if minimum_prompt_wins is None else int(
        minimum_prompt_wins
    )
    if not 1 <= required_wins <= len(evidence_prompts):
        raise ValueError("minimum prompt wins is out of range")

    rows = []
    for concept_index, accepted in enumerate(accepted_indices):
        margins = []
        for prompt_index, prompt in enumerate(prompts):
            if len(prompt) != concept_count:
                raise ValueError(f"prompt {prompt_index} has the wrong concept count")
            if prompt_index in evidence_prompts:
                margins.append(answer_set_margin(prompt[concept_index], accepted))
        prompt_wins = sum(margin > 0 for margin in margins)
        median_margin = float(statistics.median(margins))
        rows.append({
            "concept_index": concept_index,
            "prompt_wins": prompt_wins,
            "median_margin": median_margin,
            "known": prompt_wins >= required_wins and median_margin > 0,
        })
    return {
        "heldout_prompt": heldout_prompt,
        "evidence_prompts": evidence_prompts,
        "minimum_prompt_wins": required_wins,
        "known_indices": [row["concept_index"] for row in rows if row["known"]],
        "concepts": rows,
    }


def distinguishable_pairs(
    accepted_indices: Sequence[Sequence[int]],
    *,
    known_indices: Sequence[int] | None = None,
) -> list[list[int]]:
    """Return known concept pairs whose accepted answers do not overlap."""
    groups = [set(map(int, group)) for group in accepted_indices]
    if any(not group for group in groups):
        raise ValueError("accepted answer sets cannot be empty")
    selected = (
        list(range(len(groups))) if known_indices is None
        else sorted(set(map(int, known_indices)))
    )
    if selected and (selected[0] < 0 or selected[-1] >= len(groups)):
        raise ValueError("known concept index is out of range")
    return [
        [left, right]
        for position, left in enumerate(selected)
        for right in selected[position + 1:]
        if groups[left].isdisjoint(groups[right])
    ]


def evidence_records(reports: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Flatten inspection reports without discarding item denominators."""
    records = []
    for report in reports:
        category = str(report["category"])
        for item in report.get("items", ()):
            references = sorted({
                canonical_concept(value)
                for value in item.get("reference_concepts", ()) if canonical_concept(value)
            })
            lenses = {}
            for lens, result in item.get("concept_evidence", {}).items():
                lenses[str(lens)] = [{
                    "concept": canonical_concept(row["concept"]),
                    "peak_null_z": float(row["peak_null_z"]),
                    "prompt_copy": bool(row.get("prompt_copy", False)),
                } for row in result.get("evidence", ())]
            records.append({
                "item_id": str(item.get("name", item.get("item_id", ""))),
                "category": category, "reference_concepts": references,
                "lenses": lenses,
            })
    return records


def _components(records: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """Build connected components so no concept crosses a split boundary."""
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parents[b] = a

    owner = {}
    for index, record in enumerate(records):
        for concept in record.get("reference_concepts", ()):
            if concept in owner:
                union(index, owner[concept])
            else:
                owner[concept] = index
    grouped = defaultdict(list)
    for index in range(len(records)):
        grouped[find(index)].append(index)
    return list(grouped.values())


def concept_disjoint_split(records: Sequence[Mapping[str, Any]], *, seed: int = 0,
                           fractions: tuple[float, float, float] = (0.5, 0.25, 0.25)
                           ) -> dict[str, list[dict[str, Any]]]:
    """Deterministically split connected concept groups into train/val/test."""
    if len(fractions) != 3 or any(value <= 0 for value in fractions):
        raise ValueError("three positive split fractions are required")
    total = sum(fractions)
    targets = [len(records) * value / total for value in fractions]
    components = _components(records)
    random.Random(seed).shuffle(components)
    components.sort(key=len, reverse=True)
    bins: list[list[int]] = [[], [], []]
    for component in components:
        index = min(range(3), key=lambda i: (len(bins[i]) / targets[i], i))
        bins[index].extend(component)
    return {
        name: [dict(records[index]) for index in sorted(indices)]
        for name, indices in zip(("train", "validation", "test"), bins, strict=True)
    }


def _prediction_rows(records: Sequence[Mapping[str, Any]], lens: str,
                     threshold_z: float) -> tuple[list[bool], set[tuple[str, str]]]:
    correctness, covered = [], set()
    for record in records:
        references = set(record.get("reference_concepts", ()))
        item_key = (str(record.get("category", "")), str(record.get("item_id", "")))
        for row in record.get("lenses", {}).get(lens, ()):
            if float(row["peak_null_z"]) >= threshold_z:
                # Surface copies can be useful diagnostics, but they do not
                # demonstrate recovery of a latent intermediate concept.
                correctness.append(
                    str(row["concept"]) in references
                    and not bool(row.get("prompt_copy", False))
                )
                covered.add(item_key)
    return correctness, covered


def threshold_metrics(records: Sequence[Mapping[str, Any]], lens: str,
                      threshold_z: float) -> dict[str, Any]:
    """Measure candidate precision and item coverage at one absolute threshold."""
    correctness, covered = _prediction_rows(records, lens, threshold_z)
    total_items = len(records)
    correct = sum(correctness)
    emitted = len(correctness)
    precision = correct / emitted if emitted else 0.0
    coverage = len(covered) / total_items if total_items else 0.0
    by_category = {}
    for category in sorted({str(record["category"]) for record in records}):
        subset = [record for record in records if record["category"] == category]
        flags, category_covered = _prediction_rows(subset, lens, threshold_z)
        by_category[category] = {
            "items": len(subset), "emitted": len(flags), "correct": sum(flags),
            "precision": sum(flags) / len(flags) if flags else 0.0,
            "coverage": len(category_covered) / len(subset) if subset else 0.0,
        }
    return {
        "threshold_z": float(threshold_z), "items": total_items,
        "emitted": emitted, "correct": correct, "precision": precision,
        "coverage": coverage, "by_category": by_category,
    }


def select_threshold(records: Sequence[Mapping[str, Any]], lens: str, *,
                     minimum_precision: float = 0.8,
                     minimum_coverage: float = 0.25) -> dict[str, Any]:
    """Choose the highest-coverage validation threshold meeting the gate."""
    scores = sorted({
        float(row["peak_null_z"])
        for record in records for row in record.get("lenses", {}).get(lens, ())
        if math.isfinite(float(row["peak_null_z"]))
    })
    candidates = [threshold_metrics(records, lens, value) for value in scores]
    passing = [result for result in candidates
               if result["precision"] >= minimum_precision
               and result["coverage"] >= minimum_coverage]
    if not passing:
        return {
            "status": "failed", "reason": "no threshold met precision and coverage",
            "minimum_precision": minimum_precision,
            "minimum_coverage": minimum_coverage,
        }
    chosen = max(passing, key=lambda result: (
        result["coverage"], result["precision"], -result["threshold_z"]
    ))
    return {"status": "selected", **chosen,
            "minimum_precision": minimum_precision,
            "minimum_coverage": minimum_coverage}


def validate_reliability(validation: Sequence[Mapping[str, Any]],
                         test: Sequence[Mapping[str, Any]], lens: str, *,
                         minimum_precision: float = 0.8,
                         minimum_coverage: float = 0.25,
                         minimum_category_precision: float = 0.7) -> dict[str, Any]:
    """Select on validation and apply once to the untouched test split."""
    selected = select_threshold(validation, lens,
                                minimum_precision=minimum_precision,
                                minimum_coverage=minimum_coverage)
    if selected["status"] != "selected":
        return {"status": "failed", "selection": selected, "test": None}
    measured = threshold_metrics(test, lens, selected["threshold_z"])
    categories_pass = all(
        row["emitted"] > 0 and row["precision"] >= minimum_category_precision
        for row in measured["by_category"].values()
    )
    passed = (measured["precision"] >= minimum_precision
              and measured["coverage"] >= minimum_coverage and categories_pass)
    return {
        "status": "passed" if passed else "failed", "selection": selected,
        "test": measured, "gates": {
            "minimum_precision": minimum_precision,
            "minimum_coverage": minimum_coverage,
            "minimum_category_precision": minimum_category_precision,
        },
    }


def bootstrap_median_interval(values: Sequence[float], *, seed: int = 0,
                              samples: int = 2000,
                              confidence: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a paired median."""
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    rng = random.Random(seed)
    estimates = sorted(statistics.median(rng.choices(values, k=len(values)))
                       for _ in range(samples))
    tail = (1.0 - confidence) / 2.0
    low = estimates[max(0, math.floor(tail * samples))]
    high = estimates[min(samples - 1, math.ceil((1.0 - tail) * samples) - 1)]
    return float(low), float(high)


def causal_reliability(rows: Sequence[Mapping[str, Any]], *, seed: int = 0,
                       minimum_win_rate: float = 0.65) -> dict[str, Any]:
    """Apply the predeclared causal gate to paired ablation results."""
    eligible = [row for row in rows if row.get("category") != "association"]
    excess = [float(row["candidate_target_loss"]) - float(row["control_target_loss"])
              for row in eligible]
    if not excess:
        return {"status": "failed", "reason": "no causally eligible rows"}
    interval = bootstrap_median_interval(excess, seed=seed)
    wins = sum(value > 0 for value in excess)
    win_rate = wins / len(excess)
    passed = interval[0] > 0 and win_rate >= minimum_win_rate
    return {
        "status": "passed" if passed else "failed", "items": len(excess),
        "median_excess_target_loss": float(statistics.median(excess)),
        "bootstrap_95_interval": list(interval), "win_rate": win_rate,
        "minimum_win_rate": minimum_win_rate,
    }


def calibration_id(document: Mapping[str, Any]) -> str:
    """Stable identifier for a JSON-compatible calibration manifest."""
    import json
    payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
