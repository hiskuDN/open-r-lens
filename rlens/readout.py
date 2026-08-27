# SPDX-License-Identifier: MIT
"""Readable summaries for token-level lens logits.

Lens readouts are distributions over tokenizer vocabulary entries.  Raw token
strings are useful for debugging, but byte fallbacks, invisible characters,
and leading-space variants make them poor qualitative output.  This module
keeps the underlying token distribution intact while presenting its most
useful entries consistently.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import torch


_BYTE_FALLBACK = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_INVISIBLE_CATEGORIES = {"Cc", "Cf", "Cs", "Co"}


def _decode_tokens(tokenizer, token_ids: Sequence[int]) -> str:
    try:
        return tokenizer.decode(
            list(token_ids),
            clean_up_tokenization_spaces=False,
            skip_special_tokens=False,
        )
    except TypeError:
        return tokenizer.decode(list(token_ids))


def _decode_token(tokenizer, token_id: int) -> str:
    return _decode_tokens(tokenizer, [token_id])


def _raw_token(tokenizer, token_id: int) -> str:
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    if convert is None:
        return ""
    raw = convert(token_id)
    return raw if isinstance(raw, str) else ""


def token_text(tokenizer, token_id: int) -> dict[str, str] | None:
    """Return normalized and display forms for a readable vocabulary token.

    Special tokens, byte fallbacks, replacement characters, whitespace-only
    entries, and strings containing invisible control characters are omitted.
    Leading whitespace remains visible in ``display`` while ``concept`` folds
    whitespace variants together for cross-layer stability analysis.
    """

    if token_id in set(getattr(tokenizer, "all_special_ids", ())):
        return None
    raw = _raw_token(tokenizer, token_id)
    if _BYTE_FALLBACK.fullmatch(raw):
        return None

    text = _decode_token(tokenizer, token_id)
    if not text or "\ufffd" in text or not text.strip():
        return None
    if any(unicodedata.category(char) in _INVISIBLE_CATEGORIES for char in text):
        return None

    normalized = unicodedata.normalize("NFKC", text)
    concept = normalized.strip().casefold()
    if not concept:
        return None
    display = (
        normalized.replace(" ", "\u2420")
        .replace("\t", "\u21e5")
        .replace("\n", "\u21b5")
        .replace("\r", "\u240d")
    )
    return {"text": normalized, "display": display, "concept": concept}


def readable_top_tokens(logits: torch.Tensor, tokenizer, top_k: int) -> list[dict[str, Any]]:
    """Return the highest-logit readable tokens with token probabilities.

    Whitespace variants that normalize to the same concept are de-duplicated;
    the highest-ranked token represents the concept.  Probability remains the
    probability of that exact vocabulary entry and is therefore not inflated
    by the presentation-layer de-duplication.
    """

    if top_k < 1:
        raise ValueError("top_k must be positive")
    flat = logits.float().reshape(-1)
    vocabulary_size = int(flat.numel())
    if vocabulary_size == 0:
        return []
    log_probabilities = flat.log_softmax(dim=0)
    pool = min(vocabulary_size, max(32, top_k * 8))

    while True:
        values, ids = flat.topk(pool)
        entries: list[dict[str, Any]] = []
        concepts: set[str] = set()
        for rank, (token_id, logit) in enumerate(
            zip(ids.tolist(), values.tolist(), strict=True), start=1
        ):
            token = token_text(tokenizer, int(token_id))
            if token is None or token["concept"] in concepts:
                continue
            concepts.add(token["concept"])
            entries.append(
                {
                    **token,
                    "token_id": int(token_id),
                    "rank": rank,
                    "probability": float(log_probabilities[int(token_id)].exp().item()),
                    "logit": float(logit),
                }
            )
            if len(entries) == top_k:
                return entries
        if pool == vocabulary_size:
            return entries
        pool = min(vocabulary_size, pool * 2)


def _encode_text(tokenizer, text: str) -> list[int]:
    try:
        encoded = tokenizer(text, add_special_tokens=False).input_ids
    except (AttributeError, TypeError):
        encoded = tokenizer.encode(text, add_special_tokens=False)
    if torch.is_tensor(encoded):
        return [int(token_id) for token_id in encoded.flatten().tolist()]
    if encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return [int(token_id) for token_id in encoded]


def concept_token_ids(tokenizer, entry: Mapping[str, Any]) -> list[int]:
    """Find exact one-token bare/leading-space forms of a readable concept."""

    text = str(entry["text"]).strip()
    expected = str(entry["concept"])
    ids = {int(entry["token_id"])}
    for variant in (text, f" {text}"):
        encoded = _encode_text(tokenizer, variant)
        if len(encoded) != 1:
            continue
        decoded = token_text(tokenizer, encoded[0])
        if decoded is not None and decoded["concept"] == expected:
            ids.add(encoded[0])
    return sorted(ids)


def _longest_adjacent_run(indices: Sequence[int]) -> list[int]:
    runs: list[list[int]] = []
    current: list[int] = []
    for index in indices:
        if current and index != current[-1] + 1:
            runs.append(current)
            current = []
        current.append(index)
    if current:
        runs.append(current)
    return max(runs, key=len) if runs else []


def confidence_ranked_concepts(
    logits_by_layer: Mapping[int, torch.Tensor],
    layers: Sequence[int],
    tokenizer,
    *,
    top_k: int,
    limit: int = 8,
    lexical_only: bool = True,
) -> list[dict[str, Any]]:
    """Rank persistent concepts using probability mass and layer certainty.

    The score is intentionally decomposable:

    ``mean probability mass * top-k persistence * layer certainty``

    Probability mass sums exact bare and leading-space token forms. Layer
    certainty is the mean of distribution concentration (one minus normalized
    entropy) and the top-1/top-2 probability-margin ratio. Scores are useful
    for ordering concepts within one report; they are not calibrated odds.
    """

    ordered_layers = [int(layer) for layer in layers]
    if not ordered_layers:
        return []

    representatives: dict[str, dict[str, Any]] = {}
    appearances: dict[str, list[int]] = {}
    for index, layer in enumerate(ordered_layers):
        entries = readable_top_tokens(logits_by_layer[layer], tokenizer, top_k)
        for entry in entries:
            concept = entry["concept"]
            if lexical_only and not any(char.isalnum() for char in concept):
                continue
            appearances.setdefault(concept, []).append(index)
            previous = representatives.get(concept)
            if previous is None or entry["probability"] > previous["probability"]:
                representatives[concept] = entry

    probabilities: dict[int, torch.Tensor] = {}
    layer_statistics: dict[int, dict[str, float]] = {}
    for layer in ordered_layers:
        flat = logits_by_layer[layer].float().reshape(-1)
        log_probabilities = flat.log_softmax(dim=0)
        probability = log_probabilities.exp()
        probabilities[layer] = probability
        if flat.numel() > 1:
            entropy = float(-(probability * log_probabilities).sum().item())
            normalized_entropy = entropy / float(torch.tensor(flat.numel()).log().item())
            top_two = probability.topk(2).values
            margin_ratio = float(((top_two[0] - top_two[1]) / top_two[0]).item())
        else:
            normalized_entropy = 0.0
            margin_ratio = 1.0
        concentration = max(0.0, min(1.0, 1.0 - normalized_entropy))
        layer_statistics[layer] = {
            "normalized_entropy": normalized_entropy,
            "top1_margin_ratio": margin_ratio,
            "certainty": (concentration + margin_ratio) / 2,
        }

    ranked: list[dict[str, Any]] = []
    for concept, indices in appearances.items():
        representative = representatives[concept]
        token_ids = concept_token_ids(tokenizer, representative)
        masses = [
            float(probabilities[layer][token_ids].sum().item())
            for layer in ordered_layers
        ]
        persistence = len(indices) / len(ordered_layers)
        mean_mass = sum(masses) / len(masses)
        certainty = sum(
            layer_statistics[layer]["certainty"] for layer in ordered_layers
        ) / len(ordered_layers)
        mean_entropy = sum(
            layer_statistics[layer]["normalized_entropy"] for layer in ordered_layers
        ) / len(ordered_layers)
        mean_margin = sum(
            layer_statistics[layer]["top1_margin_ratio"] for layer in ordered_layers
        ) / len(ordered_layers)
        longest = _longest_adjacent_run(indices)
        ranked.append(
            {
                "concept": concept,
                "display": representative["display"],
                "token_ids": token_ids,
                "confidence_score": mean_mass * persistence * certainty,
                "mean_probability_mass": mean_mass,
                "peak_probability_mass": max(masses),
                "top_k_persistence": persistence,
                "top_k_appearances": len(indices),
                "longest_consecutive": len(longest),
                "first_layer": ordered_layers[longest[0]] if longest else None,
                "last_layer": ordered_layers[longest[-1]] if longest else None,
                "mean_layer_certainty": certainty,
                "mean_normalized_entropy": mean_entropy,
                "mean_top1_margin_ratio": mean_margin,
                "probability_mass_by_layer": [
                    {"layer": layer, "probability": mass}
                    for layer, mass in zip(ordered_layers, masses, strict=True)
                ],
            }
        )

    ranked.sort(
        key=lambda entry: (
            -entry["confidence_score"],
            -entry["longest_consecutive"],
            entry["concept"],
        )
    )
    maximum_score = ranked[0]["confidence_score"] if ranked else 0.0
    for entry in ranked:
        entry["relative_confidence"] = (
            entry["confidence_score"] / maximum_score if maximum_score > 0 else 0.0
        )
    return ranked[:limit]


def compare_concept_rankings(
    baseline: Sequence[Mapping[str, Any]],
    variant: Sequence[Mapping[str, Any]],
    *,
    limit: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Report high-confidence agreement and the largest variant shifts."""

    baseline_by_concept = {entry["concept"]: entry for entry in baseline}
    variant_by_concept = {entry["concept"]: entry for entry in variant}
    union = sorted(set(baseline_by_concept) | set(variant_by_concept))
    rows: list[dict[str, Any]] = []
    for concept in union:
        baseline_entry = baseline_by_concept.get(concept)
        variant_entry = variant_by_concept.get(concept)
        baseline_score = (
            float(baseline_entry["confidence_score"]) if baseline_entry else 0.0
        )
        variant_score = float(variant_entry["confidence_score"]) if variant_entry else 0.0
        maximum = max(baseline_score, variant_score)
        rows.append(
            {
                "concept": concept,
                "display": (variant_entry or baseline_entry)["display"],
                "status": (
                    "shared"
                    if baseline_entry and variant_entry
                    else "variant_only"
                    if variant_entry
                    else "baseline_only"
                ),
                "baseline_confidence": baseline_score,
                "variant_confidence": variant_score,
                "confidence_delta": variant_score - baseline_score,
                "agreement": (
                    1.0 - abs(variant_score - baseline_score) / maximum
                    if baseline_entry and variant_entry and maximum > 0
                    else 0.0
                ),
            }
        )

    shared = [row for row in rows if row["status"] == "shared"]
    shared.sort(
        key=lambda row: (
            -min(row["baseline_confidence"], row["variant_confidence"]),
            -row["agreement"],
            row["concept"],
        )
    )
    divergent = sorted(
        rows,
        key=lambda row: (-abs(row["confidence_delta"]), row["concept"]),
    )
    return {"shared": shared[:limit], "divergent": divergent[:limit]}


def target_trace(
    logits_by_layer: Mapping[int, torch.Tensor],
    layers: Sequence[int],
    candidate_ids: Sequence[int],
    tokenizer,
) -> dict[str, Any]:
    """Summarize the rank and probability of target token variants by layer.

    Ranks are one-based for display.  The rank is the best individual token
    rank, matching the evaluator's min-over-whitespace-variants convention;
    probability is summed over all candidate variants.
    """

    ordered_layers = [int(layer) for layer in layers]
    if not ordered_layers:
        raise ValueError("at least one layer is required")
    vocabulary_size = int(logits_by_layer[ordered_layers[0]].numel())
    candidates = sorted(
        {int(token_id) for token_id in candidate_ids if 0 <= int(token_id) < vocabulary_size}
    )
    if not candidates:
        return {
            "candidate_ids": [],
            "trace": [],
            "best_rank": None,
            "best_rank_layer": None,
            "peak_probability": 0.0,
            "peak_probability_layer": None,
        }

    trace: list[dict[str, Any]] = []
    for layer in ordered_layers:
        flat = logits_by_layer[layer].float().reshape(-1)
        if int(flat.numel()) != vocabulary_size:
            raise ValueError("all layers must use the same vocabulary")
        target = torch.tensor(candidates, device=flat.device)
        candidate_logits = flat[target]
        winner_offset = int(candidate_logits.argmax().item())
        winner_id = candidates[winner_offset]
        winner_logit = flat[winner_id]
        rank = int((flat > winner_logit).sum().item()) + 1
        probabilities = flat.softmax(dim=0)
        decoded = token_text(tokenizer, winner_id)
        trace.append(
            {
                "layer": layer,
                "rank": rank,
                "candidate_probability": float(probabilities[target].sum().item()),
                "winning_token_id": winner_id,
                "winning_token": (
                    decoded["display"] if decoded is not None else _decode_token(tokenizer, winner_id)
                ),
            }
        )

    best = min(trace, key=lambda entry: (entry["rank"], -entry["candidate_probability"]))
    peak = max(trace, key=lambda entry: entry["candidate_probability"])
    return {
        "candidate_ids": candidates,
        "trace": trace,
        "best_rank": best["rank"],
        "best_rank_layer": best["layer"],
        "peak_probability": peak["candidate_probability"],
        "peak_probability_layer": peak["layer"],
    }


def score_token_sequence(
    logits_by_step: Sequence[Mapping[int, torch.Tensor]],
    layers: Sequence[int],
    token_ids: Sequence[int],
    tokenizer,
) -> dict[str, Any]:
    """Score every token in a teacher-forced sequence at every lens layer.

    ``logits_by_step[i]`` is the next-token distribution after the original
    readout prefix plus ``token_ids[:i]``. The geometric mean makes sequences
    of different token lengths comparable without claiming that phrases have
    a vocabulary rank of their own.
    """

    tokens = [int(token_id) for token_id in token_ids]
    ordered_layers = [int(layer) for layer in layers]
    if not tokens:
        raise ValueError("cannot score an empty token sequence")
    if len(logits_by_step) != len(tokens):
        raise ValueError("one logits mapping is required for each sequence token")

    per_layer: list[dict[str, Any]] = []
    for layer in ordered_layers:
        steps: list[dict[str, Any]] = []
        total_log_probability = 0.0
        for step, (token_id, logits) in enumerate(
            zip(tokens, logits_by_step, strict=True)
        ):
            flat = logits[layer].float().reshape(-1)
            if not 0 <= token_id < flat.numel():
                raise ValueError(f"token ID {token_id} is outside the vocabulary")
            log_probabilities = flat.log_softmax(dim=0)
            log_probability = float(log_probabilities[token_id].item())
            rank = int((flat > flat[token_id]).sum().item()) + 1
            decoded = token_text(tokenizer, token_id)
            steps.append(
                {
                    "step": step,
                    "token_id": token_id,
                    "token": (
                        decoded["display"]
                        if decoded is not None
                        else _decode_token(tokenizer, token_id)
                    ),
                    "rank": rank,
                    "log_probability": log_probability,
                    "probability": math.exp(log_probability),
                }
            )
            total_log_probability += log_probability

        average_log_probability = total_log_probability / len(tokens)
        per_layer.append(
            {
                "layer": layer,
                "total_log_probability": total_log_probability,
                "average_log_probability": average_log_probability,
                "geometric_mean_probability": math.exp(average_log_probability),
                "worst_token_rank": max(step["rank"] for step in steps),
                "mean_token_rank": sum(step["rank"] for step in steps) / len(steps),
                "steps": steps,
            }
        )

    best = max(
        per_layer,
        key=lambda entry: (
            entry["average_log_probability"],
            -entry["worst_token_rank"],
        ),
    )
    return {
        "token_ids": tokens,
        "token_count": len(tokens),
        "decoded_text": _decode_tokens(tokenizer, tokens),
        "layers": per_layer,
        "best_layer": best["layer"],
        "best_total_log_probability": best["total_log_probability"],
        "best_average_log_probability": best["average_log_probability"],
        "best_geometric_mean_probability": best["geometric_mean_probability"],
        "best_worst_token_rank": best["worst_token_rank"],
        "best_mean_token_rank": best["mean_token_rank"],
    }


def stable_top_tokens(
    logits_by_layer: Mapping[int, torch.Tensor],
    layers: Sequence[int],
    tokenizer,
    *,
    top_k: int,
    min_consecutive: int = 2,
    limit: int = 8,
    lexical_only: bool = True,
) -> list[dict[str, Any]]:
    """Find readable top-k concepts that persist across adjacent lens layers.

    By default, "concept" means a token containing at least one letter or
    number. Punctuation remains visible in probe-layer output but does not
    crowd words out of the stability summary.
    """

    if min_consecutive < 2:
        raise ValueError("min_consecutive must be at least two")
    ordered_layers = [int(layer) for layer in layers]
    observations: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, layer in enumerate(ordered_layers):
        for entry in readable_top_tokens(logits_by_layer[layer], tokenizer, top_k):
            if lexical_only and not any(char.isalnum() for char in entry["concept"]):
                continue
            observations.setdefault(entry["concept"], []).append((index, entry))

    stable: list[dict[str, Any]] = []
    for concept, seen in observations.items():
        runs: list[list[tuple[int, dict[str, Any]]]] = []
        current: list[tuple[int, dict[str, Any]]] = []
        for observation in seen:
            if current and observation[0] != current[-1][0] + 1:
                runs.append(current)
                current = []
            current.append(observation)
        if current:
            runs.append(current)
        longest = max(runs, key=lambda run: (len(run), max(x[1]["probability"] for x in run)))
        if len(longest) < min_consecutive:
            continue
        representative = max(longest, key=lambda x: x[1]["probability"])[1]
        stable.append(
            {
                "concept": concept,
                "display": representative["display"],
                "first_layer": ordered_layers[longest[0][0]],
                "last_layer": ordered_layers[longest[-1][0]],
                "consecutive_layers": len(longest),
                "appearances": len(seen),
                "peak_probability": max(x[1]["probability"] for x in seen),
            }
        )

    stable.sort(
        key=lambda entry: (
            -entry["consecutive_layers"],
            -entry["appearances"],
            -entry["peak_probability"],
            entry["concept"],
        )
    )
    return stable[:limit]
