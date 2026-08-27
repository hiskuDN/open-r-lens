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
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch


_BYTE_FALLBACK = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_INVISIBLE_CATEGORIES = {"Cc", "Cf", "Cs", "Co"}
_CONTENT_TAIL_FRACTION = 0.25
_CONTENT_SCORE_GAP = 1.0
_FUNCTION_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "might",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "shall",
        "she",
        "should",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "was",
        "we",
        "were",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)
_GENERIC_ANCHOR_WORDS = _FUNCTION_WORDS | frozenset(
    {
        "also",
        "anything",
        "anyway",
        "else",
        "even",
        "everything",
        "here",
        "however",
        "how",
        "just",
        "maybe",
        "okay",
        "one",
        "ones",
        "really",
        "someone",
        "something",
        "still",
        "then",
        "there",
        "therefore",
        "thing",
        "things",
        "very",
        "well",
        "what",
        "whatever",
        "when",
        "where",
        "whether",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "yes",
    }
)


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


def score_reference_sequence(
    logits_by_step: Sequence[torch.Tensor],
    token_ids: Sequence[int],
    tokenizer,
) -> dict[str, Any]:
    """Score a phrase under one prompt-conditioned reference distribution."""

    scored = score_token_sequence(
        [{0: logits} for logits in logits_by_step],
        [0],
        token_ids,
        tokenizer,
    )
    layer = scored["layers"][0]
    return {
        "token_ids": scored["token_ids"],
        "token_count": scored["token_count"],
        "decoded_text": scored["decoded_text"],
        "total_log_probability": layer["total_log_probability"],
        "average_log_probability": layer["average_log_probability"],
        "geometric_mean_probability": layer["geometric_mean_probability"],
        "worst_token_rank": layer["worst_token_rank"],
        "mean_token_rank": layer["mean_token_rank"],
        "steps": layer["steps"],
    }


def _contrastive_log_score(
    lens_log_probability: float,
    reference_log_probability: float,
    weight: float,
) -> float:
    """Blend lens likelihood with its likelihood ratio over a reference."""

    return lens_log_probability - weight * reference_log_probability


def _phrase_words(phrase: Mapping[str, Any]) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", str(phrase["text"])).casefold()
    return tuple(re.findall(r"\w+(?:['’‑-]\w+)*", text))


def dominant_text_script(value: object) -> str | None:
    """Return the dominant writing system for lexical characters in text."""

    counts: dict[str, int] = {}
    for char in unicodedata.normalize("NFKC", str(value)):
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        script = next(
            (
                label
                for label, markers in (
                    ("latin", ("LATIN",)),
                    ("cyrillic", ("CYRILLIC",)),
                    ("greek", ("GREEK",)),
                    ("arabic", ("ARABIC",)),
                    ("hebrew", ("HEBREW",)),
                    ("devanagari", ("DEVANAGARI",)),
                    ("hangul", ("HANGUL",)),
                    (
                        "cjk",
                        (
                            "CJK",
                            "HIRAGANA",
                            "KATAKANA",
                            "IDEOGRAPH",
                        ),
                    ),
                )
                if any(marker in name for marker in markers)
            ),
            None,
        )
        if script is not None:
            counts[script] = counts.get(script, 0) + 1
    return max(counts, key=counts.get) if counts else None


def stable_lifted_token_anchors(
    logits_by_layer: Mapping[int, torch.Tensor],
    reference_logits: torch.Tensor,
    layers: Sequence[int],
    tokenizer,
    *,
    contrastive_weight: float = 0.5,
    top_k: int = 32,
    limit: int = 2,
    min_persistence: float = 0.5,
    min_consecutive: int = 2,
    min_mean_log_probability_lift: float = 0.0,
) -> list[dict[str, Any]]:
    """Find readable content tokens with stable lift over a reference.

    Eligibility comes from each lens layer's top readable tokens rather than
    an unbounded likelihood-ratio search. Bare and leading-space variants are
    tracked as one concept, then the strongest exact token is returned for
    teacher-forced cross-layer validation.
    """

    ordered_layers = [int(layer) for layer in layers]
    if not ordered_layers or limit == 0:
        return []
    if not 0 <= contrastive_weight <= 1:
        raise ValueError("contrastive_weight must be between zero and one")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if limit < 0:
        raise ValueError("limit cannot be negative")
    if not 0 <= min_persistence <= 1:
        raise ValueError("min_persistence must be between zero and one")
    if min_consecutive < 1:
        raise ValueError("min_consecutive must be positive")

    reference_flat = reference_logits.float().reshape(-1)
    reference_log_probabilities = reference_flat.log_softmax(dim=0)
    layer_log_probabilities: dict[int, torch.Tensor] = {}
    appearances: dict[str, list[int]] = {}
    representatives: dict[str, dict[str, Any]] = {}

    for position, layer in enumerate(ordered_layers):
        flat = logits_by_layer[layer].float().reshape(-1)
        if flat.numel() != reference_flat.numel():
            raise ValueError("lens and reference vocabularies do not match")
        layer_log_probabilities[layer] = flat.log_softmax(dim=0)
        for entry in readable_top_tokens(flat, tokenizer, top_k):
            stripped = entry["text"].strip()
            words = _phrase_words(entry)
            is_word = bool(stripped) and stripped[0].isalnum() and all(
                char.isalnum() or char in "'’‑-" for char in stripped
            )
            if (
                not is_word
                or not words
                or not any(word not in _FUNCTION_WORDS for word in words)
            ):
                continue
            concept = entry["concept"]
            appearances.setdefault(concept, []).append(position)
            previous = representatives.get(concept)
            if previous is None or entry["probability"] > previous["probability"]:
                representatives[concept] = entry

    minimum_appearances = max(1, math.ceil(min_persistence * len(ordered_layers)))
    required_consecutive = min(min_consecutive, len(ordered_layers))
    anchors: list[dict[str, Any]] = []
    for concept, positions in appearances.items():
        longest = _longest_adjacent_run(positions)
        if (
            len(positions) < minimum_appearances
            or len(longest) < required_consecutive
        ):
            continue
        representative = representatives[concept]
        token_ids = [
            token_id
            for token_id in concept_token_ids(tokenizer, representative)
            if 0 <= token_id < reference_flat.numel()
        ]
        if not token_ids:
            continue

        def token_metrics(token_id: int) -> dict[str, Any]:
            lens_values = [
                float(layer_log_probabilities[layer][token_id].item())
                for layer in ordered_layers
            ]
            reference_value = float(
                reference_log_probabilities[token_id].item()
            )
            lift_values = [value - reference_value for value in lens_values]
            contrastive_values = [
                _contrastive_log_score(
                    value,
                    reference_value,
                    contrastive_weight,
                )
                for value in lens_values
            ]
            return {
                "token_id": token_id,
                "lens_values": lens_values,
                "reference_value": reference_value,
                "mean_lens": sum(lens_values) / len(lens_values),
                "mean_lift": sum(lift_values) / len(lift_values),
                "mean_contrastive": (
                    sum(contrastive_values) / len(contrastive_values)
                ),
            }

        variants = [token_metrics(token_id) for token_id in token_ids]
        best = max(
            variants,
            key=lambda entry: (entry["mean_contrastive"], entry["mean_lens"]),
        )
        if best["mean_lift"] < min_mean_log_probability_lift:
            continue
        decoded = token_text(tokenizer, best["token_id"])
        if decoded is None:
            continue
        anchors.append(
            {
                **decoded,
                "token_id": best["token_id"],
                "token_ids": [best["token_id"]],
                "proposal_layers": [
                    ordered_layers[position] for position in positions
                ],
                "top_k_persistence": len(positions) / len(ordered_layers),
                "top_k_appearances": len(positions),
                "longest_consecutive": len(longest),
                "first_layer": ordered_layers[longest[0]],
                "last_layer": ordered_layers[longest[-1]],
                "mean_average_log_probability": best["mean_lens"],
                "reference_average_log_probability": best["reference_value"],
                "mean_log_probability_lift": best["mean_lift"],
                "mean_contrastive_score": best["mean_contrastive"],
                "contrastive_weight": contrastive_weight,
                "anchor_validation": {
                    "passes": True,
                    "top_k": top_k,
                    "minimum_appearances": minimum_appearances,
                    "required_consecutive": required_consecutive,
                    "minimum_mean_log_probability_lift": (
                        min_mean_log_probability_lift
                    ),
                },
            }
        )

    anchors.sort(
        key=lambda entry: (
            entry["mean_contrastive_score"],
            entry["top_k_persistence"],
            entry["longest_consecutive"],
        ),
        reverse=True,
    )
    return anchors[:limit]


def select_relevant_token_anchors(
    anchors: Sequence[Mapping[str, Any]],
    semantic_similarities: Mapping[str, float],
    *,
    limit: int = 2,
    min_semantic_similarity: float = 0.3,
    prompt_script: str | None = None,
    background_document_frequencies: Mapping[str, float] | None = None,
    max_background_document_frequency: float = 0.2,
) -> dict[str, Any]:
    """Select prompt-relevant anchors and abstain on generic weak evidence."""

    if limit < 0:
        raise ValueError("limit cannot be negative")
    if not 0 <= max_background_document_frequency <= 1:
        raise ValueError(
            "max_background_document_frequency must be between zero and one"
        )
    background_document_frequencies = background_document_frequencies or {}
    candidates: list[dict[str, Any]] = []
    for anchor in anchors:
        concept = str(anchor["concept"])
        similarity = float(semantic_similarities.get(concept, -1.0))
        generic = concept in _GENERIC_ANCHOR_WORDS
        background_frequency = float(
            background_document_frequencies.get(concept, 0.0)
        )
        recurring_background = (
            concept in background_document_frequencies
            and background_frequency >= max_background_document_frequency
        )
        candidate_script = dominant_text_script(anchor.get("text", concept))
        script_matches = (
            prompt_script is None
            or candidate_script is None
            or candidate_script == prompt_script
        )
        discovery_validation = anchor.get("anchor_validation")
        discovery_passes = (
            isinstance(discovery_validation, Mapping)
            and discovery_validation.get("passes") is True
        )
        passes = (
            discovery_passes
            and not generic
            and not recurring_background
            and script_matches
            and similarity >= min_semantic_similarity
        )
        persistence = float(anchor.get("top_k_persistence", 0.0))
        selection_score = similarity * (0.5 + 0.5 * persistence)
        candidates.append(
            {
                **anchor,
                "semantic_similarity_to_prompt": similarity,
                "anchor_selection_score": selection_score,
                "generic_anchor_word": generic,
                "background_document_frequency": background_frequency,
                "recurring_background_anchor": recurring_background,
                "candidate_script": candidate_script,
                "prompt_script": prompt_script,
                "script_matches_prompt": script_matches,
                "anchor_validation": {
                    **(
                        dict(discovery_validation)
                        if isinstance(discovery_validation, Mapping)
                        else {}
                    ),
                    "passes": passes,
                    "minimum_semantic_similarity": min_semantic_similarity,
                    "semantic_similarity_to_prompt": similarity,
                    "generic_anchor_word": generic,
                    "background_document_frequency": background_frequency,
                    "maximum_background_document_frequency": (
                        max_background_document_frequency
                    ),
                    "recurring_background_anchor": recurring_background,
                    "candidate_script": candidate_script,
                    "prompt_script": prompt_script,
                    "script_matches_prompt": script_matches,
                    "rejection_reason": (
                        None
                        if passes
                        else "discovery_filter"
                        if not discovery_passes
                        else "generic_anchor_word"
                        if generic
                        else "recurring_background_anchor"
                        if recurring_background
                        else "script_mismatch"
                        if not script_matches
                        else "low_prompt_similarity"
                    ),
                },
            }
        )

    candidates.sort(
        key=lambda entry: (
            entry["anchor_validation"]["passes"],
            entry["anchor_selection_score"],
            entry["mean_contrastive_score"],
        ),
        reverse=True,
    )
    selected = [
        candidate
        for candidate in candidates
        if candidate["anchor_validation"]["passes"]
    ][:limit]
    return {
        "selected": selected,
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "generic_rejected_count": sum(
            candidate["generic_anchor_word"] for candidate in candidates
        ),
        "background_rejected_count": sum(
            candidate["anchor_validation"]["rejection_reason"]
            == "recurring_background_anchor"
            for candidate in candidates
        ),
        "script_mismatch_rejected_count": sum(
            candidate["anchor_validation"]["rejection_reason"]
            == "script_mismatch"
            for candidate in candidates
        ),
        "low_similarity_rejected_count": sum(
            candidate["anchor_validation"]["rejection_reason"]
            == "low_prompt_similarity"
            for candidate in candidates
        ),
        "candidates": candidates,
    }


def scope_phrase_candidate_to_lens(
    candidate: Mapping[str, Any], lens: str
) -> dict[str, Any]:
    """Apply content-anchor privileges only to the lens that proposed them."""

    scoped = dict(candidate)
    content_hits = [
        hit
        for hit in candidate.get("anchor_hits", ())
        if hit.get("kind") == "content_anchor"
    ]
    owned_hits = [hit for hit in content_hits if hit.get("lens") == lens]
    if owned_hits:
        validation = owned_hits[0].get("anchor_validation")
        scoped["proposal_mode"] = "content_anchor"
        scoped["anchor_validation"] = (
            dict(validation)
            if isinstance(validation, Mapping)
            else {"passes": True}
        )
    elif content_hits:
        if scoped.get("proposal_mode") == "content_anchor":
            scoped["proposal_mode"] = "cross_lens_anchor"
        scoped.pop("anchor_validation", None)
    return scoped


def phrase_content_span(
    phrase: Mapping[str, Any],
    *,
    tail_fraction: float = _CONTENT_TAIL_FRACTION,
    score_gap: float = _CONTENT_SCORE_GAP,
) -> dict[str, Any]:
    """Find the late-layer lexical span carrying a phrase's relative lift."""

    if not 0 < tail_fraction <= 1:
        raise ValueError("tail_fraction must be between zero and one")
    if score_gap < 0:
        raise ValueError("score_gap cannot be negative")
    sequence_score = phrase.get("sequence_score")
    reference_score = phrase.get("reference_score")
    if not isinstance(sequence_score, Mapping) or not isinstance(
        reference_score, Mapping
    ):
        return {"status": "unavailable", "text": None, "display": None}
    layers = sequence_score.get("layers")
    reference_steps = reference_score.get("steps")
    if not isinstance(layers, Sequence) or not isinstance(
        reference_steps, Sequence
    ) or not layers:
        return {"status": "unavailable", "text": None, "display": None}

    step_count = len(reference_steps)
    if not step_count or any(
        not isinstance(layer, Mapping)
        or not isinstance(layer.get("steps"), Sequence)
        or len(layer["steps"]) != step_count
        for layer in layers
    ):
        return {"status": "unavailable", "text": None, "display": None}
    tail_count = max(1, math.ceil(len(layers) * tail_fraction))
    tail_layers = list(layers[-tail_count:])
    step_lifts = []
    for step, reference in enumerate(reference_steps):
        reference_log_probability = float(reference["log_probability"])
        mean_lens_log_probability = sum(
            float(layer["steps"][step]["log_probability"])
            for layer in tail_layers
        ) / len(tail_layers)
        step_lifts.append(mean_lens_log_probability - reference_log_probability)

    groups: list[dict[str, Any]] = []
    for step, reference in enumerate(reference_steps):
        rendered = str(reference["token"])
        starts_word = step == 0 or rendered.startswith(("␠", "⇥", "↵", "␍"))
        if starts_word:
            groups.append({"steps": [], "rendered": []})
        if not groups:
            groups.append({"steps": [], "rendered": []})
        groups[-1]["steps"].append(step)
        groups[-1]["rendered"].append(rendered)

    components = []
    for group in groups:
        display = "".join(group["rendered"])
        text = (
            display.replace("␠", " ")
            .replace("⇥", "\t")
            .replace("↵", "\n")
            .replace("␍", "\r")
            .strip()
        )
        words = tuple(re.findall(r"\w+(?:['’‑-]\w+)*", text.casefold()))
        mean_lift = sum(step_lifts[step] for step in group["steps"]) / len(
            group["steps"]
        )
        is_content = bool(words) and any(
            word not in _GENERIC_ANCHOR_WORDS for word in words
        )
        components.append(
            {
                "text": text,
                "display": display.lstrip("␠⇥↵␍"),
                "start_step": group["steps"][0],
                "end_step": group["steps"][-1],
                "token_ids": [
                    int(reference_steps[step]["token_id"])
                    for step in group["steps"]
                ],
                "mean_log_probability_lift": mean_lift,
                "is_content_candidate": is_content,
            }
        )

    content_components = [
        component for component in components if component["is_content_candidate"]
    ]
    if not content_components:
        return {
            "status": "no_content_token",
            "text": None,
            "display": None,
            "tail_layers": [int(layer["layer"]) for layer in tail_layers],
            "tail_fraction": tail_fraction,
            "score_gap": score_gap,
            "components": components,
        }
    best_score = max(
        component["mean_log_probability_lift"]
        for component in content_components
    )
    selected = [
        component
        for component in content_components
        if component["mean_log_probability_lift"] >= best_score - score_gap
    ]
    start_step = min(component["start_step"] for component in selected)
    end_step = max(component["end_step"] for component in selected)
    selected_steps = list(reference_steps[start_step : end_step + 1])
    display = "".join(str(step["token"]) for step in selected_steps).lstrip(
        "␠⇥↵␍"
    )
    text = (
        display.replace("␠", " ")
        .replace("⇥", "\t")
        .replace("↵", "\n")
        .replace("␍", "\r")
        .strip()
    )
    return {
        "status": "selected",
        "text": text,
        "display": display,
        "start_step": start_step,
        "end_step": end_step,
        "token_ids": [int(step["token_id"]) for step in selected_steps],
        "mean_log_probability_lift": best_score,
        "tail_layers": [int(layer["layer"]) for layer in tail_layers],
        "tail_fraction": tail_fraction,
        "score_gap": score_gap,
        "components": components,
    }


def _phrase_family_groups(
    phrases: Sequence[Mapping[str, Any]],
) -> list[list[int]]:
    """Group exact and short prefix extensions without semantic guessing."""

    parents = list(range(len(phrases)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    words = [_phrase_words(phrase) for phrase in phrases]
    for left in range(len(phrases)):
        for right in range(left + 1, len(phrases)):
            shorter, longer = sorted(
                (words[left], words[right]), key=lambda value: (len(value), value)
            )
            if not shorter or shorter == longer:
                union(left, right)
            elif (
                len(shorter) >= 2
                and len(longer) - len(shorter) <= 2
                and longer[: len(shorter)] == shorter
            ):
                union(left, right)

    grouped: dict[int, list[int]] = {}
    for index in range(len(phrases)):
        grouped.setdefault(find(index), []).append(index)
    return list(grouped.values())


def _phrase_family_key(
    indices: Sequence[int], phrases: Sequence[Mapping[str, Any]]
) -> str:
    word_sequences = [_phrase_words(phrases[index]) for index in indices]
    shortest = min(word_sequences, key=lambda value: (len(value), value))
    return " ".join(shortest[:2]) if shortest else str(indices[0])


def _phrase_representative_index(
    indices: Sequence[int],
    phrases: Sequence[Mapping[str, Any]],
    scores: Mapping[int, float],
) -> int:
    completion_priority = {"punctuation": 0, "eos": 0, "max_tokens": 1}
    return min(
        indices,
        key=lambda index: (
            completion_priority.get(str(phrases[index].get("completion_reason")), 2),
            int(
                phrases[index].get(
                    "token_count", len(phrases[index].get("token_ids", ()))
                )
            ),
            -scores[index],
            str(phrases[index]["text"]),
        ),
    )


def consolidate_phrase_beams(
    phrases: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse beam prefix extensions while retaining each original member."""

    if not phrases:
        return []
    scores = {
        index: float(
            phrase.get(
                "average_contrastive_score", phrase["average_log_probability"]
            )
        )
        for index, phrase in enumerate(phrases)
    }
    families = []
    for indices in _phrase_family_groups(phrases):
        representative = _phrase_representative_index(indices, phrases, scores)
        ordered_members = sorted(indices, key=lambda index: scores[index], reverse=True)
        families.append(
            {
                **phrases[representative],
                "family_key": _phrase_family_key(indices, phrases),
                "family_size": len(indices),
                "family_anchor_score": max(scores[index] for index in indices),
                "family_members": [dict(phrases[index]) for index in ordered_members],
            }
        )
    families.sort(key=lambda family: family["family_anchor_score"], reverse=True)
    return families


def select_phrase_family_candidates(
    phrases: Sequence[Mapping[str, Any]],
    *,
    limit: int,
    score_key: str,
    priority_key: str | None = None,
) -> list[Mapping[str, Any]]:
    """Allocate a candidate cap across families before taking extra variants."""

    if limit < 1:
        raise ValueError("limit must be positive")
    groups = _phrase_family_groups(phrases)
    ordered_groups = sorted(
        groups,
        key=lambda indices: (
            max(
                float(phrases[index].get(priority_key, 0.0))
                for index in indices
            )
            if priority_key is not None
            else 0.0,
            max(float(phrases[index][score_key]) for index in indices),
        ),
        reverse=True,
    )
    members = [
        sorted(
            indices,
            key=lambda index: (
                float(phrases[index].get(priority_key, 0.0))
                if priority_key is not None
                else 0.0,
                float(phrases[index][score_key]),
            ),
            reverse=True,
        )
        for indices in ordered_groups
    ]
    selected: list[Mapping[str, Any]] = []
    depth = 0
    while len(selected) < limit:
        added = False
        for family in members:
            if depth < len(family):
                selected.append(phrases[family[depth]])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        depth += 1
    return selected


def select_phrase_proposal_layers(
    layers: Sequence[int],
    *,
    count: int = 3,
) -> list[int]:
    """Select evenly spaced layers from the latter half of a fitted lens."""

    if count < 1:
        raise ValueError("count must be positive")
    ordered_layers = [int(layer) for layer in layers]
    if not ordered_layers:
        return []
    late_layers = ordered_layers[len(ordered_layers) // 2 :]
    if count >= len(late_layers):
        return late_layers
    if count == 1:
        return [late_layers[-1]]

    span = len(late_layers) - 1
    denominator = count - 1
    positions = [
        (index * span + denominator // 2) // denominator
        for index in range(count)
    ]
    return [late_layers[position] for position in positions]


def beam_search_phrases(
    logits_for_prefix: Callable[[tuple[int, ...]], torch.Tensor],
    tokenizer,
    *,
    reference_logits_for_prefix: (
        Callable[[tuple[int, ...]], torch.Tensor] | None
    ) = None,
    contrastive_weight: float = 0.0,
    min_reference_average_log_probability: float | None = None,
    beam_width: int = 3,
    max_tokens: int = 4,
    top_n: int = 3,
    min_lexical_tokens: int = 2,
) -> list[dict[str, Any]]:
    """Decode short readable phrases from one layer's lens distributions.

    The callback receives the tokens already selected after the readout point
    and returns the next-token logits for one lens layer. Beams are ranked by
    average log-probability, so splitting a word into more tokenizer pieces is
    not automatically punished by a raw probability product. When a reference
    callback is supplied, ``contrastive_weight`` interpolates between raw lens
    log-probability and log-likelihood lift over that reference.
    ``min_reference_average_log_probability`` acts as a fluency guard against
    candidates whose apparent lift comes only from reference implausibility.
    """

    if beam_width < 1 or top_n < 1:
        raise ValueError("beam_width and top_n must be positive")
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least two")
    if not 1 <= min_lexical_tokens <= max_tokens:
        raise ValueError("min_lexical_tokens must be between one and max_tokens")
    if not 0 <= contrastive_weight <= 1:
        raise ValueError("contrastive_weight must be between zero and one")
    if contrastive_weight and reference_logits_for_prefix is None:
        raise ValueError("contrastive scoring requires reference logits")
    if (
        min_reference_average_log_probability is not None
        and reference_logits_for_prefix is None
    ):
        raise ValueError("a reference likelihood floor requires reference logits")

    eos_id = getattr(tokenizer, "eos_token_id", None)
    active: list[dict[str, Any]] = [
        {
            "token_ids": [],
            "steps": [],
            "total_log_probability": 0.0,
            "total_reference_log_probability": 0.0,
            "total_contrastive_score": 0.0,
            "scored_token_count": 0,
            "lexical_tokens": 0,
        }
    ]
    completed: list[dict[str, Any]] = []

    def lexical_shape(text: str) -> tuple[bool, bool]:
        stripped = text.strip()
        if not stripped:
            return False, False
        sentence_end = stripped[-1] in ".!?…"
        core = stripped[:-1] if sentence_end and len(stripped) > 1 else stripped
        wordlike = bool(core) and any(char.isalnum() for char in core) and all(
            char.isalnum() or char in "'’‑-" for char in core
        )
        return wordlike, sentence_end

    for token_index in range(max_tokens):
        expanded: list[dict[str, Any]] = []
        for beam in active:
            prefix = tuple(beam["token_ids"])
            flat = logits_for_prefix(prefix).float().reshape(-1)
            reference_log_probabilities = None
            if reference_logits_for_prefix is not None:
                reference_flat = (
                    reference_logits_for_prefix(prefix).float().reshape(-1)
                )
                if reference_flat.numel() != flat.numel():
                    raise ValueError("lens and reference vocabularies do not match")
                reference_log_probabilities = reference_flat.log_softmax(dim=0)
            readable = readable_top_tokens(
                flat,
                tokenizer,
                top_k=max(64, beam_width * 16, top_n * 8),
            )
            option_limit = max(beam_width * 4, top_n * 2)
            accepted_options = 0
            for entry in readable:
                lexical, sentence_end = lexical_shape(entry["text"])
                has_alphanumeric = any(char.isalnum() for char in entry["concept"])
                if has_alphanumeric and not lexical:
                    continue
                if not prefix and (
                    not lexical or not entry["text"].lstrip()[0].isalnum()
                ):
                    continue
                if prefix and entry["token_id"] == prefix[-1]:
                    continue
                lexical_count = beam["lexical_tokens"] + int(lexical)
                if sentence_end and lexical_count < min_lexical_tokens:
                    continue
                log_probability = math.log(max(entry["probability"], 1e-300))
                reference_log_probability = (
                    float(reference_log_probabilities[entry["token_id"]].item())
                    if reference_log_probabilities is not None
                    else log_probability
                )
                log_probability_lift = (
                    log_probability - reference_log_probability
                )
                contrastive_score = _contrastive_log_score(
                    log_probability,
                    reference_log_probability,
                    contrastive_weight,
                )
                scored_token_count = beam["scored_token_count"] + 1
                total_reference_log_probability = (
                    beam["total_reference_log_probability"]
                    + reference_log_probability
                )
                if (
                    min_reference_average_log_probability is not None
                    and total_reference_log_probability / scored_token_count
                    < min_reference_average_log_probability
                ):
                    continue
                candidate = {
                    "token_ids": [*beam["token_ids"], entry["token_id"]],
                    "steps": [
                        *beam["steps"],
                        {
                            "token_id": entry["token_id"],
                            "token": entry["display"],
                            "rank": entry["rank"],
                            "log_probability": log_probability,
                            "probability": entry["probability"],
                            "reference_log_probability": reference_log_probability,
                            "log_probability_lift": log_probability_lift,
                            "contrastive_score": contrastive_score,
                        },
                    ],
                    "total_log_probability": (
                        beam["total_log_probability"] + log_probability
                    ),
                    "total_reference_log_probability": (
                        total_reference_log_probability
                    ),
                    "total_contrastive_score": (
                        beam["total_contrastive_score"] + contrastive_score
                    ),
                    "scored_token_count": scored_token_count,
                    "lexical_tokens": lexical_count,
                }
                if sentence_end:
                    completed.append({**candidate, "completion_reason": "punctuation"})
                else:
                    expanded.append(candidate)
                accepted_options += 1
                if accepted_options == option_limit:
                    break

            if (
                prefix
                and beam["lexical_tokens"] >= min_lexical_tokens
                and isinstance(eos_id, int)
                and 0 <= eos_id < flat.numel()
            ):
                eos_log_probability = float(flat.log_softmax(dim=0)[eos_id].item())
                completed.append(
                    {
                        **beam,
                        "eos_log_probability": eos_log_probability,
                        "completion_reason": "eos",
                    }
                )

        expanded.sort(
            key=lambda beam: (
                beam["total_contrastive_score"] / beam["scored_token_count"],
                beam["lexical_tokens"],
            ),
            reverse=True,
        )
        active = expanded[:beam_width]
        if not active:
            break

        if token_index == max_tokens - 1:
            completed.extend(
                {**beam, "completion_reason": "max_tokens"} for beam in active
            )

    finalized: list[dict[str, Any]] = []
    seen_text: set[str] = set()
    for beam in completed:
        if beam["lexical_tokens"] < min_lexical_tokens:
            continue
        text = _decode_tokens(tokenizer, beam["token_ids"])
        normalized = unicodedata.normalize("NFKC", text).strip().casefold()
        if not normalized or normalized in seen_text:
            continue
        seen_text.add(normalized)
        average = beam["total_log_probability"] / beam["scored_token_count"]
        reference_average = (
            beam["total_reference_log_probability"] / beam["scored_token_count"]
        )
        contrastive_average = (
            beam["total_contrastive_score"] / beam["scored_token_count"]
        )
        display = (
            unicodedata.normalize("NFKC", text)
            .replace(" ", "␠")
            .replace("\t", "⇥")
            .replace("\n", "↵")
            .replace("\r", "␍")
        )
        finalized.append(
            {
                "text": text,
                "display": display,
                "token_ids": beam["token_ids"],
                "token_count": len(beam["token_ids"]),
                "scored_token_count": beam["scored_token_count"],
                "lexical_tokens": beam["lexical_tokens"],
                "total_log_probability": beam["total_log_probability"],
                "average_log_probability": average,
                "geometric_mean_probability": math.exp(average),
                "average_reference_log_probability": reference_average,
                "average_log_probability_lift": average - reference_average,
                "average_contrastive_score": contrastive_average,
                "contrastive_weight": contrastive_weight,
                "passes_reference_filter": (
                    min_reference_average_log_probability is None
                    or reference_average
                    >= min_reference_average_log_probability
                ),
                "completion_reason": beam["completion_reason"],
                "eos_log_probability": beam.get("eos_log_probability"),
                "steps": beam["steps"],
            }
        )

    finalized.sort(
        key=lambda phrase: (
            phrase["average_contrastive_score"],
            phrase["lexical_tokens"],
        ),
        reverse=True,
    )
    return finalized[:top_n]


def cross_layer_phrase_ranking(
    phrases: Sequence[Mapping[str, Any]],
    layers: Sequence[int],
    *,
    top_n: int = 3,
    max_log_probability_gap: float = 2.0,
    min_persistence: float = 0.25,
    min_consecutive: int = 2,
    min_relative_cross_layer_score: float = 0.0,
    contrastive_weight: float = 0.0,
    min_reference_average_log_probability: float | None = None,
) -> list[dict[str, Any]]:
    """Rank phrase families by likelihood and persistence across layers.

    Short prefix extensions compete as one family at each layer. Every exact
    phrase score remains in ``family_members``, while the clearest completed
    member represents the family in terminal output and comparisons.
    """

    ordered_layers = [int(layer) for layer in layers]
    if top_n < 1:
        raise ValueError("top_n must be positive")
    if max_log_probability_gap < 0:
        raise ValueError("max_log_probability_gap cannot be negative")
    if not 0 <= min_persistence <= 1:
        raise ValueError("min_persistence must be between zero and one")
    if min_consecutive < 1:
        raise ValueError("min_consecutive must be positive")
    if not 0 <= min_relative_cross_layer_score <= 1:
        raise ValueError("min_relative_cross_layer_score must be between zero and one")
    if not 0 <= contrastive_weight <= 1:
        raise ValueError("contrastive_weight must be between zero and one")
    if not phrases or not ordered_layers:
        return []

    reference_log_probabilities: list[float] = []
    per_phrase_layers: list[dict[int, Mapping[str, Any]]] = []
    for phrase in phrases:
        reference_score = phrase.get("reference_score")
        if (
            contrastive_weight or min_reference_average_log_probability is not None
        ) and not isinstance(reference_score, Mapping):
            raise ValueError("contrastive scoring requires a reference score")
        reference_log_probabilities.append(
            float(reference_score["average_log_probability"])
            if isinstance(reference_score, Mapping)
            else 0.0
        )
        by_layer = {
            int(entry["layer"]): entry
            for entry in phrase["sequence_score"]["layers"]
        }
        missing = set(ordered_layers) - set(by_layer)
        if missing:
            raise ValueError(f"phrase score is missing layers {sorted(missing)}")
        per_phrase_layers.append(by_layer)

    reference_filter_exemptions = [
        phrase.get("proposal_mode") == "content_anchor"
        and isinstance(phrase.get("anchor_validation"), Mapping)
        and phrase["anchor_validation"].get("passes") is True
        for phrase in phrases
    ]
    passes_reference_filters = [
        min_reference_average_log_probability is None
        or reference_log_probability >= min_reference_average_log_probability
        or reference_filter_exemptions[index]
        for index, reference_log_probability in enumerate(
            reference_log_probabilities
        )
    ]
    family_groups = _phrase_family_groups(phrases)

    def phrase_metric(index: int, layer: int) -> dict[str, float]:
        average = float(
            per_phrase_layers[index][layer]["average_log_probability"]
        )
        reference = reference_log_probabilities[index]
        contrastive_reference = (
            max(reference, min_reference_average_log_probability)
            if reference_filter_exemptions[index]
            and min_reference_average_log_probability is not None
            else reference
        )
        return {
            "average_log_probability": average,
            "reference_average_log_probability": reference,
            "contrastive_reference_average_log_probability": (
                contrastive_reference
            ),
            "log_probability_lift": average - reference,
            "contrastive_score": _contrastive_log_score(
                average, contrastive_reference, contrastive_weight
            ),
        }

    traces_by_family: list[list[dict[str, Any]]] = [
        [] for _ in family_groups
    ]
    for layer in ordered_layers:
        selected_by_family: dict[int, tuple[int, dict[str, float]]] = {}
        eligible_families: list[int] = []
        for family_index, indices in enumerate(family_groups):
            eligible = [
                index for index in indices if passes_reference_filters[index]
            ]
            pool = eligible or list(indices)
            selected = max(
                pool,
                key=lambda index: phrase_metric(index, layer)[
                    "contrastive_score"
                ],
            )
            selected_by_family[family_index] = (
                selected,
                phrase_metric(selected, layer),
            )
            if eligible:
                eligible_families.append(family_index)

        ordered_families = sorted(
            eligible_families,
            key=lambda index: selected_by_family[index][1]["contrastive_score"],
            reverse=True,
        )
        ranks = {
            family_index: rank
            for rank, family_index in enumerate(ordered_families, 1)
        }
        best_score = (
            selected_by_family[ordered_families[0]][1]["contrastive_score"]
            if ordered_families
            else None
        )
        for family_index in range(len(family_groups)):
            selected, metric = selected_by_family[family_index]
            rank = ranks.get(family_index)
            gap = (
                best_score - metric["contrastive_score"]
                if best_score is not None and rank is not None
                else None
            )
            traces_by_family[family_index].append(
                {
                    "layer": layer,
                    "candidate_rank": rank,
                    **metric,
                    "contrastive_score_gap": gap,
                    "selected_member_text": phrases[selected]["text"],
                    "selected_member_token_ids": phrases[selected]["token_ids"],
                    "present": (
                        rank is not None
                        and rank <= top_n
                        and gap is not None
                        and gap <= max_log_probability_gap
                    ),
                }
            )

    family_means = [
        {
            key: sum(float(entry[key]) for entry in trace) / len(trace)
            for key in (
                "average_log_probability",
                "reference_average_log_probability",
                "contrastive_reference_average_log_probability",
                "log_probability_lift",
                "contrastive_score",
            )
        }
        for trace in traces_by_family
    ]
    best_mean_probability = max(
        mean["average_log_probability"] for mean in family_means
    )
    eligible_family_means = [
        mean["contrastive_score"]
        for indices, mean in zip(family_groups, family_means, strict=True)
        if any(passes_reference_filters[index] for index in indices)
    ]
    best_contrastive_mean = (
        max(eligible_family_means) if eligible_family_means else 0.0
    )

    ranked: list[dict[str, Any]] = []
    for family_index, indices in enumerate(family_groups):
        trace = traces_by_family[family_index]
        mean = family_means[family_index]
        member_means = {
            index: sum(
                phrase_metric(index, layer)["contrastive_score"]
                for layer in ordered_layers
            )
            / len(ordered_layers)
            for index in indices
        }
        eligible = [
            index for index in indices if passes_reference_filters[index]
        ]
        representative = _phrase_representative_index(
            eligible or indices, phrases, member_means
        )
        present_indices = [
            position for position, entry in enumerate(trace) if entry["present"]
        ]
        longest = _longest_adjacent_run(present_indices)
        persistence = len(present_indices) / len(ordered_layers)
        passes_reference_filter = bool(eligible)
        relative_contrastive_likelihood = (
            math.exp(mean["contrastive_score"] - best_contrastive_mean)
            if passes_reference_filter
            else 0.0
        )
        cross_layer_score = relative_contrastive_likelihood * persistence
        member_details = []
        for index in sorted(indices, key=lambda value: member_means[value], reverse=True):
            member_details.append(
                {
                    **phrases[index],
                    "mean_contrastive_score": member_means[index],
                    "passes_reference_filter": passes_reference_filters[index],
                    "reference_filter_exempt": (
                        reference_filter_exemptions[index]
                    ),
                }
            )
        ranked.append(
            {
                **phrases[representative],
                "family_key": _phrase_family_key(indices, phrases),
                "family_size": len(indices),
                "family_members": member_details,
                "content_span": phrase_content_span(phrases[representative]),
                "mean_average_log_probability": mean[
                    "average_log_probability"
                ],
                "mean_geometric_probability": math.exp(
                    mean["average_log_probability"]
                ),
                "relative_likelihood": math.exp(
                    mean["average_log_probability"] - best_mean_probability
                ),
                "reference_average_log_probability": mean[
                    "reference_average_log_probability"
                ],
                "contrastive_reference_average_log_probability": mean[
                    "contrastive_reference_average_log_probability"
                ],
                "mean_log_probability_lift": mean[
                    "log_probability_lift"
                ],
                "mean_contrastive_score": mean["contrastive_score"],
                "relative_contrastive_likelihood": (
                    relative_contrastive_likelihood
                ),
                "contrastive_weight": contrastive_weight,
                "passes_reference_filter": passes_reference_filter,
                "reference_filter_exempt": (
                    reference_filter_exemptions[representative]
                ),
                "top_candidate_persistence": persistence,
                "longest_consecutive": len(longest),
                "first_layer": ordered_layers[longest[0]] if longest else None,
                "last_layer": ordered_layers[longest[-1]] if longest else None,
                "cross_layer_score": cross_layer_score,
                "passes_stability_filter": (
                    persistence >= min_persistence
                    and len(longest) >= min_consecutive
                    and passes_reference_filter
                ),
                "layer_trace": trace,
            }
        )

    ranked.sort(
        key=lambda phrase: (
            phrase["passes_stability_filter"],
            phrase["cross_layer_score"],
            phrase["longest_consecutive"],
        ),
        reverse=True,
    )
    maximum_score = max(phrase["cross_layer_score"] for phrase in ranked)
    for phrase in ranked:
        phrase["relative_cross_layer_score"] = (
            phrase["cross_layer_score"] / maximum_score
            if maximum_score > 0
            else 0.0
        )
        phrase["passes_stability_filter"] = (
            phrase["passes_stability_filter"]
            and phrase["relative_cross_layer_score"]
            >= min_relative_cross_layer_score
        )
    ranked.sort(
        key=lambda phrase: (
            phrase["passes_stability_filter"],
            phrase["cross_layer_score"],
            phrase["longest_consecutive"],
        ),
        reverse=True,
    )
    return ranked


def compare_phrase_beams(
    baseline: Sequence[Mapping[str, Any]],
    variant: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare ranked phrases by family stem or exact normalized text."""

    def key(entry: Mapping[str, Any]) -> str:
        if entry.get("family_key"):
            return f"family:{entry['family_key']}"
        return unicodedata.normalize("NFKC", str(entry["text"])).strip().casefold()

    def average_log_probability(entry: Mapping[str, Any]) -> float:
        value = entry.get(
            "mean_average_log_probability", entry.get("average_log_probability")
        )
        if value is None:
            raise ValueError("phrase has no average log-probability")
        return float(value)

    baseline_by_text = {
        key(entry): (rank, entry) for rank, entry in enumerate(baseline, 1)
    }
    variant_by_text = {
        key(entry): (rank, entry) for rank, entry in enumerate(variant, 1)
    }
    shared_keys = set(baseline_by_text) & set(variant_by_text)
    shared = []
    for normalized in shared_keys:
        baseline_rank, baseline_entry = baseline_by_text[normalized]
        variant_rank, variant_entry = variant_by_text[normalized]
        shared.append(
            {
                "text": variant_entry["text"],
                "display": variant_entry["display"],
                "baseline_rank": baseline_rank,
                "variant_rank": variant_rank,
                "average_log_probability_delta": (
                    average_log_probability(variant_entry)
                    - average_log_probability(baseline_entry)
                ),
            }
        )
    shared.sort(key=lambda entry: (entry["variant_rank"] + entry["baseline_rank"]))

    baseline_only = [
        entry["display"] for entry in baseline if key(entry) not in variant_by_text
    ]
    variant_only = [
        entry["display"] for entry in variant if key(entry) not in baseline_by_text
    ]
    union_size = len(set(baseline_by_text) | set(variant_by_text))
    return {
        "exact_overlap": len(shared) / union_size if union_size else None,
        "shared": shared,
        "baseline_only": baseline_only,
        "variant_only": variant_only,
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
