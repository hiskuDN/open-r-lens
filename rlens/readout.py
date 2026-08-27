# SPDX-License-Identifier: MIT
"""Readable summaries for token-level lens logits.

Lens readouts are distributions over tokenizer vocabulary entries.  Raw token
strings are useful for debugging, but byte fallbacks, invisible characters,
and leading-space variants make them poor qualitative output.  This module
keeps the underlying token distribution intact while presenting its most
useful entries consistently.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import torch


_BYTE_FALLBACK = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_INVISIBLE_CATEGORIES = {"Cc", "Cf", "Cs", "Co"}


def _decode_token(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode(
            [token_id],
            clean_up_tokenization_spaces=False,
            skip_special_tokens=False,
        )
    except TypeError:
        return tokenizer.decode([token_id])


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
