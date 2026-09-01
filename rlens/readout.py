# SPDX-License-Identifier: MIT
"""Faithful, token-level evidence from one lens activation.

The primary readout never appends tokens or re-runs the model. It compares the
distribution produced by the original activation with an independently
measured null distribution. Text generation is an optional presentation layer.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import torch

NULL_PROFILE_SCHEMA = "null_profile.v1"
CONCEPT_EVIDENCE_SCHEMA = "concept_evidence.v1"
_BYTE_FALLBACK = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_INVISIBLE_CATEGORIES = {"Cc", "Cf", "Cs", "Co"}


def _decode_tokens(tokenizer, token_ids: Sequence[int]) -> str:
    try:
        return tokenizer.decode(
            list(token_ids), clean_up_tokenization_spaces=False,
            skip_special_tokens=False,
        )
    except TypeError:
        return tokenizer.decode(list(token_ids))


def _raw_token(tokenizer, token_id: int) -> str:
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    raw = convert(token_id) if convert is not None else ""
    return raw if isinstance(raw, str) else ""


def token_text(tokenizer, token_id: int) -> dict[str, str] | None:
    """Return readable display and canonical forms for one vocabulary token."""
    if token_id in set(getattr(tokenizer, "all_special_ids", ())):
        return None
    if _BYTE_FALLBACK.fullmatch(_raw_token(tokenizer, token_id)):
        return None
    text = _decode_tokens(tokenizer, [token_id])
    if not text or "\ufffd" in text or not text.strip():
        return None
    if any(unicodedata.category(char) in _INVISIBLE_CATEGORIES for char in text):
        return None
    normalized = unicodedata.normalize("NFKC", text)
    concept = normalized.strip().casefold()
    if not concept:
        return None
    display = (normalized.replace(" ", "\u2420").replace("\t", "\u21e5")
               .replace("\n", "\u21b5").replace("\r", "\u240d"))
    return {"text": normalized, "display": display, "concept": concept}


def readable_top_tokens(logits: torch.Tensor, tokenizer, top_k: int) -> list[dict[str, Any]]:
    """Return top readable entries without changing token probabilities."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    flat = logits.detach().float().reshape(-1).cpu()
    if flat.numel() == 0:
        return []
    logp = flat.log_softmax(dim=0)
    pool = min(flat.numel(), max(32, top_k * 8))
    while True:
        values, ids = flat.topk(pool)
        entries: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rank, (token_id, logit) in enumerate(
            zip(ids.tolist(), values.tolist(), strict=True), start=1
        ):
            token = token_text(tokenizer, int(token_id))
            if token is None or token["concept"] in seen:
                continue
            seen.add(token["concept"])
            entries.append({
                **token, "token_id": int(token_id), "rank": rank,
                "probability": float(logp[token_id].exp()),
                "log_probability": float(logp[token_id]), "logit": float(logit),
            })
            if len(entries) == top_k:
                return entries
        if pool == flat.numel():
            return entries
        pool = min(flat.numel(), pool * 2)


def _encode_text(tokenizer, text: str) -> list[int]:
    try:
        encoded = tokenizer(text, add_special_tokens=False).input_ids
    except (AttributeError, TypeError):
        encoded = tokenizer.encode(text, add_special_tokens=False)
    if torch.is_tensor(encoded):
        return [int(value) for value in encoded.flatten().tolist()]
    if encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return [int(value) for value in encoded]


def concept_token_ids(tokenizer, entry: Mapping[str, Any]) -> list[int]:
    """Find exact bare/leading-space vocabulary forms of one concept."""
    text, expected = str(entry["text"]).strip(), str(entry["concept"])
    ids = {int(entry["token_id"])}
    for variant in (text, f" {text}"):
        encoded = _encode_text(tokenizer, variant)
        if len(encoded) == 1:
            decoded = token_text(tokenizer, encoded[0])
            if decoded is not None and decoded["concept"] == expected:
                ids.add(encoded[0])
    return sorted(ids)


class NullProfileAccumulator:
    """Online sufficient statistics for null log-probabilities."""
    def __init__(self, layers: Sequence[int], vocabulary_size: int):
        if not layers or vocabulary_size < 1:
            raise ValueError("null profiles require layers and a vocabulary")
        self.layers = tuple(int(layer) for layer in layers)
        self.vocabulary_size = int(vocabulary_size)
        self.counts = {layer: 0 for layer in self.layers}
        self.sums = {layer: torch.zeros(vocabulary_size, dtype=torch.float64)
                     for layer in self.layers}
        self.squares = {layer: torch.zeros(vocabulary_size, dtype=torch.float64)
                        for layer in self.layers}

    def update(self, layer: int, logits: torch.Tensor) -> None:
        layer = int(layer)
        if layer not in self.sums:
            raise ValueError(f"unexpected null-profile layer {layer}")
        rows = logits.detach().float().reshape(-1, self.vocabulary_size).cpu()
        logp = rows.log_softmax(dim=-1).double()
        self.sums[layer] += logp.sum(dim=0)
        self.squares[layer] += logp.square().sum(dim=0)
        self.counts[layer] += int(rows.shape[0])

    def finalize(self, *, metadata: Mapping[str, Any],
                 selection: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if any(count < 2 for count in self.counts.values()):
            raise ValueError("every null-profile layer needs at least two samples")
        statistics = {}
        for layer in self.layers:
            count = self.counts[layer]
            mean = self.sums[layer] / count
            variance = (self.squares[layer] - count * mean.square()) / (count - 1)
            statistics[layer] = {
                "count": count, "mean_log_probability": mean.float(),
                "std_log_probability": variance.clamp_min(0).sqrt().float(),
            }
        return {
            "schema": NULL_PROFILE_SCHEMA, "metadata": dict(metadata),
            "layers": list(self.layers), "vocabulary_size": self.vocabulary_size,
            "normalization": "per-token null log-probability z-score",
            "selection": dict(selection or {}), "statistics": statistics,
        }


def validate_null_profile(profile: Mapping[str, Any], *, layers: Sequence[int],
                          vocabulary_size: int,
                          expected_identity: Mapping[str, Any] | None = None) -> None:
    """Fail closed when a profile is not exactly compatible with a readout."""
    if profile.get("schema") != NULL_PROFILE_SCHEMA:
        raise ValueError("unsupported or missing null-profile schema")
    if list(profile.get("layers", ())) != [int(layer) for layer in layers]:
        raise ValueError("null-profile layers do not match the lens")
    if int(profile.get("vocabulary_size", -1)) != vocabulary_size:
        raise ValueError("null-profile vocabulary does not match the model")
    metadata = profile.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("null profile has no metadata")
    for key, expected in (expected_identity or {}).items():
        if metadata.get(key) != expected:
            raise ValueError(f"null-profile identity mismatch for {key}")
    statistics = profile.get("statistics")
    if not isinstance(statistics, Mapping):
        raise ValueError("null profile has no statistics")
    for layer in layers:
        stats = statistics.get(int(layer), statistics.get(str(int(layer))))
        if not isinstance(stats, Mapping):
            raise ValueError(f"null profile has no layer {layer}")
        for field in ("mean_log_probability", "std_log_probability"):
            value = stats.get(field)
            if not torch.is_tensor(value) or value.numel() != vocabulary_size:
                raise ValueError(f"invalid {field} for layer {layer}")


def _profile_stats(profile: Mapping[str, Any], layer: int) -> Mapping[str, Any]:
    statistics = profile["statistics"]
    return statistics.get(layer, statistics.get(str(layer)))


def standardized_log_probability(logits: torch.Tensor, profile: Mapping[str, Any],
                                 layer: int, *, minimum_std: float = 1e-3
                                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return original log-probabilities and null-standardized excess."""
    logp = logits.detach().float().reshape(-1).log_softmax(dim=0).cpu()
    stats = _profile_stats(profile, int(layer))
    mean = stats["mean_log_probability"].float().cpu()
    std = stats["std_log_probability"].float().cpu().clamp_min(minimum_std)
    return logp, (logp - mean) / std


def _top_readable_ids(values: torch.Tensor, tokenizer, count: int) -> list[int]:
    pool = min(values.numel(), max(32, count * 8))
    while True:
        ids = values.topk(pool).indices.tolist()
        readable = [int(token_id) for token_id in ids if token_text(tokenizer, token_id)]
        if len(readable) >= count or pool == values.numel():
            return readable[:count]
        pool = min(values.numel(), pool * 2)


def _prompt_concepts(tokenizer, prompt: str) -> set[str]:
    result = set()
    for token_id in _encode_text(tokenizer, prompt):
        token = token_text(tokenizer, token_id)
        if token is not None:
            result.add(token["concept"])
    return result


def _episodes(rows: Sequence[Mapping[str, Any]], threshold: float) -> list[dict[str, Any]]:
    episodes, current = [], []
    for row in rows:
        if float(row["null_z"]) < threshold:
            if current:
                episodes.append(current)
                current = []
            continue
        if current and int(row["layer"]) != int(current[-1]["layer"]) + 1:
            episodes.append(current)
            current = []
        current.append(row)
    if current:
        episodes.append(current)
    return [{
        "start_layer": int(ep[0]["layer"]), "end_layer": int(ep[-1]["layer"]),
        "length": len(ep), "peak_null_z": max(float(row["null_z"]) for row in ep),
        "mean_null_z": sum(float(row["null_z"]) for row in ep) / len(ep),
    } for ep in episodes]


def concept_evidence(logits_by_layer: Mapping[int, torch.Tensor], layers: Sequence[int],
                     tokenizer, profile: Mapping[str, Any], *, prompt: str,
                     candidate_pool: int = 64, limit: int = 8,
                     expected_identity: Mapping[str, Any] | None = None,
                     namespace: str = "") -> dict[str, Any]:
    """Extract calibrated evidence from the original activation only."""
    ordered_layers = [int(layer) for layer in layers]
    if not ordered_layers:
        raise ValueError("concept evidence requires at least one layer")
    if candidate_pool < 1 or limit < 1:
        raise ValueError("candidate_pool and limit must be positive")
    vocabulary_size = int(logits_by_layer[ordered_layers[0]].numel())
    validate_null_profile(profile, layers=ordered_layers,
                          vocabulary_size=vocabulary_size,
                          expected_identity=expected_identity)
    selection = profile.get("selection", {})
    threshold = selection.get("threshold_z")
    calibrated = isinstance(threshold, (int, float)) and math.isfinite(float(threshold))
    episode_threshold = float(threshold) if calibrated else 0.0

    per_layer, representatives = {}, {}
    for layer in ordered_layers:
        logp, z = standardized_log_probability(logits_by_layer[layer], profile, layer)
        per_layer[layer] = (logp, z)
        candidate_ids = set(_top_readable_ids(logp, tokenizer, candidate_pool))
        candidate_ids.update(_top_readable_ids(z, tokenizer, candidate_pool))
        for token_id in candidate_ids:
            token = token_text(tokenizer, token_id)
            if token is None:
                continue
            previous = representatives.get(token["concept"])
            score = float(z[token_id])
            if previous is None or score > previous["representative_null_z"]:
                representatives[token["concept"]] = {
                    **token, "token_id": token_id, "representative_null_z": score,
                }

    prompt_concepts = _prompt_concepts(tokenizer, prompt)
    evidence = []
    for concept, representative in representatives.items():
        token_ids = concept_token_ids(tokenizer, representative)
        rows = []
        for layer in ordered_layers:
            logp, z = per_layer[layer]
            best_id = max(token_ids, key=lambda token_id: float(z[token_id]))
            rows.append({
                "layer": layer, "token_id": best_id, "null_z": float(z[best_id]),
                "log_probability": float(logp[best_id]),
                "raw_rank": int((logp > logp[best_id]).sum().item()) + 1,
            })
        peak = max(rows, key=lambda row: float(row["null_z"]))
        evidence.append({
            "concept": concept, "display": representative["display"],
            "token_ids": token_ids, "prompt_copy": concept in prompt_concepts,
            "peak_null_z": float(peak["null_z"]), "peak_layer": int(peak["layer"]),
            "peak_log_probability": float(peak["log_probability"]),
            "peak_raw_rank": int(peak["raw_rank"]),
            "supported": calibrated and float(peak["null_z"]) >= episode_threshold,
            "episodes": _episodes(rows, episode_threshold), "layer_trace": rows,
        })
    evidence.sort(key=lambda row: (-row["peak_null_z"], row["concept"]))
    evidence = evidence[:limit]
    for row in evidence:
        digest = hashlib.sha256(
            f"{namespace}\0{row['concept']}".encode()
        ).hexdigest()[:16]
        row["evidence_id"] = f"e-{digest}"
    return {
        "schema": CONCEPT_EVIDENCE_SCHEMA,
        "status": "calibrated" if calibrated else "uncalibrated",
        "abstained": not calibrated or not any(row["supported"] for row in evidence),
        "selection": dict(selection), "layers": ordered_layers, "evidence": evidence,
    }


def compare_concept_evidence(baseline: Mapping[str, Any], variant: Mapping[str, Any],
                             *, limit: int = 8) -> dict[str, Any]:
    """Compare absolute evidence without renormalizing either lens."""
    left = {row["concept"]: row for row in baseline.get("evidence", ())}
    right = {row["concept"]: row for row in variant.get("evidence", ())}
    rows = []
    for concept in sorted(set(left) | set(right)):
        a, b = left.get(concept), right.get(concept)
        az = float(a["peak_null_z"]) if a else None
        bz = float(b["peak_null_z"]) if b else None
        rows.append({
            "concept": concept,
            "status": "shared" if a and b else "variant_only" if b else "baseline_only",
            "baseline_peak_null_z": az, "variant_peak_null_z": bz,
            "null_z_delta": bz - az if az is not None and bz is not None else None,
        })
    rows.sort(key=lambda row: (-max(abs(row["baseline_peak_null_z"] or 0.0),
                                        abs(row["variant_peak_null_z"] or 0.0)),
                               row["concept"]))
    return {"schema": "concept_comparison.v1", "evidence": rows[:limit]}


def target_trace(logits_by_layer: Mapping[int, torch.Tensor], layers: Sequence[int],
                 candidate_ids: Sequence[int], tokenizer) -> dict[str, Any]:
    """Diagnostic rank/probability trace for a known target token."""
    ids = sorted({int(token_id) for token_id in candidate_ids})
    rows = []
    for layer in layers:
        flat = logits_by_layer[int(layer)].detach().float().reshape(-1).cpu()
        logp = flat.log_softmax(dim=0)
        best_id = max(ids, key=lambda token_id: float(logp[token_id]))
        rows.append({
            "layer": int(layer), "best_token_id": best_id,
            "best_token": token_text(tokenizer, best_id),
            "best_rank": int((flat > flat[best_id]).sum().item()) + 1,
            "probability_mass": float(logp[ids].exp().sum()),
        })
    return {"token_ids": ids, "layers": rows}
