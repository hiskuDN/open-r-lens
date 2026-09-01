# SPDX-License-Identifier: MIT
"""pass@k lens-quality eval, per data/evaluations/README.md.

Metric (upstream definition): ``pass@k`` is the mean over items of the
fraction of an item's ``intermediates`` whose *min-over-layers* lens rank is
<= k. Readout is at a single token position per item.

We keep the full per-layer rank curve for every intermediate rather than only
the min. The R-lens claim is specifically about *early* layers, so collapsing
over layers up front would hide the effect being tested; ``pass_at_k`` can
then be recomputed over any layer window from the same stored ranks.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

#: Readout position per category. Everything except poetry reads out at the
#: token immediately preceding ``target``, which is the prompt's last token.
_LAST_TOKEN = "last"
_LAST_NEWLINE = "last_newline"
READOUT_RULE: dict[str, str] = {
    "multihop": _LAST_TOKEN,
    "multilingual": _LAST_TOKEN,
    "association": _LAST_TOKEN,
    "typo": _LAST_TOKEN,
    "order-ops": _LAST_TOKEN,
    "poetry": _LAST_NEWLINE,
}


@dataclass
class ItemResult:
    """Per-layer ranks for one eval item."""

    name: str
    position: int
    seq_len: int
    #: intermediate string -> per-layer rank (0-indexed; -1 if untokenizable)
    ranks: dict[str, list[int]] = field(default_factory=dict)


@dataclass
class CategoryResult:
    category: str
    layers: list[int]
    items: list[ItemResult]

    def pass_at_k(self, k: int, *, layer_window: tuple[int, int] | None = None) -> float:
        """Mean over items of the fraction of intermediates hit at rank <= k.

        Args:
            k: Rank cutoff (1-indexed, so ``k=10`` means "in the top 10").
            layer_window: Inclusive ``(low, high)`` bound on *layer index*
                (not position in :attr:`layers`) to minimise the rank over.
                ``None`` uses every fitted layer, which is the upstream metric.
        """
        if not self.items:
            return float("nan")
        selected = [
            i
            for i, layer in enumerate(self.layers)
            if layer_window is None or layer_window[0] <= layer <= layer_window[1]
        ]
        if not selected:
            return float("nan")

        item_scores = []
        for item in self.items:
            hits = []
            for per_layer in item.ranks.values():
                valid = [per_layer[i] for i in selected if per_layer[i] >= 0]
                hits.append(bool(valid) and min(valid) < k)
            if hits:
                item_scores.append(sum(hits) / len(hits))
        return sum(item_scores) / len(item_scores) if item_scores else float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "layers": self.layers,
            "items": [
                {
                    "name": item.name,
                    "position": item.position,
                    "seq_len": item.seq_len,
                    "ranks": item.ranks,
                }
                for item in self.items
            ],
        }

    @classmethod
    def from_dict(cls, blob: dict[str, Any]) -> CategoryResult:
        return cls(
            category=blob["category"],
            layers=blob["layers"],
            items=[
                ItemResult(
                    name=i["name"],
                    position=i["position"],
                    seq_len=i["seq_len"],
                    ranks={k: list(v) for k, v in i["ranks"].items()},
                )
                for i in blob["items"]
            ],
        )


def load_eval_set(path: str | Path) -> tuple[str, list[dict[str, Any]]]:
    """Load ``lens-eval-{category}.json`` -> ``(category, items)``."""
    path = Path(path)
    category = path.stem.removeprefix("lens-eval-")
    items = json.loads(path.read_text())["items"]
    return category, items


#: Synonym sets for the order-ops category, whose spec says "each intermediate
#: is a key expanded to a synonym set (numbers -> digit and word forms;
#: operations -> symbol and word forms); rank is the min over single-token
#: synonyms". The upstream table is not published, so this is a reconstruction
#: from that description. It is applied identically to every lens under
#: comparison, so it cannot favour one over another, but absolute order-ops
#: numbers are not directly comparable to the paper's.
ORDER_OPS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "3": ("3", "three"),
    "4": ("4", "four"),
    "5": ("5", "five"),
    "6": ("6", "six"),
    "7": ("7", "seven"),
    "8": ("8", "eight"),
    "9": ("9", "nine"),
    "10": ("10", "ten"),
    "11": ("11", "eleven"),
    "12": ("12", "twelve"),
    "13": ("13", "thirteen"),
    "15": ("15", "fifteen"),
    "16": ("16", "sixteen"),
    "20": ("20", "twenty"),
    "24": ("24", "twenty-four"),
    "addition": ("+", "addition", "add", "plus", "sum"),
    "subtraction": ("-", "subtraction", "subtract", "minus"),
    "multiplication": ("*", "multiplication", "multiply", "times", "product"),
    "division": ("/", "division", "divide", "divided", "quotient"),
    "squared": ("^", "squared", "square", "power"),
    "mod": ("%", "mod", "modulo", "remainder"),
}


def _encode(tokenizer, text: str) -> list[int]:
    """Token ids for ``text``, with no special tokens, always as a flat list."""
    try:
        encoded = tokenizer(text, add_special_tokens=False).input_ids
    except TypeError:
        encoded = tokenizer(text).input_ids
    if torch.is_tensor(encoded):
        return encoded.flatten().tolist()
    if encoded and isinstance(encoded[0], (list, tuple)):
        return list(encoded[0])
    return list(encoded)


def single_token_candidates(tokenizer, texts: tuple[str, ...]) -> list[int]:
    """Ids of those ``texts`` (and their leading-space variants) that are one
    token. Used by order-ops, whose spec mins over *single-token* synonyms."""
    ids: list[int] = []
    for text in texts:
        for variant in (text, f" {text}"):
            encoded = _encode(tokenizer, variant)
            if len(encoded) == 1:
                ids.append(int(encoded[0]))
    return sorted(set(ids))


def candidate_token_sequences(tokenizer, text: str) -> list[dict[str, Any]]:
    """Exact bare and leading-space tokenizations of an intermediate.

    The returned sequences contain no special tokens. Duplicate tokenizations
    are collapsed while retaining the first form's label.
    """

    sequences: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for form, variant in (("bare", text), ("leading_space", f" {text}")):
        token_ids = tuple(int(token_id) for token_id in _encode(tokenizer, variant))
        if not token_ids or token_ids in seen:
            continue
        seen.add(token_ids)
        sequences.append(
            {
                "form": form,
                "text": variant,
                "token_ids": list(token_ids),
            }
        )
    return sequences


def candidate_token_ids(tokenizer, text: str) -> list[int]:
    """Token ids that count as surfacing ``text``.

    An intermediate is a word, and whether the model emits it with a leading
    space depends on the prompt's trailing whitespace, so both variants count.

    Single-token forms are preferred whenever any exists. Falling back to the
    first token unconditionally would score "grief" on the bare fragment
    ``'g'`` (its bare form is ``'g' + 'rief'`` for Qwen), and a high rank for
    ``'g'`` is not evidence that the model surfaced "grief". Only when neither
    variant is single-token — a genuinely multi-token word — do we fall back
    to the first token, preferring the leading-space form.
    """
    sequences = candidate_token_sequences(tokenizer, text)
    single = [
        sequence["token_ids"][0]
        for sequence in sequences
        if len(sequence["token_ids"]) == 1
    ]
    if single:
        return sorted(set(single))

    for sequence in reversed(sequences):  # leading-space form first
        return [sequence["token_ids"][0]]
    return []


def _readout_position(rule: str, input_ids: torch.Tensor, tokenizer) -> int:
    """Resolve the readout position to a non-negative index."""
    seq_len = int(input_ids.shape[1])
    if rule == _LAST_NEWLINE:
        for pos in range(seq_len - 1, -1, -1):
            piece = tokenizer.decode(
                [int(input_ids[0, pos])], clean_up_tokenization_spaces=False
            )
            if "\n" in piece:
                return pos
        logger.warning("no newline token found; falling back to the last token")
    return seq_len - 1


def evaluate_category(
    lens,
    model,
    category: str,
    items: list[dict[str, Any]],
    *,
    layers: list[int] | None = None,
    max_seq_len: int = 512,
    use_jacobian: bool = True,
) -> CategoryResult:
    """Score one eval category, keeping per-layer ranks for each intermediate."""
    from jlens.vis import _ranks_of

    rule = READOUT_RULE.get(category, _LAST_TOKEN)
    layers = sorted(layers if layers is not None else lens.source_layers)
    results: list[ItemResult] = []

    for item in items:
        prompt = item["prompt"]
        if not isinstance(prompt, str):  # chat-formatted items
            prompt = model.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
        input_ids = model.encode(prompt, max_length=max_seq_len)
        position = _readout_position(rule, input_ids, model.tokenizer)

        lens_logits, _, used_ids = lens.apply(
            model,
            prompt,
            layers=layers,
            positions=[position],
            max_seq_len=max_seq_len,
            use_jacobian=use_jacobian,
        )

        record = ItemResult(
            name=item.get("name", ""),
            position=position,
            seq_len=int(used_ids.shape[1]),
        )
        for intermediate in item["intermediates"]:
            if category == "order-ops":
                synonyms = ORDER_OPS_SYNONYMS.get(intermediate, (intermediate,))
                candidates = single_token_candidates(model.tokenizer, synonyms)
            else:
                candidates = candidate_token_ids(model.tokenizer, intermediate)
            if not candidates:
                record.ranks[intermediate] = [-1] * len(layers)
                continue
            per_layer: list[int] = []
            for layer in layers:
                logits = lens_logits[layer]  # [1, vocab]
                target = torch.tensor(candidates, device=logits.device)
                # Best (lowest) rank across the whitespace variants.
                ranks = _ranks_of(logits.float(), target)
                per_layer.append(int(ranks.min().item()))
            record.ranks[intermediate] = per_layer
        results.append(record)

    return CategoryResult(category=category, layers=layers, items=results)


def evaluate_all(
    lens,
    model,
    eval_dir: str | Path,
    *,
    layers: list[int] | None = None,
    categories: list[str] | None = None,
    max_seq_len: int = 512,
    use_jacobian: bool = True,
) -> dict[str, CategoryResult]:
    """Score every ``lens-eval-*.json`` in ``eval_dir``."""
    out: dict[str, CategoryResult] = {}
    for path in sorted(Path(eval_dir).glob("lens-eval-*.json")):
        category, items = load_eval_set(path)
        if categories and category not in categories:
            continue
        logger.info("evaluating %s (%d items)", category, len(items))
        out[category] = evaluate_category(
            lens,
            model,
            category,
            items,
            layers=layers,
            max_seq_len=max_seq_len,
            use_jacobian=use_jacobian,
        )
    return out
