#!/usr/bin/env python
# SPDX-License-Identifier: MIT
"""Compare a matched J-lens / R-lens pair from their stored per-layer ranks.

    modal volume get rlens-outputs Qwen__Qwen3-0.6B results/
    uv run python scripts/compare.py results/Qwen__Qwen3-0.6B

Reports pass@k over all layers (the upstream metric), over an early-layer
window (the R-lens claim), and the per-layer curve. Also reports the earliest
layer at which each lens first resolves an intermediate, which is the
"surfaces concepts earlier" claim stated as a number rather than a picture.
"""

from __future__ import annotations

import argparse
import json
import statistics

import sys
from pathlib import Path

# Runnable from anywhere, without PYTHONPATH gymnastics.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rlens.evaluate import CategoryResult


def load_variant(root: Path, variant: str) -> dict[str, CategoryResult]:
    path = root / variant / "eval-ranks.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; run the evaluate entrypoint first")
    blob = json.loads(path.read_text())
    return {c: CategoryResult.from_dict(v) for c, v in blob.items()}


def first_hit_layer(result: CategoryResult, k: int) -> list[int]:
    """Per intermediate, the earliest layer whose rank is <= k. Misses drop out."""
    earliest: list[int] = []
    for item in result.items:
        for per_layer in item.ranks.values():
            hits = [
                result.layers[i]
                for i, rank in enumerate(per_layer)
                if 0 <= rank < k
            ]
            if hits:
                earliest.append(min(hits))
    return earliest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="dir containing j-lens/ and r-lens/")
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument(
        "--baseline", default="j-lens", help="subdirectory of the baseline lens"
    )
    parser.add_argument(
        "--variant", default="r-lens", help="subdirectory of the lens under test"
    )
    parser.add_argument(
        "--early-frac",
        type=float,
        default=1 / 3,
        help="early-layer window is [0, early_frac * n_layers]",
    )
    args = parser.parse_args()

    j_results = load_variant(args.root, args.baseline)
    r_results = load_variant(args.root, args.variant)
    categories = sorted(set(j_results) & set(r_results))
    if not categories:
        raise SystemExit("no categories in common")

    n_layers = max(max(r.layers) for r in j_results.values()) + 1
    early = (0, int(args.early_frac * n_layers))
    k = args.k

    def table(title: str, window: tuple[int, int] | None) -> list[float]:
        print(f"\n{title}")
        print(f"  {'category':<14} {args.baseline[:8]:>8} {args.variant[:8]:>8} {'delta':>8}")
        deltas = []
        for category in categories:
            j = j_results[category].pass_at_k(k, layer_window=window)
            r = r_results[category].pass_at_k(k, layer_window=window)
            deltas.append(r - j)
            print(f"  {category:<14} {j:8.3f} {r:8.3f} {r - j:+8.3f}")
        print(f"  {'MEAN':<14} {'':>8} {'':>8} {statistics.mean(deltas):+8.3f}")
        return deltas

    print(f"=== pass@{k} ===  ({n_layers} layers, early window = layers {early[0]}-{early[1]})")
    table("all layers (upstream metric)", None)
    early_deltas = table(f"early layers only {early}", early)

    print("\n=== earliest layer at which an intermediate is resolved ===")
    print(f"  {'category':<14} {'J-lens':>8} {'R-lens':>8} {'shift':>8}  {'n(J)':>5} {'n(R)':>5}")
    for category in categories:
        j_hits = first_hit_layer(j_results[category], k)
        r_hits = first_hit_layer(r_results[category], k)
        j_median = statistics.median(j_hits) if j_hits else float("nan")
        r_median = statistics.median(r_hits) if r_hits else float("nan")
        print(
            f"  {category:<14} {j_median:8.1f} {r_median:8.1f} "
            f"{r_median - j_median:+8.1f}  {len(j_hits):5d} {len(r_hits):5d}"
        )

    # A k-sweep, printed by default. pass@10 saturates near zero whenever the
    # model is far from the answer, and then reports a large improvement as
    # +0.000: on Qwen3-0.6B it hid +0.449 on poetry and +0.118 on association.
    # A single k is not a safe default for reading these evals.
    print("\n=== k-sweep: is the headline k saturated? ===")
    sweep = (10, 50, 100, 500, 1000)
    print(f"  {'category':<14}" + "".join(f"{('d@'+str(x)):>9}" for x in sweep))
    for category in categories:
        row = f"  {category:<14}"
        for x in sweep:
            row += f"{r_results[category].pass_at_k(x) - j_results[category].pass_at_k(x):>+9.3f}"
        print(row)
    saturated = [
        c
        for c in categories
        if max(j_results[c].pass_at_k(k), r_results[c].pass_at_k(k)) < 0.05
        and abs(r_results[c].pass_at_k(1000) - j_results[c].pass_at_k(1000)) > 0.05
    ]
    if saturated:
        print(
            f"\n  WARNING: pass@{k} is saturated for {saturated}; the delta there "
            "is not measuring anything. Read the sweep, not the headline."
        )

    print(f"\n=== per-layer pass@{k}, mean over categories ===")
    print(f"  {'layer':>5} {'J-lens':>8} {'R-lens':>8} {'delta':>8}")
    for layer in range(n_layers):
        window = (layer, layer)
        j_values = [j_results[c].pass_at_k(k, layer_window=window) for c in categories]
        r_values = [r_results[c].pass_at_k(k, layer_window=window) for c in categories]
        j_values = [v for v in j_values if v == v]
        r_values = [v for v in r_values if v == v]
        if not j_values or not r_values:
            continue
        j_mean, r_mean = statistics.mean(j_values), statistics.mean(r_values)
        bar = "#" * int(40 * max(j_mean, r_mean))
        print(f"  {layer:5d} {j_mean:8.3f} {r_mean:8.3f} {r_mean - j_mean:+8.3f}  {bar}")

    verdict = statistics.mean(early_deltas)
    print(
        f"\nverdict: mean early-layer pass@{k} delta = {verdict:+.3f} "
        f"({'R-lens ahead' if verdict > 0 else 'no R-lens advantage'})"
    )


if __name__ == "__main__":
    main()
