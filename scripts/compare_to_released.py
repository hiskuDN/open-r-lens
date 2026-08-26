#!/usr/bin/env python
# SPDX-License-Identifier: MIT
"""Check our fitted lenses against the authors' released ones.

    modal volume get rlens-outputs Qwen__Qwen3.5-4B results/
    uv run python scripts/compare_to_released.py results/Qwen__Qwen3.5-4B \
        --released-slug qwen3.5-4b

Three questions, in increasing sharpness:

1. Does our J-lens match theirs? Tests the *pipeline* — corpus, estimator,
   truncation, skipped positions — with the rules out of the picture.
2. Does our R-lens match theirs? Tests pipeline plus rules together.
3. Does our ``R - J`` match their ``R - J``? This is the sharpest test of the
   rules alone: both sides share the J baseline, so the difference isolates
   what the backward-pass rules did. A high cosine here with a mediocre score
   on (1) means our rules are right and our corpus is not.

The 2x2 cross-similarity is the guard against fooling ourselves: our R must
look more like their R than like their J, and vice versa. If our R matches
their J better than their R, we have not implemented the rules.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

def _check_integrity(blob: dict, source: object) -> dict:
    """Reject a lens whose matrices are not finite or are degenerate.

    ``torch.load`` succeeds on a file that is still being written as long as
    the zip directory is intact, and the resulting tensors look plausible --
    which silently produced wrong comparison numbers once here. This catches
    the blatant cases; the real defence is not reading a lens until its
    download has actually finished.
    """
    for layer, matrix in blob["J"].items():
        if not torch.isfinite(matrix).all():
            raise SystemExit(f"{source}: layer {layer} has non-finite entries")
        if matrix.float().norm() == 0:
            raise SystemExit(f"{source}: layer {layer} is all zeros")
    return blob


def load_released(slug: str, variant: str, cache_dir: str) -> dict:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "camilablank/workspace-lenses", f"{slug}/{variant}/lens.pt", cache_dir=cache_dir
    )
    return _check_integrity(
        torch.load(path, map_location="cpu", weights_only=True), f"{slug}/{variant}"
    )


def load_ours(root: Path, variant: str) -> dict:
    path = root / variant / "lens.pt"
    if not path.exists():
        raise SystemExit(f"missing {path}; run the replicate entrypoint first")
    return _check_integrity(
        torch.load(path, map_location="cpu", weights_only=True), path
    )


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    denominator = a.norm() * b.norm()
    return float("nan") if denominator == 0 else (a @ b / denominator).item()


def relative_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a - b|| / ||b||, i.e. error in a relative to reference b."""
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm()).item() if b.norm() > 0 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="dir with our j-lens/ and r-lens/")
    parser.add_argument("--released-slug", default="qwen3.5-4b")
    parser.add_argument("--cache-dir", default="hf-lenses")
    args = parser.parse_args()

    theirs = {v: load_released(args.released_slug, v, args.cache_dir) for v in ("j-lens", "r-lens")}
    ours = {v: load_ours(args.root, v) for v in ("j-lens", "r-lens")}

    print("=== provenance ===")
    for side, blob in (("theirs", theirs["r-lens"]), ("ours", ours["r-lens"])):
        prov = blob.get("provenance", {})
        print(f"  {side:7s} n_prompts={blob.get('n_prompts')} d_model={blob.get('d_model')}")
        if prov:
            print(f"          {json.dumps(prov, sort_keys=True)[:400]}")

    if theirs["j-lens"]["d_model"] != ours["j-lens"]["d_model"]:
        raise SystemExit(
            f"d_model mismatch: theirs {theirs['j-lens']['d_model']} "
            f"vs ours {ours['j-lens']['d_model']} — different model?"
        )

    layers = sorted(
        set(ours["j-lens"]["J"]) & set(theirs["j-lens"]["J"]) & set(ours["r-lens"]["J"])
        & set(theirs["r-lens"]["J"])
    )
    # The target layer's J is exactly the identity in both, which would inflate
    # every similarity; drop any layer that is the identity on either side.
    def is_identity(matrix: torch.Tensor) -> bool:
        eye = torch.eye(matrix.shape[0], dtype=torch.float64)
        return relative_error(matrix.double(), eye) < 1e-3

    trivial = [l for l in layers if is_identity(theirs["j-lens"]["J"][l].float())]
    if trivial:
        print(f"\nexcluding trivially-identity layers: {trivial}")
        layers = [l for l in layers if l not in trivial]
    if not layers:
        raise SystemExit("no comparable layers")
    print(f"comparing {len(layers)} layers: {layers[0]}..{layers[-1]}")

    def get(side: dict, variant: str, layer: int) -> torch.Tensor:
        return side[variant]["J"][layer].float()

    print("\n=== per-layer: cosine(ours, theirs) ===")
    print(f"  {'layer':>5} {'J vs J':>9} {'R vs R':>9} {'dR vs dR':>9} {'relerr J':>9} {'relerr R':>9}")
    scores = {"jj": [], "rr": [], "dd": [], "ej": [], "er": [], "jr": [], "rj": []}
    for layer in layers:
        our_j, our_r = get(ours, "j-lens", layer), get(ours, "r-lens", layer)
        their_j, their_r = get(theirs, "j-lens", layer), get(theirs, "r-lens", layer)
        our_d, their_d = our_r - our_j, their_r - their_j

        row = {
            "jj": cosine(our_j, their_j),
            "rr": cosine(our_r, their_r),
            "dd": cosine(our_d, their_d),
            "ej": relative_error(our_j, their_j),
            "er": relative_error(our_r, their_r),
            "jr": cosine(our_j, their_r),
            "rj": cosine(our_r, their_j),
        }
        for key, value in row.items():
            scores[key].append(value)
        print(
            f"  {layer:5d} {row['jj']:9.4f} {row['rr']:9.4f} {row['dd']:9.4f} "
            f"{row['ej']:9.4f} {row['er']:9.4f}"
        )

    mean = {k: statistics.mean(v) for k, v in scores.items()}
    median = {k: statistics.median(v) for k, v in scores.items()}
    # Per-layer outliers: layers whose R disagreement breaks the trend. Judged
    # against the median rather than a fixed cut, since the disagreement is
    # strongly layer-dependent by construction (early layers are noisier).
    outliers = [
        (layer, scores["er"][i], scores["dd"][i])
        for i, layer in enumerate(layers)
        if scores["er"][i] > 4 * median["er"]
    ]
    print("\n=== 2x2 cross-similarity (mean cosine over layers) ===")
    print(f"  {'':12} {'theirs J':>10} {'theirs R':>10}")
    print(f"  {'ours J':12} {mean['jj']:10.4f} {mean['jr']:10.4f}")
    print(f"  {'ours R':12} {mean['rj']:10.4f} {mean['rr']:10.4f}")

    print("\n=== verdict ===")
    # Thresholds are on the median, not the mean: agreement improves
    # monotonically with depth, so a mean is dominated by the few early layers
    # and a fixed cut on it reports on layer 0 rather than on the pipeline.
    checks = [
        ("our J matches their J best", mean["jj"] > mean["jr"], f"{mean['jj']:.4f} > {mean['jr']:.4f}"),
        ("our R matches their R best", mean["rr"] > mean["rj"], f"{mean['rr']:.4f} > {mean['rj']:.4f}"),
        ("rule delta agrees (dR vs dR)", median["dd"] > 0.9, f"median cos = {median['dd']:.4f}"),
        ("pipeline agrees (J relerr)", median["ej"] < 0.1, f"median relerr = {median['ej']:.4f}"),
    ]
    for label, passed, detail in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {label:32s} {detail}")
    print(
        f"  (means, for reference: dR cos {mean['dd']:.4f}, "
        f"J relerr {mean['ej']:.4f}, R relerr {mean['er']:.4f})"
    )
    if outliers:
        print("\n  per-layer outliers (R relerr > 4x median):")
        for layer, er, dd in outliers:
            print(f"    layer {layer}: R relerr {er:.4f}, dR cosine {dd:.4f}")

    if median["dd"] > 0.9 and median["ej"] > 0.1:
        print(
            "\n  Rules agree but the J baseline does not: the discrepancy is in "
            "the fitting corpus or estimator, not in the LRP rules."
        )
    elif median["dd"] <= 0.9 and median["ej"] < 0.1:
        print(
            "\n  Pipeline agrees but the rule delta does not: the discrepancy "
            "is in the rules themselves."
        )


if __name__ == "__main__":
    main()
