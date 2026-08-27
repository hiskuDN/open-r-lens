# SPDX-License-Identifier: MIT
"""Fit and evaluate matched J-lens / R-lens pairs on Modal.

    modal run modal_app.py::verify   --model-id Qwen/Qwen3-0.6B
    modal run modal_app.py::fit      --model-id Qwen/Qwen3-0.6B --variant both
    modal run modal_app.py::evaluate --model-id Qwen/Qwen3-0.6B

Fitting is sharded over disjoint prompt slices and merged with
``JacobianLens.merge`` (the upstream-supported parallel path), so wall-clock
scales with shard count rather than model size.
"""

from __future__ import annotations

import json
import os

import modal

APP_NAME = "rlens"
CACHE_DIR = "/cache"
OUT_DIR = "/out"

image = (
    modal.Image.debian_slim(python_version="3.12")
    # git is needed to resolve the VCS install of jlens below.
    .apt_install("git")
    .uv_pip_install(
        "torch>=2.13.0",
        "transformers>=5.16.1",
        "datasets>=4.0.0",
        "accelerate>=1.0.0",
        "hf_transfer>=0.1.8",
        "numpy<3",
        "jlens @ git+https://github.com/anthropics/jacobian-lens.git",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": f"{CACHE_DIR}/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("rlens")
    .add_local_dir("data", "/root/data")
)

app = modal.App(APP_NAME, image=image)
hf_cache = modal.Volume.from_name("rlens-hf-cache", create_if_missing=True)
outputs = modal.Volume.from_name("rlens-outputs", create_if_missing=True)
VOLUMES = {CACHE_DIR: hf_cache, OUT_DIR: outputs}

# GPU per model size. Fitting needs weights + a
# len(source_layers)*d_model^2*4-byte fp32 accumulator resident.
GPU_FOR_MODEL = {
    "Qwen/Qwen3-0.6B": "L4",
    "Qwen/Qwen3-1.7B": "L4",
    "Qwen/Qwen3-4B": "L40S",
    # Qwen3.5-4B needs more than its parameter count suggests: intermediate_size
    # is 9216 and the retained graph covers 31 blocks x dim_batch copies of the
    # prompt, which OOMs a 48 GB L40S at dim_batch=32.
    "Qwen/Qwen3.5-4B": "H100",
    "Qwen/Qwen3-8B": "L40S",
    "Qwen/Qwen3-14B": "A100-80GB",
    # Scale series for the released-lens scale curve. Evaluation needs the
    # weights plus one d_model^2 fp32 Jacobian on device at a time; the 27B is
    # ~54 GB of bf16 weights plus a 6.8 GB lens, so it gets an H200 rather than
    # risking a wasted OOM on an 80 GB card.
    "Qwen/Qwen3.5-9B": "L40S",
    "Qwen/Qwen3.5-27B": "H200",
    "Qwen/Qwen3.6-27B": "H200",
    "Qwen/Qwen3-32B": "H100",
    "google/gemma-3-27b-it": "H100",
}
DEFAULT_GPU = "L40S"


def _gpu_for(model_id: str) -> str:
    return GPU_FOR_MODEL.get(model_id, DEFAULT_GPU)


def _load(model_id: str, dtype: str = "bfloat16"):
    """Load an HF causal LM + tokenizer and wrap it as a jlens LensModel."""
    import jlens
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch_dtype, device_map="cuda" if torch.cuda.is_available() else "cpu"
    )
    return hf_model, jlens.from_hf(hf_model, tokenizer)


def _lens_path(model_id: str, variant: str, tag: str = "") -> str:
    slug = model_id.replace("/", "__")
    suffix = f"-{tag}" if tag else ""
    return f"{OUT_DIR}/{slug}/{variant}{suffix}/lens.pt"


# --------------------------------------------------------------------------
# verify: does the patch behave on a real architecture?
# --------------------------------------------------------------------------


@app.function(gpu="L4", timeout=1800, volumes=VOLUMES)
def verify_rules(model_id: str = "Qwen/Qwen3-0.6B", dtype: str = "float32") -> dict:
    """Patch a real model and confirm: forward unchanged, backward changed.

    This is the gate to run before spending money on a fit. It reports what
    was patched, the worst forward drift, and the relative change in the
    layer-0 gradient — the quantity the whole lens is built from.

    The rules are algebraically value-preserving, so the forward pass should
    only move by float rounding. In bf16 that rounding accumulates over the
    depth of the model to a few percent, which is too loose to prove
    correctness; run this in ``float32``, where the bound is tight, and treat
    a bf16 run as informational only.
    """
    import math

    import torch

    from rlens.rules import RuleConfig, lrp_rules

    hf_model, model = _load(model_id, dtype)
    ids = model.encode("The capital of the country that invented paper is ", max_length=64)

    def final_grad() -> tuple[torch.Tensor, torch.Tensor]:
        from jlens.hooks import ActivationRecorder

        source = 1
        with ActivationRecorder(
            model.layers, at=[source, model.n_layers - 1], start_graph_at=source
        ) as rec, torch.enable_grad():
            model.forward(ids)
            final = rec.activations[model.n_layers - 1]
            (grad,) = torch.autograd.grad(final, rec.activations[source], torch.ones_like(final))
        return final.detach().float(), grad.detach().float()

    j_out, j_grad = final_grad()
    with lrp_rules(hf_model, RuleConfig()) as report:
        r_out, r_grad = final_grad()
        patch_summary = report.summary()
        n_norms, n_mlps = len(report.norms), len(report.gated_mlps)
        n_out_of_scope = len(report.out_of_scope_norms)
        drift = report.max_forward_drift
        skipped = list(report.skipped)

    # Relative, not absolute: the model runs in bf16, so a fixed absolute
    # threshold would trip on ordinary rounding of a large residual.
    forward_delta = ((r_out - j_out).norm() / j_out.norm()).item()
    grad_delta = ((r_grad - j_grad).norm() / j_grad.norm()).item()
    cosine = torch.nn.functional.cosine_similarity(
        j_grad.flatten(), r_grad.flatten(), dim=0
    ).item()

    # Rounding budget: ~eps per layer, accumulating as a random walk over depth.
    eps = torch.finfo(getattr(torch, dtype)).eps
    forward_budget = 16 * eps * math.sqrt(model.n_layers)

    result = {
        "model_id": model_id,
        "dtype": dtype,
        "n_layers": model.n_layers,
        "d_model": model.d_model,
        "patched_norms": n_norms,
        "patched_gated_mlps": n_mlps,
        "out_of_scope_norms": n_out_of_scope,
        "skipped": skipped,
        "max_module_forward_drift": drift,
        "whole_model_forward_delta": forward_delta,
        "forward_rounding_budget": forward_budget,
        "grad_relative_change": grad_delta,
        "grad_cosine_similarity": cosine,
        "summary": patch_summary,
    }
    print(json.dumps(result, indent=2))

    assert n_norms > 0 and n_mlps > 0, "nothing was patched — check the duck-typing"
    assert grad_delta > 1e-3, f"rules barely changed the backward pass ({grad_delta})"
    if dtype == "float32":
        assert forward_delta < forward_budget, (
            f"rules perturbed the fp32 forward pass by {forward_delta:.3e} "
            f"relative, over the {forward_budget:.3e} rounding budget — "
            "that is a bug in a rule, not rounding"
        )
    else:
        print(
            f"note: {dtype} forward drift {forward_delta:.3e} vs budget "
            f"{forward_budget:.3e}; run dtype=float32 to gate correctness"
        )
    return result


# --------------------------------------------------------------------------
# fit: one shard of one variant
# --------------------------------------------------------------------------


@app.function(timeout=24 * 3600, volumes=VOLUMES, retries=1)
def fit_shard(spec: dict) -> str:
    """Fit ``J_l`` over this shard's prompt slice and save it to the volume."""
    # Set before torch's first CUDA allocation. The retained graph spans every
    # block from the lowest source layer to the target, so the allocator sees a
    # long-lived, highly fragmented pattern.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import hashlib
    import inspect
    import logging
    from dataclasses import asdict
    from importlib.metadata import distribution
    from pathlib import Path

    import jlens
    import torch

    from rlens.checkpoints import (
        CHECKPOINT_SPEC_SCHEMA_VERSION,
        prepare_checkpoint,
        prompt_digest,
    )
    from rlens.rules import RuleConfig, lrp_rules

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    model_id = spec["model_id"]
    variant = spec["variant"]
    shard, n_shards = spec["shard"], spec["n_shards"]

    hf_model, model = _load(model_id, spec.get("dtype", "bfloat16"))
    prompts = _corpus(
        spec["n_prompts"], source=spec.get("corpus", "pile-10k"), seed=spec.get("seed", 0)
    )
    my_prompts = prompts[shard::n_shards]
    print(f"shard {shard}/{n_shards}: {len(my_prompts)} prompts, variant={variant}")

    source_layers = spec.get("source_layers")
    target_layer = spec.get("target_layer")
    resolved_target = model.n_layers - 1 if target_layer is None else target_layer
    if resolved_target < 0:
        resolved_target += model.n_layers
    resolved_sources = (
        list(range(resolved_target))
        if source_layers is None
        else sorted({layer + model.n_layers if layer < 0 else layer for layer in source_layers})
    )

    is_j_lens = variant.startswith("j-lens")
    cfg = RuleConfig.j_lens() if is_j_lens else RuleConfig(**spec["rules"])

    def package_identity(name: str) -> dict:
        installed = distribution(name)
        direct_url = installed.read_text("direct_url.json")
        return {
            "version": installed.version,
            "direct_url": json.loads(direct_url) if direct_url else None,
        }

    rules_path = inspect.getsourcefile(lrp_rules)
    if rules_path is None:
        raise RuntimeError("cannot identify the R-lens rule source for checkpointing")
    rules_source = Path(rules_path).read_bytes()
    model_config = hf_model.config.to_json_string(use_diff=False).encode("utf-8")
    tokenizer_kwargs = getattr(model.tokenizer, "init_kwargs", {}) or {}
    run_spec = {
        "schema_version": CHECKPOINT_SPEC_SCHEMA_VERSION,
        "model": {
            "id": model_id,
            "revision": getattr(hf_model.config, "_commit_hash", None),
            "config_sha256": f"sha256:{hashlib.sha256(model_config).hexdigest()}",
            "tokenizer_revision": tokenizer_kwargs.get("_commit_hash"),
            "n_layers": model.n_layers,
            "d_model": model.d_model,
            "dtype": spec.get("dtype", "bfloat16"),
        },
        "data": {
            "corpus": spec.get("corpus", "pile-10k"),
            "seed": spec.get("seed", 0),
            "n_prompts_requested": spec["n_prompts"],
            "prompt_digest": prompt_digest(prompts),
        },
        "fit": {
            "source_layers": resolved_sources,
            "target_layer": resolved_target,
            "dim_batch": spec.get("dim_batch", 32),
            "max_seq_len": spec.get("max_seq_len", 128),
            "skip_first": spec.get("skip_first", 16),
            "checkpoint_every": spec.get("checkpoint_every", 10),
            "n_shards": n_shards,
        },
        "lens": {
            "variant": variant,
            "rule_config": asdict(cfg),
            "rule_provenance": cfg.as_provenance(),
        },
        "software": {
            "jlens": package_identity("jlens"),
            "numpy": package_identity("numpy"),
            "torch": package_identity("torch"),
            "transformers": package_identity("transformers"),
            "rules_source_sha256": f"sha256:{hashlib.sha256(rules_source).hexdigest()}",
        },
        "runtime": {
            "gpu_requested": spec.get("gpu"),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cuda": torch.version.cuda,
        },
    }
    checkpoint_path, checkpoint_run_id = prepare_checkpoint(
        f"{OUT_DIR}/ckpt/{model_id.replace('/', '__')}/{variant}",
        run_spec,
        shard=shard,
        n_shards=n_shards,
    )
    print(f"checkpoint run {checkpoint_run_id}: {checkpoint_path}")

    fit_kwargs = dict(
        source_layers=source_layers,
        target_layer=target_layer,
        dim_batch=spec.get("dim_batch", 32),
        max_seq_len=spec.get("max_seq_len", 128),
        skip_first=spec.get("skip_first", 16),
        checkpoint_path=checkpoint_path,
        checkpoint_every=spec.get("checkpoint_every", 10),
    )

    print("rule provenance:", json.dumps(cfg.as_provenance()))
    if cfg.any_enabled():
        with lrp_rules(hf_model, cfg) as report:
            print("rules:", report.summary())
            lens = jlens.fit(model, my_prompts, **fit_kwargs)
    else:
        lens = jlens.fit(model, my_prompts, **fit_kwargs)

    path = _lens_path(model_id, variant, tag=f"shard{shard}of{n_shards}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lens.save(path, dtype=torch.float32)
    outputs.commit()
    print(f"saved {path}")
    return path


@app.function(timeout=3600, volumes=VOLUMES, memory=32768)
def merge_shards(model_id: str, variant: str, shard_paths: list[str], meta: dict) -> str:
    """Merge shard lenses into the final lens, with provenance attached."""
    import torch
    from jlens import JacobianLens

    # A container reused from an earlier merge holds the volume state it saw at
    # mount time, so shards committed since then are invisible without this.
    # Skipping it fails with FileNotFoundError on a shard that plainly exists.
    outputs.reload()

    missing = [path for path in shard_paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} shard(s) still missing after volume reload: {missing}"
        )

    lenses = [JacobianLens.load(p) for p in shard_paths]
    merged = JacobianLens.merge(lenses)
    path = _lens_path(model_id, variant)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    merged.save(path, dtype=torch.float32)

    provenance = {**meta, "n_prompts": merged.n_prompts, "shards": shard_paths}
    # Embed provenance in the .pt as well, so a lens file is self-describing
    # the way the released ones are and can be diffed against them directly.
    blob = torch.load(path, map_location="cpu", weights_only=True)
    blob["provenance"] = provenance
    torch.save(blob, path)

    with open(os.path.join(os.path.dirname(path), "provenance.json"), "w") as handle:
        json.dump(provenance, handle, indent=2)
    outputs.commit()
    print(f"merged {len(lenses)} shards ({merged.n_prompts} prompts) -> {path}")
    return path


#: Config recorded in the provenance of the released lenses at
#: huggingface.co/camilablank/workspace-lenses. Matching it is what makes a
#: fit comparable to theirs rather than merely similar.
RELEASED_CONFIG = {
    "corpus": "pile-10k",
    "n_prompts": 25,
    "max_seq_len": 128,
    "skip_first": 4,
    # Qwen3.5-4B has 32 blocks, so their target_layer=30 is the penultimate
    # one. Their source_layers run 0..30, but J at the target is trivially the
    # identity (verified against the released file), so we fit 0..29 and
    # compare over that range.
    "Qwen/Qwen3.5-4B": {"target_layer": 30, "n_source_layers": 30},
    # No 0.6B lens was released, so this is their *recipe* extrapolated rather
    # than a published config: target the penultimate block (26 of 28, matching
    # 30 of 32 for the 4B) and fit every layer below it.
    "Qwen/Qwen3-0.6B": {"target_layer": 26, "n_source_layers": 26},
}


def _corpus(n_prompts: int, *, source: str = "pile-10k", seed: int = 0) -> list[str]:
    """The fitting corpus.

    ``pile-10k`` is what the released lenses were fitted on
    (``dataset_id: NeelNanda/pile-10k`` in their provenance); documents are
    taken in dataset order and unfiltered, since their ``docs_consumed``
    equals their ``n_prompts``, meaning nothing was skipped.
    """
    if source == "wikitext":
        from jlens.examples import load_wikitext_prompts

        return load_wikitext_prompts(n_prompts)
    if source == "pile-10k":
        from datasets import load_dataset

        dataset = load_dataset("NeelNanda/pile-10k", split="train")
        return [dataset[i]["text"] for i in range(n_prompts)]
    raise ValueError(f"unknown corpus {source!r}; use 'pile-10k' or 'wikitext'")


# --------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------


@app.function(timeout=6 * 3600, volumes=VOLUMES)
def evaluate_lens(
    model_id: str,
    variant: str,
    *,
    categories: list[str] | None = None,
    k: int = 10,
    use_jacobian: bool = True,
) -> dict:
    """Score a fitted lens with pass@k, keeping per-layer ranks.

    ``use_jacobian=False`` skips the ``J_l`` transport entirely, giving the
    vanilla logit-lens baseline. That is the floor any fitted lens must clear:
    if transporting through ``J_l`` does not beat not transporting at all,
    the lens is not doing anything.
    """
    import logging

    from jlens import JacobianLens

    from rlens.evaluate import evaluate_all

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _, model = _load(model_id)
    lens = JacobianLens.load(_lens_path(model_id, variant))

    results = evaluate_all(
        lens,
        model,
        "/root/data/evaluations",
        categories=categories,
        use_jacobian=use_jacobian,
    )
    n_layers = model.n_layers
    early = (0, max(1, n_layers // 3))

    summary = {
        "model_id": model_id,
        "variant": variant,
        "use_jacobian": use_jacobian,
        "k": k,
        "n_layers": n_layers,
        "early_window": early,
        "all_layers": {c: r.pass_at_k(k) for c, r in results.items()},
        "early_layers": {c: r.pass_at_k(k, layer_window=early) for c, r in results.items()},
    }

    slug = model_id.replace("/", "__")
    suffix = "" if use_jacobian else "-logitlens"
    out_dir = f"{OUT_DIR}/{slug}/{variant}{suffix}"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/eval-ranks.json", "w") as handle:
        json.dump({c: r.to_dict() for c, r in results.items()}, handle)
    with open(f"{out_dir}/eval-summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    outputs.commit()

    print(json.dumps(summary, indent=2))
    return summary


@app.function(timeout=6 * 3600, volumes=VOLUMES)
def evaluate_released(
    model_id: str = "Qwen/Qwen3.5-4B",
    released_slug: str = "qwen3.5-4b",
    variant: str = "r-lens",
    k: int = 10,
) -> dict:
    """Score the authors' *released* lens with our harness.

    This validates the scorer on known-good input. Our lens weights were
    checked against theirs, but the pass@k implementation was written from the
    eval README's prose and reproduces no published number. If their artifacts
    show the early-layer pattern under this harness, the harness is trustworthy
    on input we did not produce; if they do not, our own numbers are suspect.
    """
    import logging

    import torch
    from huggingface_hub import hf_hub_download
    from jlens import JacobianLens

    from rlens.evaluate import evaluate_all

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _, model = _load(model_id)

    path = hf_hub_download(
        "camilablank/workspace-lenses",
        f"{released_slug}/{variant}/lens.pt",
        cache_dir=f"{CACHE_DIR}/released",
    )
    blob = torch.load(path, map_location="cpu", weights_only=True)
    print("released provenance:", blob.get("provenance"))
    # Drop the target layer: its J is exactly the identity, so a readout there
    # is the model's own final-layer distribution, not a lens readout.
    jacobians = {
        layer: matrix
        for layer, matrix in blob["J"].items()
        if not torch.allclose(
            matrix.float(), torch.eye(blob["d_model"]), atol=1e-3
        )
    }
    print(f"using {len(jacobians)} of {len(blob['J'])} layers (dropped identity)")
    lens = JacobianLens(
        jacobians=jacobians, n_prompts=blob["n_prompts"], d_model=blob["d_model"]
    )

    results = evaluate_all(lens, model, "/root/data/evaluations")
    n_layers = model.n_layers
    early = (0, max(1, n_layers // 3))
    summary = {
        "source": f"released:{released_slug}/{variant}",
        "model_id": model_id,
        "k": k,
        "all_layers": {c: r.pass_at_k(k) for c, r in results.items()},
        "early_layers": {c: r.pass_at_k(k, layer_window=early) for c, r in results.items()},
    }

    out_dir = f"{OUT_DIR}/{model_id.replace('/', '__')}/released-{variant}"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/eval-ranks.json", "w") as handle:
        json.dump({c: r.to_dict() for c, r in results.items()}, handle)
    with open(f"{out_dir}/eval-summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    outputs.commit()
    print(json.dumps(summary, indent=2))
    return summary


@app.function(timeout=1800, volumes=VOLUMES, memory=32768)
def shard_diagnostics(
    model_id: str, variant: str, n_shards: int, layers: list[int]
) -> dict:
    """Per-shard Frobenius norms at chosen layers, read from the volume.

    Distinguishes a systematic property of the fit from one shard blowing up,
    without downloading hundreds of MB per shard to do it.
    """
    import statistics

    import torch

    outputs.reload()
    slug = model_id.replace("/", "__")
    out: dict[int, list[float]] = {layer: [] for layer in layers}
    for shard in range(n_shards):
        path = f"{OUT_DIR}/{slug}/{variant}-shard{shard}of{n_shards}/lens.pt"
        blob = torch.load(path, map_location="cpu", weights_only=True)
        for layer in layers:
            out[layer].append(blob["J"][layer].float().norm().item())

    # Pairwise shard agreement per layer. The merged lens is a mean, so shards
    # that point in different directions cancel; low pairwise cosine at one
    # layer explains a merged matrix whose norm collapses there.
    mats: dict[int, list] = {layer: [] for layer in layers}
    for shard in range(n_shards):
        path = f"{OUT_DIR}/{slug}/{variant}-shard{shard}of{n_shards}/lens.pt"
        blob = torch.load(path, map_location="cpu", weights_only=True)
        for layer in layers:
            mats[layer].append(blob["J"][layer].float())

    print(f"\n{variant}: pairwise shard cosine per layer")
    print(f"  {'layer':>5} {'mean cos':>9} {'min cos':>9} {'merged/meannorm':>16}")
    for layer in layers:
        ms = mats[layer]
        cosines = []
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = ms[i].flatten().double(), ms[j].flatten().double()
                cosines.append((a @ b / (a.norm() * b.norm())).item())
        merged = torch.stack(ms).mean(0)
        mean_norm = statistics.mean(m.norm().item() for m in ms)
        print(
            f"  {layer:5d} {statistics.mean(cosines):9.4f} {min(cosines):9.4f} "
            f"{merged.norm().item() / mean_norm:16.4f}"
        )

    print(f"\n{variant}: per-shard ||J_l|| over {n_shards} shards")
    print(f"  {'layer':>5} {'mean':>9} {'stdev':>9} {'cv':>7}  per-shard")
    summary = {}
    for layer in layers:
        values = out[layer]
        mean = statistics.mean(values)
        stdev = statistics.stdev(values) if len(values) > 1 else 0.0
        summary[layer] = {"mean": mean, "stdev": stdev, "cv": stdev / mean if mean else 0.0}
        pretty = " ".join(f"{v:7.1f}" for v in values)
        print(f"  {layer:5d} {mean:9.2f} {stdev:9.3f} {stdev / mean:7.4f}  {pretty}")
    return summary


@app.function(timeout=3600, volumes=VOLUMES, memory=65536)
def compare_to_released(
    model_id: str = "Qwen/Qwen3.5-4B",
    released_slug: str = "qwen3.5-4b",
    variant_j: str = "j-lens",
    variant_r: str = "r-lens",
) -> dict:
    """2x2 cross-similarity against the released lenses, computed on Modal.

    Both operands already live here -- ours on the volume, theirs one HF cache
    hop away -- so there is no reason to move hundreds of MB to a laptop to
    multiply them. Doing this locally also exposes the comparison to
    partially-downloaded ``.pt`` files, which ``torch.load`` accepts silently.
    """
    import statistics

    import torch
    from huggingface_hub import hf_hub_download

    outputs.reload()
    slug = model_id.replace("/", "__")

    def ours(variant: str) -> dict:
        return torch.load(
            f"{OUT_DIR}/{slug}/{variant}/lens.pt", map_location="cpu", weights_only=True
        )

    def released(variant: str) -> dict:
        path = hf_hub_download(
            "camilablank/workspace-lenses",
            f"{released_slug}/{variant}/lens.pt",
            cache_dir=f"{CACHE_DIR}/released",
        )
        return torch.load(path, map_location="cpu", weights_only=True)

    oj, orr = ours(variant_j), ours(variant_r)
    tj, tr = released("j-lens"), released("r-lens")

    def cos(a, b):
        a, b = a.flatten().double(), b.flatten().double()
        return (a @ b / (a.norm() * b.norm())).item()

    def rel(a, b):
        return ((a.double() - b.double()).norm() / b.double().norm()).item()

    eye = None
    layers = []
    for layer in sorted(set(oj["J"]) & set(tj["J"]) & set(orr["J"]) & set(tr["J"])):
        matrix = tj["J"][layer].float()
        if eye is None or eye.shape[0] != matrix.shape[0]:
            eye = torch.eye(matrix.shape[0])
        if rel(matrix, eye) < 1e-3:  # trivially-identity target layer
            continue
        layers.append(layer)

    scores = {k: [] for k in ("jj", "jr", "rj", "rr", "dd", "ej", "er")}
    print(f"  {'L':>3} {'J~J':>8} {'R~R':>8} {'dR~dR':>8} {'relerrJ':>9} {'relerrR':>9}")
    for layer in layers:
        a, b = oj["J"][layer].float(), orr["J"][layer].float()
        c, d = tj["J"][layer].float(), tr["J"][layer].float()
        row = {
            "jj": cos(a, c), "jr": cos(a, d), "rj": cos(b, c), "rr": cos(b, d),
            "dd": cos(b - a, d - c), "ej": rel(a, c), "er": rel(b, d),
        }
        for key, value in row.items():
            scores[key].append(value)
        if layer < 6 or layer % 8 == 0 or layer == layers[-1]:
            print(
                f"  {layer:>3} {row['jj']:8.4f} {row['rr']:8.4f} {row['dd']:8.4f} "
                f"{row['ej']:9.4f} {row['er']:9.4f}"
            )

    mean = {k: statistics.mean(v) for k, v in scores.items()}
    median = {k: statistics.median(v) for k, v in scores.items()}
    print(f"\n  2x2 mean cosine over {len(layers)} layers")
    print(f"  {'':12}{'theirs J':>10}{'theirs R':>10}")
    print(f"  {'ours J':12}{mean['jj']:10.4f}{mean['jr']:10.4f}")
    print(f"  {'ours R':12}{mean['rj']:10.4f}{mean['rr']:10.4f}")
    print(f"\n  rule delta cos: median {median['dd']:.4f}  mean {mean['dd']:.4f}")
    print(f"  J relerr: median {median['ej']:.4f}  mean {mean['ej']:.4f}")
    print(f"  R relerr: median {median['er']:.4f}  mean {mean['er']:.4f}")
    outliers = [
        (l, scores["er"][i]) for i, l in enumerate(layers) if scores["er"][i] > 4 * median["er"]
    ]
    print(f"  per-layer R outliers (>4x median): {outliers}")
    return {"mean": mean, "median": median, "outliers": outliers, "n_layers": len(layers)}


@app.function(timeout=1800, volumes=VOLUMES, memory=65536)
def verify_merge(model_id: str, variant: str, n_shards: int) -> dict:
    """Check a merged lens on the volume against a fresh mean of its shards.

    The merge is an unweighted mean when every shard has the same prompt count,
    so any layer where the stored merge differs from a recomputed mean points
    at a corrupted read or write rather than at the estimator.
    """
    import torch

    outputs.reload()
    slug = model_id.replace("/", "__")
    merged = torch.load(
        f"{OUT_DIR}/{slug}/{variant}/lens.pt", map_location="cpu", weights_only=True
    )
    shards = [
        torch.load(
            f"{OUT_DIR}/{slug}/{variant}-shard{s}of{n_shards}/lens.pt",
            map_location="cpu",
            weights_only=True,
        )
        for s in range(n_shards)
    ]

    bad = {}
    print(f"  {'L':>3} {'stored':>9} {'recomputed':>11} {'relerr':>9}")
    for layer in sorted(merged["J"]):
        stored = merged["J"][layer].float()
        fresh = torch.stack([s["J"][layer].float() for s in shards]).mean(0)
        relerr = ((stored - fresh).norm() / fresh.norm()).item()
        if relerr > 1e-3:
            bad[layer] = relerr
        if layer < 5 or relerr > 1e-3:
            print(f"  {layer:>3} {stored.norm():9.2f} {fresh.norm():11.2f} {relerr:9.5f}")
    print(f"\n  layers disagreeing with their own shards: {sorted(bad)}")
    return {"bad_layers": bad}


@app.function(timeout=3600, volumes=VOLUMES)
def inspect_readout(
    model_id: str,
    variant: str,
    category: str = "association",
    n_items: int = 4,
    top_k: int = 10,
) -> None:
    """Dump top-k lens readouts and target ranks for a few eval items.

    The qualitative check behind the numbers: if a category scores zero, this
    says whether the lens is emitting sensible tokens and the target is merely
    far down (a hard task) or whether the readout is garbage (a bug).
    """
    import torch
    from jlens import JacobianLens
    from jlens.vis import _ranks_of

    from rlens.evaluate import (
        READOUT_RULE,
        _readout_position,
        candidate_token_ids,
        load_eval_set,
    )

    _, model = _load(model_id)
    lens = JacobianLens.load(_lens_path(model_id, variant))
    _, items = load_eval_set(f"/root/data/evaluations/lens-eval-{category}.json")
    rule = READOUT_RULE.get(category, "last")
    layers = lens.source_layers
    probe_layers = [layers[i] for i in (0, len(layers) // 3, 2 * len(layers) // 3, -1)]

    for item in items[:n_items]:
        prompt = item["prompt"]
        input_ids = model.encode(prompt, max_length=512)
        position = _readout_position(rule, input_ids, model.tokenizer)
        readout_token = model.tokenizer.decode([int(input_ids[0, position])])
        print(f"\n{'=' * 78}\n{item.get('name')!r}  ...{prompt[-60:]!r}")
        print(f"  readout at position {position}/{input_ids.shape[1]} = {readout_token!r}")

        lens_logits, _, _ = lens.apply(
            model, prompt, layers=layers, positions=[position], max_seq_len=512
        )
        for intermediate in item["intermediates"]:
            candidates = candidate_token_ids(model.tokenizer, intermediate)
            decoded = [model.tokenizer.decode([c]) for c in candidates]
            per_layer = []
            for layer in layers:
                target = torch.tensor(candidates, device=lens_logits[layer].device)
                per_layer.append(int(_ranks_of(lens_logits[layer].float(), target).min()))
            best = min(per_layer)
            print(
                f"  target {intermediate!r} -> ids {candidates} {decoded}\n"
                f"    best rank {best} at layer {layers[per_layer.index(best)]}; "
                f"per-layer ranks {per_layer}"
            )
        for layer in probe_layers:
            top = lens_logits[layer].float().topk(top_k, dim=-1).indices[0].tolist()
            print(f"  L{layer:<3} top{top_k}: {[model.tokenizer.decode([i]) for i in top]}")


# --------------------------------------------------------------------------
# entrypoints
# --------------------------------------------------------------------------


@app.local_entrypoint()
def verify(model_id: str = "Qwen/Qwen3-0.6B", dtype: str = "float32"):
    verify_rules.with_options(gpu=_gpu_for(model_id)).remote(model_id, dtype)


#: Rule presets. "all" is the paper's R-lens; the rest exist so a per-rule
#: ablation can be run without editing code.
RULE_PRESETS: dict[str, dict] = {
    "all": {"ln_rule": True, "identity_rule": True, "half_rule": True},
    "ln": {"ln_rule": True, "identity_rule": False, "half_rule": False},
    "identity": {"ln_rule": False, "identity_rule": True, "half_rule": False},
    "half": {"ln_rule": False, "identity_rule": False, "half_rule": True},
    "ln+identity": {"ln_rule": True, "identity_rule": True, "half_rule": False},
    "ln+half": {"ln_rule": True, "identity_rule": False, "half_rule": True},
    "identity+half": {"ln_rule": False, "identity_rule": True, "half_rule": True},
}


@app.local_entrypoint()
def fit(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "both",
    n_prompts: int = 100,
    n_shards: int = 4,
    dim_batch: int = 32,
    max_seq_len: int = 128,
    rules_preset: str = "all",
    ln_scope: str = "residual",
    gpu: str = "",
):
    """Fit J-lens, R-lens, or both, sharded across containers.

    ``--rules-preset`` selects which rules the R-lens gets; anything other
    than ``all`` is tagged into the variant name so ablation lenses do not
    overwrite the headline pair.
    """
    if rules_preset not in RULE_PRESETS:
        raise SystemExit(
            f"unknown --rules-preset {rules_preset!r}; "
            f"choose from {sorted(RULE_PRESETS)}"
        )
    rules = {**RULE_PRESETS[rules_preset], "ln_scope": ln_scope}
    r_name = "r-lens" if rules_preset == "all" else f"r-lens-{rules_preset}"
    variants = ["j-lens", r_name] if variant == "both" else [
        r_name if variant == "r-lens" else variant
    ]
    gpu = gpu or _gpu_for(model_id)
    sharded = fit_shard.with_options(gpu=gpu)

    for name in variants:
        specs = [
            {
                "model_id": model_id,
                "variant": name,
                "shard": s,
                "n_shards": n_shards,
                "n_prompts": n_prompts,
                "dim_batch": dim_batch,
                "max_seq_len": max_seq_len,
                "rules": rules,
                "gpu": gpu,
            }
            for s in range(n_shards)
        ]
        paths = list(sharded.map(specs))
        meta = {
            "model_id": model_id,
            "variant": name,
            "rules_preset": rules_preset if name != "j-lens" else "none",
            "rules": rules if name != "j-lens" else {},
            "n_prompts_requested": n_prompts,
            "n_shards": n_shards,
            "dim_batch": dim_batch,
            "max_seq_len": max_seq_len,
            "gpu": gpu,
        }
        merge_shards.remote(model_id, name, paths, meta)


@app.local_entrypoint()
def released_compare(
    model_id: str = "Qwen/Qwen3.5-4B", released_slug: str = "qwen3.5-4b"
):
    """Run the 2x2 comparison on Modal, where both lenses already are."""
    compare_to_released.remote(model_id, released_slug)


@app.local_entrypoint()
def merge_check(
    model_id: str = "Qwen/Qwen3.5-4B", variant: str = "r-lens", n_shards: int = 5
):
    verify_merge.remote(model_id, variant, n_shards)


@app.local_entrypoint()
def shard_check(
    model_id: str = "Qwen/Qwen3.5-4B",
    n_shards: int = 5,
    layers: str = "0,1,2,3,10",
):
    """Compare per-shard spread of J and R at given layers."""
    wanted = [int(x) for x in layers.split(",")]
    fn = shard_diagnostics
    for variant in ("j-lens", "r-lens"):
        fn.remote(model_id, variant, n_shards, wanted)


@app.local_entrypoint()
def merge_existing(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens-paper",
    n_shards: int = 5,
):
    """Merge shards already on the volume, without refitting.

    Fitting is the expensive half; a merge that fails for an unrelated reason
    should not cost a refit.
    """
    slug = model_id.replace("/", "__")
    paths = [
        f"{OUT_DIR}/{slug}/{variant}-shard{s}of{n_shards}/lens.pt"
        for s in range(n_shards)
    ]
    merge_shards.remote(
        model_id,
        variant,
        paths,
        {"model_id": model_id, "variant": variant, "n_shards": n_shards,
         "note": "merged from existing shards"},
    )


@app.local_entrypoint()
def logit_lens_floor(model_id: str = "Qwen/Qwen3-0.6B", variant: str = "j-lens", k: int = 10):
    """The sanity floor: does transporting through J_l beat not transporting?"""
    scorer = evaluate_lens.with_options(gpu=_gpu_for(model_id))
    with_j = scorer.remote(model_id, variant, k=k, use_jacobian=True)
    without = scorer.remote(model_id, variant, k=k, use_jacobian=False)
    print(f"\n=== pass@{k}: {variant} transport vs raw logit lens ===")
    for window in ("all_layers", "early_layers"):
        print(f"\n{window}:")
        for category in sorted(with_j[window]):
            a, b = with_j[window][category], without[window][category]
            print(f"  {category:14s} J_l={a:.3f}  logit-lens={b:.3f}  delta={a - b:+.3f}")


@app.local_entrypoint()
def eval_released(
    model_id: str = "Qwen/Qwen3.5-4B",
    released_slug: str = "qwen3.5-4b",
    k: int = 10,
):
    """Score both released lenses with our harness and print the delta."""
    scorer = evaluate_released.with_options(gpu=_gpu_for(model_id))
    results = {
        v: scorer.remote(model_id, released_slug, v, k=k) for v in ("j-lens", "r-lens")
    }
    print(f"\n=== released {released_slug}: pass@{k}, r-lens minus j-lens ===")
    for window in ("all_layers", "early_layers"):
        print(f"\n{window}:")
        for category in sorted(results["j-lens"][window]):
            j = results["j-lens"][window][category]
            r = results["r-lens"][window][category]
            print(f"  {category:14s} j={j:.3f}  r={r:.3f}  delta={r - j:+.3f}")


@app.local_entrypoint()
def inspect(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "j-lens",
    category: str = "association",
    n_items: int = 4,
):
    inspect_readout.with_options(gpu=_gpu_for(model_id)).remote(
        model_id, variant, category, n_items
    )


@app.local_entrypoint()
def replicate(
    model_id: str = "Qwen/Qwen3.5-4B",
    n_shards: int = 5,
    dim_batch: int = 8,
    gpu: str = "",
    tag: str = "",
):
    """Fit a J/R pair under the released lenses' exact recorded provenance.

    Corpus, prompt count, truncation, skipped positions and target layer are
    all taken from :data:`RELEASED_CONFIG`, so the result is comparable to
    ``camilablank/workspace-lenses`` rather than merely similar. Compare with
    ``scripts/compare_to_released.py``.
    """
    per_model = RELEASED_CONFIG.get(model_id)
    if per_model is None:
        raise SystemExit(
            f"no released-lens config recorded for {model_id}; "
            f"known: {[k for k in RELEASED_CONFIG if '/' in k]}"
        )
    gpu = gpu or _gpu_for(model_id)
    rules = {**RULE_PRESETS["all"], "ln_scope": "residual", "half_rule_beta": 0.5}
    common = {
        "model_id": model_id,
        "n_prompts": RELEASED_CONFIG["n_prompts"],
        "corpus": RELEASED_CONFIG["corpus"],
        "max_seq_len": RELEASED_CONFIG["max_seq_len"],
        "skip_first": RELEASED_CONFIG["skip_first"],
        "target_layer": per_model["target_layer"],
        "source_layers": list(range(per_model["n_source_layers"])),
        "dim_batch": dim_batch,
        "n_shards": n_shards,
        "rules": rules,
        "checkpoint_every": 5,
        "gpu": gpu,
    }
    sharded = fit_shard.with_options(gpu=gpu)

    # A tag keeps a replication run from overwriting lenses fitted under other
    # settings; without it these would clobber the default j-lens / r-lens.
    suffix = f"-{tag}" if tag else ""
    for name in (f"j-lens{suffix}", f"r-lens{suffix}"):
        specs = [{**common, "variant": name, "shard": s} for s in range(n_shards)]
        paths = list(sharded.map(specs))
        merge_shards.remote(
            model_id,
            name,
            paths,
            {**{k: v for k, v in common.items() if k != "rules"},
             "variant": name,
             "rules": rules if name.startswith("r-lens") else {},
             "replicating": "camilablank/workspace-lenses",
             "gpu": gpu},
        )


@app.local_entrypoint()
def evaluate(model_id: str = "Qwen/Qwen3-0.6B", variant: str = "both", k: int = 10):
    """Score one variant, or a comma-separated list, or ``both``."""
    variants = (
        ["j-lens", "r-lens"]
        if variant == "both"
        else [v.strip() for v in variant.split(",") if v.strip()]
    )
    scorer = evaluate_lens.with_options(gpu=_gpu_for(model_id))
    results = {name: scorer.remote(model_id, name, k=k) for name in variants}
    if len(results) == 2:
        baseline = next(
            (n for n in results if n.startswith("j-lens")), sorted(results)[0]
        )
        other = next(n for n in results if n != baseline)
        print(f"\n=== pass@{k}: {other} minus {baseline} ===")
        for window in ("all_layers", "early_layers"):
            print(f"\n{window}:")
            for category in sorted(results[baseline][window]):
                j = results[baseline][window][category]
                r = results[other][window][category]
                print(f"  {category:14s} j={j:.3f}  r={r:.3f}  delta={r - j:+.3f}")
