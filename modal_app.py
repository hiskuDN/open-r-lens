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
import uuid

import modal

from rlens.artifacts import (
    artifact_lens_path,
    artifact_shard_path,
    artifact_variant_dir,
    lens_artifact_identity,
    model_slug,
    publish_latest,
    resolve_lens_artifact,
    write_json_atomic,
)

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
        "huggingface-hub>=1.28.0",
        "numpy<3",
        "jlens @ git+https://github.com/anthropics/jacobian-lens.git",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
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
HF_PUBLISH_SECRET = modal.Secret.from_name(
    "rlens-hf-publish", required_keys=["HF_TOKEN"]
)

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
def fit_shard(spec: dict) -> dict:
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
        artifact_variant_dir(f"{OUT_DIR}/ckpt", model_id, variant),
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

    path = artifact_shard_path(
        OUT_DIR,
        model_id,
        variant,
        checkpoint_run_id,
        shard=shard,
        n_shards=n_shards,
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lens.save(path, dtype=torch.float32)
    outputs.commit()
    print(f"saved {path}")
    return {
        "path": str(path),
        "run_id": checkpoint_run_id,
        "shard": shard,
        "n_shards": n_shards,
    }


@app.function(timeout=3600, volumes=VOLUMES, memory=32768)
def merge_shards(
    model_id: str, variant: str, shard_results: list[dict], meta: dict
) -> dict:
    """Merge shard lenses into the final lens, with provenance attached."""
    import torch
    from jlens import JacobianLens

    # A container reused from an earlier merge holds the volume state it saw at
    # mount time, so shards committed since then are invisible without this.
    # Skipping it fails with FileNotFoundError on a shard that plainly exists.
    outputs.reload()

    if not shard_results:
        raise ValueError("cannot merge an empty shard result list")
    run_ids = {result["run_id"] for result in shard_results}
    shard_counts = {result["n_shards"] for result in shard_results}
    if len(run_ids) != 1 or len(shard_counts) != 1:
        raise ValueError(
            f"shards do not identify one run: run_ids={run_ids}, n_shards={shard_counts}"
        )
    run_id = run_ids.pop()
    n_shards = shard_counts.pop()
    by_index = {result["shard"]: result for result in shard_results}
    if set(by_index) != set(range(n_shards)) or len(by_index) != len(shard_results):
        raise ValueError(
            f"expected shards 0..{n_shards - 1}, got {sorted(by_index)}"
        )
    ordered = [by_index[index] for index in range(n_shards)]
    shard_paths = [result["path"] for result in ordered]
    for result in ordered:
        if result.get("legacy"):
            continue
        expected = artifact_shard_path(
            OUT_DIR,
            model_id,
            variant,
            run_id,
            shard=result["shard"],
            n_shards=n_shards,
        )
        if result["path"] != str(expected):
            raise ValueError(
                f"shard {result['shard']} path does not match run {run_id}: "
                f"{result['path']}"
            )

    missing = [path for path in shard_paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} shard(s) still missing after volume reload: {missing}"
        )

    path = artifact_lens_path(OUT_DIR, model_id, variant, run_id)
    provenance_path = path.parent / "provenance.json"
    if path.exists() and provenance_path.exists():
        existing_provenance = json.loads(provenance_path.read_text())
        if existing_provenance.get("artifact_run_id") != run_id:
            raise RuntimeError(f"completed artifact has the wrong run ID: {path}")
        if existing_provenance.get("shards") != shard_paths or any(
            existing_provenance.get(key) != value for key, value in meta.items()
        ):
            raise RuntimeError(f"completed artifact provenance mismatch: {path}")
        existing_blob = torch.load(path, map_location="cpu", weights_only=True)
        if existing_blob.get("provenance") != existing_provenance:
            raise RuntimeError(
                f"embedded and sidecar provenance disagree for completed artifact {path}"
            )
        latest_path = publish_latest(OUT_DIR, model_id, variant, run_id)
        outputs.commit()
        print(f"reused completed immutable artifact {path}")
        return {
            "path": str(path),
            "run_id": run_id,
            "latest": str(latest_path),
            "reused": True,
        }

    lenses = [JacobianLens.load(p) for p in shard_paths]
    merged = JacobianLens.merge(lenses)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    provenance = {
        **meta,
        "artifact_run_id": run_id,
        "n_prompts": merged.n_prompts,
        "shards": shard_paths,
    }
    # Build beside the immutable destination, then atomically publish the
    # complete lens. Readers never see a partially rewritten run artifact.
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        merged.save(temporary_path, dtype=torch.float32)
        blob = torch.load(temporary_path, map_location="cpu", weights_only=True)
        blob["provenance"] = provenance
        torch.save(blob, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)

    write_json_atomic(provenance_path, provenance)
    latest_path = publish_latest(OUT_DIR, model_id, variant, run_id)
    outputs.commit()
    print(f"merged {len(lenses)} shards ({merged.n_prompts} prompts) -> {path}")
    return {"path": str(path), "run_id": run_id, "latest": str(latest_path)}


# --------------------------------------------------------------------------
# publish: copy one sanitized completed run to a private Hugging Face repo
# --------------------------------------------------------------------------


@app.function(
    timeout=12 * 3600,
    volumes=VOLUMES,
    secrets=[HF_PUBLISH_SECRET],
    memory=32768,
    max_containers=1,
    single_use_containers=True,
)
def publish_run_to_hf(
    model_id: str,
    variant: str,
    repo_id: str,
    run_id: str | None = None,
) -> dict:
    """Publish one allowlisted, sanitized run to a private HF dataset repo."""
    import tempfile
    from pathlib import Path

    import torch
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    from rlens.publishing import (
        assert_publish_metadata_safe,
        bytes_sha256,
        file_sha256,
        hub_run_prefix,
        json_bytes,
        legacy_run_id,
        legacy_run_spec,
        release_manifest,
        run_readme,
        sanitize_legacy_provenance,
        sanitize_provenance,
        sanitize_run_spec,
    )

    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    provenance_path = lens_path.parent / "provenance.json"
    raw_provenance = json.loads(provenance_path.read_text())
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    identity = api.whoami()
    token_role = (
        identity.get("auth", {}).get("accessToken", {}).get("role")
    )
    if token_role == "read":
        raise RuntimeError(
            f"HF_TOKEN for {identity.get('name', 'unknown')} is read-only; "
            "publishing requires a write token"
        )

    is_legacy = resolved_run_id is None or resolved_run_id.startswith("legacy-")
    if is_legacy:
        source_sha256 = file_sha256(lens_path)
        publish_run_id = legacy_run_id(source_sha256)
        public_provenance = sanitize_legacy_provenance(
            raw_provenance, publish_run_id, source_sha256
        )
        public_run_spec = legacy_run_spec(
            public_provenance, publish_run_id, source_sha256
        )
    else:
        publish_run_id = resolved_run_id
        public_provenance = sanitize_provenance(raw_provenance, publish_run_id)
        checkpoint_spec_path = (
            artifact_variant_dir(f"{OUT_DIR}/ckpt", model_id, variant)
            / publish_run_id
            / "run-spec.json"
        )
        if not checkpoint_spec_path.is_file():
            raise FileNotFoundError(
                f"checkpoint run specification is missing: {checkpoint_spec_path}"
            )
        raw_run_spec = json.loads(checkpoint_spec_path.read_text())
        public_run_spec = sanitize_run_spec(raw_run_spec, publish_run_id)

    try:
        repo = api.repo_info(repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        api.create_repo(
            repo_id,
            repo_type="dataset",
            private=True,
            exist_ok=False,
        )
        repo = api.repo_info(repo_id, repo_type="dataset")
    if repo.private is not True:
        raise RuntimeError(
            f"refusing to upload to public Hugging Face repository {repo_id}"
        )

    prefix = hub_run_prefix(model_id, variant, publish_run_id)
    with tempfile.TemporaryDirectory(
        prefix="rlens-publish-", dir=CACHE_DIR
    ) as staging:
        staged_lens = Path(staging) / "lens.pt"
        blob = torch.load(lens_path, map_location="cpu", weights_only=True)
        embedded_provenance = blob.get("provenance")
        if is_legacy:
            if embedded_provenance is not None:
                if not isinstance(embedded_provenance, dict):
                    raise RuntimeError(
                        "legacy lens has malformed embedded provenance; refusing upload"
                    )
                embedded_public = sanitize_legacy_provenance(
                    embedded_provenance, publish_run_id, source_sha256
                )
                if embedded_public != public_provenance:
                    raise RuntimeError(
                        "embedded and sidecar scientific provenance differ; refusing upload"
                    )
        else:
            if not isinstance(embedded_provenance, dict):
                raise RuntimeError("lens has no embedded provenance; refusing upload")
            if embedded_provenance != raw_provenance:
                raise RuntimeError(
                    "embedded lens provenance does not match its sidecar; refusing upload"
                )
        blob["provenance"] = public_provenance
        assert_publish_metadata_safe(
            {key: value for key, value in blob.items() if key != "J"},
            location="lens",
        )
        torch.save(blob, staged_lens)

        assets: dict[str, Path | bytes] = {
            "lens.pt": staged_lens,
            "provenance.json": json_bytes(public_provenance),
            "run-spec.json": json_bytes(public_run_spec),
            "README.md": run_readme(
                model_id, variant, publish_run_id, legacy=is_legacy
            ),
        }
        for name in (
            "eval-ranks.json",
            "eval-summary.json",
            "eval-logitlens-ranks.json",
            "eval-logitlens-summary.json",
        ):
            candidate = lens_path.parent / name
            if candidate.is_file():
                parsed = json.loads(candidate.read_text())
                assert_publish_metadata_safe(parsed, location=name)
                assets[name] = json_bytes(parsed)

        file_records = {}
        for name, source in assets.items():
            if isinstance(source, Path):
                file_records[name] = (source.stat().st_size, file_sha256(source))
            else:
                file_records[name] = (len(source), bytes_sha256(source))
        assets["manifest.json"] = json_bytes(
            release_manifest(
                model_id=model_id,
                variant=variant,
                run_id=publish_run_id,
                files=file_records,
                legacy=is_legacy,
            )
        )

        operations = [
            CommitOperationAdd(
                path_in_repo=f"{prefix}/{name}", path_or_fileobj=source
            )
            for name, source in assets.items()
        ]
        latest = {
            "schema_version": 1,
            "run_id": publish_run_id,
            "manifest": f"{prefix}/manifest.json",
            "legacy": is_legacy,
        }
        assert_publish_metadata_safe(latest, location="latest")
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"{model_slug(model_id)}/{variant}/latest.json",
                path_or_fileobj=json_bytes(latest),
            )
        )
        commit = api.create_commit(
            repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=(
                f"Publish {model_id} {variant} run {publish_run_id}"
            ),
        )

    return {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "private": True,
        "run_id": publish_run_id,
        "legacy": is_legacy,
        "path": prefix,
        "commit_url": commit.commit_url,
        "files": sorted(assets),
    }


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
    run_id: str | None = None,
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
    outputs.reload()
    _, model = _load(model_id)
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    lens = JacobianLens.load(lens_path)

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
        "artifact_run_id": resolved_run_id,
        "use_jacobian": use_jacobian,
        "k": k,
        "n_layers": n_layers,
        "early_window": early,
        "all_layers": {c: r.pass_at_k(k) for c, r in results.items()},
        "early_layers": {c: r.pass_at_k(k, layer_window=early) for c, r in results.items()},
    }

    suffix = "" if use_jacobian else "-logitlens"
    out_dir = lens_path.parent
    with open(out_dir / f"eval{suffix}-ranks.json", "w") as handle:
        json.dump({c: r.to_dict() for c, r in results.items()}, handle)
    with open(out_dir / f"eval{suffix}-summary.json", "w") as handle:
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

    out_dir = f"{OUT_DIR}/{model_slug(model_id)}/released-{variant}"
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
    model_id: str,
    variant: str,
    n_shards: int,
    layers: list[int],
    run_id: str | None = None,
) -> dict:
    """Per-shard Frobenius norms at chosen layers, read from the volume.

    Distinguishes a systematic property of the fit from one shard blowing up,
    without downloading hundreds of MB per shard to do it.
    """
    import statistics

    import torch

    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    merged = torch.load(lens_path, map_location="cpu", weights_only=True)
    shard_paths = merged.get("provenance", {}).get("shards", [])
    if len(shard_paths) != n_shards:
        raise ValueError(
            f"artifact {resolved_run_id or 'legacy'} records {len(shard_paths)} "
            f"shards, expected {n_shards}"
        )
    out: dict[int, list[float]] = {layer: [] for layer in layers}
    for path in shard_paths:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        for layer in layers:
            out[layer].append(blob["J"][layer].float().norm().item())

    # Pairwise shard agreement per layer. The merged lens is a mean, so shards
    # that point in different directions cancel; low pairwise cosine at one
    # layer explains a merged matrix whose norm collapses there.
    mats: dict[int, list] = {layer: [] for layer in layers}
    for path in shard_paths:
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
    run_id_j: str | None = None,
    run_id_r: str | None = None,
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

    def ours(variant: str, run_id: str | None) -> tuple[dict, str | None]:
        path, resolved_run_id = resolve_lens_artifact(
            OUT_DIR, model_id, variant, run_id=run_id
        )
        return (
            torch.load(path, map_location="cpu", weights_only=True),
            resolved_run_id,
        )

    def released(variant: str) -> dict:
        path = hf_hub_download(
            "camilablank/workspace-lenses",
            f"{released_slug}/{variant}/lens.pt",
            cache_dir=f"{CACHE_DIR}/released",
        )
        return torch.load(path, map_location="cpu", weights_only=True)

    (oj, resolved_j), (orr, resolved_r) = ours(variant_j, run_id_j), ours(
        variant_r, run_id_r
    )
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
    return {
        "mean": mean,
        "median": median,
        "outliers": outliers,
        "n_layers": len(layers),
        "artifact_runs": {variant_j: resolved_j, variant_r: resolved_r},
    }


@app.function(timeout=1800, volumes=VOLUMES, memory=65536)
def verify_merge(
    model_id: str,
    variant: str,
    n_shards: int,
    run_id: str | None = None,
) -> dict:
    """Check a merged lens on the volume against a fresh mean of its shards.

    The merge is an unweighted mean when every shard has the same prompt count,
    so any layer where the stored merge differs from a recomputed mean points
    at a corrupted read or write rather than at the estimator.
    """
    import torch

    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    merged = torch.load(lens_path, map_location="cpu", weights_only=True)
    shard_paths = merged.get("provenance", {}).get("shards", [])
    if len(shard_paths) != n_shards:
        raise ValueError(
            f"artifact {resolved_run_id or 'legacy'} records {len(shard_paths)} "
            f"shards, expected {n_shards}"
        )
    shards = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in shard_paths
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
    return {"bad_layers": bad, "artifact_run_id": resolved_run_id}


@app.function(timeout=3600, volumes=VOLUMES)
def inspect_readout(
    model_id: str,
    variant: str,
    category: str = "association",
    n_items: int = 4,
    top_k: int = 10,
    run_id: str | None = None,
    baseline_variant: str | None = None,
    baseline_run_id: str | None = None,
    item_name: str | None = None,
    max_phrase_tokens: int = 8,
    decode_phrases: bool = False,
    phrase_beam_width: int = 3,
    phrase_max_tokens: int = 4,
    phrase_top_n: int = 3,
    phrase_validation_limit: int = 8,
    phrase_proposal_layer_count: int = 3,
    phrase_anchor_count: int = 2,
    phrase_anchor_candidate_top_k: int = 256,
    phrase_anchor_candidate_limit: int = 64,
    phrase_anchor_min_lift: float = 0.0,
    phrase_anchor_semantic_model_id: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ),
    phrase_anchor_min_semantic_similarity: float = 0.3,
    phrase_anchor_use_background_profile: bool = True,
    phrase_anchor_max_background_frequency: float = 0.2,
    phrase_anchor_min_background_documents: int = 2,
    phrase_min_persistence: float = 0.25,
    phrase_min_consecutive: int = 2,
    phrase_min_relative_score: float = 0.0,
    phrase_max_logprob_gap: float = 2.0,
    phrase_contrastive_weight: float = 0.5,
    phrase_reference_logprob_floor: float = -6.0,
    item_sample_seed: int | None = None,
    report_group: str | None = None,
    compact_return: bool = False,
) -> dict:
    """Write a readable single-lens or baseline-vs-variant inspection report.

    The qualitative check behind the numbers: if a category scores zero, this
    says whether the lens is emitting sensible tokens and the target is merely
    far down (a hard task) or whether the readout is garbage (a bug).

    Raw vocabulary entries are kept in the JSON report, but the terminal view
    hides byte/control tokens and marks leading spaces. Multi-token targets are
    scored with teacher forcing from the exact readout prefix. The inspector
    scores only supplied targets; it does not generate continuations.
    """
    import torch
    from jlens import JacobianLens

    from rlens.evaluate import (
        ORDER_OPS_SYNONYMS,
        READOUT_RULE,
        _readout_position,
        candidate_token_ids,
        candidate_token_sequences,
        load_eval_set,
        single_token_candidates,
    )
    from rlens.readout import (
        beam_search_phrases,
        compare_concept_rankings,
        compare_phrase_beams,
        consolidate_phrase_beams,
        confidence_ranked_concepts,
        cross_layer_phrase_ranking,
        dominant_text_script,
        readable_top_tokens,
        score_reference_sequence,
        score_token_sequence,
        select_phrase_family_candidates,
        select_phrase_proposal_layers,
        select_relevant_token_anchors,
        scope_phrase_candidate_to_lens,
        stable_lifted_token_anchors,
        stable_top_tokens,
        target_trace,
    )

    def format_probability(value: float) -> str:
        return "<0.01%" if value < 0.0001 else f"{value:.2%}"

    def format_probability_delta(value: float) -> str:
        if 0 < abs(value) < 0.0001:
            return f"{100 * value:+.4f}pp"
        return f"{100 * value:+.2f}pp"

    def format_family_size(entry: dict) -> str:
        size = int(entry.get("family_size", 1))
        return f" [{size} variants]" if size > 1 else ""

    def format_content_span(entry: dict) -> str:
        span = entry.get("content_span")
        if not isinstance(span, dict) or span.get("status") != "selected":
            return ""
        return f" → core {span['display']}"

    class FixedInputModel:
        """Delegate model operations while returning one exact token sequence."""

        def __init__(self, delegate, input_ids):
            self.delegate = delegate
            self.input_ids = input_ids

        def encode(self, _text: str, *, max_length: int = 512):
            if self.input_ids.shape[1] > max_length:
                raise ValueError("fixed input exceeds the requested maximum length")
            return self.input_ids

        def __getattr__(self, name):
            return getattr(self.delegate, name)

    if n_items < 1:
        raise ValueError("n_items must be positive")
    if report_group and (
        len(report_group) > 128
        or any(not (char.isalnum() or char in "._+-") for char in report_group)
    ):
        raise ValueError(f"report group is not safe for an artifact path: {report_group!r}")
    if max_phrase_tokens < 2:
        raise ValueError("max_phrase_tokens must be at least two")
    if decode_phrases and (phrase_beam_width < 1 or phrase_top_n < 1):
        raise ValueError("phrase_beam_width and phrase_top_n must be positive")
    if decode_phrases and phrase_max_tokens < 2:
        raise ValueError("phrase_max_tokens must be at least two")
    if decode_phrases and phrase_validation_limit < 1:
        raise ValueError("phrase_validation_limit must be positive")
    if decode_phrases and phrase_proposal_layer_count < 1:
        raise ValueError("phrase_proposal_layer_count must be positive")
    if decode_phrases and phrase_anchor_count < 0:
        raise ValueError("phrase_anchor_count cannot be negative")
    if decode_phrases and phrase_anchor_candidate_top_k < 1:
        raise ValueError("phrase_anchor_candidate_top_k must be positive")
    if decode_phrases and phrase_anchor_candidate_limit < phrase_anchor_count:
        raise ValueError(
            "phrase_anchor_candidate_limit cannot be less than phrase_anchor_count"
        )
    if decode_phrases and phrase_anchor_count and not phrase_anchor_semantic_model_id:
        raise ValueError("content anchors require a semantic model")
    if decode_phrases and not -1 <= phrase_anchor_min_semantic_similarity <= 1:
        raise ValueError(
            "phrase_anchor_min_semantic_similarity must be between -1 and 1"
        )
    if decode_phrases and not 0 <= phrase_anchor_max_background_frequency <= 1:
        raise ValueError(
            "phrase_anchor_max_background_frequency must be between zero and one"
        )
    if decode_phrases and phrase_anchor_min_background_documents < 1:
        raise ValueError("phrase_anchor_min_background_documents must be positive")
    if decode_phrases and not 0 <= phrase_min_persistence <= 1:
        raise ValueError("phrase_min_persistence must be between zero and one")
    if decode_phrases and phrase_min_consecutive < 1:
        raise ValueError("phrase_min_consecutive must be positive")
    if decode_phrases and not 0 <= phrase_min_relative_score <= 1:
        raise ValueError("phrase_min_relative_score must be between zero and one")
    if decode_phrases and phrase_max_logprob_gap < 0:
        raise ValueError("phrase_max_logprob_gap cannot be negative")
    if decode_phrases and not 0 <= phrase_contrastive_weight <= 1:
        raise ValueError("phrase_contrastive_weight must be between zero and one")
    if decode_phrases and phrase_reference_logprob_floor > 0:
        raise ValueError("phrase_reference_logprob_floor cannot be positive")

    outputs.reload()
    _, model = _load(model_id)
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    lenses = {variant: JacobianLens.load(lens_path)}
    lens_paths = {variant: lens_path}
    run_ids = {variant: resolved_run_id}
    if baseline_variant == variant:
        baseline_variant = None
        baseline_run_id = None
    if baseline_variant:
        baseline_path, resolved_baseline_run_id = resolve_lens_artifact(
            OUT_DIR, model_id, baseline_variant, run_id=baseline_run_id
        )
        lenses = {
            baseline_variant: JacobianLens.load(baseline_path),
            **lenses,
        }
        lens_paths[baseline_variant] = baseline_path
        run_ids[baseline_variant] = resolved_baseline_run_id
    lens_artifact_identities = {
        name: lens_artifact_identity(lens_paths[name], run_ids[name])
        for name in lenses
    }

    anchor_background_state = {
        "enabled": phrase_anchor_use_background_profile,
        "status": "disabled",
        "calibration_id": None,
        "minimum_document_count": phrase_anchor_min_background_documents,
        "maximum_document_frequency": phrase_anchor_max_background_frequency,
    }
    anchor_background_frequencies: dict[str, dict[str, float]] = {
        name: {} for name in lenses
    }
    if decode_phrases and phrase_anchor_count and phrase_anchor_use_background_profile:
        anchor_background_state["status"] = "unavailable"
        calibration_dir = os.path.join(
            os.path.dirname(lens_path), "calibrations"
        )
        latest_calibration_path = os.path.join(calibration_dir, "latest.json")
        try:
            with open(latest_calibration_path, encoding="utf-8") as handle:
                latest_calibration = json.load(handle)
            profile_path = str(latest_calibration["report_path"])
            if not os.path.isabs(profile_path):
                profile_path = os.path.join(OUT_DIR, profile_path)
            output_root = os.path.realpath(OUT_DIR) + os.sep
            if not os.path.realpath(profile_path).startswith(output_root):
                raise ValueError("calibration report path is outside the output volume")
            with open(profile_path, encoding="utf-8") as handle:
                calibration_report = json.load(handle)
            profile = calibration_report.get("anchor_background_profile")
            profile_run_ids = calibration_report.get("run_ids")
            profile_artifact_identities = calibration_report.get(
                "lens_artifact_identities"
            )
            if not isinstance(profile, dict):
                anchor_background_state["status"] = "profile_missing"
            elif profile_run_ids != run_ids:
                anchor_background_state["status"] = "run_mismatch"
            elif profile_artifact_identities != lens_artifact_identities:
                anchor_background_state["status"] = "artifact_mismatch"
            else:
                from rlens.calibration import recurring_anchor_frequencies

                anchor_background_frequencies = {
                    name: recurring_anchor_frequencies(
                        profile,
                        category,
                        name,
                        minimum_document_count=(
                            phrase_anchor_min_background_documents
                        ),
                    )
                    for name in lenses
                }
                anchor_background_state.update(
                    {
                        "status": "loaded",
                        "calibration_id": latest_calibration.get(
                            "calibration_id"
                        ),
                        "concept_counts": {
                            name: len(frequencies)
                            for name, frequencies in anchor_background_frequencies.items()
                        },
                    }
                )
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            anchor_background_state["reason"] = str(exc)

    layer_sets = [set(lens.source_layers) for lens in lenses.values()]
    layers = sorted(set.intersection(*layer_sets))
    if not layers:
        raise ValueError(f"lenses have no source layers in common: {list(lenses)}")
    probe_indices = sorted({0, len(layers) // 3, 2 * len(layers) // 3, len(layers) - 1})
    probe_layers = [layers[index] for index in probe_indices]
    phrase_decode_layers = select_phrase_proposal_layers(
        layers,
        count=phrase_proposal_layer_count,
    )

    if category not in READOUT_RULE:
        raise ValueError(
            f"unknown evaluation category {category!r}; choose from {sorted(READOUT_RULE)}"
        )
    _, items = load_eval_set(f"/root/data/evaluations/lens-eval-{category}.json")
    if item_name:
        if len(item_name) > 128 or any(
            not (char.isalnum() or char in "._+-") for char in item_name
        ):
            raise ValueError(f"item name is not safe for an artifact path: {item_name!r}")
        items = [item for item in items if item.get("name") == item_name]
        if not items:
            raise ValueError(f"category {category!r} has no item named {item_name!r}")
    elif item_sample_seed is not None and n_items < len(items):
        import random

        indices = sorted(
            random.Random(f"{category}:{item_sample_seed}").sample(
                range(len(items)), n_items
            )
        )
        items = [items[index] for index in indices]
    else:
        items = items[:n_items]
    rule = READOUT_RULE.get(category, "last")
    report = {
        "schema_version": 1,
        "model_id": model_id,
        "category": category,
        "baseline_variant": baseline_variant,
        "variant": variant,
        "run_ids": run_ids,
        "lens_artifact_identities": lens_artifact_identities,
        "layers": layers,
        "probe_layers": probe_layers,
        "top_k": top_k,
        "item_name": item_name,
        "item_sample_seed": item_sample_seed,
        "report_group": report_group,
        "max_phrase_tokens": max_phrase_tokens,
        "freeform_phrase_config": {
            "enabled": decode_phrases,
            "layers": phrase_decode_layers if decode_phrases else [],
            "beam_width": phrase_beam_width,
            "max_tokens": phrase_max_tokens,
            "top_n": phrase_top_n,
            "validation_candidate_limit": phrase_validation_limit,
            "proposal_layer_count": phrase_proposal_layer_count,
            "content_anchor_count_per_lens": phrase_anchor_count,
            "content_anchor_candidate_top_k": phrase_anchor_candidate_top_k,
            "content_anchor_candidate_limit_per_lens": (
                phrase_anchor_candidate_limit
            ),
            "content_anchor_min_persistence": 0.5,
            "content_anchor_min_consecutive": 2,
            "content_anchor_min_mean_log_probability_lift": (
                phrase_anchor_min_lift
            ),
            "content_anchor_reference_policy": (
                "validated anchors bypass the surface continuation floor"
            ),
            "content_anchor_semantic_model_id": (
                phrase_anchor_semantic_model_id
            ),
            "content_anchor_semantic_model_revision": None,
            "content_anchor_min_semantic_similarity": (
                phrase_anchor_min_semantic_similarity
            ),
            "content_anchor_background_profile": anchor_background_state,
            "content_anchor_semantic_policy": (
                "target-blind cosine similarity between the prompt and anchor"
            ),
            "min_persistence": phrase_min_persistence,
            "min_consecutive": phrase_min_consecutive,
            "min_relative_cross_layer_score": phrase_min_relative_score,
            "max_log_probability_gap": phrase_max_logprob_gap,
            "contrastive_weight": phrase_contrastive_weight,
            "reference_average_log_probability_floor": (
                phrase_reference_logprob_floor
            ),
            "reference": "base model final-layer logits on the same token prefix",
            "min_lexical_tokens": 2,
            "length_normalization": "mean per-token score",
            "contrastive_formula": (
                "(1 - weight) * lens log-probability + weight * "
                "(lens log-probability - reference log-probability)"
            ),
            "content_span": {
                "layers": "final quarter of fitted layers",
                "score": "mean token lens-minus-reference log-probability",
                "selection_gap": 1.0,
                "boundary_filter": "English function words",
            },
        },
        "rank_convention": "one-based; lower is better",
        "probability_convention": (
            "softmax probability over next-token lens logits; target probability "
            "sums the accepted whitespace/synonym token variants"
        ),
        "concept_confidence_formula": (
            "mean exact-token probability mass * top-k layer persistence * "
            "mean layer certainty; layer certainty averages one-minus-normalized-"
            "entropy and the top-1/top-2 probability-margin ratio"
        ),
        "concept_confidence_scope": (
            "relative_confidence is normalized within one lens and item; "
            "confidence_score is not a calibrated probability"
        ),
        "sequence_scoring": (
            "multi-token targets use teacher forcing from the exact token prefix "
            "through the readout position; variants are compared by mean token "
            "log-probability, and pass@k remains unchanged"
        ),
        "teacher_forced_forward_passes": 0,
        "items": [],
    }

    anchor_semantic_tokenizer = None
    anchor_semantic_encoder = None

    def anchor_semantic_similarities(
        prompt_text: str,
        concepts: list[str],
    ) -> dict[str, float]:
        nonlocal anchor_semantic_tokenizer, anchor_semantic_encoder
        if not concepts:
            return {}
        if anchor_semantic_encoder is None:
            from huggingface_hub import model_info
            from transformers import AutoModel, AutoTokenizer

            revision = model_info(phrase_anchor_semantic_model_id).sha
            if not revision:
                raise RuntimeError(
                    "could not resolve the content-anchor semantic model revision"
                )
            anchor_semantic_tokenizer = AutoTokenizer.from_pretrained(
                phrase_anchor_semantic_model_id,
                revision=revision,
            )
            anchor_semantic_encoder = AutoModel.from_pretrained(
                phrase_anchor_semantic_model_id,
                revision=revision,
            )
            anchor_semantic_encoder.eval()
            report["freeform_phrase_config"][
                "content_anchor_semantic_model_revision"
            ] = revision

        texts = [prompt_text, *concepts]
        vectors = []
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            encoded = anchor_semantic_tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            with torch.inference_mode():
                hidden = anchor_semantic_encoder(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            vectors.extend(
                torch.nn.functional.normalize(pooled, dim=1).cpu()
            )
        prompt_vector = vectors[0]
        return {
            concept: float(torch.dot(prompt_vector, vector).item())
            for concept, vector in zip(concepts, vectors[1:], strict=True)
        }

    for item in items:
        prompt = item["prompt"]
        if not isinstance(prompt, str):
            prompt = model.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
        input_ids = model.encode(prompt, max_length=512)
        position = _readout_position(rule, input_ids, model.tokenizer)
        readout_token = model.tokenizer.decode(
            [int(input_ids[0, position])], clean_up_tokenization_spaces=False
        )
        logits_by_variant = {}
        reference_logits = None
        for name, lens in lenses.items():
            lens_logits, model_logits, _ = lens.apply(
                model, prompt, layers=layers, positions=[position], max_seq_len=512
            )
            logits_by_variant[name] = lens_logits
            if reference_logits is None:
                reference_logits = model_logits
        if reference_logits is None:
            raise RuntimeError("no reference logits were produced")

        readout_prefix = input_ids[:, : position + 1]
        continuation_cache = {
            name: {(): logits_by_variant[name]} for name in lenses
        }
        reference_cache = {(): reference_logits}

        def continuation_logits(name: str, preceding_tokens: tuple[int, ...]):
            cached = continuation_cache[name]
            if preceding_tokens not in cached:
                appended = torch.tensor(
                    preceding_tokens,
                    dtype=readout_prefix.dtype,
                    device=readout_prefix.device,
                ).unsqueeze(0)
                fixed_ids = torch.cat((readout_prefix, appended), dim=1)
                fixed_model = FixedInputModel(model, fixed_ids)
                step_logits, step_reference_logits, used_ids = lenses[name].apply(
                    fixed_model,
                    "",
                    layers=layers,
                    positions=[-1],
                    max_seq_len=int(fixed_ids.shape[1]),
                )
                if not torch.equal(used_ids, fixed_ids):
                    raise RuntimeError("teacher-forced lens pass changed its token IDs")
                cached[preceding_tokens] = step_logits
                reference_cache.setdefault(
                    preceding_tokens, step_reference_logits
                )
                report["teacher_forced_forward_passes"] += 1
            return cached[preceding_tokens]

        def reference_logits_for_prefix(preceding_tokens: tuple[int, ...]):
            if preceding_tokens not in reference_cache:
                first_lens = next(iter(lenses))
                continuation_logits(first_lens, preceding_tokens)
            return reference_cache[preceding_tokens]

        item_report = {
            "name": item.get("name", ""),
            "prompt_suffix": prompt[-120:],
            "position": position,
            "seq_len": int(input_ids.shape[1]),
            "readout_token": readout_token,
            "targets": [],
            "probe_readouts": {},
            "stable_concepts": {},
            "confidence_concepts": {},
            "concept_comparison": None,
            "freeform_phrases": None,
            "content_anchors": None,
            "content_anchor_diagnostics": None,
            "cross_layer_phrases": None,
        }
        for intermediate in item["intermediates"]:
            if category == "order-ops":
                synonyms = ORDER_OPS_SYNONYMS.get(intermediate, (intermediate,))
                candidates = single_token_candidates(model.tokenizer, synonyms)
                sequences = []
                seen_sequences = set()
                for synonym in synonyms:
                    for sequence in candidate_token_sequences(
                        model.tokenizer, synonym
                    ):
                        key = tuple(sequence["token_ids"])
                        if key in seen_sequences:
                            continue
                        seen_sequences.add(key)
                        sequences.append({**sequence, "synonym": synonym})
            else:
                candidates = candidate_token_ids(model.tokenizer, intermediate)
                sequences = candidate_token_sequences(model.tokenizer, intermediate)
            exact_single_token = any(
                len(sequence["token_ids"]) == 1 for sequence in sequences
            )
            metrics = {
                name: target_trace(logits, layers, candidates, model.tokenizer)
                for name, logits in logits_by_variant.items()
            }
            target_report = {
                "text": intermediate,
                "candidate_ids": candidates,
                "token_metric_kind": (
                    "exact_single_token" if exact_single_token else "first_token_proxy"
                ),
                "token_sequences": sequences,
                "lenses": metrics,
                "comparison": None,
                "phrase_lenses": None,
                "phrase_comparison": None,
            }
            if baseline_variant:
                baseline = metrics[baseline_variant]
                candidate = metrics[variant]
                if baseline["best_rank"] is not None and candidate["best_rank"] is not None:
                    target_report["comparison"] = {
                        "rank_gain": baseline["best_rank"] - candidate["best_rank"],
                        "peak_probability_delta": (
                            candidate["peak_probability"] - baseline["peak_probability"]
                        ),
                    }

            if not exact_single_token and sequences:
                eligible = [
                    sequence
                    for sequence in sequences
                    if len(sequence["token_ids"]) <= max_phrase_tokens
                ]
                if eligible:
                    phrase_lenses = {}
                    for name in lenses:
                        variants = []
                        for sequence in eligible:
                            token_ids = sequence["token_ids"]
                            logits_by_step = [
                                continuation_logits(name, tuple(token_ids[:step]))
                                for step in range(len(token_ids))
                            ]
                            score = score_token_sequence(
                                logits_by_step,
                                layers,
                                token_ids,
                                model.tokenizer,
                            )
                            variants.append(
                                {
                                    "form": sequence["form"],
                                    "text": sequence["text"],
                                    **(
                                        {"synonym": sequence["synonym"]}
                                        if "synonym" in sequence
                                        else {}
                                    ),
                                    **score,
                                }
                            )
                        best = max(
                            variants,
                            key=lambda entry: (
                                entry["best_average_log_probability"],
                                -entry["token_count"],
                            ),
                        )
                        phrase_lenses[name] = {
                            "best": best,
                            "variants": variants,
                        }
                    target_report["phrase_lenses"] = phrase_lenses
                    if baseline_variant:
                        baseline_phrase = phrase_lenses[baseline_variant]["best"]
                        candidate_phrase = phrase_lenses[variant]["best"]
                        log_gain = (
                            candidate_phrase["best_average_log_probability"]
                            - baseline_phrase["best_average_log_probability"]
                        )
                        target_report["phrase_comparison"] = {
                            "average_log_probability_gain": log_gain,
                            "geometric_mean_probability_ratio": (
                                candidate_phrase["best_geometric_mean_probability"]
                                / baseline_phrase["best_geometric_mean_probability"]
                                if baseline_phrase["best_geometric_mean_probability"] > 0
                                else None
                            ),
                        }
                else:
                    target_report["phrase_lenses"] = {
                        "status": "all tokenizations exceed max_phrase_tokens",
                        "shortest_token_count": min(
                            len(sequence["token_ids"]) for sequence in sequences
                        ),
                    }
            item_report["targets"].append(target_report)

        for layer in probe_layers:
            item_report["probe_readouts"][str(layer)] = {
                name: readable_top_tokens(logits[layer], model.tokenizer, top_k)
                for name, logits in logits_by_variant.items()
            }
        item_report["stable_concepts"] = {
            name: stable_top_tokens(
                logits,
                layers,
                model.tokenizer,
                top_k=top_k,
                min_consecutive=2,
            )
            for name, logits in logits_by_variant.items()
        }
        item_report["confidence_concepts"] = {
            name: confidence_ranked_concepts(
                logits,
                layers,
                model.tokenizer,
                top_k=top_k,
            )
            for name, logits in logits_by_variant.items()
        }
        if baseline_variant:
            item_report["concept_comparison"] = compare_concept_rankings(
                item_report["confidence_concepts"][baseline_variant],
                item_report["confidence_concepts"][variant],
            )
        if decode_phrases:
            discovered_content_anchors = {
                name: stable_lifted_token_anchors(
                    logits,
                    reference_logits,
                    phrase_decode_layers,
                    model.tokenizer,
                    contrastive_weight=phrase_contrastive_weight,
                    top_k=phrase_anchor_candidate_top_k,
                    limit=phrase_anchor_candidate_limit,
                    min_persistence=0.5,
                    min_consecutive=2,
                    min_mean_log_probability_lift=phrase_anchor_min_lift,
                )
                for name, logits in logits_by_variant.items()
            }
            anchor_concepts = sorted(
                {
                    anchor["concept"]
                    for anchors in discovered_content_anchors.values()
                    for anchor in anchors
                }
            )
            anchor_similarities = (
                anchor_semantic_similarities(prompt, anchor_concepts)
                if phrase_anchor_count
                else {}
            )
            content_anchor_results = {
                name: select_relevant_token_anchors(
                    anchors,
                    anchor_similarities,
                    limit=phrase_anchor_count,
                    min_semantic_similarity=(
                        phrase_anchor_min_semantic_similarity
                    ),
                    prompt_script=dominant_text_script(prompt),
                    background_document_frequencies=(
                        anchor_background_frequencies[name]
                    ),
                    max_background_document_frequency=(
                        phrase_anchor_max_background_frequency
                    ),
                )
                for name, anchors in discovered_content_anchors.items()
            }
            content_anchors = {
                name: result["selected"]
                for name, result in content_anchor_results.items()
            }
            item_report["content_anchors"] = content_anchors
            item_report["content_anchor_diagnostics"] = {
                name: {
                    "candidate_count": result["candidate_count"],
                    "selected_count": result["selected_count"],
                    "generic_rejected_count": result[
                        "generic_rejected_count"
                    ],
                    "background_rejected_count": result[
                        "background_rejected_count"
                    ],
                    "script_mismatch_rejected_count": result[
                        "script_mismatch_rejected_count"
                    ],
                    "low_similarity_rejected_count": result[
                        "low_similarity_rejected_count"
                    ],
                    "candidates": result["candidates"],
                }
                for name, result in content_anchor_results.items()
            }
            freeform = {}
            for layer in phrase_decode_layers:
                phrase_lenses = {}
                for name in lenses:
                    raw_phrases = beam_search_phrases(
                        lambda prefix, lens_name=name, lens_layer=layer: (
                            continuation_logits(lens_name, prefix)[lens_layer]
                        ),
                        model.tokenizer,
                        reference_logits_for_prefix=reference_logits_for_prefix,
                        contrastive_weight=phrase_contrastive_weight,
                        min_reference_average_log_probability=(
                            phrase_reference_logprob_floor
                        ),
                        beam_width=phrase_beam_width,
                        max_tokens=phrase_max_tokens,
                        top_n=phrase_top_n * 2,
                    )
                    phrase_lenses[name] = consolidate_phrase_beams(
                        raw_phrases
                    )[:phrase_top_n]
                freeform[str(layer)] = {
                    "lenses": phrase_lenses,
                    "comparison": (
                        compare_phrase_beams(
                            phrase_lenses[baseline_variant],
                            phrase_lenses[variant],
                        )
                        if baseline_variant
                        else None
                    ),
                }
            item_report["freeform_phrases"] = freeform

            candidate_pool = {}
            for anchor_layer, decoded in freeform.items():
                for name, families in decoded["lenses"].items():
                    for rank, family in enumerate(families, 1):
                        for phrase in family["family_members"]:
                            key = (
                                phrase["text"].strip().casefold(),
                                tuple(phrase["token_ids"]),
                            )
                            candidate = candidate_pool.setdefault(
                                key,
                                {
                                    "text": phrase["text"],
                                    "display": phrase["display"],
                                    "token_ids": phrase["token_ids"],
                                    "token_count": phrase["token_count"],
                                    "completion_reason": phrase[
                                        "completion_reason"
                                    ],
                                    "proposal_mode": "layer_beam",
                                    "proposal_priority": 0,
                                    "anchor_hits": [],
                                    "best_anchor_average_log_probability": phrase[
                                        "average_log_probability"
                                    ],
                                    "best_anchor_contrastive_score": phrase[
                                        "average_contrastive_score"
                                    ],
                                },
                            )
                            candidate["anchor_hits"].append(
                                {
                                    "kind": "layer_beam",
                                    "layer": int(anchor_layer),
                                    "lens": name,
                                    "family_rank": rank,
                                }
                            )
                            candidate[
                                "best_anchor_average_log_probability"
                            ] = max(
                                candidate[
                                    "best_anchor_average_log_probability"
                                ],
                                phrase["average_log_probability"],
                            )
                            candidate["best_anchor_contrastive_score"] = max(
                                candidate["best_anchor_contrastive_score"],
                                phrase["average_contrastive_score"],
                            )
            for name, anchors in content_anchors.items():
                for rank, anchor in enumerate(anchors, 1):
                    key = (
                        anchor["text"].strip().casefold(),
                        tuple(anchor["token_ids"]),
                    )
                    candidate = candidate_pool.setdefault(
                        key,
                        {
                            "text": anchor["text"],
                            "display": anchor["display"],
                            "token_ids": anchor["token_ids"],
                            "token_count": 1,
                            "completion_reason": "content_anchor",
                            "proposal_mode": "content_anchor",
                            "proposal_priority": 1,
                            "anchor_validation": anchor[
                                "anchor_validation"
                            ],
                            "anchor_hits": [],
                            "best_anchor_average_log_probability": anchor[
                                "mean_average_log_probability"
                            ],
                            "best_anchor_contrastive_score": anchor[
                                "mean_contrastive_score"
                            ],
                        },
                    )
                    candidate["proposal_priority"] = max(
                        candidate.get("proposal_priority", 0), 1
                    )
                    candidate["anchor_hits"].append(
                        {
                            "kind": "content_anchor",
                            "lens": name,
                            "rank": rank,
                            "layers": anchor["proposal_layers"],
                            "top_k_persistence": anchor[
                                "top_k_persistence"
                            ],
                            "longest_consecutive": anchor[
                                "longest_consecutive"
                            ],
                            "mean_log_probability_lift": anchor[
                                "mean_log_probability_lift"
                            ],
                            "anchor_validation": anchor[
                                "anchor_validation"
                            ],
                        }
                    )
                    candidate["best_anchor_average_log_probability"] = max(
                        candidate["best_anchor_average_log_probability"],
                        anchor["mean_average_log_probability"],
                    )
                    candidate["best_anchor_contrastive_score"] = max(
                        candidate["best_anchor_contrastive_score"],
                        anchor["mean_contrastive_score"],
                    )
            candidates = select_phrase_family_candidates(
                list(candidate_pool.values()),
                limit=phrase_validation_limit,
                score_key="best_anchor_contrastive_score",
                priority_key="proposal_priority",
            )

            for candidate in candidates:
                token_ids = candidate["token_ids"]
                candidate["reference_score"] = score_reference_sequence(
                    [
                        reference_logits_for_prefix(tuple(token_ids[:step]))
                        for step in range(len(token_ids))
                    ],
                    token_ids,
                    model.tokenizer,
                )

            cross_layer_lenses = {}
            for name in lenses:
                rescored = []
                for candidate in candidates:
                    scoped_candidate = scope_phrase_candidate_to_lens(
                        candidate, name
                    )
                    token_ids = scoped_candidate["token_ids"]
                    logits_by_step = [
                        continuation_logits(name, tuple(token_ids[:step]))
                        for step in range(len(token_ids))
                    ]
                    rescored.append(
                        {
                            **scoped_candidate,
                            "sequence_score": score_token_sequence(
                                logits_by_step,
                                layers,
                                token_ids,
                                model.tokenizer,
                            ),
                        }
                    )
                cross_layer_lenses[name] = cross_layer_phrase_ranking(
                    rescored,
                    layers,
                    top_n=phrase_top_n,
                    max_log_probability_gap=phrase_max_logprob_gap,
                    min_persistence=phrase_min_persistence,
                    min_consecutive=phrase_min_consecutive,
                    min_relative_cross_layer_score=phrase_min_relative_score,
                    contrastive_weight=phrase_contrastive_weight,
                    min_reference_average_log_probability=(
                        phrase_reference_logprob_floor
                    ),
                )

            stable_by_lens = {
                name: [
                    phrase
                    for phrase in ranking
                    if phrase["passes_stability_filter"]
                ][:phrase_top_n]
                for name, ranking in cross_layer_lenses.items()
            }
            item_report["cross_layer_phrases"] = {
                "candidate_count": len(candidates),
                "proposal_candidate_count": len(candidate_pool),
                "content_anchor_candidate_count": sum(
                    candidate.get("proposal_mode") == "content_anchor"
                    for candidate in candidates
                ),
                "family_count": (
                    len(next(iter(cross_layer_lenses.values())))
                    if cross_layer_lenses
                    else 0
                ),
                "lenses": cross_layer_lenses,
                "stable": stable_by_lens,
                "comparison": (
                    compare_phrase_beams(
                        stable_by_lens[baseline_variant],
                        stable_by_lens[variant],
                    )
                    if baseline_variant
                    else None
                ),
            }
        report["items"].append(item_report)

        print(f"\n{'=' * 88}")
        print(f"{item_report['name'] or '(unnamed)'}  ...{prompt[-72:]!r}")
        print(
            f"readout position {position}/{input_ids.shape[1]} "
            f"after token {readout_token!r}"
        )
        if item_report["targets"]:
            print("targets:")
        for target in item_report["targets"]:
            summaries = []
            for name in lenses:
                metric = target["lenses"][name]
                rank = metric["best_rank"]
                if rank is None:
                    summaries.append(f"{name}=untokenizable")
                else:
                    summaries.append(
                        f"{name}=#{rank}@L{metric['best_rank_layer']} / "
                        f"{format_probability(metric['peak_probability'])}"
                        f"@L{metric['peak_probability_layer']}"
                    )
            comparison = target["comparison"]
            gain = (
                f"; rank gain {comparison['rank_gain']:+d}; peak probability "
                f"delta {format_probability_delta(comparison['peak_probability_delta'])}"
                if comparison
                else ""
            )
            metric_label = (
                "single token"
                if target["token_metric_kind"] == "exact_single_token"
                else "first-token proxy"
            )
            print(
                f"  {target['text']!r} [{metric_label}]: "
                f"{' | '.join(summaries)}{gain}"
            )
            phrase_lenses = target["phrase_lenses"]
            if phrase_lenses and "status" not in phrase_lenses:
                print("    teacher-forced full sequence:")
                for name in lenses:
                    best = phrase_lenses[name]["best"]
                    print(
                        f"      {name}={best['decoded_text']!r} "
                        f"({best['token_count']} tokens), mean p "
                        f"{format_probability(best['best_geometric_mean_probability'])}, "
                        f"worst token #{best['best_worst_token_rank']} "
                        f"at L{best['best_layer']}"
                    )
                phrase_comparison = target["phrase_comparison"]
                if phrase_comparison:
                    ratio = phrase_comparison["geometric_mean_probability_ratio"]
                    ratio_text = f"{ratio:.2f}x" if ratio is not None else "undefined"
                    print(
                        f"      {variant} gain: "
                        f"{phrase_comparison['average_log_probability_gain']:+.3f} "
                        f"nats/token ({ratio_text})"
                    )
            elif phrase_lenses:
                print(
                    f"    sequence score skipped: {phrase_lenses['status']} "
                    f"(shortest is {phrase_lenses['shortest_token_count']} tokens)"
                )
        print(f"probe-layer top {top_k}:")
        for layer in probe_layers:
            print(f"  L{layer}")
            for name in lenses:
                entries = item_report["probe_readouts"][str(layer)][name]
                tokens = "  ".join(
                    f"{entry['display']} {format_probability(entry['probability'])}"
                    for entry in entries
                )
                print(f"    {name}: {tokens or '(no readable tokens)'}")
        print("confidence-ranked concepts:")
        for name in lenses:
            ranked = item_report["confidence_concepts"][name]
            concepts = ", ".join(
                f"{entry['display']} "
                f"(relative {entry['relative_confidence']:.0%}, "
                f"mass {format_probability(entry['mean_probability_mass'])}, "
                f"top-k {entry['top_k_persistence']:.0%}, "
                f"streak {entry['longest_consecutive']})"
                for entry in ranked
            )
            print(f"  {name}: {concepts or '(none)'}")
        comparison = item_report["concept_comparison"]
        if comparison:
            shared = ", ".join(
                f"{entry['display']} ({entry['agreement']:.0%})"
                for entry in comparison["shared"]
            )
            divergent = ", ".join(
                f"{entry['display']} ({entry['confidence_delta']:+.4f})"
                for entry in comparison["divergent"]
            )
            print(f"J/R shared confidence: {shared or '(none)'}")
            print(f"largest confidence shifts ({variant} minus {baseline_variant}):")
            print(f"  {divergent or '(none)'}")
        if item_report["freeform_phrases"]:
            print("stable high-lift content anchors:")
            for name in lenses:
                anchors = item_report["content_anchors"][name]
                rendered = ", ".join(
                    f"{anchor['display']} "
                    f"(present {anchor['top_k_persistence']:.0%}, "
                    f"lift {anchor['mean_log_probability_lift']:+.2f}, "
                    f"prompt similarity "
                    f"{anchor['semantic_similarity_to_prompt']:.2f})"
                    for anchor in anchors
                )
                diagnostics = item_report["content_anchor_diagnostics"][name]
                rejection_summary = (
                    f"{diagnostics['generic_rejected_count']} generic, "
                    f"{diagnostics['background_rejected_count']} recurring, "
                    f"{diagnostics['script_mismatch_rejected_count']} script, "
                    f"{diagnostics['low_similarity_rejected_count']} weak rejected"
                )
                print(
                    f"  {name}: {rendered or '(abstained)'}; "
                    f"{rejection_summary}"
                )
            print("free-form contrastive phrase beams (mean probability, lift):")
            for layer, decoded in item_report["freeform_phrases"].items():
                print(f"  L{layer}")
                for name in lenses:
                    phrases = decoded["lenses"][name]
                    rendered = " | ".join(
                        f"{phrase['display']}{format_family_size(phrase)} "
                        f"({format_probability(phrase['geometric_mean_probability'])}, "
                        f"lift {phrase['average_log_probability_lift']:+.2f})"
                        for phrase in phrases
                    )
                    print(f"    {name}: {rendered or '(none)'}")
                phrase_comparison = decoded["comparison"]
                if phrase_comparison:
                    overlap = phrase_comparison["exact_overlap"]
                    overlap_text = f"{overlap:.0%}" if overlap is not None else "n/a"
                    print(f"    J/R family overlap: {overlap_text}")
        cross_layer = item_report["cross_layer_phrases"]
        if cross_layer:
            print(
                f"cross-layer phrase validation "
                f"({cross_layer['family_count']} families from "
                f"{cross_layer['candidate_count']} candidates):"
            )
            for name in lenses:
                stable = cross_layer["stable"][name]
                rendered = " | ".join(
                    f"{phrase['display']}"
                    f"{' [anchor]' if phrase.get('proposal_mode') == 'content_anchor' else ''}"
                    f"{format_family_size(phrase)}"
                    f"{format_content_span(phrase)} "
                    f"(relative {phrase['relative_cross_layer_score']:.0%}, "
                    f"present {phrase['top_candidate_persistence']:.0%}, "
                    f"streak {phrase['longest_consecutive']}, mean p "
                    f"{format_probability(phrase['mean_geometric_probability'])}, "
                    f"lift {phrase['mean_log_probability_lift']:+.2f} nats/token)"
                    for phrase in stable
                )
                suppressed = sum(
                    not phrase["passes_stability_filter"]
                    for phrase in cross_layer["lenses"][name]
                )
                print(
                    f"  {name}: {rendered or '(none stable)'}; "
                    f"suppressed {suppressed}"
                )
            phrase_comparison = cross_layer["comparison"]
            if phrase_comparison:
                overlap = phrase_comparison["exact_overlap"]
                overlap_text = f"{overlap:.0%}" if overlap is not None else "n/a"
                print(f"  stable J/R family overlap: {overlap_text}")

    if decode_phrases:
        print(
            f"\nteacher-forced forward passes (target + free-form): "
            f"{report['teacher_forced_forward_passes']}"
        )

    report_name = (
        f"{category}--{item_name}.json" if item_name else f"{category}.json"
    )
    report_parts = [os.path.dirname(lens_path), "readouts"]
    if report_group:
        report_parts.extend(("calibrations", report_group))
    report_path = os.path.join(*report_parts, report_name)
    if report_group and os.path.exists(report_path):
        raise FileExistsError(f"calibration source report already exists: {report_path}")
    write_json_atomic(report_path, report)
    outputs.commit()
    report["report_path"] = report_path
    print(f"\nsaved structured report: {report_path}")
    if compact_return:
        from rlens.calibration import calibration_records

        return {
            "report_path": report_path,
            "category": category,
            "run_ids": run_ids,
            "lens_artifact_identities": lens_artifact_identities,
            "records": calibration_records(report),
        }
    return report


@app.function(image=image, volumes=VOLUMES, timeout=300)
def save_calibration_report(
    model_id: str,
    variant: str,
    run_id: str | None,
    calibration_id: str,
    payload: dict,
) -> dict:
    """Save one immutable calibration summary beside the selected lens."""

    outputs.reload()
    lens_path, resolved_run_id = resolve_lens_artifact(
        OUT_DIR, model_id, variant, run_id=run_id
    )
    if len(calibration_id) > 128 or any(
        not (char.isalnum() or char in "._+-") for char in calibration_id
    ):
        raise ValueError(f"invalid calibration ID: {calibration_id!r}")
    calibration_dir = os.path.join(os.path.dirname(lens_path), "calibrations")
    report_path = os.path.join(calibration_dir, f"{calibration_id}.json")
    if os.path.exists(report_path):
        raise FileExistsError(f"calibration report already exists: {report_path}")
    document = {
        **payload,
        "calibration_id": calibration_id,
        "model_id": model_id,
        "variant": variant,
        "run_id": resolved_run_id,
    }
    write_json_atomic(report_path, document)
    write_json_atomic(
        os.path.join(calibration_dir, "latest.json"),
        {
            "calibration_id": calibration_id,
            "report_path": report_path,
            "model_id": model_id,
            "variant": variant,
            "run_id": resolved_run_id,
        },
    )
    outputs.commit()
    return {"calibration_id": calibration_id, "report_path": report_path}


@app.function(image=image, volumes={CACHE_DIR: hf_cache}, timeout=900)
def score_calibration_semantics(
    records: list[dict],
    embedding_model_id: str,
    holdout_fraction: float,
    split_seed: int,
) -> dict:
    """Attach target-aware semantic scores for offline calibration only."""

    import torch
    from huggingface_hub import model_info
    from transformers import AutoModel, AutoTokenizer

    from rlens.calibration import (
        attach_semantic_relevance,
        split_calibration_records,
    )

    revision = model_info(embedding_model_id).sha
    if not revision:
        raise RuntimeError(f"could not resolve a revision for {embedding_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        embedding_model_id, revision=revision
    )
    encoder = AutoModel.from_pretrained(embedding_model_id, revision=revision)
    encoder.eval()
    texts = sorted(
        {
            str(text)
            for record in records
            for text in (
                *record.get("targets", ()),
                *(
                    candidate["semantic_text"]
                    for lens in record.get("lenses", {}).values()
                    for candidate in lens.get("candidates", ())
                ),
            )
        }
    )
    embeddings = {}
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = encoder(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        normalized = torch.nn.functional.normalize(pooled, dim=1)
        embeddings.update(
            {
                text: vector
                for text, vector in zip(
                    batch, normalized.cpu().tolist(), strict=True
                )
            }
        )
    tuning, holdout = split_calibration_records(
        records,
        holdout_fraction=holdout_fraction,
        seed=split_seed,
    )
    enriched = [
        *attach_semantic_relevance(tuning, embeddings),
        *attach_semantic_relevance(holdout, embeddings),
    ]
    return {
        "evaluator": {
            "model_id": embedding_model_id,
            "revision": revision,
            "pooling": "attention-mask mean pooling with L2 normalization",
            "hard_negatives": "other targets within the same split only",
            "usage": "offline calibration only; never used to select runtime output",
        },
        "records": enriched,
    }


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
        shard_results = list(sharded.map(specs))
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
        merge_shards.remote(model_id, name, shard_results, meta)


@app.local_entrypoint()
def publish_hf(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens",
    repo_id: str = "hisku/open-r-lens-artifacts",
    run_id: str = "",
):
    """Publish one completed run to a private Hugging Face dataset repo."""
    result = publish_run_to_hf.remote(
        model_id, variant, repo_id, run_id=run_id or None
    )
    print(json.dumps(result, indent=2))


@app.local_entrypoint()
def released_compare(
    model_id: str = "Qwen/Qwen3.5-4B",
    released_slug: str = "qwen3.5-4b",
    run_id_j: str = "",
    run_id_r: str = "",
):
    """Run the 2x2 comparison on Modal, where both lenses already are."""
    compare_to_released.remote(
        model_id,
        released_slug,
        run_id_j=run_id_j or None,
        run_id_r=run_id_r or None,
    )


@app.local_entrypoint()
def merge_check(
    model_id: str = "Qwen/Qwen3.5-4B",
    variant: str = "r-lens",
    n_shards: int = 5,
    run_id: str = "",
):
    verify_merge.remote(model_id, variant, n_shards, run_id or None)


@app.local_entrypoint()
def shard_check(
    model_id: str = "Qwen/Qwen3.5-4B",
    n_shards: int = 5,
    layers: str = "0,1,2,3,10",
    run_id_j: str = "",
    run_id_r: str = "",
):
    """Compare per-shard spread of J and R at given layers."""
    wanted = [int(x) for x in layers.split(",")]
    fn = shard_diagnostics
    for variant, run_id in (("j-lens", run_id_j), ("r-lens", run_id_r)):
        fn.remote(model_id, variant, n_shards, wanted, run_id or None)


@app.local_entrypoint()
def merge_existing(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens-paper",
    n_shards: int = 5,
    run_id: str = "",
):
    """Merge shards already on the volume, without refitting.

    Fitting is the expensive half; a merge that fails for an unrelated reason
    should not cost a refit.
    """
    legacy = not run_id
    if legacy:
        from rlens.checkpoints import checkpoint_run_id

        slug = model_slug(model_id)
        paths = [
            f"{OUT_DIR}/{slug}/{variant}-shard{s}of{n_shards}/lens.pt"
            for s in range(n_shards)
        ]
        run_id = "legacy-" + checkpoint_run_id(
            {
                "schema_version": 1,
                "model_id": model_id,
                "variant": variant,
                "n_shards": n_shards,
                "paths": paths,
            }
        )
    else:
        paths = [
            str(
                artifact_shard_path(
                    OUT_DIR,
                    model_id,
                    variant,
                    run_id,
                    shard=shard,
                    n_shards=n_shards,
                )
            )
            for shard in range(n_shards)
        ]
    shard_results = [
        {
            "path": path,
            "run_id": run_id,
            "shard": shard,
            "n_shards": n_shards,
            "legacy": legacy,
        }
        for shard, path in enumerate(paths)
    ]
    merge_shards.remote(
        model_id,
        variant,
        shard_results,
        {"model_id": model_id, "variant": variant, "n_shards": n_shards,
         "note": "merged from existing shards", "legacy_shards": legacy},
    )


@app.local_entrypoint()
def logit_lens_floor(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "j-lens",
    k: int = 10,
    run_id: str = "",
):
    """The sanity floor: does transporting through J_l beat not transporting?"""
    scorer = evaluate_lens.with_options(gpu=_gpu_for(model_id))
    with_j = scorer.remote(
        model_id, variant, k=k, use_jacobian=True, run_id=run_id or None
    )
    without = scorer.remote(
        model_id, variant, k=k, use_jacobian=False, run_id=run_id or None
    )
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
    variant: str = "r-lens",
    baseline_variant: str = "j-lens",
    category: str = "association",
    n_items: int = 4,
    top_k: int = 10,
    run_id: str = "",
    baseline_run_id: str = "",
    item_name: str = "",
    max_phrase_tokens: int = 8,
    decode_phrases: bool = False,
    phrase_beam_width: int = 3,
    phrase_max_tokens: int = 4,
    phrase_top_n: int = 3,
    phrase_validation_limit: int = 8,
    phrase_proposal_layer_count: int = 3,
    phrase_anchor_count: int = 2,
    phrase_anchor_candidate_top_k: int = 256,
    phrase_anchor_candidate_limit: int = 64,
    phrase_anchor_min_lift: float = 0.0,
    phrase_anchor_semantic_model_id: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ),
    phrase_anchor_min_semantic_similarity: float = 0.3,
    phrase_anchor_use_background_profile: bool = True,
    phrase_anchor_max_background_frequency: float = 0.2,
    phrase_anchor_min_background_documents: int = 2,
    phrase_min_persistence: float = 0.25,
    phrase_min_consecutive: int = 2,
    phrase_min_relative_score: float = 0.0,
    phrase_max_logprob_gap: float = 2.0,
    phrase_contrastive_weight: float = 0.5,
    phrase_reference_logprob_floor: float = -6.0,
):
    """Compare readable lens outputs; pass an empty baseline for one lens."""
    result = inspect_readout.with_options(gpu=_gpu_for(model_id)).remote(
        model_id,
        variant,
        category,
        n_items,
        top_k,
        run_id=run_id or None,
        baseline_variant=baseline_variant or None,
        baseline_run_id=baseline_run_id or None,
        item_name=item_name or None,
        max_phrase_tokens=max_phrase_tokens,
        decode_phrases=decode_phrases,
        phrase_beam_width=phrase_beam_width,
        phrase_max_tokens=phrase_max_tokens,
        phrase_top_n=phrase_top_n,
        phrase_validation_limit=phrase_validation_limit,
        phrase_proposal_layer_count=phrase_proposal_layer_count,
        phrase_anchor_count=phrase_anchor_count,
        phrase_anchor_candidate_top_k=phrase_anchor_candidate_top_k,
        phrase_anchor_candidate_limit=phrase_anchor_candidate_limit,
        phrase_anchor_min_lift=phrase_anchor_min_lift,
        phrase_anchor_semantic_model_id=phrase_anchor_semantic_model_id,
        phrase_anchor_min_semantic_similarity=(
            phrase_anchor_min_semantic_similarity
        ),
        phrase_anchor_use_background_profile=(
            phrase_anchor_use_background_profile
        ),
        phrase_anchor_max_background_frequency=(
            phrase_anchor_max_background_frequency
        ),
        phrase_anchor_min_background_documents=(
            phrase_anchor_min_background_documents
        ),
        phrase_min_persistence=phrase_min_persistence,
        phrase_min_consecutive=phrase_min_consecutive,
        phrase_min_relative_score=phrase_min_relative_score,
        phrase_max_logprob_gap=phrase_max_logprob_gap,
        phrase_contrastive_weight=phrase_contrastive_weight,
        phrase_reference_logprob_floor=phrase_reference_logprob_floor,
    )
    print(f"structured report: {result['report_path']}")


@app.local_entrypoint()
def calibrate(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "r-lens",
    baseline_variant: str = "j-lens",
    categories: str = "association,multihop,multilingual,order-ops,poetry,typo",
    items_per_category: int = 3,
    sample_seed: int = 0,
    top_k: int = 10,
    run_id: str = "",
    baseline_run_id: str = "",
    phrase_beam_width: int = 3,
    phrase_max_tokens: int = 4,
    phrase_top_n: int = 3,
    phrase_validation_limit: int = 8,
    phrase_proposal_layer_count: int = 3,
    phrase_anchor_count: int = 2,
    phrase_anchor_candidate_top_k: int = 256,
    phrase_anchor_candidate_limit: int = 64,
    phrase_anchor_min_lift: float = 0.0,
    phrase_anchor_semantic_model_id: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ),
    phrase_anchor_min_semantic_similarity: float = 0.3,
    phrase_anchor_use_background_profile: bool = True,
    phrase_anchor_max_background_frequency: float = 0.2,
    phrase_anchor_min_background_documents: int = 2,
    phrase_min_persistence: float = 0.25,
    phrase_min_consecutive: int = 2,
    phrase_min_relative_score: float = 0.0,
    phrase_max_logprob_gap: float = 2.0,
    phrase_contrastive_weight: float = 0.5,
    phrase_reference_logprob_floor: float = -6.0,
    semantic_model_id: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ),
    semantic_holdout_fraction: float = 0.5,
    semantic_minimum_coverage: float = 0.8,
):
    """Sample categories in parallel and save readout calibration metrics."""

    from rlens.calibration import (
        DEFAULT_THRESHOLD_GRID,
        aggregate_calibration_records,
        anchor_background_profile,
        sweep_selection_thresholds,
    )

    selected_categories = [
        category.strip() for category in categories.split(",") if category.strip()
    ]
    if not selected_categories:
        raise ValueError("at least one category is required")
    if len(set(selected_categories)) != len(selected_categories):
        raise ValueError("categories must not contain duplicates")
    if items_per_category < 1:
        raise ValueError("items_per_category must be positive")
    if semantic_model_id and items_per_category < 2:
        raise ValueError(
            "semantic calibration needs at least two items per category"
        )
    if semantic_model_id and not 0 < semantic_holdout_fraction < 1:
        raise ValueError("semantic_holdout_fraction must be between zero and one")
    if semantic_model_id and not 0 <= semantic_minimum_coverage <= 1:
        raise ValueError("semantic_minimum_coverage must be between zero and one")

    calibration_id = uuid.uuid4().hex
    scorer = inspect_readout.with_options(gpu=_gpu_for(model_id))
    calls = {
        category: scorer.spawn(
            model_id,
            variant,
            category,
            items_per_category,
            top_k,
            run_id=run_id or None,
            baseline_variant=baseline_variant or None,
            baseline_run_id=baseline_run_id or None,
            decode_phrases=True,
            phrase_beam_width=phrase_beam_width,
            phrase_max_tokens=phrase_max_tokens,
            phrase_top_n=phrase_top_n,
            phrase_validation_limit=phrase_validation_limit,
            phrase_proposal_layer_count=phrase_proposal_layer_count,
            phrase_anchor_count=phrase_anchor_count,
            phrase_anchor_candidate_top_k=phrase_anchor_candidate_top_k,
            phrase_anchor_candidate_limit=phrase_anchor_candidate_limit,
            phrase_anchor_min_lift=phrase_anchor_min_lift,
            phrase_anchor_semantic_model_id=phrase_anchor_semantic_model_id,
            phrase_anchor_min_semantic_similarity=(
                phrase_anchor_min_semantic_similarity
            ),
            phrase_anchor_use_background_profile=(
                phrase_anchor_use_background_profile
            ),
            phrase_anchor_max_background_frequency=(
                phrase_anchor_max_background_frequency
            ),
            phrase_anchor_min_background_documents=(
                phrase_anchor_min_background_documents
            ),
            phrase_min_persistence=phrase_min_persistence,
            phrase_min_consecutive=phrase_min_consecutive,
            phrase_min_relative_score=phrase_min_relative_score,
            phrase_max_logprob_gap=phrase_max_logprob_gap,
            phrase_contrastive_weight=phrase_contrastive_weight,
            phrase_reference_logprob_floor=phrase_reference_logprob_floor,
            item_sample_seed=sample_seed,
            report_group=calibration_id,
            compact_return=True,
        )
        for category in selected_categories
    }
    results = {category: call.get() for category, call in calls.items()}
    run_ids = results[selected_categories[0]]["run_ids"]
    if any(result["run_ids"] != run_ids for result in results.values()):
        raise RuntimeError(
            "selected lens runs changed during calibration; rerun with explicit run IDs"
        )
    lens_artifact_identities = results[selected_categories[0]][
        "lens_artifact_identities"
    ]
    if any(
        result["lens_artifact_identities"] != lens_artifact_identities
        for result in results.values()
    ):
        raise RuntimeError(
            "selected lens artifacts changed during calibration; rerun the batch"
        )
    records = [
        record
        for category in selected_categories
        for record in results[category]["records"]
    ]
    semantic = None
    threshold_sweep = None
    if semantic_model_id:
        semantic = score_calibration_semantics.remote(
            records,
            semantic_model_id,
            semantic_holdout_fraction,
            sample_seed,
        )
        records = semantic["records"]
        baseline_selection_config = {
            "top_n": phrase_top_n,
            "min_persistence": phrase_min_persistence,
            "min_consecutive": phrase_min_consecutive,
            "max_log_probability_gap": phrase_max_logprob_gap,
            "reference_average_log_probability_floor": (
                phrase_reference_logprob_floor
            ),
            "min_relative_cross_layer_score": phrase_min_relative_score,
        }
        threshold_grid = {
            key: tuple(sorted({*values, baseline_selection_config[key]}))
            for key, values in DEFAULT_THRESHOLD_GRID.items()
        }
        threshold_grid["top_n"] = tuple(
            value for value in threshold_grid["top_n"] if value <= phrase_top_n
        )
        threshold_grid["reference_average_log_probability_floor"] = tuple(
            value
            for value in threshold_grid[
                "reference_average_log_probability_floor"
            ]
            if value >= phrase_reference_logprob_floor
        )
        threshold_sweep = sweep_selection_thresholds(
            records,
            variant,
            holdout_fraction=semantic_holdout_fraction,
            seed=sample_seed,
            minimum_tuning_coverage=semantic_minimum_coverage,
            grid=threshold_grid,
            baseline_config=baseline_selection_config,
        )
    category_summaries = {
        category: aggregate_calibration_records(results[category]["records"])
        for category in selected_categories
    }
    payload = {
        "schema_version": 3,
        "config": {
            "categories": selected_categories,
            "items_per_category": items_per_category,
            "sample_seed": sample_seed,
            "top_k": top_k,
            "baseline_variant": baseline_variant or None,
            "phrase_beam_width": phrase_beam_width,
            "phrase_max_tokens": phrase_max_tokens,
            "phrase_top_n": phrase_top_n,
            "phrase_validation_limit": phrase_validation_limit,
            "phrase_proposal_layer_count": phrase_proposal_layer_count,
            "phrase_anchor_count": phrase_anchor_count,
            "phrase_anchor_candidate_top_k": phrase_anchor_candidate_top_k,
            "phrase_anchor_candidate_limit": phrase_anchor_candidate_limit,
            "phrase_anchor_min_lift": phrase_anchor_min_lift,
            "phrase_anchor_semantic_model_id": phrase_anchor_semantic_model_id,
            "phrase_anchor_min_semantic_similarity": (
                phrase_anchor_min_semantic_similarity
            ),
            "phrase_anchor_use_background_profile": (
                phrase_anchor_use_background_profile
            ),
            "phrase_anchor_max_background_frequency": (
                phrase_anchor_max_background_frequency
            ),
            "phrase_anchor_min_background_documents": (
                phrase_anchor_min_background_documents
            ),
            "phrase_min_persistence": phrase_min_persistence,
            "phrase_min_consecutive": phrase_min_consecutive,
            "phrase_min_relative_score": phrase_min_relative_score,
            "phrase_max_logprob_gap": phrase_max_logprob_gap,
            "phrase_contrastive_weight": phrase_contrastive_weight,
            "phrase_reference_logprob_floor": phrase_reference_logprob_floor,
            "semantic_model_id": semantic_model_id or None,
            "semantic_holdout_fraction": semantic_holdout_fraction,
            "semantic_minimum_coverage": semantic_minimum_coverage,
        },
        "source_reports": {
            category: results[category]["report_path"]
            for category in selected_categories
        },
        "run_ids": run_ids,
        "lens_artifact_identities": lens_artifact_identities,
        "records": records,
        "anchor_background_profile": anchor_background_profile(
            records,
            minimum_document_count=phrase_anchor_min_background_documents,
        ),
        "overall": aggregate_calibration_records(records),
        "categories": category_summaries,
        "semantic_evaluator": semantic["evaluator"] if semantic else None,
        "threshold_sweep": threshold_sweep,
    }
    saved = save_calibration_report.remote(
        model_id,
        variant,
        run_ids[variant],
        calibration_id,
        payload,
    )

    def percent(value):
        return "n/a" if value is None else f"{value:.0%}"

    print("\n=== readable lens calibration ===")
    for category in selected_categories:
        summary = category_summaries[category]
        comparison = summary["comparison"]
        print(
            f"{category:14s} items={summary['item_count']:2d} "
            f"families={summary['family_count']:2d} "
            f"compression={percent(summary['family_compression_rate'])} "
            f"J/R overlap={percent(comparison['mean_stable_family_overlap'])}"
        )
        for lens, metrics in summary["lenses"].items():
            print(
                f"  {lens:12s} stable={percent(metrics['stable_item_coverage'])} "
                f"core={percent(metrics['core_family_coverage'])} "
                f"lexical-target={percent(metrics['lexical_core_target_item_rate'])} "
                f"hit@1000={percent(metrics['target_hit_at_1000'])}"
            )
    overall = payload["overall"]
    print(
        f"overall: items={overall['item_count']} targets={overall['target_count']} "
        f"compression={percent(overall['family_compression_rate'])} "
        f"median rank gain={overall['comparison']['median_target_rank_gain']}"
    )
    if threshold_sweep:
        baseline = threshold_sweep["baseline"]["holdout"]
        selected = threshold_sweep["selected"]["holdout"]
        print(
            "held-out semantic objective: "
            f"default={baseline['semantic_objective']:.3f} "
            f"selected={selected['semantic_objective']:.3f}; "
            f"coverage={selected['item_coverage']:.0%}"
        )
        print(f"tuning-selected thresholds: {threshold_sweep['selected']['config']}")
        comparison = threshold_sweep["heldout_comparison"]
        print(
            f"held-out delta={comparison['semantic_objective_delta']:+.3f}; "
            f"guidance={comparison['guidance']}"
        )
    print(f"saved calibration: {saved['report_path']}")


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

    # A tag gives replications their own human-readable variant channel. Run
    # IDs prevent artifact collisions even when the tag is omitted.
    suffix = f"-{tag}" if tag else ""
    for name in (f"j-lens{suffix}", f"r-lens{suffix}"):
        specs = [{**common, "variant": name, "shard": s} for s in range(n_shards)]
        shard_results = list(sharded.map(specs))
        merge_shards.remote(
            model_id,
            name,
            shard_results,
            {**{k: v for k, v in common.items() if k != "rules"},
             "variant": name,
             "rules": rules if name.startswith("r-lens") else {},
             "replicating": "camilablank/workspace-lenses",
             "gpu": gpu},
        )


@app.local_entrypoint()
def evaluate(
    model_id: str = "Qwen/Qwen3-0.6B",
    variant: str = "both",
    k: int = 10,
    run_id: str = "",
):
    """Score one variant, or a comma-separated list, or ``both``."""
    variants = (
        ["j-lens", "r-lens"]
        if variant == "both"
        else [v.strip() for v in variant.split(",") if v.strip()]
    )
    if run_id and len(variants) != 1:
        raise SystemExit("--run-id requires exactly one --variant")
    scorer = evaluate_lens.with_options(gpu=_gpu_for(model_id))
    results = {
        name: scorer.remote(model_id, name, k=k, run_id=run_id or None)
        for name in variants
    }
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
